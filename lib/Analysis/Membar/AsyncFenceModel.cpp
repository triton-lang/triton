#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::triton::membar {
namespace {

using FenceCFG = MembarCFG<AsyncFenceFacts>;

bool mayObserveBarrier(const Node<AsyncFenceFacts> &node,
                       ArrayRef<const BufferRegionFootprint *> barriers) {
  return isa<nvidia_gpu::WaitBarrierOp>(node.op) &&
         llvm::any_of(barriers, [&](const auto *barrier) {
           return mayOverlap(barrier, node.effects.completionBarrier);
         });
}

} // namespace

void AsyncFenceModel::describeThreadPredicate(Node<AsyncFenceFacts> &node,
                                              Block &block) {
  // The guarded accesses may execute. Fences inside the block cover only
  // the participating threads.
  block.walk([&](Operation *op) {
    Node<Facts> nested{.op = op};
    describe(nested);
    assert(nested.effects.async.empty() &&
           "unexpected async payload in compiler-generated thread guard");
    llvm::append_range(node.effects.generic, nested.effects.generic);
  });
}

bool AsyncFenceModel::describe(Node<AsyncFenceFacts> &node) {
  Operation *op = node.op;
  auto &facts = node.effects;
  auto &fixed = node.fixed;
  if (auto fence = dyn_cast<nvidia_gpu::FenceAsyncSharedOp>(op)) {
    fixed.after = coverage(fence.getBCluster() ? SyncKind::ClusterProxyFence
                                               : SyncKind::CTAProxyFence);
    return true;
  }
  if (auto barrier = dyn_cast<nvidia_gpu::ClusterBarrierOp>(op)) {
    if (!barrier.getRelaxed())
      fixed.after = bit(SyncKind::ClusterBarrier);
    return fixed != FixedSync{};
  }
  bool usesCompletionBarrier =
      isa<nvidia_gpu::AsyncSharedStoreOp, nvidia_gpu::AsyncCopyMbarrierArriveOp,
          nvidia_gpu::WaitBarrierOp>(op);
  if (usesCompletionBarrier) {
    Value barrier = cast<gpu::MBarrierOpInterface>(op).getBarrier();
    facts.completionBarrier = getFootprint(barrier);
  }
  for (const MemoryAccess &access : getMemoryAccesses(op)) {
    if (!access.isShared() || access.isShared(gpu::SharedKind::Barrier))
      continue;
    auto &payload =
        access.isShared(gpu::SharedKind::Async) ? facts.async : facts.generic;
    payload.push_back(getSharedAccess(op, access));
  }
  if (op->hasAttr("allocation.size")) {
    auto *scratch = getScratchFootprint(op);
    // Each CTA writes its own scratch. A distributed layout can read a peer's.
    facts.generic.push_back({scratch, /*isWrite=*/true});
    if (hasCrossCTAScratch(op))
      facts.generic.push_back({scratch, /*isWrite=*/false, /*crossCTA=*/true});
  }
  return !facts.generic.empty() || !facts.async.empty() ||
         usesCompletionBarrier ||
         isa<gpu::AsyncCommitGroupOp, gpu::AsyncWaitOp>(op);
}

static void recordCompletedWrites(FenceCFG &cfg) {
  using namespace nvidia_gpu;
  llvm::SetVector<const BufferRegionFootprint *> copyBarriers;
  for (const auto &node : cfg.nodes)
    if (isa<AsyncCopyMbarrierArriveOp>(node.op))
      copyBarriers.insert(node.effects.completionBarrier);

  for (const auto &producer : cfg.nodes) {
    bool copy = isa<gpu::AsyncCopyGlobalToLocalOp>(producer.op);
    if (!copy && !isa<AsyncSharedStoreOp>(producer.op))
      continue;
    // st.async names its barrier. A cp.async may signal any copy barrier.
    auto barriers = copy ? copyBarriers.getArrayRef()
                         : ArrayRef(producer.effects.completionBarrier);
    const SharedAccess &write = producer.effects.generic.front();
    walkEdges(
        cfg, producer, /*committed=*/0u,
        [&](unsigned point, bool committed,
            bool canExitWorker) -> std::optional<unsigned> {
          auto &node = cfg.nodes[point];
          // A worker that inherited the copy may reuse its issuer's warps.
          // Only a wait by the original issuer can retire it.
          bool inherited = node.inWorker && !canExitWorker;
          auto wait = dyn_cast<gpu::AsyncWaitOp>(node.op);
          bool groupWait = copy && wait && producer.inWorker == node.inWorker &&
                           (committed || inherited);
          // A sibling may have observed the write before the roles rejoin.
          bool roleExit =
              !inherited && isa<gpu::WarpYieldOp, gpu::WarpReturnOp>(node.op);
          if ((groupWait || roleExit || mayObserveBarrier(node, barriers)) &&
              !llvm::is_contained(node.effects.generic, write))
            node.effects.generic.push_back(write);
          if (groupWait && !inherited && wait.getNum() == 0)
            return std::nullopt;
          return committed || (copy && isa<gpu::AsyncCommitGroupOp>(node.op));
        });
  }
}

SmallVector<Demand> AsyncFenceModel::discoverDemands(FenceCFG &cfg) {
  recordCompletedWrites(cfg);
  // Observing async-proxy completion already orders subsequent generic
  // accesses. Only the generic -> async direction needs an explicit fence.
  SmallVector<Demand> demands;
  for (auto [sink, consumer] : llvm::enumerate(cfg.nodes))
    for (const auto &async : consumer.effects.async)
      for (auto [source, producer] : llvm::enumerate(cfg.nodes))
        for (const auto &generic : producer.effects.generic) {
          if (!generic.conflicts(async))
            continue;
          // The async operand selects the address window. A CTA fence
          // covers peer accesses only after the owner acquires them.
          SyncKind fence = async.crossCTA ? SyncKind::ClusterProxyFence
                                          : SyncKind::CTAProxyFence;
          Path path = generic.crossCTA && !async.crossCTA
                          ? Path::ClusterThenProxy
                          : Path::Any;
          demands.push_back({unsigned(source), unsigned(sink), fence, path});
        }
  coalesceDemands(demands);
  return demands;
}

} // namespace mlir::triton::membar

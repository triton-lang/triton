#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::triton::membar {
namespace {

using FenceCFG = MembarCFG<AsyncFenceFacts>;
using Event = AsyncFenceFacts::Event;

bool mayObserveBarrier(const AsyncFenceFacts &facts,
                       ArrayRef<const BufferRegionFootprint *> barriers) {
  return facts.event == Event::WaitBarrier &&
         llvm::any_of(barriers, [&](const auto *barrier) {
           return mayOverlap(barrier, facts.completionBarrier);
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

void AsyncFenceModel::describe(Node<AsyncFenceFacts> &node) {
  Operation *op = node.op;
  auto &facts = node.effects;
  auto &fixed = node.fixed;
  if (auto fence = dyn_cast<nvidia_gpu::FenceAsyncSharedOp>(op)) {
    fixed.after = coverage(fence.getBCluster() ? SyncKind::ClusterProxyFence
                                               : SyncKind::CTAProxyFence);
    return;
  }
  fixed = FixedSync::fromStages(nvidia_gpu::getClusterBarrierStages(op),
                                bit(SyncKind::ClusterBarrier));
  if (isa<gpu::AsyncCopyGlobalToLocalOp>(op))
    facts.event = Event::Copy;
  else if (isa<gpu::AsyncCommitGroupOp>(op))
    facts.event = Event::CommitGroup;
  else if (auto wait = dyn_cast<gpu::AsyncWaitOp>(op))
    facts.event = wait.getNum() ? Event::WaitGroup : Event::WaitAllGroups;
  else if (isa<gpu::WarpYieldOp, gpu::WarpReturnOp>(op))
    facts.event = Event::RoleExit;
  else if (auto store = dyn_cast<nvidia_gpu::AsyncSharedStoreOp>(op)) {
    facts.event = Event::Store;
    facts.completionBarrier = getFootprint(store.getBarrier());
  } else if (auto arrive =
                 dyn_cast<nvidia_gpu::AsyncCopyMbarrierArriveOp>(op)) {
    facts.event = Event::CopyArrival;
    facts.completionBarrier = getFootprint(arrive.getBarrier());
  } else if (auto wait = dyn_cast<nvidia_gpu::WaitBarrierOp>(op)) {
    facts.event = Event::WaitBarrier;
    facts.completionBarrier = getFootprint(wait.getBarrier());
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
    if (fixed.inside)
      facts.generic.push_back({scratch, /*isWrite=*/false, /*crossCTA=*/true});
  }
}

static void recordCompletedWrites(FenceCFG &cfg) {
  llvm::SetVector<const BufferRegionFootprint *> copyBarriers;
  for (const auto &node : cfg.nodes)
    if (node.effects.event == Event::CopyArrival)
      copyBarriers.insert(node.effects.completionBarrier);

  for (const auto &producer : cfg.nodes) {
    bool copy = producer.effects.event == Event::Copy;
    if (!copy && producer.effects.event != Event::Store)
      continue;
    // st.async names its barrier. A cp.async may signal any copy barrier.
    auto barriers = copy ? copyBarriers.getArrayRef()
                         : ArrayRef(producer.effects.completionBarrier);
    const SharedAccess &write = producer.effects.generic.front();
    walkEdges(cfg, producer, /*committed=*/0u,
              [&](unsigned point, bool committed,
                  bool canExitWorker) -> std::optional<unsigned> {
                auto &node = cfg.nodes[point];
                // A worker that inherited the copy may reuse its issuer's
                // warps. Only a wait by the original issuer can retire it.
                bool inherited = node.inWorker && !canExitWorker;
                Event event = node.effects.event;
                bool groupWait = copy &&
                                 (event == Event::WaitGroup ||
                                  event == Event::WaitAllGroups) &&
                                 producer.inWorker == node.inWorker &&
                                 (committed || inherited);
                // A sibling may have observed the write before the roles
                // rejoin.
                bool roleExit = !inherited && event == Event::RoleExit;
                if ((groupWait || roleExit ||
                     mayObserveBarrier(node.effects, barriers)) &&
                    !llvm::is_contained(node.effects.generic, write))
                  node.effects.generic.push_back(write);
                if (groupWait && !inherited && event == Event::WaitAllGroups)
                  return std::nullopt;
                return committed || (copy && event == Event::CommitGroup);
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

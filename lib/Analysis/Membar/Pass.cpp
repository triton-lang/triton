#include "triton/Analysis/Membar/Pass.h"
#include "triton/Analysis/CallGraph.h"
#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Membar/Dependencies.h"
#include "triton/Analysis/Membar/Solver.h"
#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"

#include <algorithm>

#define DEBUG_TYPE "membar-placement"

namespace mlir::triton::membar {
namespace {

template <typename Facts>
FailureOr<llvm::BitVector>
placeRequired(FunctionOpInterface function, const MembarCFG<Facts> &cfg,
              ArrayRef<Demand> required, ArrayRef<SyncKind> actions) {
  auto cut = solveMembarCut(cfg, required, actions);
  if (!cut)
    return function.emitError("synchronization demand has no legal cut");
  LLVM_DEBUG({
    llvm::dbgs() << function.getName() << ": " << cfg.nodes.size()
                 << " CFG points, " << required.size() << " demands, "
                 << cut->sites.count() << " sites, cost " << cut->cost
                 << ", lower bound " << cut->lowerBound << "\n";
  });
  for (unsigned id : cut->sites.set_bits()) {
    const auto &node = cfg.nodes[id / actions.size()];
    Operation *before = node.op;
    SyncKind action = actions[id % actions.size()];
    OpBuilder builder(before);
    auto loc = before->getLoc();
    switch (action) {
    case SyncKind::ClusterTMemBarrier:
    case SyncKind::ClusterBarrier:
    case SyncKind::ClusterFenceMbarInit: {
      // The specialized release must run on the thread that issued the init.
      bool init = action == SyncKind::ClusterFenceMbarInit && node.body == 0;
      if (init)
        nvidia_gpu::FenceMBarrierInitReleaseClusterOp::create(builder, loc);
      // An existing rendezvous at a selected site is a relaxed barrier.
      if (auto barrier = dyn_cast<nvidia_gpu::ClusterBarrierOp>(before))
        barrier.setRelaxed(init);
      else
        nvidia_gpu::ClusterBarrierOp::create(builder, loc, /*relaxed=*/init);
      break;
    }
    case SyncKind::CTAProxyFence:
    case SyncKind::ClusterProxyFence:
      nvidia_gpu::FenceAsyncSharedOp::create(
          builder, loc, action == SyncKind::ClusterProxyFence);
      break;
    case SyncKind::WaitLoad:
    case SyncKind::WaitStore:
      nvidia_gpu::TMEMWaitOp::create(builder, loc,
                                     action == SyncKind::WaitLoad
                                         ? nvidia_gpu::TMEMWaitKind::LOAD
                                         : nvidia_gpu::TMEMWaitKind::STORE);
      break;
    case SyncKind::RegionBarrier:
    case SyncKind::WarpBarrier:
      gpu::BarrierOp::create(builder, loc, gpu::AddrSpace::Local,
                             action == SyncKind::WarpBarrier
                                 ? gpu::BarrierScope::Warp
                                 : gpu::BarrierScope::CTA);
      break;
    }
  }
  return std::move(cut->sites);
}

// Invalidation is required before reusing a counter's bytes. Views, constants
// and deallocations in the return block's cleanup sequence cannot reuse them.
void eraseTerminalInvalidations(FunctionOpInterface kernel) {
  for (auto ret : kernel.getFunctionBody().getOps<triton::ReturnOp>()) {
    for (Operation *op = ret->getPrevNode(); op;) {
      Operation *prev = op->getPrevNode();
      if (isa<nvidia_gpu::InvalBarrierOp>(op))
        op->erase();
      else if (!isa<gpu::LocalDeallocOp>(op) &&
               !op->hasTrait<OpTrait::MemDescViewTrait>() &&
               !op->hasTrait<OpTrait::ConstantLike>())
        break;
      op = prev;
    }
  }
}

template <typename T, typename Model, typename Discover>
LogicalResult placeAcrossRoles(const CallGraph<T> &calls, Model &model,
                               Discover discover, ArrayRef<SyncKind> actions) {
  MembarCFGBuilder builder(model, calls.getModuleOp());
  for (auto function : calls.getRoots()) {
    auto cfg =
        builder.build(function.getFunctionBody(), /*expandWarpRoles=*/true);
    if (failed(placeRequired(function, cfg, discover(cfg), actions)))
      return failure();
  }
  return success();
}

} // namespace

LogicalResult placeProxyFences(ModuleOp module, BufferRegionAnalysis &regions) {
  AsyncFenceModel model(regions);
  return placeAcrossRoles(
      CallGraph<int>(module), model, AsyncFenceModel::discoverDemands,
      {SyncKind::ClusterProxyFence, SyncKind::CTAProxyFence});
}

LogicalResult placeClusterBarriers(ModuleAllocation &allocation,
                                   BufferRegionAnalysis &regions) {
  ModuleOp module = allocation.getModuleOp();
  if (gpu::TritonGPUDialect::getNumCTAs(module) == 1)
    return success();

  // Once shared memory is allocated, paired kernels can keep their final
  // counters live through the TMEM exit barrier. Worker dispatch has separate
  // scratch for the lifetime of the kernel.
  if (module->hasAttr("ttg.shared") && nvidia_gpu::getModuleTwoCTAs(module))
    for (auto function : allocation.getRoots())
      if (isKernel(function))
        eraseTerminalInvalidations(function);

  MembarModel model(allocation, regions, SMemModel::Mode::Cluster);
  return placeAcrossRoles(
      allocation, model, discoverClusterDemands,
      {SyncKind::ClusterTMemBarrier, SyncKind::ClusterFenceMbarInit});
}

LogicalResult placeBarriers(ModuleAllocation &moduleAllocation,
                            BufferRegionAnalysis &regions,
                            MembarFilterFn sharedFilter, PlacementMode mode,
                            DenseSet<Operation *> distributable) {
  ModuleOp module = moduleAllocation.getModuleOp();
  std::optional<TMemModel> tmem;
  if (mode != PlacementMode::Shared)
    tmem.emplace(module, regions);

  auto sharedMode = mode == PlacementMode::TensorMemory
                        ? SMemModel::Mode::SynchronizationOnly
                        : SMemModel::Mode::AllEffects;
  MembarModel model(moduleAllocation, regions, sharedMode,
                    tmem ? &*tmem : nullptr);
  MembarCFGBuilder builder(model, module);
  for (auto function : moduleAllocation.getRoots()) {
    // Callee footprints are in kernel coordinates.
    Allocation &allocation = *moduleAllocation.getFuncData(function);
    SmallVector<Region *> bodies{&function.getFunctionBody()};
    function.walk([&](gpu::WarpSpecializeOp ws) {
      bodies.push_back(&ws.getDefaultRegion());
      llvm::append_range(bodies, ws.getPartitionRegions());
    });
    for (Region *body : bodies) {
      auto cfg = builder.build(*body, /*expandWarpRoles=*/false);
      // A shared callee occurs once per role graph. The first role chooses
      // its notification modes. Later roles see the emitted modes as fixed.
      for (auto &node : cfg.nodes)
        if (distributable.erase(node.op))
          node.effects.arrivalMode = ArrivalMode::Either;
      auto demands = discoverDemands(cfg, allocation, sharedFilter);
      // A later region barrier can cover an arrival's warp barrier by
      // moving ahead of the signal. Place independent demands first so
      // each warp can signal before the region joins to reuse storage.
      auto split = llvm::partition(demands.required, [&](const Demand &d) {
        const auto &sink = cfg.nodes[d.sink].effects;
        return d.first == SyncKind::WarpBarrier && sink.shared.peerArrival &&
               sink.arrivalMode == ArrivalMode::Either;
      });
      // A store's warp barrier can cover both a peer arrival and the next
      // access to the same bytes. Let the second cut place them together.
      if (split != demands.required.begin())
        split = std::partition(
            split, demands.required.end(), [&](const Demand &d) {
              return d.first == SyncKind::WarpBarrier &&
                     !isa<gpu::MBarrierOpInterface>(cfg.nodes[d.sink].op);
            });
      ArrayRef<Demand> warpDemands(demands.required.begin(), split);
      ArrayRef<Demand> independent(split, demands.required.end());
      auto sites = placeRequired(function, cfg, independent, ACTIONS);
      if (failed(sites))
        return failure();

      // Without a region barrier, each warp must contribute its own arrival.
      for (unsigned sink :
           findUncoveredSinks(cfg, demands.optional, ACTIONS, *sites)) {
        Operation *op = cfg.nodes[sink].op;
        if (auto arrive = dyn_cast<nvidia_gpu::ArriveBarrierOp>(op))
          arrive.setPerWarp(true);
        else
          cast<nvidia_gpu::BarrierExpectOp>(op).setPerWarp(true);
      }

      // Keep the first cut fixed. The second can share warp barriers among
      // arrivals and place them only on paths that need them.
      if (!warpDemands.empty()) {
        for (unsigned site : sites->set_bits())
          cfg.nodes[site / ACTIONS.size()].fixed.before |=
              coverage(ACTIONS[site % ACTIONS.size()]);
        if (failed(placeRequired(function, cfg, warpDemands,
                                 {SyncKind::WarpBarrier})))
          return failure();
      }
    }
  }
  return success();
}

} // namespace mlir::triton::membar

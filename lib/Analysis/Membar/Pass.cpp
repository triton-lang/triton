#include "triton/Analysis/Membar/Pass.h"
#include "triton/Analysis/CallGraph.h"
#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Membar/Dependencies.h"
#include "triton/Analysis/Membar/Solver.h"
#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/Support/Debug.h"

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
    case SyncKind::TMemRelease:
    case SyncKind::TMemAcquire:
      nvidia_gpu::TCGen5FenceOp::create(builder, loc,
                                        action == SyncKind::TMemRelease);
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

  // At a shared insertion point both waits precede a single release, and
  // the acquire follows the rendezvous.
  constexpr std::array tmemActions{
      SyncKind::WaitLoad,      SyncKind::WaitStore,   SyncKind::TMemRelease,
      SyncKind::RegionBarrier, SyncKind::WarpBarrier, SyncKind::TMemAcquire};
  ArrayRef<SyncKind> actions = tmem ? ArrayRef(tmemActions) : ArrayRef(ACTIONS);

  auto sharedMode = mode == PlacementMode::TensorMemory
                        ? SMemModel::Mode::SynchronizationOnly
                        : SMemModel::Mode::AllEffects;
  MembarModel model(moduleAllocation, regions, sharedMode,
                    tmem ? &*tmem : nullptr);
  MembarCFGBuilder builder(model, module);
  for (auto function : moduleAllocation.getRoots()) {
    if (tmem) {
      // A completion may be observed and forwarded by different warp roles.
      // Place the acquire before the release at a relay. The regional solver
      // then sees that release and joins the lanes before an elected arrival.
      auto cfg =
          builder.build(function.getFunctionBody(), /*expandWarpRoles=*/true);
      auto demands = discoverTMemCompletions(cfg, regions);
      if (failed(placeRequired(function, cfg, demands,
                               {SyncKind::TMemAcquire, SyncKind::TMemRelease})))
        return failure();
    }
    // Callee footprints are in kernel coordinates.
    Allocation &allocation = *moduleAllocation.getFuncData(function);
    DenseSet<Operation *> publishedLaunches;
    SmallVector<Region *> bodies{&function.getFunctionBody()};
    function.walk([&](gpu::WarpSpecializeOp ws) {
      bodies.push_back(&ws.getDefaultRegion());
      llvm::append_range(bodies, ws.getPartitionRegions());
    });
    for (Region *body : bodies) {
      auto cfg = builder.build(*body, /*expandWarpRoles=*/false);
      // Model the launch rendezvous as a predecessor of each role when
      // the parent had to publish a transfer before launching the roles.
      if (auto ws = body->getParentOfType<gpu::WarpSpecializeOp>();
          ws && publishedLaunches.contains(ws)) {
        unsigned entry = cfg.nodes.size();
        cfg.nodes.push_back({.op = ws.getOperation(),
                             .effects = {.tensor = {.observesPeer = true}},
                             .next = {{0}},
                             .insertionPointId = entry});
      }
      // A shared callee occurs once per role graph. The first role chooses
      // its notification modes. Later roles see the emitted modes as fixed.
      for (auto &node : cfg.nodes)
        if (distributable.erase(node.op))
          node.effects.arrivalMode = ArrivalMode::Either;
      auto [required, optional] =
          discoverDemands(cfg, allocation, sharedFilter);
      for (const Demand &d : required)
        if (d.path == Path::TMemRelease &&
            isa<gpu::WarpSpecializeOp>(cfg.nodes[d.sink].op))
          publishedLaunches.insert(cfg.nodes[d.sink].op);
      auto sites = placeRequired(function, cfg, required, actions);
      if (failed(sites))
        return failure();
      for (unsigned sink : findUncoveredSinks(cfg, optional, actions, *sites)) {
        Operation *op = cfg.nodes[sink].op;
        if (auto arrive = dyn_cast<nvidia_gpu::ArriveBarrierOp>(op))
          arrive.setPerWarp(true);
        else
          cast<nvidia_gpu::BarrierExpectOp>(op).setPerWarp(true);
      }
    }
  }
  return success();
}

} // namespace mlir::triton::membar

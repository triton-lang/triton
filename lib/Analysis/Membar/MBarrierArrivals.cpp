#include "triton/Analysis/Membar/MBarrierArrivals.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "triton/Analysis/Membar/Pass.h"
#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"

#include <numeric>

namespace mlir::triton::membar {

namespace {

using namespace nvidia_gpu;

struct BarrierUses {
  SmallVector<InitBarrierOp> inits;
  SmallVector<ArriveBarrierOp> arrivals;
  SmallVector<BarrierExpectOp> expects;
  SmallVector<WaitBarrierOp, 1> waits;
  bool softwareOnly = true;
  bool closed = true;

  bool add(Operation *op) {
    // A group with a per-warp contribution already has finalized counts.
    if (auto init = dyn_cast<InitBarrierOp>(op))
      inits.push_back(init);
    else if (auto arrive = dyn_cast<ArriveBarrierOp>(op);
             arrive && !arrive.getPerWarp())
      arrivals.push_back(arrive);
    else if (auto expect = dyn_cast<BarrierExpectOp>(op);
             expect && !expect.getPerWarp())
      expects.push_back(expect);
    else
      return false;
    return true;
  }
};

// Validate the full group before Membar; later subsets need no larger scale.
static uint64_t getDistributionScale(const BarrierUses &uses,
                                     bool distributeAll) {
  auto usePerWarp = [=](auto op) { return distributeAll || op.getPerWarp(); };
  if (uses.inits.empty())
    return 0;
  constexpr uint64_t maxCount = (1 << 20) - 1;
  uint64_t maxInitCount = 0;
  for (InitBarrierOp init : uses.inits) {
    // Lowering counts all CTAs that contribute to the same physical barrier.
    uint64_t ctasPerBarrier =
        gpu::lookupNumCTAs(init) / init.getAlloc().getType().getNumElements();
    maxInitCount =
        std::max(maxInitCount, uint64_t(init.getCount()) * ctasPerBarrier);
  }
  // Each distributed expectation contributes exactly once per warp.
  // Ordinary arrivals can split any count divisible by their warp count.
  auto first = llvm::find_if(uses.expects, usePerWarp);
  uint64_t scale =
      first == uses.expects.end() ? 1 : gpu::lookupNumWarps(*first);
  for (ArriveBarrierOp arrive : uses.arrivals) {
    if (!usePerWarp(arrive))
      continue;
    uint64_t numWarps = gpu::lookupNumWarps(arrive);
    // Each count * scale must be divisible by numWarps. Take the least
    // common multiple of the factors still missing from each count.
    scale = std::lcm(
        scale, numWarps / std::gcd(numWarps, uint64_t(arrive.getCount())));
  }
  for (BarrierExpectOp expect : uses.expects) {
    if (!usePerWarp(expect))
      continue;
    // A phase has at most maxInitCount expectations. Bound the transaction
    // balance even when copies complete before other warps add their shares.
    if (scale == 1 || gpu::lookupNumWarps(expect) != scale ||
        expect.getSize() > maxCount / maxInitCount ||
        expect.getSize() % scale != 0)
      return 0;
  }
  for (ArriveBarrierOp arrive : uses.arrivals)
    if (arrive.getCount() > maxCount / scale)
      return 0;
  if (maxInitCount > maxCount / scale)
    return 0;
  return scale;
}

static bool hasSingleOrigin(const RegionInfo &info) {
  return !info.views.empty() && llvm::all_of(info.views, [&](const auto &view) {
    return view.allocation == info.views.begin()->allocation;
  });
}

static SmallVector<BarrierUses> collectGroups(ModuleAllocation &allocation,
                                              BufferRegionAnalysis &regions,
                                              int computeCapability,
                                              bool inferOrdering) {
  // Completing arrivals with an explicit count requires SM90.
  if (computeCapability < 90)
    return {};
  SmallVector<BarrierUses> groups;
  for (auto fn : allocation.getModuleOp().getOps<FunctionOpInterface>()) {
    auto &buffers = *allocation.getFuncData(fn);
    DenseMap<Allocation::BufferId, BarrierUses> uses;
    fn.walk([&](Operation *op) {
      // Aliases already follow views, block arguments and warp captures.
      if (op->hasTrait<OpTrait::MemDescViewTrait>() ||
          isa<arith::SelectOp, BranchOpInterface,
              gpu::WarpSpecializePartitionsOp, gpu::WarpYieldOp>(op))
        return;
      // Wait dependencies only keep allocations live. Transaction completions
      // update the byte balance. These uses can refer to differently scaled
      // counters because none of them changes the arrival count.
      if (isa<InvalBarrierOp, gpu::LocalDeallocOp>(op))
        return;
      if (isa<WaitBarrierOp>(op) || completesTransactions(op)) {
        // Count scaling is independent of ordering. A hardware completion
        // or an ambiguous wait precludes changing the synchronization.
        if (!inferOrdering)
          return;
        auto wait = dyn_cast<WaitBarrierOp>(op);
        for (Value bar : cast<gpu::MBarrierOpInterface>(op).getBarriers()) {
          auto ids = buffers.getAllBufferIdsWithAliases(bar);
          for (auto id : ids) {
            auto &group = uses[id];
            if (!wait || ids.size() != 1 ||
                !hasSingleOrigin(regions.getRegionInfo(bar)))
              group.softwareOnly = false;
            else
              group.waits.push_back(wait);
          }
        }
        return;
      }
      for (Value value : op->getOperands()) {
        if (!isa<gpu::MemDescType>(value.getType()))
          continue;
        // Alias IDs retain the known inputs to an unknown join. The region
        // also tracks descriptors from other allocation frames.
        auto ids = buffers.getAllBufferIdsWithAliases(value);
        for (auto id : ids) {
          auto &group = uses[id];
          if (group.closed)
            group.closed = ids.size() == 1 &&
                           hasSingleOrigin(regions.getRegionInfo(value)) &&
                           group.add(op);
        }
      }
    });
    for (auto &[id, group] : uses)
      if (group.closed && getDistributionScale(group, /*distributeAll=*/true))
        groups.push_back(std::move(group));
  }
  return groups;
}

// A barrier's deps only describe liveness. Collect every possible producer
// before an arrival and consumer after a wait, including loop-carried effects.
// The same ordering must work for every phase and slot in the allocation.
struct HandoffEffects {
  SmallVector<AsyncFenceFacts::Access> generic, async;
  bool global = false;
  bool globalWrite = false;
};

// A private completion cannot relay the handoff to another role or CTA.
static bool privateCompletion(gpu::MBarrierOpInterface op,
                              BufferRegionAnalysis &regions) {
  return llvm::all_of(op.getBarriers(), [&](Value value) {
    const auto &info = regions.getRegionInfo(value);
    return hasSingleOrigin(info) && info.views.begin()->allocation &&
           hasRegionLocalUses(info.views.begin()->allocation->getResult(0));
  });
}

template <bool before>
static bool collectEffects(const BarrierUses &uses, Operation *outer,
                           BufferRegionAnalysis &regions,
                           HandoffEffects &effects) {
  AsyncFenceModel model(regions);
  llvm::SmallSetVector<Operation *, 32> work;
  auto advance = [&](Operation *op) {
    if (Operation *next = before ? op->getPrevNode() : op->getNextNode()) {
      work.insert(next);
    } else if (before) {
      for (Block *pred : op->getBlock()->getPredecessors())
        work.insert(pred->getTerminator());
    } else {
      for (Block *succ : op->getSuccessors())
        work.insert(&succ->front());
    }
  };
  if constexpr (before)
    llvm::for_each(uses.arrivals, advance);
  else
    llvm::for_each(uses.waits, advance);
  if (outer)
    advance(outer);
  for (unsigned i = 0; i < work.size(); ++i) {
    Operation *op = work[i];
    advance(op);
    if (isa<BranchOpInterface, triton::ReturnOp, gpu::WarpYieldOp,
            gpu::WarpReturnOp, gpu::BarrierOp, ClusterBarrierOp,
            FenceAsyncSharedOp, FenceMBarrierInitReleaseClusterOp,
            gpu::LocalDeallocOp, InitBarrierOp, InvalBarrierOp>(op))
      continue;
    // A wait can import another role's writes. A signal can forward the
    // acquire to consumers outside this CFG. Earlier/later phases of this
    // allocation are covered because we visit all of its endpoints together.
    if (auto wait = dyn_cast<WaitBarrierOp>(op)) {
      if (before && !llvm::is_contained(uses.waits, wait))
        return false;
      continue;
    }
    if (auto arrive = dyn_cast<ArriveBarrierOp>(op)) {
      if (!before && !llvm::is_contained(uses.arrivals, arrive))
        return false;
      continue;
    }
    // An uninitialized accumulator publishes nothing. The consumer may
    // read the MMA result because no producer TMEM accesses are allowed.
    if (auto alloc = dyn_cast<TMEMAllocOp>(op); alloc && !alloc.getSrc())
      continue;
    if (!before && isa<TMAStoreWaitOp, WarpGroupDotWaitOp, TMEMLoadOp>(op))
      continue;
    if (isa<triton::LoadOp, triton::StoreOp>(op)) {
      effects.global = true;
      effects.globalWrite |= isa<triton::StoreOp>(op);
      continue;
    }
    if (!before &&
        isa<BarrierExpectOp, AsyncLoadOpInterface, MMAv5OpInterface>(op)) {
      if (!privateCompletion(cast<gpu::MBarrierOpInterface>(op), regions))
        return false;
      if (isa<BarrierExpectOp>(op))
        continue;
    }
    if (!before && isa<AsyncLoadOpInterface, AsyncStoreOpInterface>(op)) {
      effects.global = true;
      effects.globalWrite |= isa<AsyncStoreOpInterface>(op);
    } else if (!isa<gpu::LocalAllocOp, gpu::LocalLoadOp, gpu::LocalStoreOp,
                    gpu::LocalGatherOp, gpu::LocalScatterOp>(op) &&
               (before || !isa<WarpGroupDotOp, MMAv5OpInterface>(op))) {
      // This also excludes opaque calls, atomics and TMEM publications.
      if (op->getNumRegions() || !isMemoryEffectFree(op))
        return false;
      if (!op->hasAttr("allocation.size"))
        continue;
    }
    Node<AsyncFenceFacts> node{.op = op};
    model.describe(node);
    llvm::append_range(effects.generic, node.effects.generic);
    llvm::append_range(effects.async, node.effects.async);
  }
  return true;
}

using Kind = FenceSyncRestrictKind;

static std::optional<Kind>
inferRelease(const BarrierUses &uses, BufferRegionAnalysis &regions, int ptx) {
  if (!uses.softwareOnly || !uses.expects.empty() || uses.arrivals.empty() ||
      uses.waits.empty())
    return std::nullopt;
  // All participants must belong to one launch. Its CTA barriers order
  // the enclosing program locally. For clusters also visit the parent CFG
  // before the launch and after the join to include cross-CTA dependencies.
  auto ws = uses.arrivals.front()->getParentOfType<gpu::WarpSpecializeOp>();
  Operation *outer =
      ws && gpu::lookupNumCTAs(ws) > 1 ? ws.getOperation() : nullptr;
  auto implicit = [&](auto op) {
    return !op.getPred() && !op.getSem() && !op.getScope() &&
           isa<FunctionOpInterface, gpu::WarpSpecializeOp,
               gpu::WarpSpecializePartitionsOp>(op->getParentOp()) &&
           op->template getParentOfType<gpu::WarpSpecializeOp>() == ws;
  };
  for (ArriveBarrierOp op : uses.arrivals)
    if (!implicit(op) || op.getFromCTA() || op.isMulticast())
      return std::nullopt;
  for (WaitBarrierOp op : uses.waits)
    if (!implicit(op) || op.getPhaseType() != MBarrierPhaseType::PRIMARY)
      return std::nullopt;

  HandoffEffects producer, consumer;
  if (!collectEffects<true>(uses, outer, regions, producer) ||
      !collectEffects<false>(uses, outer, regions, consumer) ||
      producer.globalWrite || (producer.global && consumer.globalWrite))
    return std::nullopt;

  // A one-way proxy fence cannot also order a generic consumer. Include
  // allocation reuse and scratch when deciding which orderings are needed.
  bool generic = false, async = false, remote = false, writes = false;
  for (const auto &src : producer.generic) {
    auto conflicts = [&](const auto &dst) { return src.conflicts(dst); };
    bool toGeneric = llvm::any_of(consumer.generic, conflicts);
    bool toAsync = llvm::any_of(consumer.async, conflicts);
    if (!toGeneric && !toAsync)
      continue;
    generic |= toGeneric;
    async |= toAsync;
    remote |= src.crossCTA;
    writes |= src.isWrite;
  }
  if (generic == async) // Mixed consumers or no shared handoff.
    return std::nullopt;
  // Non-cumulative releases cannot publish reads from the enclosing region.
  if (async && !writes && !outer && ptx >= 94)
    return Kind::ASYNC_RELEASE_READ;
  if (remote)
    return std::nullopt;
  return async ? Kind::ASYNC_RELEASE : Kind::RELEASE;
}

static void
restrictOrdering(const BarrierUses &uses, Kind release,
                 SmallVectorImpl<std::pair<WaitBarrierOp, Kind>> &acquires) {
  auto relax = [](auto op) {
    auto *ctx = op.getContext();
    op.setSemAttr(MemSemanticAttr::get(ctx, MemSemantic::RELAXED));
    op.setScopeAttr(MBarrierScopeAttr::get(ctx, MBarrierScope::CLUSTER));
  };
  for (ArriveBarrierOp arrive : uses.arrivals) {
    OpBuilder b(arrive);
    FenceSyncRestrictOp::create(b, arrive.getLoc(), release);
    relax(arrive);
  }
  Kind acquire = release == Kind::RELEASE ? Kind::ACQUIRE : Kind::ASYNC_ACQUIRE;
  for (WaitBarrierOp wait : uses.waits) {
    relax(wait);
    acquires.emplace_back(wait, acquire);
  }
}

static void finalizeGroup(const BarrierUses &uses) {
  uint64_t scale = getDistributionScale(uses, /*distributeAll=*/false);
  if (scale <= 1)
    return;
  // Scale every contribution, including bootstrap and conditional arrivals.
  OpBuilder builder(uses.inits.front());
  for (InitBarrierOp init : uses.inits)
    init.setCountAttr(builder.getI32IntegerAttr(init.getCount() * scale));
  for (ArriveBarrierOp arrive : uses.arrivals)
    arrive.setCountAttr(builder.getI32IntegerAttr(arrive.getCount() * scale));
  for (BarrierExpectOp expect : uses.expects) {
    if (expect.getPerWarp())
      continue;
    builder.setInsertionPointAfter(expect);
    // Register all bytes before supplying the remaining arrivals.
    auto arrive =
        ArriveBarrierOp::create(builder, expect.getLoc(), expect.getAlloc(),
                                scale - 1, expect.getPred());
    arrive.setFromCTAAttr(expect.getFromCTAAttr());
  }
}

} // namespace

LogicalResult placeBarriersAndArrivals(ModuleAllocation &allocation,
                                       BufferRegionAnalysis &regions,
                                       MembarFilterFn filter,
                                       int computeCapability,
                                       int syncRestrictPtxVersion) {
  ModuleOp mod = allocation.getModuleOp();
  bool inferOrdering = syncRestrictPtxVersion >= 86;
  auto groups =
      collectGroups(allocation, regions, computeCapability, inferOrdering);
  DenseSet<Operation *> distributable;
  SmallVector<std::pair<WaitBarrierOp, Kind>> acquires;
  for (const BarrierUses &uses : groups) {
    if (inferOrdering &&
        isKernel(uses.inits.front()->getParentOfType<FunctionOpInterface>())) {
      if (auto release = inferRelease(uses, regions, syncRestrictPtxVersion))
        restrictOrdering(uses, *release, acquires);
    }
    for (BarrierExpectOp expect : uses.expects)
      distributable.insert(expect);
    for (ArriveBarrierOp arrive : uses.arrivals)
      if (gpu::lookupNumWarps(arrive) > 1)
        distributable.insert(arrive);
  }
  auto mode = usesTensorMemory(mod) ? PlacementMode::SharedAndTensorMemory
                                    : PlacementMode::Shared;
  if (failed(placeBarriers(allocation, regions, std::move(filter), mode,
                           std::move(distributable))))
    return failure();
  // Every participating lane waits and acquires for itself. Materialize the
  // acquire immediately after its wait once Membar has ordered the wait with
  // subsequent signals. Unlike a standalone fence, this pair needs no extra
  // rendezvous before the consumer. Releases must participate in placement
  // above so that the signaling lanes gather the payload before publication.
  for (auto [wait, kind] : acquires) {
    OpBuilder b(wait);
    b.setInsertionPointAfter(wait);
    FenceSyncRestrictOp::create(b, wait.getLoc(), kind);
  }
  for (const BarrierUses &uses : groups)
    finalizeGroup(uses);
  return success();
}

} // namespace mlir::triton::membar

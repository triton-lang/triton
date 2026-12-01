#include "triton/Analysis/Membar/SmemModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/MBarrierUtilities.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"

namespace ttng = mlir::triton::nvidia_gpu;

namespace mlir::triton::membar {

bool mayCrossCTA(Operation *op, const MemoryAccess &access) {
  using namespace nvidia_gpu;
  // Init, inval and wait execute on the CTA that owns the mbarrier.
  if (gpu::lookupNumCTAs(op) == 1 ||
      isa<InitBarrierOp, InvalBarrierOp, WaitBarrierOp, CLCLoadResultOp,
          gpu::AsyncCopyGlobalToLocalOp>(op))
    return false;
  if (access.isShared(gpu::SharedKind::Barrier))
    return hasCrossCTAMBarrierUse(cast<gpu::MBarrierOpInterface>(op)) ||
           hasCGABroadcast(cast<gpu::MemDescType>(access.value.getType()));
  if (access.isShared(gpu::SharedKind::Async))
    return hasCrossCTAAsyncSharedAccess(op);
  if (auto store = dyn_cast<AsyncSharedStoreOp>(op))
    return isCrossCTALoadStore(store.getDst().getType(),
                               store.getSrc().getType());
  return hasCrossCTASharedAccess(op).value_or(true);
}

void SMemData::merge(const SMemData &other) {
  llvm::append_range(accesses, other.accesses);
  threads.merge(other.threads);
}

bool SMemAccess::sameWarp(const SMemAccess &sink) const {
  if (!warpLayout || !sink.warpLayout ||
      warpLayout->descriptor != sink.warpLayout->descriptor ||
      warpLayout->elementToWarp != sink.warpLayout->elementToWarp)
    return false;
  if (!footprint || !sink.footprint || footprint->regionInfo.views.empty() ||
      sink.footprint->regionInfo.views.empty())
    return false;
  // Equal descriptor layouts and origins map each common byte to the same
  // logical element, even when a loop or call rebinds the descriptor.
  for (const auto &a : footprint->regionInfo.views)
    for (const auto &b : sink.footprint->regionInfo.views) {
      if (!a.allocationFrame || a.allocationFrame != b.allocationFrame)
        return false;
      if (!a.hasSameOrigin(b) && a.region.intersects(b.region))
        return false;
    }
  return true;
}

const SMemWarpLayout *SMemModel::getWarpLayout(Operation *op,
                                               const MemoryAccess &access) {
  auto transfer = gpu::getLocalLoadStore(op);
  if (!transfer || transfer->buffer != access.value || !transfer->tensor)
    return nullptr;
  auto regTy = transfer->tensor.getType();
  auto memTy = transfer->buffer.getType();
  auto [it, inserted] = warpLayouts.try_emplace(
      {regTy, memTy, transfer->isStore ? RW::Write : RW::Read});
  if (!inserted)
    return it->second.get();
  if (!gpu::isCudaTarget(op) || !regTy.getEncoding() ||
      getIntOrFloatOrPtrBitWidth(regTy.getElementType()) % 8 != 0 ||
      ttng::isCrossCTALoadStore(memTy, regTy, transfer->isStore))
    return nullptr;
  auto offset = StringAttr::get(op->getContext(), "offset");
  if (gpu::toLinearLayoutIgnoringPadding(memTy).getFreeVariableMasks().lookup(
          offset))
    return nullptr;
  // Matrix instructions only permute within a warp.
  auto owners = getWarpOwners(gpu::toLinearLayout(regTy));
  if (owners)
    it->second = std::make_unique<SMemWarpLayout>(memTy, std::move(*owners));
  return it->second.get();
}

SMemAccess SMemAccess::fromDescriptor(Operation *op, const MemoryAccess &effect,
                                      RelativeAddress relative) {
  Kind kind = effect.isWrite ? Write : Read;
  return {.entry = kind,
          .exit = kind,
          .isMBarrier = effect.isShared(gpu::SharedKind::Barrier),
          .issuer = op,
          .relative = relative};
}

bool SMemAccess::hasStorageHazard(const SMemAccess &sink,
                                  AllocationOrigin origin,
                                  Operation *sourceAllocation) const {
  return exit != None && (exit == Write || sink.entry == Write) &&
         mayOverlap(footprint, sink.footprint, origin, sourceAllocation);
}

Conflict SMemAccess::conflict(const SMemAccess &sink,
                              const MembarFilterFn &filter,
                              Allocation &allocation) const {
  if (!hasStorageHazard(sink, AllocationOrigin::Any) ||
      (filter && issuer && sink.issuer && filter(*this, sink, allocation)))
    return Conflict::None;
  // Only relative disjointness can expire on a backedge or call entry.
  if (relative.disjoint(sink.relative))
    return Conflict::AfterRebind;
  return Conflict::Always;
}

namespace {

template <typename Op> uint8_t getNotificationIssuer(Op op) {
  // Nonidentity routing may use several lanes to signal the peer CTAs.
  if (op.getFromCTA())
    return ThreadEffects::AnyIssuer;
  return op.getPerWarp() ? ThreadEffects::WarpLeaders : ThreadEffects::Thread0;
}

uint8_t payloadIssuer(Operation *op) {
  // Each issuing CTA elects a lane in its partition's warp zero.
  // Init and inval use thread zero before SM90.
  if (isa<ttng::InitBarrierOp, ttng::InvalBarrierOp, ttng::TMEMCopyOp,
          ttng::CLCTryCancelOp, ttng::FenceMBarrierInitReleaseClusterOp,
          ttng::MMAv5OpInterface>(op))
    return ThreadEffects::Warp0Leader;
  return ThreadEffects::AnyIssuer;
}

// A direct notification orders the work of every contributing thread.
uint8_t publicationIssuer(Operation *op) {
  if (auto arrive = dyn_cast<ttng::ArriveBarrierOp>(op))
    return getNotificationIssuer(arrive);
  if (auto expect = dyn_cast<ttng::BarrierExpectOp>(op))
    return getNotificationIssuer(expect);
  if (auto mma = dyn_cast<ttng::MMAv5OpInterface>(op))
    return mma.getCompletionBarriers().empty() ? 0 : ThreadEffects::Warp0Leader;
  if (isa<ttng::TCGen5CommitOp>(op))
    return ThreadEffects::Warp0Leader;
  return 0;
}

} // namespace

// Follow views and selects within this region. For calls, record which results
// carry each descriptor argument back to the caller.
static bool
usesStayLocal(Value root,
              DenseMap<Value, SmallVector<unsigned>> &calleeReturns) {
  SmallVector<Value> worklist{root};
  llvm::SmallPtrSet<Value, 8> seen;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (user->hasTrait<OpTrait::MemDescViewTrait>() ||
          isa<arith::SelectOp>(user)) {
        llvm::append_range(worklist, user->getResults());
        continue;
      }
      if (user->getParentRegion() != root.getParentRegion())
        return false;
      if (auto call = dyn_cast<triton::CallOp>(user)) {
        auto callee = cast<triton::FuncOp>(call.resolveCallable());
        BlockArgument arg = callee.getArgument(use.getOperandNumber());
        if (calleeReturns.try_emplace(arg).second &&
            !usesStayLocal(arg, calleeReturns))
          return false;
        for (unsigned index : calleeReturns.at(arg))
          worklist.push_back(call.getResult(index));
        continue;
      }
      if (isa<BlockArgument>(root) && isa<triton::ReturnOp>(user)) {
        calleeReturns.at(root).push_back(use.getOperandNumber());
        continue;
      }
      // TMEM loads and stores only access the issuing CTA's tensor memory.
      if (isa<triton::gpu::LocalDeallocOp, ttng::TMEMLoadOp, ttng::TMEMStoreOp>(
              user))
        continue;
      // Wait dependencies only keep allocations live.
      if (auto wait = dyn_cast<ttng::WaitBarrierOp>(user);
          wait && wait.getAlloc() != value)
        continue;
      auto barrier = dyn_cast<triton::gpu::MBarrierOpInterface>(user);
      if (barrier && llvm::is_contained(barrier.getBarriers(), value)) {
        if (ttng::hasCrossCTAMBarrierUse(barrier) ||
            ttng::hasCGABroadcast(
                cast<triton::gpu::MemDescType>(value.getType())))
          return false;
        continue;
      }
      if (ttng::hasCrossCTASharedAccess(user).value_or(true))
        return false;
    }
  }
  return true;
}

bool hasRegionLocalUses(Value root) {
  if (ttng::hasCrossCTASharedAccess(root.getDefiningOp()).value_or(false))
    return false;
  DenseMap<Value, SmallVector<unsigned>> calleeReturns;
  return usesStayLocal(root, calleeReturns);
}

bool SMemModel::isRegionLocal(Value value) {
  auto *footprint = regions.getFootprint(value);
  return footprint &&
         llvm::all_of(footprint->regionInfo.views, [&](auto &view) {
           Value root = view.allocation->getResult(0);
           auto [it, inserted] =
               regionLocalAllocations.try_emplace(root, false);
           if (inserted)
             it->second = hasRegionLocalUses(root);
           return it->second;
         });
}

bool SMemModel::mayNotifyPeer(Operation *op, ArrayRef<MemoryAccess> accesses) {
  namespace tt = triton;
  namespace ttg = triton::gpu;
  namespace tti = triton::instrument;

  // We may just notify a different WS partition with barriers or global atomics
  return llvm::TypeSwitch<Operation *, bool>(op)
      // Atomic loads and polls model a write to prevent elimination.
      .Case<tt::AtomicLoadOp, tt::AtomicPollOp,
            tti::ExperimentalGSanAtomicLoadOp>([](auto) { return false; })
      // Pure inline assembly and extern calls have no payload to publish.
      .Case<tt::AtomicOpInterface, tt::GridDependencyLaunchDependentsOp,
            tt::ElementwiseInlineAsmOp, ttg::InlineAsmOp,
            tt::ExternElementwiseOp>([](auto) { return true; })
      .Case<ttg::LocalAtomicScatterRMWOp>(
          [&](auto atomic) { return !isRegionLocal(atomic.getDst()); })
      .Case<ttg::MBarrierOpInterface>([&](auto) {
        return llvm::any_of(accesses, [&](const MemoryAccess &access) {
          return access.isShared(ttg::SharedKind::Barrier) &&
                 !isRegionLocal(access.value);
        });
      })
      .Default(false);
}

static bool scratchBufferUsesWarpSync(Operation *op) {
  if (isa<ttng::TensormapCreateOp>(op))
    return true;
  auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(op);
  if (!cvt)
    return false;

  auto srcTy = cast<RankedTensorType>(cvt.getSrc().getType());
  auto dstTy = cast<RankedTensorType>(cvt.getType());
  auto srcLayout = triton::gpu::toLinearLayout(srcTy);
  auto dstLayout = triton::gpu::toLinearLayout(dstTy);
  auto kWarp = StringAttr::get(op->getContext(), "warp");
  return mlir::isCvtDimSync(srcLayout, dstLayout, kWarp);
}

static triton::BarrierStages getLocalBarrierStages(Operation *op,
                                                   bool hasScratch) {
  triton::BarrierStages stages;
  if (isa<ttng::ClusterBarrierOp>(op))
    return ttng::getClusterBarrierStages(op);
  // Pure layout conversions and reductions can still use shared scratch and
  // internal barriers even without descriptor memory effects.
  bool hasScratchBarrier = hasScratch && !scratchBufferUsesWarpSync(op);

  // Atomic polls always end in a rendezvous. With scratch, the rendezvous is
  // between the scratch write and read; otherwise it follows all effects.
  if (isa<triton::AtomicPollOp>(op)) {
    stages.betweenMemoryEffects = hasScratchBarrier;
    stages.afterMemoryEffects = !hasScratchBarrier;
    return stages;
  }

  if (auto atomic = dyn_cast<triton::AtomicOpInterface>(op)) {
    if (op->getParentOfType<triton::gpu::ThreadScopeOp>())
      return stages;
    // Atomic result broadcast uses a scratch write, rendezvous, and read for
    // every memory semantic, including relaxed.
    return triton::getAtomicBarrierStages(atomic.getMemSemantic(),
                                          hasScratchBarrier);
  }

  // Scratch-backed operations contain a rendezvous between their scratch
  // write and read phases. Warp-specialization boundaries synchronize before
  // the operation.
  stages.betweenMemoryEffects = hasScratchBarrier;
  stages.beforeMemoryEffects =
      isa<triton::gpu::WarpYieldOp, triton::gpu::WarpReturnOp>(op);

  // The first launch rendezvous publishes captures. The second finishes their
  // reads before any partition starts its body and reuses capture storage.
  if (isa<triton::gpu::WarpSpecializeOp>(op))
    stages.afterMemoryEffects = true;
  return stages;
}

// Classify the operation's own payload. A full completion must precede
// even an independent global read. A shared completion may overlap it.
static uint8_t joinedCompletions(Operation *op) {
  // Region children contribute their own effects. A thread handoff only
  // accesses private scratch, which is accounted for separately. Cluster
  // barriers provide fixed synchronization. Assumptions access no memory.
  if (isa<RegionBranchOpInterface, ttng::ClusterBarrierOp,
          triton::gpu::ThreadHandoffOp, LLVM::AssumeOp>(op))
    return 0;
  // Bulk prefetch has opaque effects but only reads global memory.
  if (isa<ttng::PrefetchBulkOp>(op))
    return ThreadEffects::FullCompletion;
  auto effects = getEffectsRecursively(op);
  if (!effects)
    return ThreadEffects::Completions;
  uint8_t joins = 0;
  for (const auto &effect : *effects) {
    auto *resource = effect.getResource();
    // Lifetime markers do not access payload.
    // TMEM transfers have their own completion and publication protocol.
    if (isa<ttng::TensorMemory>(resource) ||
        isa<MemoryEffects::Allocate, MemoryEffects::Free>(effect.getEffect()))
      continue;
    // A global write can overwrite the source of an asynchronous copy.
    if (!isa<triton::GlobalMemory>(resource) ||
        !isa<MemoryEffects::Read>(effect.getEffect()))
      return ThreadEffects::Completions;
    joins = ThreadEffects::FullCompletion;
  }
  return joins;
}

ThreadEffects SMemModel::getThreadEffects(Operation *op, bool hasScratch,
                                          ArrayRef<MemoryAccess> accesses) {
  // Wait dependencies only keep allocations live. Even a wait local to one
  // warp group or CTA can complete accesses before peer reuse.
  ThreadEffects threads{.pending = ThreadEffects::AnyIssuer};
  if (mode == Mode::Cluster)
    threads.pending |= ThreadEffects::SharedCompletion;
  if (auto wait = dyn_cast<ttng::WaitBarrierOp>(op)) {
    // Finish waiting before a notification lets a peer advance the phase.
    // Storage hazards already order updates to private counters.
    if (!isRegionLocal(wait.getAlloc()))
      threads.pending |= ThreadEffects::PeerWait;
    return threads;
  }
  if (auto wait = dyn_cast<gpu::MemWaitOpInterface>(op)) {
    threads.pending |= wait.getMayCompleteGlobalWrites()
                           ? ThreadEffects::Completions
                           : ThreadEffects::SharedCompletion;
    return threads;
  }
  if (auto wait = dyn_cast<ttng::WarpGroupDotWaitOp>(op)) {
    // WGMMA waits only synchronize the issuing warp group.
    if (!wait.getWarpGroupLocal() && gpu::lookupNumWarps(op) > 4)
      threads.pending |= ThreadEffects::Completions;
    return threads;
  }
  if (mode == Mode::Cluster)
    return {};
  if (isa<ttng::FenceAsyncSharedOp>(op))
    return threads;
  if (isa<ttng::TensormapFenceproxyAcquireOp>(op))
    return {.pending = ThreadEffects::AnyIssuer | ThreadEffects::Completions};

  threads = {};
  if (auto issuer = publicationIssuer(op)) {
    threads.pending = issuer;
    // Routed signals have no guaranteed participant. Direct signals join
    // only work that may have been issued outside their participating lanes.
    unsigned participants = issuer == ThreadEffects::AnyIssuer ? 0 : issuer;
    threads.joins = ThreadEffects::AnyIssuer & ~participants;
    return threads;
  }

  threads.joins =
      hasScratch ? ThreadEffects::Completions : joinedCompletions(op);
  // Diagnostics consume completions without leaving payload to publish.
  if (!threads.joins || isa<triton::PrintOp, triton::AssertOp>(op))
    return threads;
  threads.pending = payloadIssuer(op);
  if (mayNotifyPeer(op, accesses))
    threads.joins |= ThreadEffects::PeerWait;
  return threads;
}

static void describeClusterEffects(Operation *op, SMemData &data,
                                   BufferRegionAnalysis &regions) {
  using namespace nvidia_gpu;
  data.allocates = isa<gpu::LocalAllocOp>(op);
  auto dot = dyn_cast<WarpGroupDotOp>(op);
  if ((dot && !dot.getIsAsync()) ||
      isa<gpu::WarpYieldOp, gpu::WarpReturnOp>(op)) {
    data.threads.pending |= ThreadEffects::SharedCompletion;
  } else if (isa<gpu::InlineAsmOp, ElementwiseInlineAsmOp>(op) &&
             !isMemoryEffectFree(op)) {
    // Impure assembly may wait for a transfer or signal a peer.
    data.threads.pending |= ThreadEffects::SharedCompletion;
    data.threads.joins |= ThreadEffects::PeerInit;
  } else if (isa<InitBarrierOp>(op)) {
    data.threads.pending = ThreadEffects::PeerInit | ThreadEffects::ShadowInit;
  } else if (isa<gpu::WarpSpecializeOp, ClusterBarrierOp>(op)) {
    data.threads.joins |= ThreadEffects::PeerInit;
  } else if (auto arrive =
                 dyn_cast<instrument::ExperimentalGSanMBarrierArriveOp>(op);
             arrive && (arrive.getMulticast() ||
                        hasCGABroadcast(arrive.getBarrier().getType()))) {
    data.threads.joins |= ThreadEffects::ShadowInit;
    data.shadowCounter = regions.getFootprint(arrive.getBarrier());
  }
}

SMemData SMemModel::describe(Operation *op, FixedSync &fixed,
                             ArrayRef<MemoryAccess> accesses) {
  // A verified callback has no scratch or payload accesses to publish.
  // TMEM waits order the transfers described by the TMEM model.
  if (isa<triton::MapElementwiseOp, ttng::TMEMWaitOp>(op))
    return {};
  // The local-memory mask guarantees ordering of local memory accesses.
  bool cluster = mode == Mode::Cluster;
  if (auto barrier = dyn_cast<triton::gpu::BarrierOp>(op)) {
    if (!cluster && barrier.hasLocal())
      fixed.after = barrier.isWarp() ? warpBarrier : fullBarrier;
    return {};
  }

  bool hasScratch = allocation.getBufferId(op) != Allocation::InvalidBufferId;
  fixed = cluster ? FixedSync::fromStages(ttng::getClusterBarrierStages(op),
                                          coverage(SyncKind::ClusterBarrier))
                  : FixedSync::fromStages(getLocalBarrierStages(op, hasScratch),
                                          fullBarrier);
  if (mode == Mode::SynchronizationOnly)
    return {};

  SMemData data;
  data.threads = getThreadEffects(op, hasScratch, accesses);
  // Only the lead CTA waits on a paired load. Its peer must rendezvous
  // before reusing even a CTA-local destination.
  auto tma = dyn_cast<ttng::AsyncLoadOpInterface>(op);
  bool paired =
      cluster && tma &&
      ttng::hasCGABroadcast(cast<gpu::MemDescType>(tma.getBarrier().getType()));
  for (const auto &effect : accesses) {
    if (!effect.isShared())
      continue;
    auto relative = cluster
                        ? RelativeAddress{}
                        : bufferIndexAnalysis.getRelativeAddress(effect.value);
    auto access = SMemAccess::fromDescriptor(op, effect, relative);
    // Use every lattice origin. Function-local alias analysis can miss
    // roots returned through calls or joined with descriptor arguments.
    access.footprint = regions.getFootprint(effect.value);
    // The internal rendezvous orders all incoming effects. Only accesses
    // after it can conflict with subsequent operations.
    if (fixed.inside)
      access.exit = SMemAccess::None;
    if (cluster) {
      access.entryCrossCTA = mayCrossCTA(op, effect);
      access.exitCrossCTA = access.entryCrossCTA || paired;
      if (access.isMBarrier && !isRegionLocal(effect.value))
        data.threads.joins |= ThreadEffects::PeerInit;
    } else {
      access.warpLayout = getWarpLayout(op, effect);
    }
    data.accesses.push_back(access);
  }

  // Scratch follows write -> ... -> read. An internal barrier orders the
  // initial write. The final read must still finish before publication or
  // reuse. Without the barrier, the write also conflicts with later reads.
  if (hasScratch)
    data.accesses.push_back(
        {.entry = SMemAccess::Write,
         .exit = fixed.inside ? SMemAccess::Read : SMemAccess::Write,
         .exitCrossCTA = bool(fixed.inside & bit(SyncKind::ClusterBarrier)),
         .footprint = regions.getScratchFootprint(op)});
  if (cluster)
    describeClusterEffects(op, data, regions);
  return data;
}

} // namespace mlir::triton::membar

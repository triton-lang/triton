#include "triton/Analysis/Membar/SmemModel.h"
#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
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
#include "llvm/ADT/SetVector.h"

namespace ttng = mlir::triton::nvidia_gpu;

namespace mlir::triton::membar {

bool mayCrossCTABarrier(gpu::MBarrierOpInterface op, Value barrier) {
  // Only the owner initializes, invalidates and waits on a broadcast counter.
  if (isa<ttng::InitBarrierOp, ttng::InvalBarrierOp, ttng::WaitBarrierOp>(
          op.getOperation()))
    return false;
  return ttng::hasCrossCTAMBarrierUse(op) ||
         ttng::hasCGABroadcast(cast<gpu::MemDescType>(barrier.getType()));
}

bool mayCrossCTA(Operation *op, const MemoryAccess &access) {
  if (gpu::lookupNumCTAs(op) == 1)
    return false;
  if (access.isShared(gpu::SharedKind::Barrier))
    return mayCrossCTABarrier(cast<gpu::MBarrierOpInterface>(op), access.value);
  return ttng::mayHaveCrossCTAAccess(op);
}

bool SMemAccess::sameWarp(const SMemAccess &sink, bool rebound) const {
  if (!warpLayout || !sink.warpLayout ||
      warpLayout->descriptor != sink.warpLayout->descriptor ||
      warpLayout->elementToWarp != sink.warpLayout->elementToWarp)
    return false;
  // Equal layouts and origins map each common byte to the same element.
  // Padding can map several offsets to that element, all with the same owner.
  // Two uses of the same SSA binding select the same origin even when the
  // footprint lists several possible views.
  return (!rebound && footprint && footprint == sink.footprint) ||
         !mayOverlap(
             footprint, sink.footprint,
             [](const auto &a, const auto &b) { return !a.hasSameOrigin(b); });
}

const SMemWarpLayout *SMemModel::getWarpLayout(Operation *op) {
  auto transfer = gpu::LocalLoadStore::create(op);
  if (!transfer)
    return nullptr;
  auto [it, inserted] = warpLayouts.try_emplace(*transfer);
  if (!inserted)
    return it->second.get();
  // Within each issuing CTA, routing to peer storage preserves the warp
  // that owns the element. Matrix instructions only permute within a warp.
  auto owners = getWarpOwners(gpu::toLinearLayout(transfer->regTy));
  if (owners)
    it->second =
        std::make_unique<SMemWarpLayout>(transfer->memTy, std::move(*owners));
  return it->second.get();
}

AsyncPipeline getAsyncPipeline(Operation *op) {
  using namespace nvidia_gpu;
  if (auto mma = dyn_cast<MMAv5OpInterface>(op))
    return mma.isAsync() ? AsyncPipeline::TCGen5 : AsyncPipeline::None;
  if (isa<TMEMCopyOp>(op))
    return AsyncPipeline::TCGen5;
  if (isa<gpu::AsyncCopyGlobalToLocalOp>(op))
    return AsyncPipeline::CpAsync;
  if (isa<AsyncStoreOpInterface>(op))
    return AsyncPipeline::BulkStore;
  if (auto dot = dyn_cast<WarpGroupDotOp>(op); dot && dot.getIsAsync())
    return AsyncPipeline::WGMMA;
  return completesTransactions(op) ? AsyncPipeline::MBarrierTx
                                   : AsyncPipeline::None;
}

static SMemAccess::Completion getAccessCompletion(Operation *op) {
  using namespace nvidia_gpu;
  using Completion = SMemAccess::Completion;
  // Standalone commits access only the counter. The payload accesses belong
  // to the instructions they commit.
  auto pipeline = getAsyncPipeline(op);
  if (pipeline == AsyncPipeline::MBarrierTx ||
      pipeline == AsyncPipeline::TCGen5 ||
      isa<TCGen5CommitOp, AsyncCopyMbarrierArriveOp>(op))
    return Completion::MBarrier;
  // Group waits can leave other threads' accesses outstanding. A cp.async
  // can also signal an mbarrier, but the copy alone gives no such guarantee.
  if (pipeline != AsyncPipeline::None ||
      op->hasTrait<OpTrait::GlobalToLocalCopyTrait>() || isOpaqueCall(op))
    return Completion::OtherAsync;
  return Completion::Synchronous;
}

SMemAccess SMemAccess::fromDescriptor(Operation *op, const MemoryAccess &effect,
                                      RelativeAddress relative) {
  Kind kind = effect.isWrite ? Write : Read;
  auto mma = dyn_cast<ttng::MMAv5OpInterface>(op);
  return {.entry = kind,
          .exit = kind,
          .isMBarrier = effect.isShared(gpu::SharedKind::Barrier),
          .isMMAOperandA = mma && effect.value == mma.getA(),
          .completion = getAccessCompletion(op),
          .issuer = op,
          .relative = relative};
}

bool SMemAccess::hasStorageHazard(const SMemAccess &sink, ViewFilter filter,
                                  Operation *sourceAllocation) const {
  return exit != None && (exit == Write || sink.entry == Write) &&
         mayOverlap(footprint, sink.footprint, filter, sourceAllocation);
}

bool SMemAccess::conflicts(const SMemAccess &sink, const MembarFilterFn &filter,
                           Allocation &allocation, bool rebound) const {
  // Only relative disjointness can expire on a backedge or call entry.
  return hasStorageHazard(sink) &&
         (rebound || !relative.disjoint(sink.relative)) &&
         !(filter && issuer && sink.issuer && filter(*this, sink, allocation));
}

namespace {

template <typename Op> uint8_t getNotificationIssuer(Op op) {
  // Nonidentity routing may use several lanes to signal the peer CTAs.
  if (op.getFromCTA())
    return ThreadEffects::AnyIssuer;
  return op.getPerWarp() ? ThreadEffects::WarpLeaders : ThreadEffects::Thread0;
}

uint8_t payloadIssuer(Operation *op) {
  // Thread zero can publish its own scalar work. A guarded tensor store
  // outside warp_scope can still involve several lanes.
  if (op->getParentOfType<gpu::WarpScopeOp>())
    return ThreadEffects::Thread0;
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

// Follow a descriptor through its uses in this region. For calls, record
// which results carry each descriptor argument back to the caller.
static bool
usesStayLocal(Value root,
              DenseMap<Value, SmallVector<unsigned>> &calleeReturns) {
  llvm::SmallSetVector<Value, 8> worklist;
  worklist.insert(root);
  for (unsigned i = 0; i < worklist.size(); ++i) {
    Value value = worklist[i];
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (user->hasTrait<OpTrait::MemDescViewTrait>() ||
          isa<arith::SelectOp>(user)) {
        worklist.insert(user->result_begin(), user->result_end());
        continue;
      }
      if (user->getParentRegion() != root.getParentRegion())
        return false;
      if (auto wait = dyn_cast<ttng::WarpGroupDotWaitOp>(user)) {
        worklist.insert(wait.getResult(use.getOperandNumber()));
        continue;
      }
      if (auto branch = dyn_cast<BranchOpInterface>(user)) {
        auto arg = branch.getSuccessorBlockArgument(use.getOperandNumber());
        if (!arg)
          return false;
        worklist.insert(*arg);
        continue;
      }
      if (auto call = dyn_cast<triton::CallOp>(user)) {
        auto callee = cast<triton::FuncOp>(call.resolveCallable());
        BlockArgument arg = callee.getArgument(use.getOperandNumber());
        if (calleeReturns.try_emplace(arg).second &&
            !usesStayLocal(arg, calleeReturns))
          return false;
        for (unsigned index : calleeReturns.at(arg))
          worklist.insert(call.getResult(index));
        continue;
      }
      if (isa<BlockArgument>(root) && isa<triton::ReturnOp>(user)) {
        calleeReturns.at(root).push_back(use.getOperandNumber());
        continue;
      }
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
      if (ttng::mayHaveCrossCTAAccess(user))
        return false;
    }
  }
  return true;
}

bool hasRegionLocalUses(Value root) {
  if (ttng::mayHaveCrossCTAAccess(root.getDefiningOp()))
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

// Impure assembly and externs can hide a wait or a notification to a peer.
bool isOpaqueCall(Operation *op) {
  return isa<ElementwiseInlineAsmOp, gpu::InlineAsmOp, ExternElementwiseOp>(
             op) &&
         !isMemoryEffectFree(op);
}

// A peer can advance the phase of a counter we are still waiting on.
// Even a notification through a different counter or a global atomic can
// tell the peer to proceed.
bool SMemModel::mayNotifyPeer(Operation *op, ArrayRef<MemoryAccess> accesses) {
  // Atomic loads and polls model a write to prevent elimination.
  if (isa<AtomicLoadOp, AtomicPollOp, instrument::ExperimentalGSanAtomicLoadOp>(
          op))
    return false;
  if (auto atomic = dyn_cast<gpu::LocalAtomicScatterRMWOp>(op))
    return !isRegionLocal(atomic.getDst());
  if (isa<AtomicOpInterface, GridDependencyLaunchDependentsOp>(op) ||
      isOpaqueCall(op))
    return true;
  return llvm::any_of(accesses, [&](const MemoryAccess &access) {
    return access.isShared(gpu::SharedKind::Barrier) &&
           !isRegionLocal(access.value);
  });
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
    if (op->getParentOfType<triton::gpu::WarpScopeOp>())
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

// Intra-CTA placement joins pending completions in the memory spaces the
// operation can observe. It collects region children separately.
static uint8_t joinedCompletions(Operation *op) {
  // Thread handoffs only use private scratch. Cluster barriers provide
  // fixed synchronization. Assumptions access no memory.
  if (isa<RegionBranchOpInterface, ttng::ClusterBarrierOp, gpu::ThreadHandoffOp,
          LLVM::AssumeOp>(op))
    return 0;
  // Bulk prefetch has opaque effects but only reads global memory.
  if (isa<ttng::PrefetchBulkOp>(op))
    return ThreadEffects::GlobalCompletion;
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
    if (isa<gpu::SharedMemory>(resource)) {
      joins |= ThreadEffects::SharedCompletion;
      continue;
    }
    // A global write can overwrite a pending copy's source. Atomics and
    // grid waits can relay writes. Warp scopes preserve the operand owner.
    auto *operand = effect.getEffectValue<OpOperand *>();
    if (!isa<GlobalMemory>(resource) || !operand ||
        isa<AtomicOpInterface>(operand->getOwner()) ||
        !isa<MemoryEffects::Read>(effect.getEffect()))
      return ThreadEffects::Completions;
    joins |= ThreadEffects::GlobalCompletion;
  }
  return joins;
}

ThreadEffects SMemModel::getThreadEffects(Operation *op, bool hasScratch,
                                          ArrayRef<MemoryAccess> accesses) {
  ThreadEffects threads{.pending = ThreadEffects::AnyIssuer};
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
    // WGMMA waits only synchronize the issuing warp group. Independent
    // global reads can overlap other groups finishing their shared reads.
    if (!wait.getWarpGroupLocal() && gpu::lookupNumWarps(op) > 4)
      threads.pending |= ThreadEffects::SharedCompletion;
    return threads;
  }
  if (isa<ttng::FenceAsyncSharedOp>(op))
    return threads;
  if (isa<ttng::TensormapFenceproxyAcquireOp>(op)) {
    threads.pending |= ThreadEffects::GlobalCompletion;
    return threads;
  }

  threads = {};
  if (auto issuer = publicationIssuer(op)) {
    threads.pending = issuer;
    // Routed signals have no guaranteed participant. Direct signals join
    // only work that may have been issued outside their participating lanes.
    unsigned participants = issuer == ThreadEffects::AnyIssuer ? 0 : issuer;
    threads.joins = ThreadEffects::AnyIssuer & ~participants;
    return threads;
  }

  threads.joins = joinedCompletions(op);
  if (hasScratch)
    threads.joins |= ThreadEffects::SharedCompletion;
  // Diagnostics consume completions without leaving payload to publish.
  if (!threads.joins || isa<triton::PrintOp, triton::AssertOp>(op))
    return threads;
  threads.pending = payloadIssuer(op);
  if (mayNotifyPeer(op, accesses))
    threads.joins |= ThreadEffects::PeerWait | ThreadEffects::GlobalCompletion;
  return threads;
}

static void describeClusterEffects(Operation *op, SMemData &data,
                                   BufferRegionAnalysis &regions) {
  using namespace nvidia_gpu;
  data.allocates = isa<gpu::LocalAllocOp>(op);
  auto dot = dyn_cast<WarpGroupDotOp>(op);
  // Even a local wait can complete an access before a peer reuses storage.
  if ((dot && !dot.getIsAsync()) ||
      isa<WaitBarrierOp, gpu::MemWaitOpInterface, WarpGroupDotWaitOp,
          gpu::WarpYieldOp, gpu::WarpReturnOp>(op)) {
    data.threads.pending = ThreadEffects::SharedCompletion;
  } else if (isOpaqueCall(op)) {
    // Assembly and externs may wait for a transfer or signal a peer.
    data.threads.pending = ThreadEffects::SharedCompletion;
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
  if (cluster) {
    // Only explicit strong phases drain native TMEM transfers before joining.
    auto kind = isa<ttng::ClusterBarrierOp>(op) ? SyncKind::ClusterTMemBarrier
                                                : SyncKind::ClusterBarrier;
    fixed = FixedSync::fromStages(ttng::getClusterBarrierStages(op),
                                  coverage(kind));
  } else {
    fixed = FixedSync::fromStages(getLocalBarrierStages(op, hasScratch),
                                  fullBarrier);
    // Multi-warp queries finish with a partition-scoped completion reduction,
    // even though their result transport does not use shared scratch.
    if (isa<ttng::BarrierTestWaitReportOp>(op) &&
        triton::gpu::lookupNumWarps(op) > 1)
      fixed.after = fullBarrier;
  }
  if (mode == Mode::SynchronizationOnly)
    return {};

  SMemData data;
  if (cluster)
    describeClusterEffects(op, data, regions);
  else {
    data.threads = getThreadEffects(op, hasScratch, accesses);
    if (auto arrive = dyn_cast<ttng::ArriveBarrierOp>(op))
      data.peerArrival = !isRegionLocal(arrive.getAlloc());
  }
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
      access.warpLayout = getWarpLayout(op);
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
  return data;
}

} // namespace mlir::triton::membar

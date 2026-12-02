#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonInstrument/Transforms/ConSanTargetHooks.h"

namespace ttg = mlir::triton::gpu;
namespace ttag = mlir::triton::amdgpu;
namespace tti = mlir::triton::instrument;

using tti::BarrierInitInfo;
using tti::BarrierInvalidateInfo;
using tti::BarrierWaitInfo;
using tti::CommitKindDesc;
using tti::MemEffectsOpInfo;
using tti::WaitOpInfo;

namespace mlir {

// Async loads and stores share commit groups, so a wait retires the same groups
// of both.
static SmallVector<WaitOpInfo> getAsyncCopyWaitInfo(int pendingCount,
                                                    bool includeStaged) {
  return {WaitOpInfo{tti::CommitKind::AsyncCp, pendingCount,
                     /*transferWrites=*/true, /*transferReads=*/false,
                     includeStaged},
          WaitOpInfo{tti::CommitKind::AsyncCpRead, pendingCount,
                     /*transferWrites=*/false, /*transferReads=*/true,
                     includeStaged}};
}

static int getNumPartitionThreads(Operation *op) {
  auto mod = op->getParentOfType<ModuleOp>();
  return ttg::lookupNumWarps(op) *
         ttg::TritonGPUDialect::getThreadsPerWarp(mod);
}

class AMDConSanHooks : public tti::ConSanTargetHooks {
public:
  bool isTMAOp(Operation *op) const override {
    return isa<ttag::TDMOpInterface, ttag::AsyncTDMFusedCopyGlobalToLocalOp>(
        op);
  }

  bool usesAsyncCopyMbarrierArriveThread(Operation *op) const override {
    return isa<ttag::AsyncCopyMbarrierArriveOp>(op);
  }

  // TDM ops from the same warp complete in issue order. ConSan's thread model
  // uses one logical TDM thread per WS partition, so the outstanding-commit
  // check excludes the calling thread's own column to avoid intra-partition
  // false positives while still detecting cross-partition races.
  bool isOrderedCommitKind(tti::CommitKind::Kind kind) const override {
    return kind == tti::CommitKind::TmaStore;
  }

  std::optional<BarrierInitInfo>
  getBarrierInitInfo(Operation *op) const override {
    if (auto initOp = dyn_cast<ttag::InitBarrierOp>(op))
      return BarrierInitInfo{initOp.getBarrier(), initOp.getCount()};
    return std::nullopt;
  }

  std::optional<BarrierWaitInfo>
  getBarrierWaitInfo(Operation *op) const override {
    if (auto waitOp = dyn_cast<ttag::WaitBarrierOp>(op))
      return BarrierWaitInfo{waitOp.getBarrier(), waitOp.getPhase(),
                             /*pred=*/Value()};
    return std::nullopt;
  }

  std::optional<BarrierInvalidateInfo>
  getBarrierInvalidateInfo(Operation *op) const override {
    return std::nullopt;
  }

  bool barrierWritesInvalidate() const override { return true; }

  SmallVector<WaitOpInfo> getWaitOpInfo(Operation *op) const override {
    // On asyncmark targets (CDNA3/CDNA4), ttg::AsyncWaitOp is kept as-is
    // by UpdateAsyncWaitCount — read the commit group count directly.
    if (auto asyncWaitOp = dyn_cast<ttg::AsyncWaitOp>(op))
      return getAsyncCopyWaitInfo(asyncWaitOp.getNum(),
                                  /*includeStaged=*/false);
    // On non-asyncmark targets, amdgpu::AsyncWaitOp replaces ttg::AsyncWaitOp
    // after UpdateAsyncWaitCount. Read the preserved commit-group count.
    if (auto asyncWaitOp = dyn_cast<ttag::AsyncWaitOp>(op)) {
      if (auto attr = asyncWaitOp->getAttrOfType<IntegerAttr>(
              "ttg.num_commit_groups")) {
        // A tokenless wait for a negative number of groups lowers to a wait
        // for all async copies, including uncommitted ones. Token-bearing
        // waits take their instruction count from the tokens instead.
        bool includeStaged = asyncWaitOp.getAsyncToken().empty() &&
                             attr.getInt() < 0 && asyncWaitOp.getNumInst() == 0;
        return getAsyncCopyWaitInfo((int)attr.getInt(), includeStaged);
      }
      return {};
    }
    if (auto tdmWaitOp = dyn_cast<ttag::AsyncTDMWait>(op)) {
      return {WaitOpInfo{tti::CommitKind::TmaStore,
                         static_cast<int>(tdmWaitOp.getNum()),
                         /*transferWrites=*/true, /*transferReads=*/true}};
    }
    // AMD AsyncTDMIntrinsicWait: replaces AsyncTDMWait after
    // UpdateAsyncWaitCount. Read the preserved TDM operation count.
    if (auto tdmWaitOp = dyn_cast<ttag::AsyncTDMIntrinsicWait>(op)) {
      if (auto attr =
              tdmWaitOp->getAttrOfType<IntegerAttr>("ttg.num_tdm_ops")) {
        return {WaitOpInfo{tti::CommitKind::TmaStore, (int)attr.getInt(),
                           /*transferWrites=*/true, /*transferReads=*/true}};
      }
      return {};
    }
    return {};
  }

  Value getIssuerCTAPred(ImplicitLocOpBuilder & /*b*/,
                         Operation * /*op*/) const override {
    return nullptr;
  }

  // The native cluster barrier synchronizes execution only. The fences make
  // CTA0's state initialization and lock release visible before other CTAs
  // acquire the lock.
  SmallVector<Operation *>
  createInitClusterBarrier(ImplicitLocOpBuilder &b) const override {
    Location loc = b.getLoc();
    LLVM::FenceOp::create(b, loc, LLVM::AtomicOrdering::release, "cluster");
    auto arrive = ttag::ClusterBarrierArriveOp::create(b, loc);
    SmallVector<Operation *> barriers = {arrive};
    // Every warp must execute the startup cluster wait. Otherwise, their next
    // cluster wait could consume the startup completion and return early.
    // All warps in the CTA must finish the startup wait before the CTA signals
    // another cluster arrival, so they join after the wait.
    triton::emitClusterSyncForAllWarps(
        b, loc, arrive,
        [&](OpBuilder &rb) {
          barriers.push_back(ttag::ClusterBarrierWaitOp::create(rb, loc));
        },
        /*joinWarps=*/true);
    LLVM::FenceOp::create(b, loc, LLVM::AtomicOrdering::acquire, "cluster");
    return barriers;
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<ttag::TritonAMDGPUDialect, LLVM::LLVMDialect>();
  }

  bool supportsCrossCTASharedMemory() const override { return false; }

  bool isSplitClusterBarrierArrive(Operation *op) const override {
    return isa<ttag::ClusterBarrierArriveOp>(op);
  }

  bool isSplitClusterBarrierWait(Operation *op) const override {
    return isa<ttag::ClusterBarrierWaitOp>(op);
  }

  triton::BarrierStages
  getSplitClusterBarrierStages(Operation *op) const override {
    auto atomic = dyn_cast<triton::AtomicOpInterface>(op);
    if (!atomic || ttg::lookupNumCTAs(op) == 1 ||
        op->getParentOfType<ttg::ThreadScopeOp>())
      return {};
    return triton::getAtomicBarrierStages(
        atomic.getMemSemantic(), triton::atomicResultHasCTABroadcast(op));
  }

  bool hasUnsummarizableCalleeState(Operation *op) const override {
    return isa<ttag::ClusterBarrierArriveOp, ttag::ClusterBarrierWaitOp>(op);
  }

  std::optional<MemEffectsOpInfo>
  getMemEffectsOpInfo(Operation *op) const override {
    bool isAsyncStore = isa<ttag::AsyncCopyLocalToGlobalOp>(op);
    bool isAsyncCopy = isAsyncStore || isa<ttag::BufferLoadToLocalOp>(op);
    if (isAsyncCopy || isTMAOp(op)) {
      MemEffectsOpInfo info = *ConSanTargetHooks::getMemEffectsOpInfo(op);
      Value barrier;
      if (auto barrierOp = dyn_cast<ttg::MBarrierOpInterface>(op))
        barrier = barrierOp.getBarrier();
      if (barrier) {
        info.trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
        info.barriers.push_back({barrier, nullptr, ttg::lookupNumWarps(op)});
      } else {
        info.trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
        info.commitKind = isAsyncStore  ? tti::CommitKind::AsyncCpRead
                          : isAsyncCopy ? tti::CommitKind::AsyncCp
                                        : tti::CommitKind::TmaStore;
        info.implicitCommit = !isAsyncCopy;
      }
      return info;
    }
    // AMD ArriveBarrierOp: Explicit barrier arrival.
    // Arrive is per-THREAD when called explicitly (unlike TDM which
    // is per-warp). Scale by total threads in the partition so ConSan's shadow
    // barrier state matches the hardware arrival count.
    if (auto arriveOp = dyn_cast<ttag::ArriveBarrierOp>(op)) {
      MemEffectsOpInfo info;
      info.trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
      int totalCount =
          (int)arriveOp.getCount() * getNumPartitionThreads(arriveOp);
      info.barriers.push_back({arriveOp.getBarrier(), nullptr, totalCount});
      return info;
    }
    // The arrive completes after the thread's earlier async loads, committed or
    // not. Async stores are not covered.
    if (auto arriveOp = dyn_cast<ttag::AsyncCopyMbarrierArriveOp>(op)) {
      MemEffectsOpInfo info;
      info.trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
      info.barriers.push_back(
          {arriveOp.getBarrier(), nullptr, getNumPartitionThreads(arriveOp),
           MemEffectsOpInfo::BarrierTrackingMode::AsyncCopies});
      return info;
    }

    return ConSanTargetHooks::getMemEffectsOpInfo(op);
  }

  SmallVector<CommitKindDesc> getOutstandingWriteCommitKinds() const override {
    return {{tti::CommitKind::AsyncCp, "async_copy_global_to_shared"},
            {tti::CommitKind::TmaStore, "async_tdm_global_to_shared"}};
  }

  SmallVector<CommitKindDesc> getOutstandingReadCommitKinds() const override {
    return {{tti::CommitKind::AsyncCpRead, "async_copy_shared_to_global"},
            {tti::CommitKind::TmaStore, "async_tdm_shared_to_global"}};
  }

  SmallVector<tti::CommitKind::Kind>
  getRequiredCommitKinds(ModuleOp module) const override {
    SmallVector<tti::CommitKind::Kind> kinds;
    bool needsTdm = false;
    bool needsAsyncCp = false;
    bool needsAsyncCpRead = false;
    module.walk([&](Operation *op) {
      needsTdm |= isTMAOp(op) ||
                  isa<ttag::AsyncTDMWait, ttag::AsyncTDMIntrinsicWait>(op);
      needsAsyncCp |=
          isa<ttg::AsyncCopyGlobalToLocalOp, ttg::AsyncCommitGroupOp,
              ttg::AsyncWaitOp, ttag::BufferLoadToLocalOp, ttag::AsyncWaitOp>(
              op);
      needsAsyncCpRead |= isa<ttag::AsyncCopyLocalToGlobalOp>(op);
    });
    if (needsTdm)
      kinds.push_back(tti::CommitKind::TmaStore);
    if (needsAsyncCp)
      kinds.push_back(tti::CommitKind::AsyncCp);
    if (needsAsyncCpRead)
      kinds.push_back(tti::CommitKind::AsyncCpRead);
    return kinds;
  }
};

void registerConSanAMDHooks() {
  tti::registerConSanHooks("amd",
                           [] { return std::make_unique<AMDConSanHooks>(); });
}

} // namespace mlir

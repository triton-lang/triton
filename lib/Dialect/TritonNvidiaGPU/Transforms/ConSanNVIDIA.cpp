#include "triton/Analysis/Allocation.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/Transforms/ConSanTargetHooks.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"

#include <cassert>

namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;
namespace tti = mlir::triton::instrument;

using tti::AsyncProxyFenceInfo;
using tti::BarrierInitInfo;
using tti::BarrierInvalidateInfo;
using tti::BarrierWaitInfo;
using tti::CommitKindDesc;
using tti::MemEffectsOpInfo;
using tti::WaitOpInfo;

namespace mlir {
namespace triton {
namespace nvidia_gpu {

namespace {

Value getLeaderCTAPredicate(ImplicitLocOpBuilder &b, uint32_t broadcastMask) {
  Value ctaId = tti::ExperimentalClusterCTAIdOp::create(b, b.getLoc());
  Value ctaIdInGroup = arith::AndIOp::create(
      b, ctaId, arith::ConstantIntOp::create(b, broadcastMask, 32));
  return arith::CmpIOp::create(b, arith::CmpIPredicate::eq, ctaIdInGroup,
                               arith::ConstantIntOp::create(b, 0, 32));
}

uint32_t getBlockBroadcastMask(Type type) {
  auto memDescTy = cast<ttg::MemDescType>(type);
  auto kBlock = StringAttr::get(type.getContext(), "block");
  return toLinearLayoutIgnoringPadding(memDescTy).getFreeVariableMasks().lookup(
      kBlock);
}

int getAsyncStoreBytesPerBarrier(AsyncSharedStoreOp store) {
  auto block = StringAttr::get(store.getContext(), "block");
  auto access = tti::getSharedMemoryAccess(store);
  assert(access && "expected a shared store layout");
  auto writes = ttg::getLayoutWithinBlock(access->conversion);
  auto targets =
      writes.sublayout(llvm::to_vector(writes.getInDimNames()), {block});
  // st.async requires the destination and its mbarrier to be in the same
  // CTA. Each target CTA receives the same number of distinct writes.
  int elems = 1 << (writes.getImageSizeLog2() - targets.getImageSizeLog2());
  return elems * store.getDst().getType().getElementTypeBitWidth() / 8;
}

} // namespace

class NVIDIAConSanHooks : public tti::ConSanTargetHooks {
public:
  bool isTMAOp(Operation *op) const override {
    return isa<ttng::TMAOpInterface, ttng::AsyncSharedStoreOp,
               ttng::AsyncBulkCopyGlobalToLocalOp,
               ttng::AsyncBulkCopyLocalToGlobalOp>(op);
  }

  bool isCLCOp(Operation *op) const override {
    return isa<ttng::CLCTryCancelOp>(op);
  }

  std::optional<BarrierInitInfo>
  getBarrierInitInfo(Operation *op) const override {
    if (auto initOp = dyn_cast<ttng::InitBarrierOp>(op)) {
      auto barrierTy = initOp.getAlloc().getType();
      // Match mbarrier.init lowering: the leader barrier accounts for every CTA
      // that routes arrivals to it.
      uint32_t count = initOp.getCount() * ttg::lookupNumCTAs(op) /
                       barrierTy.getNumElements();
      return BarrierInitInfo{initOp.getAlloc(), count};
    }
    return std::nullopt;
  }

  std::optional<BarrierWaitInfo>
  getBarrierWaitInfo(Operation *op) const override {
    if (auto poll = dyn_cast<ttng::BarrierTestWaitReportOp>(op))
      return BarrierWaitInfo{poll.getBarrier(), poll.getPhase(), poll.getPred(),
                             poll.getWaitComplete()};
    if (auto waitOp = dyn_cast<ttng::WaitBarrierOp>(op)) {
      bool acquire = waitOp.getSem() != MemSemantic::RELAXED;
      return BarrierWaitInfo{waitOp.getBarrier(),
                             waitOp.getPhase(),
                             waitOp.getPred(),
                             /*done=*/{},
                             acquire,
                             acquire || hasExplicitTMemFence(op)};
    }
    return std::nullopt;
  }

  std::optional<BarrierInvalidateInfo>
  getBarrierInvalidateInfo(Operation *op) const override {
    if (auto invalOp = dyn_cast<ttng::InvalBarrierOp>(op))
      return BarrierInvalidateInfo{invalOp.getAlloc()};
    return std::nullopt;
  }

  SmallVector<WaitOpInfo> getWaitOpInfo(Operation *op) const override {
    if (auto tmaStoreWaitOp = dyn_cast<ttng::TMAStoreWaitOp>(op)) {
      assert(!tmaStoreWaitOp.getToken() &&
             "TMA store tokens must be resolved before ConSan runs");
      auto pendings = tmaStoreWaitOp.getPendingsAttr();
      if (!pendings)
        return {};
      return {WaitOpInfo{tti::CommitKind::TmaStore,
                         static_cast<int>(pendings.getInt()),
                         /*transferWrites=*/false, /*transferReads=*/true}};
    }
    return {};
  }

  std::optional<AsyncProxyFenceInfo>
  getAsyncProxyFenceInfo(Operation *op) const override {
    if (auto fence = dyn_cast<ttng::FenceAsyncSharedOp>(op))
      return AsyncProxyFenceInfo{fence.getBCluster()};
    return std::nullopt;
  }

  bool needsAsyncProxyFenceTracking(ModuleOp module) const override {
    bool needed = false;
    module.walk([&](Operation *op) {
      needed |= hasSharedAccess(op, ttg::SharedKind::Async);
    });
    return needed;
  }

  bool needsPtxasMaskedStoreBarrierWorkaround() const override { return true; }

  Value getIssuerCTAPred(ImplicitLocOpBuilder &b,
                         Operation *op) const override {
    // mask = 0 means no CTA predication.
    uint32_t mask = 0;
    if (auto initOp = dyn_cast<ttng::InitBarrierOp>(op))
      mask = getBlockBroadcastMask(initOp.getAlloc().getType());
    if (auto waitOp = dyn_cast<ttng::WaitBarrierOp>(op))
      mask = getBlockBroadcastMask(waitOp.getAlloc().getType());
    if (auto poll = dyn_cast<ttng::BarrierTestWaitReportOp>(op))
      mask = getBlockBroadcastMask(poll.getAlloc().getType());
    if (auto invalOp = dyn_cast<ttng::InvalBarrierOp>(op))
      mask = getBlockBroadcastMask(invalOp.getAlloc().getType());
    if (isa<ttng::BarrierExpectOp, ttng::ArriveBarrierOp>(op)) {
      std::optional<uint32_t> fromCTA;
      if (auto expectOp = dyn_cast<ttng::BarrierExpectOp>(op))
        fromCTA = expectOp.getFromCTA();
      else
        fromCTA = cast<ttng::ArriveBarrierOp>(op).getFromCTA();
      if (fromCTA)
        mask = ~*fromCTA & (ttg::lookupNumCTAs(op) - 1);
    }
    if (auto loadOp = dyn_cast<ttng::AsyncLoadOpInterface>(op)) {
      if (loadOp.getMulticast())
        mask = getBlockBroadcastMask(loadOp.getResult().getType());
    }
    if (auto storeOp = dyn_cast<ttng::AsyncStoreOpInterface>(op))
      mask = getBlockBroadcastMask(storeOp.getSrc().getType());
    // Replicated CTAs skip local atomics even when the result needs no scratch.
    if (op->hasAttr("allocation.size") || isa<ttg::LocalAtomicScatterRMWOp>(op))
      mask = getResultScratchBroadcastMask(op).value_or(mask);
    if (isa<ttng::CLCTryCancelOp>(op) && ttg::lookupNumCTAs(op) > 1) {
      Value ctaId = tti::ExperimentalClusterCTAIdOp::create(b, b.getLoc());
      return arith::CmpIOp::create(b, arith::CmpIPredicate::eq, ctaId,
                                   arith::ConstantIntOp::create(b, 0, 32));
    }

    // In 2CTA tcgen05 and tmem_copy, only the even CTA in each (i, i^1) pair
    // issues the op.
    if (isa<ttng::TCGen5MMAOp, ttng::TCGen5MMAScaledOp, ttng::TCGen5CommitOp,
            ttng::TMEMCopyOp>(op) &&
        ttng::getModuleTwoCTAs(op))
      mask = 0x1;
    if (!mask)
      return nullptr;
    return getLeaderCTAPredicate(b, mask);
  }

  SmallVector<Operation *>
  createInitClusterBarrier(ImplicitLocOpBuilder &b) const override {
    return {ClusterBarrierOp::create(b, b.getLoc()).getOperation()};
  }

  BarrierStages getClusterBarrierStages(Operation *op) const override {
    return ttng::getClusterBarrierStages(op);
  }

  bool hasUnsummarizableCalleeState(Operation *op) const override {
    if (isa<ClusterBarrierOp>(op))
      return true;
    return op->hasAttr("allocation.size") &&
           getResultScratchBroadcastMask(op).value_or(0) != 0;
  }

  std::optional<MemEffectsOpInfo>
  getMemEffectsOpInfo(Operation *op) const override {
    std::optional<MemEffectsOpInfo> info =
        ConSanTargetHooks::getMemEffectsOpInfo(op);
    if (!info) {
      if (!isa<ttng::BarrierExpectOp, ttng::TCGen5CommitOp,
               ttng::ArriveBarrierOp, ttng::AsyncCopyMbarrierArriveOp>(op))
        return std::nullopt;
      info.emplace();
      info->trackingKind = MemEffectsOpInfo::TrackingKind::Barrier;
    }

    SmallVector<std::pair<Value, StringRef>> namedOperands;
    if (auto expectOp = dyn_cast<ttng::BarrierExpectOp>(op)) {
      info->pred = expectOp.getPred();
      info->barriers.push_back(
          {expectOp.getBarrier(), nullptr,
           expectOp.getPerWarp() ? ttg::lookupNumWarps(expectOp) : 1,
           MemEffectsOpInfo::BarrierTrackingMode::Frontier,
           /*txCount=*/static_cast<int>(expectOp.getSize())});
    }
    if (auto copyOp = dyn_cast<ttng::TMEMCopyOp>(op)) {
      info->pred = copyOp.getPred();
      namedOperands = {{copyOp.getSrc(), "Src"}, {copyOp.getDst(), "Dst"}};
    }
    if (auto mmav5Op = dyn_cast<ttng::MMAv5OpInterface>(op)) {
      info->pred = mmav5Op.getPredicate();
      for (auto [barrier, barrierPred] :
           llvm::zip(mmav5Op.getCompletionBarriers(),
                     mmav5Op.getCompletionBarrierPreds())) {
        info->barriers.push_back({barrier, barrierPred, 1});
      }
      namedOperands = {{mmav5Op.getA(), "A"},
                       {mmav5Op.getB(), "B"},
                       {mmav5Op.getAccumulator(), "Acc"}};
      if (auto mmaScaledOp = dyn_cast<ttng::TCGen5MMAScaledOp>(op)) {
        namedOperands.emplace_back(mmaScaledOp.getAScale(), "AScale");
        namedOperands.emplace_back(mmaScaledOp.getBScale(), "BScale");
      }
    }
    if (auto commitOp = dyn_cast<ttng::TCGen5CommitOp>(op)) {
      info->pred = commitOp.getPred();
      info->barriers.push_back({commitOp.getBarrier(), nullptr, 1});
    }
    if (auto wgmmaOp = dyn_cast<ttng::WarpGroupDotOp>(op)) {
      if (wgmmaOp.getIsAsync() == true) {
        info->trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
        info->commitKind = tti::CommitKind::Wgmma;
        info->implicitCommit = true;
        info->barriers = {};
      }
      namedOperands = {{wgmmaOp.getA(), "A"}, {wgmmaOp.getB(), "B"}};
    }
    if (auto loadOp = dyn_cast<ttng::TMALoadLikeOpInterface>(op)) {
      info->pred = loadOp.getPred();
      auto resultTy = cast<ttg::MemDescType>(loadOp.getResult().getType());
      // TMA splits the logical tile across issuers even when the entire
      // destination slice resides in one CTA's allocation.
      int txCount = product(ttg::getShapePerCTA(resultTy)) *
                    resultTy.getElementTypeBitWidth() / 8;
      // Packed FP6 completes 12 payload bytes per 16-byte shared memory group.
      if (ttg::NVMMASharedEncodingAttr::isPackedFp6(resultTy.getEncoding()))
        txCount = txCount * 3 / 4;
      if (loadOp.getMulticast()) {
        uint32_t resultMask = getBlockBroadcastMask(resultTy);
        uint32_t barrierMask =
            getBlockBroadcastMask(loadOp.getBarrier().getType());
        uint32_t collapsedMask = resultMask & barrierMask;
        for (; collapsedMask; collapsedMask &= collapsedMask - 1)
          txCount *= 2;
      }
      info->barriers.push_back(
          {loadOp.getBarrier(), nullptr, /*count=*/0,
           MemEffectsOpInfo::BarrierTrackingMode::EffectWrites,
           /*txCount=*/-txCount});
    }
    if (auto copyOp = dyn_cast<ttng::AsyncBulkCopyGlobalToLocalOp>(op)) {
      info->pred = copyOp.getPred();
      info->barriers.push_back(
          {copyOp.getBarrier(), nullptr, /*count=*/0,
           MemEffectsOpInfo::BarrierTrackingMode::EffectWrites,
           /*txCount=*/-static_cast<int>(copyOp.getNumBytesPerCTA())});
    }
    if (auto storeOp = dyn_cast<ttng::AsyncSharedStoreOp>(op)) {
      info->barriers.push_back(
          {storeOp.getBarrier(), nullptr, /*count=*/0,
           MemEffectsOpInfo::BarrierTrackingMode::EffectWrites,
           /*txCount=*/-getAsyncStoreBytesPerBarrier(storeOp)});
    }
    if (auto tryCancelOp = dyn_cast<ttng::CLCTryCancelOp>(op)) {
      int bytes = tti::getSharedBytesPerCTA(tryCancelOp.getResult());
      info->barriers.push_back(
          {tryCancelOp.getMbarrier(), nullptr, /*count=*/0,
           MemEffectsOpInfo::BarrierTrackingMode::EffectWrites,
           /*txCount=*/-bytes});
    }
    if (isa<ttng::AsyncStoreOpInterface>(op)) {
      info->trackingKind = MemEffectsOpInfo::TrackingKind::CommitCount;
      info->commitKind = tti::CommitKind::TmaStore;
      info->implicitCommit = true;
    }
    if (auto storeOp = dyn_cast<ttng::AsyncBulkCopyLocalToGlobalOp>(op))
      info->pred = storeOp.getPred();
    if (auto arriveOp = dyn_cast<ttng::ArriveBarrierOp>(op)) {
      info->pred = arriveOp.getPred();
      using Mode = MemEffectsOpInfo::BarrierTrackingMode;
      auto mode = Mode::Frontier;
      if (arriveOp.getSem() == MemSemantic::RELAXED)
        mode = hasExplicitTMemFence(op) ? Mode::TensorMemory : Mode::PhaseOnly;
      info->barriers.push_back(
          {arriveOp.getBarrier(), nullptr, (int)arriveOp.getCount(), mode});
    }
    if (auto arriveOp = dyn_cast<ttng::AsyncCopyMbarrierArriveOp>(op)) {
      int count = arriveOp.getNoIncrement() ? ttg::lookupNumWarps(op) * 32 : 0;
      info->barriers.push_back(
          {arriveOp.getBarrier(), nullptr, count,
           MemEffectsOpInfo::BarrierTrackingMode::AsyncCopies});
    }

    if (!namedOperands.empty()) {
      SmallVector<MemEffectsOpInfo::Effects> effects;
      for (auto [value, name] : namedOperands)
        for (auto it = info->operandEffects.begin();
             it != info->operandEffects.end(); ++it)
          if (auto *buffer = std::get_if<Value>(&it->buffer);
              buffer && *buffer == value) {
            auto &effect = effects.emplace_back(*it);
            effect.operandName = name.str();
            effect.isTensorCoreARead =
                isa<ttng::MMAv5OpInterface>(op) && name == "A" &&
                isa<ttg::SharedMemorySpaceAttr>(
                    cast<ttg::MemDescType>(value.getType()).getMemorySpace());
            break;
          }
      info->operandEffects = std::move(effects);
    }
    return info;
  }

  SmallVector<CommitKindDesc> getOutstandingReadCommitKinds() const override {
    return {{tti::CommitKind::Wgmma, "warpgroup_mma operand read"},
            {tti::CommitKind::TmaStore, "async_copy_shared_to_global"}};
  }

  SmallVector<tti::CommitKind::Kind>
  getRequiredCommitKinds(ModuleOp module) const override {
    SmallVector<tti::CommitKind::Kind> kinds;
    bool needsTmaStore = false;
    bool needsWgmma = false;
    module.walk([&](Operation *op) {
      if (isa<ttng::AsyncStoreOpInterface, ttng::TMAStoreWaitOp>(op))
        needsTmaStore = true;
      if (isa<ttng::WarpGroupDotOp, ttng::WarpGroupDotWaitOp>(op))
        needsWgmma = true;
    });
    if (needsWgmma)
      kinds.push_back(tti::CommitKind::Wgmma);
    if (needsTmaStore)
      kinds.push_back(tti::CommitKind::TmaStore);
    return kinds;
  }
};

void registerConSanNVIDIAHooks() {
  tti::registerConSanHooks(
      "nvidia", [] { return std::make_unique<NVIDIAConSanHooks>(); });
}

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir

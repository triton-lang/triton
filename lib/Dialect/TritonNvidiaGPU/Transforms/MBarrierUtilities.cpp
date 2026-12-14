#include "triton/Dialect/TritonNvidiaGPU/Transforms/MBarrierUtilities.h"

#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::nvidia_gpu {

namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

bool isCrossCTALoadStore(ttg::MemDescType memDescTy, RankedTensorType regTy,
                         bool isStore) {
  if (ttg::getNumCTAs(memDescTy.getEncoding()) == 1)
    return false;
  auto kRegister = StringAttr::get(memDescTy.getContext(), "register");
  auto kBlock = StringAttr::get(memDescTy.getContext(), "block");
  LinearLayout regLayout =
      ttg::toLinearLayout(regTy).removeZeroBasesAlongDim(kRegister);
  LinearLayout sharedLayout = ttg::toLinearLayoutIgnoringPadding(memDescTy);
  LinearLayout conversion =
      isStore ? invertAndComposeStore(sharedLayout, regLayout)
              : invertAndComposeLocal(sharedLayout, regLayout, {kBlock});
  return !conversion.isIdentityOnOutDim(kBlock) ||
         ttg::getSharedSubviewMasks(memDescTy).block;
}

bool isCrossCTAGatherScatter(ttg::MemDescType memDescTy, RankedTensorType regTy,
                             unsigned axis) {
  if (ttg::getNumCTAs(memDescTy.getEncoding()) == 1)
    return false;
  MLIRContext *ctx = memDescTy.getContext();
  LinearLayout sharedLayout = ttg::toLinearLayoutIgnoringPadding(memDescTy);
  auto axisDim = standardOutDimNames(ctx, memDescTy.getRank())[axis];
  auto kRegister = StringAttr::get(ctx, "register");
  auto kBlock = StringAttr::get(ctx, "block");
  LinearLayout regLayout =
      ttg::toLinearLayout(regTy).removeZeroBasesAlongDim(kRegister);
  // The conversion includes every possible runtime index along the axis.
  // High coordinate bits fixed by the subview origin can also select a peer.
  LinearLayout conversion =
      getGatherScatterLayout(sharedLayout, regLayout, axisDim);
  return !conversion.isIdentityOnOutDim(kBlock) ||
         ttg::getSharedSubviewMasks(memDescTy).block;
}

// st.async routes the payload and the completion to the same CTA.
static bool isCrossCTA(AsyncSharedStoreOp store) {
  return isCrossCTALoadStore(store.getDst().getType(),
                             store.getSrc().getType());
}

bool mayHaveCrossCTAAccess(Operation *op) {
  // Init and inval operate on the CTA that owns the counter.
  // tc_gen5_commit uses descriptor layouts only to route mbarrier arrivals.
  if (isa<InitBarrierOp, InvalBarrierOp, TCGen5CommitOp, TMEMAllocOp,
          TMEMLoadOp, TMEMStoreOp, WarpGroupDotOp, AsyncStoreOpInterface,
          CLCLoadResultOp, ttg::AsyncCopyGlobalToLocalOp, ttg::LocalDeallocOp>(
          op))
    return false;
  // The instruction's CTA group covers both its shared and tensor operands.
  if (auto mma = dyn_cast<MMAv5OpInterface>(op))
    return mma.getTwoCtas();
  if (isa<TMEMCopyOp>(op))
    return getModuleTwoCTAs(op);
  if (auto store = dyn_cast<AsyncSharedStoreOp>(op))
    return isCrossCTA(store);
  if (isa<CLCTryCancelOp>(op))
    return ttg::lookupNumCTAs(op) > 1;
  if (auto load = dyn_cast<AsyncLoadOpInterface>(op)) {
    auto type = cast<ttg::MemDescType>(load.getResult().getType());
    return ttg::lookupNumCTAs(op) > 1 &&
           (load.getMulticast() || ttg::getSharedSubviewMasks(type).block);
  }
  if (auto transfer = ttg::LocalLoadStore::create(op))
    return isCrossCTALoadStore(transfer->memTy, transfer->regTy,
                               transfer->isStore);
  if (isa<ttg::LocalAllocOp, ttng::WarpGroupDotWaitOp>(op))
    return false;
  if (auto gather = dyn_cast<ttg::LocalGatherOp>(op))
    return isCrossCTAGatherScatter(gather.getSrc().getType(), gather.getType(),
                                   gather.getAxis());
  if (auto scatter = dyn_cast<ttg::LocalScatterOp>(op))
    return isCrossCTAGatherScatter(scatter.getDst().getType(),
                                   scatter.getValues().getType(),
                                   scatter.getAxis());
  if (auto atomic = dyn_cast<ttg::LocalAtomicScatterRMWOp>(op))
    return isCrossCTAGatherScatter(atomic.getDst().getType(),
                                   atomic.getValues().getType(),
                                   atomic.getAxis());
  return true;
}

bool completesTransactions(Operation *op) {
  return isa<AsyncLoadOpInterface, AsyncSharedStoreOp, CLCTryCancelOp>(op);
}

static bool hasTCGen5CommitCrossCTA(Operation *op) {
  SmallVector<Value> descs;
  if (auto mma = dyn_cast<ttng::MMAv5OpInterface>(op))
    descs = mma.getCompletionDescs();
  else if (auto commit = dyn_cast<ttng::TCGen5CommitOp>(op))
    llvm::append_range(descs, commit.getDescs());
  else
    return false;
  return !ttng::getCTABroadcastMasks(ttng::getModuleTwoCTAs(op), descs).empty();
}

bool hasCrossCTAMBarrierUse(ttg::MBarrierOpInterface barrier) {
  Operation *op = barrier.getOperation();
  int numCTAs = ttg::lookupNumCTAs(op);
  if (numCTAs == 1)
    return false;
  if (auto tma = dyn_cast<ttng::AsyncLoadOpInterface>(op))
    return tma.getMulticast();
  if (isa<ttng::CLCTryCancelOp>(op))
    return true;
  if (auto store = dyn_cast<ttng::AsyncSharedStoreOp>(op))
    return isCrossCTA(store);
  if (auto expect = dyn_cast<ttng::BarrierExpectOp>(op))
    return expect.getFromCTA().value_or(numCTAs - 1) != numCTAs - 1;
  if (auto arrive = dyn_cast<ttng::ArriveBarrierOp>(op))
    return arrive.isMulticast() ||
           arrive.getFromCTA().value_or(numCTAs - 1) != numCTAs - 1;
  return hasTCGen5CommitCrossCTA(op);
}

bool requiresCrossCTAMBarrierInitSync(
    FunctionOpInterface funcOp, Value barrier, int numCTAs,
    llvm::function_ref<bool(Value)> aliasesBarrier) {
  // Barrier init sync is needed for barriers that are themselves cross-CTA,
  // and also for per-CTA barriers consumed by multi-CTA ops that multicast or
  // otherwise fan out barrier state across the cluster.
  auto barrierTy = dyn_cast<ttg::MemDescType>(barrier.getType());
  if (barrierTy && barrierTy.getShape()[0] != numCTAs)
    return true;

  // Or if it's used by a multi-CTA consumer that broadcasts barrier state
  // across CTAs even though the barrier allocation itself looks per-CTA.
  return funcOp
      ->walk<WalkOrder::PreOrder>([&](ttg::MBarrierOpInterface user) {
        return llvm::any_of(user.getBarriers(), aliasesBarrier) &&
                       hasCrossCTAMBarrierUse(user)
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

} // namespace mlir::triton::nvidia_gpu

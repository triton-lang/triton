#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Conversion/TritonInstrumentToLLVM/GSanTargetHooks.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TMAUtils.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include <limits>
#include <type_traits>
#include <utility>

namespace tt = mlir::triton;
namespace tti = mlir::triton::instrument;
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

namespace {

struct GSanSourceLocation {
  Value file;
  Value line;
};

static constexpr StringLiteral kGSanLoadTensorRuntimeFn =
    "__triton_gsan_load_tensor";
static constexpr StringLiteral kGSanStoreTensorRuntimeFn =
    "__triton_gsan_store_tensor";
static constexpr StringLiteral kGSanStoreRangeRuntimeFn =
    "__triton_gsan_store_range";
static constexpr StringLiteral kGSanLoadRangeRuntimeFn =
    "__triton_gsan_load_range";
static constexpr StringLiteral kGSanLoadTensorDescRuntimeFn =
    "__triton_gsan_load_tensor_desc";
static constexpr StringLiteral kGSanLoadIm2ColTensorDescRuntimeFn =
    "__triton_gsan_load_im2col_tensor_desc";
static constexpr StringLiteral kGSanStoreTensorDescRuntimeFn =
    "__triton_gsan_store_tensor_desc";
static constexpr StringLiteral kGSanLoadIndexedTensorDescRuntimeFn =
    "__triton_gsan_load_indexed_tensor_desc";
static constexpr StringLiteral kGSanStoreIndexedTensorDescRuntimeFn =
    "__triton_gsan_store_indexed_tensor_desc";
static constexpr StringLiteral kGSanAtomicTensorDescRuntimeFn =
    "__triton_gsan_atomic_tensor_desc";
static constexpr StringLiteral kGSanAtomicBeginRuntimeFn =
    "__triton_gsan_atomic_begin_scalar";
static constexpr StringLiteral kGSanAtomicEndRuntimeFn =
    "__triton_gsan_atomic_end_scalar";
static constexpr StringLiteral kGSanFenceAsyncGlobalRuntimeFn =
    "__triton_gsan_fence_async_global";
static constexpr StringLiteral kGSanInitRuntimeFn = "__triton_gsan_init";
static constexpr StringLiteral kGSanKernelExitRuntimeFn =
    "__triton_gsan_kernel_exit";
static constexpr StringLiteral kGSanGridDependencyWaitRuntimeFn =
    "__triton_gsan_grid_dependency_wait";
static constexpr StringLiteral kGSanClusterBarrierInitRuntimeFn =
    "__triton_gsan_cluster_barrier_init";
static constexpr StringLiteral kGSanClusterBarrierSyncRuntimeFn =
    "__triton_gsan_cluster_barrier_sync";
static constexpr StringLiteral kGSanMBarrierTableInitRuntimeFn =
    "__triton_gsan_mbarrier_table_init";
static constexpr StringLiteral kGSanMBarrierInitRuntimeFn =
    "__triton_gsan_mbarrier_init";
static constexpr StringLiteral kGSanMBarrierArriveRuntimeFn =
    "__triton_gsan_mbarrier_arrive";
static constexpr StringLiteral kGSanMBarrierWaitRuntimeFn =
    "__triton_gsan_mbarrier_wait";
static constexpr StringLiteral kGSanGlobalStateArgAttr =
    "tti.gsan_global_state";
static constexpr StringLiteral kGSanLaunchTableArgAttr =
    "tti.gsan_launch_table";
static constexpr StringLiteral kGSanLaunchIndexArgAttr =
    "tti.gsan_launch_index";

LLVM::LLVMFuncOp
getOrCreateGSanRuntimeFunction(ConversionPatternRewriter &rewriter,
                               StringRef funcName) {
  auto moduleOp = rewriter.getBlock()->getParent()->getParentOfType<ModuleOp>();
  if (auto funcOp = moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(funcName))
    return funcOp;

  auto *ctx = rewriter.getContext();
  SmallVector<Type> argTys;
  if (funcName == kGSanFenceAsyncGlobalRuntimeFn) {
    argTys = {ptr_ty(ctx), i32_ty, i32_ty, i32_ty, ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanInitRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), i64_ty,      i32_ty,
              i32_ty,      i32_ty,      ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanKernelExitRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), i64_ty,      i32_ty,
              i32_ty,      i32_ty,      ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanGridDependencyWaitRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), i64_ty, i32_ty, i32_ty, i32_ty};
  } else if (funcName == kGSanClusterBarrierInitRuntimeFn) {
    argTys = {ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanClusterBarrierSyncRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), i32_ty, i32_ty,
              i32_ty,      ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanMBarrierTableInitRuntimeFn) {
    argTys = {ptr_ty(ctx), i32_ty, i32_ty};
  } else if (funcName == kGSanMBarrierInitRuntimeFn) {
    argTys = {ptr_ty(ctx), i32_ty, i32_ty, i32_ty, i32_ty, ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanMBarrierArriveRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), i32_ty, i32_ty,      i32_ty,
              i32_ty,      i32_ty,      i32_ty, ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanMBarrierWaitRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), i32_ty,      i32_ty,
              i32_ty,      i32_ty,      ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanLoadTensorRuntimeFn ||
             funcName == kGSanStoreTensorRuntimeFn ||
             funcName == kGSanLoadRangeRuntimeFn ||
             funcName == kGSanStoreRangeRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), i32_ty, i32_ty, ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanLoadTensorDescRuntimeFn ||
             funcName == kGSanStoreTensorDescRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), ptr_ty(ctx), i32_ty,
              ptr_ty(ctx), i32_ty,      i32_ty,      i32_ty,
              i32_ty,      ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanLoadIm2ColTensorDescRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), ptr_ty(ctx), i32_ty,
              ptr_ty(ctx), ptr_ty(ctx), i32_ty,      i32_ty,
              i32_ty,      i32_ty,      ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanLoadIndexedTensorDescRuntimeFn ||
             funcName == kGSanStoreIndexedTensorDescRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), ptr_ty(ctx), i32_ty,      i32_ty,
              i32_ty,      i32_ty,      i32_ty,      ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanAtomicTensorDescRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), ptr_ty(ctx), i32_ty,
              ptr_ty(ctx), i32_ty,      i32_ty,      i32_ty,
              i32_ty,      i32_ty,      ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanAtomicBeginRuntimeFn) {
    argTys = {ptr_ty(ctx), ptr_ty(ctx), i32_ty, i64_ty,      i32_ty, i32_ty,
              i32_ty,      i32_ty,      i32_ty, ptr_ty(ctx), i32_ty};
  } else if (funcName == kGSanAtomicEndRuntimeFn) {
    argTys = {ptr_ty(ctx), i32_ty, i32_ty,      i32_ty,
              i32_ty,      i32_ty, ptr_ty(ctx), i32_ty};
  } else {
    llvm_unreachable("unexpected GSan runtime symbol");
  }
  auto funcTy = LLVM::LLVMFunctionType::get(void_ty(ctx), argTys);
  RewriterBase::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(moduleOp.getBody());
  return LLVM::LLVMFuncOp::create(rewriter, UnknownLoc::get(ctx), funcName,
                                  funcTy);
}

LLVM::LLVMStructType
getGSanAtomicEventStateType(ConversionPatternRewriter &rewriter) {
  auto *ctx = rewriter.getContext();
  return LLVM::LLVMStructType::getLiteral(
      ctx, {ptr_ty(ctx), array_ty(ptr_ty(ctx), 8), i8_ty});
}

FileLineColLoc extractSourceLocation(Location loc) {
  if (auto fileLoc = dyn_cast<FileLineColLoc>(loc))
    return fileLoc;
  if (auto nameLoc = dyn_cast<NameLoc>(loc))
    return extractSourceLocation(nameLoc.getChildLoc());
  if (auto opaqueLoc = dyn_cast<OpaqueLoc>(loc))
    return extractSourceLocation(opaqueLoc.getFallbackLocation());
  if (auto fusedLoc = dyn_cast<FusedLoc>(loc))
    return extractSourceLocation(fusedLoc.getLocations().front());
  if (auto callSiteLoc = dyn_cast<CallSiteLoc>(loc))
    return extractSourceLocation(callSiteLoc.getCallee());

  StringAttr unknownFile = StringAttr::get(loc.getContext(), "<unknown>");
  return FileLineColLoc::get(unknownFile, 0, 0);
}

GSanSourceLocation
materializeSourceLocation(ConversionPatternRewriter &rewriter, Location loc) {
  auto fileLoc = extractSourceLocation(loc);
  auto *ctx = rewriter.getContext();
  TritonLLVMOpBuilder b(loc, rewriter);

  llvm::SmallString<64> fileName(fileLoc.getFilename().getValue());
  fileName.push_back('\0');
  Value file = LLVM::addStringToModule(UnknownLoc::get(ctx), rewriter,
                                       "gsanLocation_", fileName);
  return {file, b.i32_val(fileLoc.getLine())};
}

////////////////////////////////////////////
// Utility functions
////////////////////////////////////////////

std::pair<Value, unsigned>
prepareTensorStackArg(ConversionPatternRewriter &rewriter, Location loc,
                      ArrayRef<Value> ptrElems, ArrayRef<Value> maskElems,
                      uint32_t regMask, Value threadPred,
                      unsigned elemIndexStride, const GSanTargetHooks &hooks) {
  auto *ctx = rewriter.getContext();
  TritonLLVMOpBuilder b(loc, rewriter);
  Value one = b.i32_val(1);
  Value zero = b.i32_val(0);
  Type i8Ty = rewriter.getI8Type();
  Type i64Ty = rewriter.getI64Type();

  unsigned numElems = 0;
  for (unsigned i = 0; i < ptrElems.size(); ++i)
    numElems += isCanonicalIndex(i * elemIndexStride, regMask);
  auto ptrArrayTy = array_ty(i64Ty, numElems);
  auto maskArrayTy = array_ty(i8Ty, numElems);
  SmallVector<Type> argsFieldTys = {ptrArrayTy, maskArrayTy};
  auto argsTy = LLVM::LLVMStructType::getLiteral(ctx, argsFieldTys);
  auto argsBuffer = hooks.createArgBuffer(rewriter, loc, argsTy);

  unsigned packedIndex = 0;
  for (unsigned i = 0; i < ptrElems.size(); ++i) {
    if (!isCanonicalIndex(i * elemIndexStride, regMask))
      continue;
    Value idx = b.i32_val(packedIndex++);
    Value ptrValue = b.ptrtoint(i64_ty, ptrElems[i]);
    Value ptrSlot =
        b.gep(ptr_ty(ctx), argsTy, argsBuffer, ValueRange{zero, zero, idx});
    b.store(ptrValue, ptrSlot);

    Value maskValue = maskElems.empty() ? b.true_val() : maskElems[i];
    maskValue = ttg::maybeAnd(rewriter, loc, maskValue, threadPred);
    Value maskByte = b.zext(i8Ty, maskValue);
    Value maskSlot =
        b.gep(ptr_ty(ctx), argsTy, argsBuffer, ValueRange{zero, one, idx});
    b.store(maskByte, maskSlot);
  }

  return {argsBuffer, numElems};
}

void emitTensorAccessRuntimeCall(ConversionPatternRewriter &rewriter,
                                 Location loc, Value gsanGlobalStatePtr,
                                 ArrayRef<Value> ptrElems,
                                 ArrayRef<Value> maskElems, uint32_t regMask,
                                 Value threadPred, int32_t bytesPerElem,
                                 bool isStore, const GSanTargetHooks &hooks,
                                 unsigned elemIndexStride = 1) {
  if (ptrElems.empty())
    return;

  TritonLLVMOpBuilder b(loc, rewriter);
  auto [stackPtr, numElems] =
      prepareTensorStackArg(rewriter, loc, ptrElems, maskElems, regMask,
                            threadPred, elemIndexStride, hooks);
  StringRef funcName =
      isStore ? kGSanStoreTensorRuntimeFn : kGSanLoadTensorRuntimeFn;
  auto runtimeFunc = getOrCreateGSanRuntimeFunction(rewriter, funcName);
  auto sourceLoc = materializeSourceLocation(rewriter, loc);

  b.call(runtimeFunc,
         ValueRange{gsanGlobalStatePtr, stackPtr, b.i32_val(numElems),
                    b.i32_val(bytesPerElem), sourceLoc.file, sourceLoc.line});
}

Value materializeI32Bool(ConversionPatternRewriter &rewriter,
                         TritonLLVMOpBuilder &b, Value pred) {
  if (!pred)
    return b.i32_val(1);
  return b.zext(i32_ty, pred);
}

Value castToGenericPointer(ConversionPatternRewriter &rewriter, Location loc,
                           Value ptr) {
  Type genericPtrTy = ptr_ty(rewriter.getContext());
  if (ptr.getType() == genericPtrTy)
    return ptr;
  TritonLLVMOpBuilder b(loc, rewriter);
  return b.addrspacecast(genericPtrTy, ptr);
}

void emitGSanAtomicBeginCall(ConversionPatternRewriter &rewriter, Location loc,
                             Value gsanGlobalStatePtr, Value eventStatePtr,
                             Value pred, Value ptr, int32_t nBytes,
                             int32_t bytesPerElem, bool doesRead, int32_t sem,
                             int32_t scope, GSanSourceLocation sourceLoc) {
  TritonLLVMOpBuilder b(loc, rewriter);
  Value statePtr = b.bitcast(eventStatePtr, ptr_ty(rewriter.getContext()));
  auto runtimeFunc =
      getOrCreateGSanRuntimeFunction(rewriter, kGSanAtomicBeginRuntimeFn);
  b.call(runtimeFunc, ValueRange{gsanGlobalStatePtr, statePtr,
                                 materializeI32Bool(rewriter, b, pred),
                                 b.ptrtoint(i64_ty, ptr), b.i32_val(nBytes),
                                 b.i32_val(bytesPerElem), b.i32_val(doesRead),
                                 b.i32_val(sem), b.i32_val(scope),
                                 sourceLoc.file, sourceLoc.line});
}

void emitGSanAtomicEndCall(ConversionPatternRewriter &rewriter, Location loc,
                           Value eventStatePtr, Value pred, Value didWrite,
                           bool isRmw, int32_t sem, int32_t scope,
                           GSanSourceLocation sourceLoc) {
  TritonLLVMOpBuilder b(loc, rewriter);
  auto runtimeFunc =
      getOrCreateGSanRuntimeFunction(rewriter, kGSanAtomicEndRuntimeFn);
  Value statePtr = b.bitcast(eventStatePtr, ptr_ty(rewriter.getContext()));
  b.call(runtimeFunc,
         ValueRange{statePtr, materializeI32Bool(rewriter, b, pred),
                    materializeI32Bool(rewriter, b, didWrite), b.i32_val(isRmw),
                    b.i32_val(sem), b.i32_val(scope), sourceLoc.file,
                    sourceLoc.line});
}

template <typename OpT>
unsigned getTensorAccessVecSize(OpT op,
                                ModuleAxisInfoAnalysis &axisInfoAnalysis) {
  auto contiguity = axisInfoAnalysis.getContiguity(op.getPtr());

  if (!op.getMask())
    return contiguity;

  // The pointer may refer to a byte-granular pool. Never merge masked-out
  // bytes into an enabled range, even when they share a four-byte word.
  auto maskAlign = axisInfoAnalysis.getMaskAlignment(op.getMask());
  return std::min(contiguity, maskAlign);
}

void mergeTensorAccessElements(ConversionPatternRewriter &rewriter,
                               Location loc, SmallVector<Value> &ptrElems,
                               SmallVector<Value> &maskElems, unsigned mergeVec,
                               int32_t &bytesPerElem) {
  if (mergeVec <= 1)
    return;

  SmallVector<Value> mergedPtrElems;
  SmallVector<Value> mergedMaskElems;
  mergedPtrElems.reserve(ptrElems.size() / mergeVec);
  if (!maskElems.empty())
    mergedMaskElems.reserve(ptrElems.size() / mergeVec);

  for (unsigned i = 0; i < ptrElems.size(); i += mergeVec) {
    mergedPtrElems.push_back(ptrElems[i]);
    if (maskElems.empty())
      continue;
    mergedMaskElems.push_back(maskElems[i]);
  }

  ptrElems = std::move(mergedPtrElems);
  maskElems = std::move(mergedMaskElems);
  bytesPerElem *= mergeVec;
}

Value bitcastToScalarInt(ConversionPatternRewriter &rewriter, Location loc,
                         Value value) {
  Type ty = value.getType();
  if (ty.isInteger())
    return value;
  auto intTy =
      IntegerType::get(rewriter.getContext(), ty.getIntOrFloatBitWidth());
  TritonLLVMOpBuilder b(loc, rewriter);
  return b.bitcast(value, intTy);
}

FailureOr<Value> getGSanGlobalStateArg(Operation *op,
                                       ConversionPatternRewriter &rewriter,
                                       Location loc) {
  auto funcOp = op->getParentOfType<FunctionOpInterface>();
  for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
    if (!funcOp.getArgAttr(i, kGSanGlobalStateArgAttr))
      continue;
    Value arg = funcOp.getArgument(i);
    if (arg.getType() == ptr_ty(rewriter.getContext()))
      return arg;
    TritonLLVMOpBuilder b(loc, rewriter);
    arg = b.addrspacecast(ptr_ty(rewriter.getContext()), arg);
    return arg;
  }
  return emitError(loc, "Unable to find gsan global state");
}

FailureOr<Value> getGSanLaunchTableArg(Operation *op,
                                       ConversionPatternRewriter &rewriter,
                                       Location loc) {
  auto funcOp = op->getParentOfType<FunctionOpInterface>();
  for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
    if (!funcOp.getArgAttr(i, kGSanLaunchTableArgAttr))
      continue;
    Value arg = funcOp.getArgument(i);
    if (arg.getType() == ptr_ty(rewriter.getContext()))
      return arg;
    TritonLLVMOpBuilder b(loc, rewriter);
    arg = b.addrspacecast(ptr_ty(rewriter.getContext()), arg);
    return arg;
  }
  return emitError(loc, "Unable to find gsan launch table");
}

FailureOr<Value> getGSanLaunchIndexArg(Operation *op,
                                       ConversionPatternRewriter &rewriter,
                                       Location loc) {
  auto funcOp = op->getParentOfType<FunctionOpInterface>();
  for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
    if (funcOp.getArgAttr(i, kGSanLaunchIndexArgAttr))
      return funcOp.getArgument(i);
  }
  return emitError(loc, "Unable to find gsan kernel ID");
}

////////////////////////////////////////////
// Patterns
////////////////////////////////////////////

struct GSanTensorAccessOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanTensorAccessOp> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanTensorAccessOp>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;
  ModuleAxisInfoAnalysis *axisInfoAnalysis;

  GSanTensorAccessOpConversion(LLVMTypeConverter &typeConverter,
                               ModuleAxisInfoAnalysis &axisInfoAnalysis,
                               const TargetInfoBase &targetInfo,
                               std::shared_ptr<const GSanTargetHooks> hooks,
                               PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(&targetInfo),
        hooks(std::move(hooks)), axisInfoAnalysis(&axisInfoAnalysis) {}

  unsigned getVecSize(tti::ExperimentalGSanTensorAccessOp op) const {
    return getTensorAccessVecSize(op, *axisInfoAnalysis);
  }

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanTensorAccessOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto ptrTy = op.getPtr().getType();
    int32_t bytesPerElem = tt::getPointeeBitWidth(ptrTy) / 8;
    auto ptrElems =
        unpackTensorElements(loc, adaptor.getPtr(), rewriter, ptrTy);
    SmallVector<Value> maskElems;
    if (Value llMask = adaptor.getMask()) {
      maskElems =
          unpackTensorElements(loc, llMask, rewriter, op.getMask().getType());
    }

    unsigned mergeVec = getVecSize(op);
    mergeTensorAccessElements(rewriter, loc, ptrElems, maskElems, mergeVec,
                              bytesPerElem);

    auto ctx = op.getContext();
    auto kReg = str_attr("register");
    auto freeVarMasks = getFreeVariableMasks(ptrTy);
    // Stores keep the backend's redundant-CTA suppression.
    if (hooks->checksReplicatedLoadsPerCTA() && !op.getIsStore())
      freeVarMasks[str_attr("block")] = 0;
    auto threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                        loc, *targetInfo);
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();
    emitTensorAccessRuntimeCall(rewriter, loc, *gsanGlobalStatePtr, ptrElems,
                                maskElems, freeVarMasks.lookup(kReg),
                                threadPred, bytesPerElem, op.getIsStore(),
                                *hooks, mergeVec);
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename AccessOp>
struct GSanRangeOpConversion : public ConvertOpToLLVMPattern<AccessOp> {
  using ConvertOpToLLVMPattern<AccessOp>::ConvertOpToLLVMPattern;
  using OpAdaptor = typename AccessOp::Adaptor;

  LogicalResult
  matchAndRewrite(AccessOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    TritonLLVMOpBuilder b(loc, rewriter);
    // Like a one-row TMA access, the range is distributed over one warp.
    // The warp ID is relative to the current warp-specialized region.
    Value warpId = getLaneAndWarpId(rewriter, loc).second;
    Value pred = ttg::maybeAnd(rewriter, loc, adaptor.getPred(),
                               b.icmp_eq(warpId, b.i32_val(0)));
    auto runtimeFunc = getOrCreateGSanRuntimeFunction(
        rewriter, std::is_same_v<AccessOp, tti::ExperimentalGSanLoadRangeOp>
                      ? kGSanLoadRangeRuntimeFn
                      : kGSanStoreRangeRuntimeFn);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    b.call(runtimeFunc,
           ValueRange{*gsanGlobalStatePtr,
                      castToGenericPointer(rewriter, loc, adaptor.getPtr()),
                      b.i32_val(op.getNumBytes()),
                      materializeI32Bool(rewriter, b, pred), sourceLoc.file,
                      sourceLoc.line});
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename AccessOp>
struct GSanTensorDescAccessOpConversion
    : public ConvertOpToLLVMPattern<AccessOp> {
public:
  using ConvertOpToLLVMPattern<AccessOp>::ConvertOpToLLVMPattern;
  using OpAdaptor = typename AccessOp::Adaptor;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanTensorDescAccessOpConversion(LLVMTypeConverter &typeConverter,
                                   const TargetInfoBase &targetInfo,
                                   std::shared_ptr<const GSanTargetHooks> hooks,
                                   PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<AccessOp>(typeConverter, benefit),
        targetInfo(&targetInfo), hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(AccessOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    auto descTy = op.getDesc().getType();
    int numCTAs = ttg::lookupNumCTAs(op);
    SmallVector<Value> ctaOffsets;
    SmallVector<int64_t> blockShape;
    ttg::MemDescType resultType;
    unsigned rank = op.getCoords().size();
    bool isIm2Col = isa<ttng::TensorDescIm2ColType>(descTy);
    if (isIm2Col) {
      // Im2col loads are NVIDIA-only. Each CTA checks its own per-CTA block;
      // the message offsets below place it in the tensor.
      if constexpr (std::is_same_v<AccessOp,
                                   tti::ExperimentalGSanTensorDescAccessOp>) {
        auto dst = op.getResult();
        if (!dst || op.getIsStore() || rank < 3 || rank > 5 ||
            op.getOffsets().size() != rank - 2)
          return rewriter.notifyMatchFailure(
              op, "expected an im2col load with three to five coordinates and "
                  "spatial offsets and a destination layout");
        resultType = dst.getType();
        blockShape = ttng::getTMABlockShape(descTy, /*packedSize=*/true,
                                            ttg::TMAMode::Im2Col);
      } else {
        return rewriter.notifyMatchFailure(op,
                                           "im2col atomics are unsupported");
      }
    } else {
      auto slice = hooks->getDescriptorCTASlice(
          rewriter, loc, cast<tt::TensorDescType>(descTy), numCTAs);
      ctaOffsets = std::move(slice.coordOffsets);
      blockShape = std::move(slice.blockShape);
      if (blockShape.empty() || blockShape.size() > 5 ||
          blockShape.size() != rank)
        return rewriter.notifyMatchFailure(
            op, "expected one to five descriptor coordinates");
    }

    // The runtimes read block extents as unsigned 16-bit values.
    int64_t maxExtent = std::numeric_limits<uint16_t>::max();
    for (int64_t extent : blockShape)
      if (extent < 1 || extent > maxExtent)
        return rewriter.notifyMatchFailure(
            op,
            "descriptor block extent does not fit in runtime shape storage");

    auto elemTy = descTy.getSignlessBlockType().getElementType();
    if (!elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() % 8 != 0) {
      return rewriter.notifyMatchFailure(op,
                                         "expected byte-addressable element");
    }

    auto *ctx = rewriter.getContext();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto coordsTy = array_ty(i32_ty, rank);
    Value coords = hooks->createArgBuffer(rewriter, loc, coordsTy);
    auto shapeTy = array_ty(i16_ty, blockShape.size());
    Value shape = hooks->createArgBuffer(rewriter, loc, shapeTy);
    for (auto [dim, coord] : llvm::enumerate(
             adaptor.getCoords().take_front(isIm2Col ? rank - 2 : rank))) {
      Value coordSlot = b.gep(ptr_ty(ctx), coordsTy, coords,
                              ValueRange{b.i32_val(0), b.i32_val(dim)});
      if (!ctaOffsets.empty())
        coord = b.add(coord, ctaOffsets[dim]);
      b.store(coord, coordSlot);
    }
    for (auto [dim, extent] : llvm::enumerate(blockShape)) {
      Value shapeSlot = b.gep(ptr_ty(ctx), shapeTy, shape,
                              ValueRange{b.i32_val(0), b.i32_val(dim)});
      b.store(b.i16_val(extent), shapeSlot);
    }

    // Im2col CTAs check disjoint per-CTA blocks, so only their own warps split
    // the checks.
    auto [warpId, numWarps] = hooks->getDescriptorCheckWarp(
        rewriter, loc, ttg::lookupNumWarps(op), isIm2Col ? 1 : numCTAs);

    StringRef funcName;
    if constexpr (std::is_same_v<
                      AccessOp,
                      tti::ExperimentalGSanAtomicTensorDescAccessOp>) {
      funcName = kGSanAtomicTensorDescRuntimeFn;
    } else {
      funcName = op.getIsStore() ? kGSanStoreTensorDescRuntimeFn
                                 : kGSanLoadTensorDescRuntimeFn;
      if (isIm2Col)
        funcName = kGSanLoadIm2ColTensorDescRuntimeFn;
    }
    auto runtimeFunc = getOrCreateGSanRuntimeFunction(rewriter, funcName);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    Value descriptor =
        hooks->materializeDescriptorArg(rewriter, loc, adaptor.getDesc());
    SmallVector<Value> args{*gsanGlobalStatePtr, descriptor, coords,
                            b.i32_val(rank), shape};
    if constexpr (std::is_same_v<AccessOp,
                                 tti::ExperimentalGSanTensorDescAccessOp>) {
      if (isIm2Col) {
        auto offsetsTy = array_ty(i16_ty, rank - 2);
        Value offsets = hooks->createArgBuffer(rewriter, loc, offsetsTy);
        for (auto [dim, offset] : llvm::enumerate(adaptor.getOffsets())) {
          Value slot = b.gep(ptr_ty(ctx), offsetsTy, offsets,
                             ValueRange{b.i32_val(0), b.i32_val(dim)});
          b.store(offset, slot);
        }
        args.push_back(offsets);
      }
    }
    args.push_back(b.i32_val(elemTy.getIntOrFloatBitWidth() / 8));
    if constexpr (std::is_same_v<
                      AccessOp,
                      tti::ExperimentalGSanAtomicTensorDescAccessOp>) {
      args.append({b.i32_val(static_cast<int32_t>(op.getSem())),
                   b.i32_val(static_cast<int32_t>(op.getScope()))});
    } else {
      args.push_back(materializeI32Bool(rewriter, b, adaptor.getPred()));
    }
    args.append({warpId, b.i32_val(numWarps), sourceLoc.file, sourceLoc.line});
    if (isIm2Col) {
      // TMA adds each message's offsets to W and C before traversing the
      // spatial box. A W offset is a coordinate displacement, not a row count.
      auto layout = ttng::getTMAMessageLayouts(resultType, ttg::TMAMode::Im2Col)
                        .messageToPackedOffset;
      auto msg = rewriter.getStringAttr("msg");
      auto block = rewriter.getStringAttr("block");
      Value cta = numCTAs > 1 ? targetInfo->getClusterCTAId(rewriter, loc)
                              : b.i32_val(0);
      for (int i = 0; i < layout.getInDimSize(msg); ++i) {
        auto offsets = applyLinearLayout(loc, rewriter, layout,
                                         {{msg, b.i32_val(i)}, {block, cta}});
        for (auto [dim, offset] : llvm::enumerate(offsets)) {
          unsigned idx = rank - 2 + dim;
          Value slot = b.gep(ptr_ty(ctx), coordsTy, coords,
                             ValueRange{b.i32_val(0), b.i32_val(idx)});
          b.store(b.add(adaptor.getCoords()[idx], offset.second), slot);
        }
        b.call(runtimeFunc, args);
      }
    } else {
      b.call(runtimeFunc, args);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanIndexedTensorDescAccessOpConversion
    : public ConvertOpToLLVMPattern<
          tti::ExperimentalGSanIndexedTensorDescAccessOp> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanIndexedTensorDescAccessOp>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanIndexedTensorDescAccessOpConversion(
      LLVMTypeConverter &typeConverter, const TargetInfoBase &targetInfo,
      std::shared_ptr<const GSanTargetHooks> hooks, PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(&targetInfo),
        hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanIndexedTensorDescAccessOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    auto descTy = cast<tt::TensorDescType>(op.getDesc().getType());
    auto [ctaOffsets, blockShape] = hooks->getDescriptorCTASlice(
        rewriter, loc, descTy, ttg::lookupNumCTAs(op));
    if (!hooks->isSupportedIndexedDescriptorBlock(blockShape))
      return rewriter.notifyMatchFailure(
          op, "unsupported indexed descriptor block shape");

    auto elemTy = descTy.getSignlessBlockType().getElementType();
    if (!elemTy.isIntOrFloat() || elemTy.getIntOrFloatBitWidth() % 8 != 0) {
      return rewriter.notifyMatchFailure(op,
                                         "expected byte-addressable element");
    }

    auto *ctx = rewriter.getContext();
    TritonLLVMOpBuilder b(loc, rewriter);
    SmallVector<Value> indexElems =
        unpackUniqueTensorElements(loc, adaptor.getIndices(), rewriter);
    auto indicesTy = array_ty(i32_ty, indexElems.size());
    Value indices = hooks->createArgBuffer(rewriter, loc, indicesTy);
    for (auto [index, elem] : llvm::enumerate(indexElems)) {
      Value slot = b.gep(ptr_ty(ctx), indicesTy, indices,
                         ValueRange{b.i32_val(0), b.i32_val(index)});
      b.store(elem, slot);
    }

    auto freeVarMasks = getFreeVariableMasks(op.getIndices().getType());
    freeVarMasks[StringAttr::get(ctx, "lane")] = 0;
    // CTAs with their own descriptor slice each check it, even when the
    // indices are replicated across CTAs.
    if (!ctaOffsets.empty())
      freeVarMasks[StringAttr::get(ctx, "block")] = 0;
    Value pred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter, loc,
                                                   *targetInfo);
    pred = ttg::maybeAnd(rewriter, loc, pred, adaptor.getPred());

    StringRef funcName = op.getIsStore() ? kGSanStoreIndexedTensorDescRuntimeFn
                                         : kGSanLoadIndexedTensorDescRuntimeFn;
    auto runtimeFunc = getOrCreateGSanRuntimeFunction(rewriter, funcName);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    Value descriptor =
        hooks->materializeDescriptorArg(rewriter, loc, adaptor.getDesc());
    b.call(runtimeFunc,
           ValueRange{*gsanGlobalStatePtr, descriptor, indices,
                      b.i32_val(indexElems.size()),
                      ctaOffsets.empty()
                          ? adaptor.getOffset()
                          : b.add(adaptor.getOffset(), ctaOffsets.back()),
                      b.i32_val(blockShape.back()),
                      b.i32_val(elemTy.getIntOrFloatBitWidth() / 8),
                      materializeI32Bool(rewriter, b, pred), sourceLoc.file,
                      sourceLoc.line});
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanAtomicLoadOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanAtomicLoadOp> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanAtomicLoadOp>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;
  ModuleAxisInfoAnalysis &axisInfoAnalysis;

  GSanAtomicLoadOpConversion(LLVMTypeConverter &typeConverter,
                             const TargetInfoBase &targetInfo,
                             std::shared_ptr<const GSanTargetHooks> hooks,
                             ModuleAxisInfoAnalysis &axisInfoAnalysis,
                             PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(&targetInfo),
        hooks(std::move(hooks)), axisInfoAnalysis(axisInfoAnalysis) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanAtomicLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *ctx = rewriter.getContext();
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    auto sem = op.getSem();
    auto scope = op.getScope();
    insertAtomicOrderingBarriers(op, sem, scope, rewriter, *targetInfo);
    StringRef syncScope = targetInfo->getAtomicSyncScope(scope);

    TritonLLVMOpBuilder b(loc, rewriter);
    auto ptrElements =
        unpackUniqueTensorElements(loc, adaptor.getPtr(), rewriter);
    SmallVector<Value> maskElements;
    if (adaptor.getMask())
      maskElements =
          unpackUniqueTensorElements(loc, adaptor.getMask(), rewriter);
    auto valueTy = op.getType();
    Type valueElemTy =
        getTypeConverter()->convertType(getElementTypeOrSelf(valueTy));
    int32_t bytesPerElem = valueElemTy.getIntOrFloatBitWidth() / 8;
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, *targetInfo);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    auto eventStateTy = getGSanAtomicEventStateType(rewriter);
    Value eventState = hooks->createArgBuffer(rewriter, loc, eventStateTy);
    SmallVector<Value> resultVals;
    resultVals.reserve(ptrElements.size());

    unsigned vec = getAtomicLoadStoreVectorSize(op.getPtr(), op.getMask(),
                                                axisInfoAnalysis, *targetInfo);
    // AtomicEventState holds at most three 4-byte shadow cells. Keep each
    // vector within the existing 8-byte atomic-access bound.
    vec = std::min(vec, 8u / bytesPerElem);
    Type loadTy = vec == 1 ? valueElemTy : vec_ty(valueElemTy, vec);
    for (size_t i = 0; i < ptrElements.size(); i += vec) {
      Value pred =
          maskElements.empty()
              ? threadPred
              : ttg::maybeAnd(rewriter, loc, threadPred, maskElements[i]);
      auto results = hooks->emitLockedLaneRegion(
          rewriter, loc, pred, TypeRange{loadTy}, [&] {
            emitGSanAtomicBeginCall(
                rewriter, loc, *gsanGlobalStatePtr, eventState, pred,
                ptrElements[i], bytesPerElem * vec, bytesPerElem,
                /*doesRead=*/true, static_cast<int32_t>(sem),
                static_cast<int32_t>(scope), sourceLoc);
            Value loaded = targetInfo->loadRelaxed(
                rewriter, loc, ptrElements[i], loadTy, pred, op.getScope());
            emitGSanAtomicEndCall(rewriter, loc, eventState, pred,
                                  b.false_val(), /*isRmw=*/false,
                                  static_cast<int32_t>(sem),
                                  static_cast<int32_t>(scope), sourceLoc);
            return SmallVector<Value>{loaded};
          });
      Value loaded = results.front();
      auto values = unpackLLVector(loc, loaded, rewriter);
      resultVals.append(values.begin(), values.end());
    }

    if (sem == MemSemantic::ACQUIRE)
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::acquire,
                            syncScope);
    finalizeAtomicResults(op, rewriter, resultVals, threadPred, *targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct GSanAtomicStoreOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanAtomicStoreOp> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanAtomicStoreOp>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;
  ModuleAxisInfoAnalysis &axisInfoAnalysis;

  GSanAtomicStoreOpConversion(LLVMTypeConverter &typeConverter,
                              const TargetInfoBase &targetInfo,
                              std::shared_ptr<const GSanTargetHooks> hooks,
                              ModuleAxisInfoAnalysis &axisInfoAnalysis,
                              PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(&targetInfo),
        hooks(std::move(hooks)), axisInfoAnalysis(axisInfoAnalysis) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanAtomicStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *ctx = rewriter.getContext();
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    auto sem = op.getSem();
    auto scope = op.getScope();
    insertAtomicOrderingBarriers(op, sem, scope, rewriter, *targetInfo);
    StringRef syncScope = targetInfo->getAtomicSyncScope(scope);

    TritonLLVMOpBuilder b(loc, rewriter);
    auto ptrElements =
        unpackUniqueTensorElements(loc, adaptor.getPtr(), rewriter);
    auto valueElements =
        unpackUniqueTensorElements(loc, adaptor.getValue(), rewriter);
    SmallVector<Value> maskElements;
    if (adaptor.getMask())
      maskElements =
          unpackUniqueTensorElements(loc, adaptor.getMask(), rewriter);
    int32_t bytesPerElem =
        valueElements.front().getType().getIntOrFloatBitWidth() / 8;
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, *targetInfo);
    if (sem == MemSemantic::RELEASE)
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::release,
                            syncScope);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    auto eventStateTy = getGSanAtomicEventStateType(rewriter);
    Value eventState = hooks->createArgBuffer(rewriter, loc, eventStateTy);

    unsigned vec = getAtomicLoadStoreVectorSize(op.getPtr(), op.getMask(),
                                                axisInfoAnalysis, *targetInfo);
    // Match the load path's bound for AtomicEventState's shadow-cell capacity.
    vec = std::min(vec, 8u / bytesPerElem);
    for (size_t i = 0; i < ptrElements.size(); i += vec) {
      Value pred =
          maskElements.empty()
              ? threadPred
              : ttg::maybeAnd(rewriter, loc, threadPred, maskElements[i]);
      hooks->emitLockedLaneRegion(rewriter, loc, pred, TypeRange{}, [&] {
        emitGSanAtomicBeginCall(rewriter, loc, *gsanGlobalStatePtr, eventState,
                                pred, ptrElements[i], bytesPerElem * vec,
                                bytesPerElem,
                                /*doesRead=*/false, static_cast<int32_t>(sem),
                                static_cast<int32_t>(scope), sourceLoc);
        Value value =
            vec == 1 ? valueElements[i]
                     : packLLVector(loc, ArrayRef(valueElements).slice(i, vec),
                                    rewriter);
        targetInfo->storeRelaxed(rewriter, loc, ptrElements[i], value, pred,
                                 op.getScope());
        emitGSanAtomicEndCall(rewriter, loc, eventState, pred, pred,
                              /*isRmw=*/false, static_cast<int32_t>(sem),
                              static_cast<int32_t>(scope), sourceLoc);
        return SmallVector<Value>{};
      });
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanAtomicPollOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanAtomicPollOp> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanAtomicPollOp>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanAtomicPollOpConversion(LLVMTypeConverter &typeConverter,
                             const TargetInfoBase &targetInfo,
                             std::shared_ptr<const GSanTargetHooks> hooks,
                             PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(&targetInfo),
        hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanAtomicPollOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *ctx = rewriter.getContext();
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    auto ptrs = unpackUniqueTensorElements(loc, adaptor.getPtr(), rewriter);
    auto matched =
        unpackUniqueTensorElements(loc, adaptor.getMatched(), rewriter);
    int32_t bytesPerElem = tt::getPointeeBitWidth(op.getPtr().getType()) / 8;
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, *targetInfo);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);

    TritonLLVMOpBuilder b(loc, rewriter);
    auto eventStateTy = getGSanAtomicEventStateType(rewriter);
    Value eventState = hooks->createArgBuffer(rewriter, loc, eventStateTy);
    for (auto [ptr, success] : llvm::zip_equal(ptrs, matched)) {
      Value pred = ttg::maybeAnd(rewriter, loc, threadPred, success);
      hooks->emitLockedLaneRegion(rewriter, loc, pred, TypeRange{}, [&] {
        emitGSanAtomicBeginCall(rewriter, loc, *gsanGlobalStatePtr, eventState,
                                pred, ptr, bytesPerElem, bytesPerElem,
                                /*doesRead=*/true,
                                static_cast<int32_t>(op.getSem()),
                                static_cast<int32_t>(op.getScope()), sourceLoc);
        emitGSanAtomicEndCall(rewriter, loc, eventState, pred, b.false_val(),
                              /*isRmw=*/false,
                              static_cast<int32_t>(op.getSem()),
                              static_cast<int32_t>(op.getScope()), sourceLoc);
        return SmallVector<Value>{};
      });
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanAtomicRMWOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanAtomicRMWOp> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanAtomicRMWOp>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanAtomicRMWOpConversion(LLVMTypeConverter &typeConverter,
                            const TargetInfoBase &targetInfo,
                            std::shared_ptr<const GSanTargetHooks> hooks,
                            PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(&targetInfo),
        hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanAtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *ctx = rewriter.getContext();
    Location loc = op.getLoc();
    // Reject unsupported atomics before creating any IR.
    if (!hooks->supportsUserAtomicRMW(op.getAtomicRmwOp(), op.getSem()))
      return rewriter.notifyMatchFailure(op, "unsupported GSan atomic RMW");
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    auto rmwOp = op.getAtomicRmwOp();
    auto sem = op.getSem();
    auto scope = op.getScope();
    insertAtomicOrderingBarriers(op, sem, scope, rewriter, *targetInfo);

    TritonLLVMOpBuilder b(loc, rewriter);
    Value llPtr = adaptor.getPtr();
    Value llVal = adaptor.getVal();
    Value llMask = adaptor.getMask();

    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);
    SmallVector<Value> maskElements;
    if (llMask)
      maskElements = unpackUniqueTensorElements(loc, llMask, rewriter);

    Type valueElemTy = valElements[0].getType();
    unsigned valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    int32_t bytesPerElem = std::max<int32_t>(1, valueElemNBits / 8);
    auto elemsPerThread = ttg::getUniqueElemsPerThread(op.getVal().getType());
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, *targetInfo);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    auto eventStateTy = getGSanAtomicEventStateType(rewriter);
    Value eventState = hooks->createArgBuffer(rewriter, loc, eventStateTy);

    SmallVector<Value> resultVals(elemsPerThread);

    for (size_t i = 0; i < elemsPerThread; ++i) {
      Value pred =
          llMask ? ttg::maybeAnd(rewriter, loc, threadPred, maskElements[i])
                 : threadPred;
      Value rmwPtr = ptrElements[i];
      Value rmwVal = valElements[i];

      bool rmwFailed = false;
      auto results =
          hooks->emitLockedLaneRegion(rewriter, loc, pred, valueElemTy, [&] {
            emitGSanAtomicBeginCall(
                rewriter, loc, *gsanGlobalStatePtr, eventState, pred, rmwPtr,
                bytesPerElem, bytesPerElem,
                /*doesRead=*/true, static_cast<int32_t>(sem),
                static_cast<int32_t>(scope), sourceLoc);

            auto old =
                hooks->emitUserAtomicRMW(rewriter, loc, valueElemTy, rmwPtr,
                                         rmwVal, rmwOp, sem, scope, pred);
            if (failed(old)) {
              rmwFailed = true;
              return SmallVector<Value>{b.undef(valueElemTy)};
            }

            emitGSanAtomicEndCall(rewriter, loc, eventState, pred, pred,
                                  /*isRmw=*/true, static_cast<int32_t>(sem),
                                  static_cast<int32_t>(scope), sourceLoc);
            return SmallVector<Value>{*old};
          });
      if (rmwFailed)
        return failure();
      resultVals[i] = results.front();
    }

    finalizeAtomicResults(op, rewriter, resultVals, threadPred, *targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct GSanAtomicCASOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanAtomicCASOp> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanAtomicCASOp>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanAtomicCASOpConversion(LLVMTypeConverter &typeConverter,
                            const TargetInfoBase &targetInfo,
                            std::shared_ptr<const GSanTargetHooks> hooks,
                            PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(&targetInfo),
        hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanAtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *ctx = rewriter.getContext();
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    auto sem = op.getSem();
    auto scope = op.getScope();
    insertAtomicOrderingBarriers(op, sem, scope, rewriter, *targetInfo);

    TritonLLVMOpBuilder b(loc, rewriter);
    Value llPtr = adaptor.getPtr();
    Value llCmp = adaptor.getCmp();
    Value llVal = adaptor.getVal();
    Value llMask = adaptor.getMask();

    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto cmpElements = unpackUniqueTensorElements(loc, llCmp, rewriter);
    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);
    SmallVector<Value> maskElements;
    if (llMask)
      maskElements = unpackUniqueTensorElements(loc, llMask, rewriter);

    Type valueElemTy = valElements[0].getType();
    unsigned valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    int32_t bytesPerElem = valueElemNBits / 8;
    auto elemsPerThread = ttg::getUniqueElemsPerThread(op.getVal().getType());
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, *targetInfo);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    auto eventStateTy = getGSanAtomicEventStateType(rewriter);
    Value eventState = hooks->createArgBuffer(rewriter, loc, eventStateTy);

    SmallVector<Value> resultVals(elemsPerThread);

    for (size_t i = 0; i < elemsPerThread; ++i) {
      Value pred =
          llMask ? ttg::maybeAnd(rewriter, loc, threadPred, maskElements[i])
                 : threadPred;
      Value casPtr = ptrElements[i];
      Value casCmp = cmpElements[i];
      Value casVal = valElements[i];

      auto results =
          hooks->emitLockedLaneRegion(rewriter, loc, pred, valueElemTy, [&] {
            emitGSanAtomicBeginCall(
                rewriter, loc, *gsanGlobalStatePtr, eventState, pred, casPtr,
                bytesPerElem, bytesPerElem,
                /*doesRead=*/true, static_cast<int32_t>(sem),
                static_cast<int32_t>(scope), sourceLoc);

            Value old =
                hooks->emitUserAtomicCAS(rewriter, loc, valueElemTy, casPtr,
                                         casCmp, casVal, sem, scope, pred);

            auto oldInt = bitcastToScalarInt(rewriter, loc, old);
            auto cmpInt = bitcastToScalarInt(rewriter, loc, casCmp);
            Value didWrite = LLVM::ICmpOp::create(
                rewriter, loc, i1_ty, LLVM::ICmpPredicate::eq, oldInt, cmpInt);
            didWrite = ttg::maybeAnd(rewriter, loc, pred, didWrite);
            emitGSanAtomicEndCall(rewriter, loc, eventState, pred, didWrite,
                                  /*isRmw=*/true, static_cast<int32_t>(sem),
                                  static_cast<int32_t>(scope), sourceLoc);
            return SmallVector<Value>{old};
          });
      resultVals[i] = results.front();
    }

    finalizeAtomicResults(op, rewriter, resultVals, threadPred, *targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct GSanFenceAsyncGlobalOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanFenceAsyncGlobalOp> {
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanFenceAsyncGlobalOp>::ConvertOpToLLVMPattern;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanFenceAsyncGlobalOpConversion(LLVMTypeConverter &typeConverter,
                                   std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern(typeConverter), hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanFenceAsyncGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto state = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(state))
      return failure();
    auto runtimeFunc = getOrCreateGSanRuntimeFunction(
        rewriter, kGSanFenceAsyncGlobalRuntimeFn);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    int numThreads =
        ttg::lookupNumWarps(op) * ttg::lookupThreadsPerWarp(rewriter);
    hooks->emitStreamClockCall(rewriter, loc, runtimeFunc, ValueRange{*state},
                               ValueRange{sourceLoc.file, sourceLoc.line},
                               numThreads);
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanInitOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanInitOp> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalGSanInitOp>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanInitOpConversion(LLVMTypeConverter &typeConverter,
                       const TargetInfoBase &targetInfo,
                       std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern(typeConverter), targetInfo(&targetInfo),
        hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanInitOp op,
                  [[maybe_unused]] OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();
    auto launchTablePtr = getGSanLaunchTableArg(op, rewriter, loc);
    if (failed(launchTablePtr))
      return failure();
    auto launchIndex = getGSanLaunchIndexArg(op, rewriter, loc);
    if (failed(launchIndex))
      return failure();

    auto runtimeFunc =
        getOrCreateGSanRuntimeFunction(rewriter, kGSanInitRuntimeFn);

    TritonLLVMOpBuilder b(loc, rewriter);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    int numThreads =
        ttg::lookupNumWarps(op) * ttg::lookupThreadsPerWarp(rewriter);
    hooks->emitInitCall(
        rewriter, loc, runtimeFunc,
        ValueRange{*gsanGlobalStatePtr, *launchTablePtr, *launchIndex},
        ValueRange{sourceLoc.file, sourceLoc.line}, numThreads);
    b.barrier(ttg::AddrSpace::Local);
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename OpTy>
struct GSanStreamClockOpConversion : public ConvertOpToLLVMPattern<OpTy> {
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;
  const TargetInfoBase *targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanStreamClockOpConversion(LLVMTypeConverter &typeConverter,
                              const TargetInfoBase &targetInfo,
                              std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern<OpTy>(typeConverter), targetInfo(&targetInfo),
        hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    auto launchTablePtr = getGSanLaunchTableArg(op, rewriter, loc);
    auto launchIndex = getGSanLaunchIndexArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr) || failed(launchTablePtr) ||
        failed(launchIndex))
      return failure();

    StringRef runtimeFn;
    if constexpr (std::is_same_v<OpTy, tti::ExperimentalGSanKernelExitOp>)
      runtimeFn = kGSanKernelExitRuntimeFn;
    else
      runtimeFn = kGSanGridDependencyWaitRuntimeFn;
    auto runtimeFunc = getOrCreateGSanRuntimeFunction(rewriter, runtimeFn);
    int numThreads =
        ttg::lookupNumWarps(op) * ttg::lookupThreadsPerWarp(rewriter);
    SmallVector<Value> trailingArgs;
    if constexpr (std::is_same_v<OpTy, tti::ExperimentalGSanKernelExitOp>) {
      auto sourceLoc = materializeSourceLocation(rewriter, loc);
      trailingArgs.append({sourceLoc.file, sourceLoc.line});
    }
    hooks->emitStreamClockCall(
        rewriter, loc, runtimeFunc,
        ValueRange{*gsanGlobalStatePtr, *launchTablePtr, *launchIndex},
        trailingArgs, numThreads);
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanClusterBarrierInitOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanClusterBarrierInitOp> {
  const TargetInfoBase &targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanClusterBarrierInitOpConversion(
      LLVMTypeConverter &typeConverter, const TargetInfoBase &targetInfo,
      std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern<tti::ExperimentalGSanClusterBarrierInitOp>(
            typeConverter),
        targetInfo(targetInfo), hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanClusterBarrierInitOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    Value elect = hooks->emitElectWarp0Predicate(rewriter, loc);
    Value ctaRank = targetInfo.getClusterCTAId(rewriter, loc);
    Value isCTA0 = b.icmp_eq(ctaRank, b.i32_val(0));
    Value pred = b.and_(elect, isCTA0);
    auto runtimeFunc = getOrCreateGSanRuntimeFunction(
        rewriter, kGSanClusterBarrierInitRuntimeFn);
    Value scratch = castToGenericPointer(rewriter, loc, adaptor.getScratch());
    b.call(runtimeFunc, ValueRange{scratch, b.zext(i32_ty, pred)});
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanClusterBarrierSyncOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanClusterBarrierSyncOp> {
  const TargetInfoBase &targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanClusterBarrierSyncOpConversion(
      LLVMTypeConverter &typeConverter, const TargetInfoBase &targetInfo,
      std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern<tti::ExperimentalGSanClusterBarrierSyncOp>(
            typeConverter),
        targetInfo(targetInfo), hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanClusterBarrierSyncOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    TritonLLVMOpBuilder b(loc, rewriter);
    Value elect = hooks->emitElectWarp0Predicate(rewriter, loc);
    Value ctaRank = targetInfo.getClusterCTAId(rewriter, loc);
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    auto runtimeFunc = getOrCreateGSanRuntimeFunction(
        rewriter, kGSanClusterBarrierSyncRuntimeFn);
    Value scratch = castToGenericPointer(rewriter, loc, adaptor.getScratch());
    b.call(runtimeFunc,
           ValueRange{*gsanGlobalStatePtr, scratch, b.zext(i32_ty, elect),
                      b.i32_val(ttg::lookupNumCTAs(op)), ctaRank,
                      sourceLoc.file, sourceLoc.line});
    rewriter.eraseOp(op);
    return success();
  }
};

static Value getMBarrierOffset(Location loc, Value barrier,
                               ConversionPatternRewriter &rewriter) {
  auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
      loc, barrier, rewriter.getI64Type(), rewriter);
  TritonLLVMOpBuilder b(loc, rewriter);
  Value address = b.ptrtoint(i32_ty, smemObj.getBase());
  return b.and_(address, b.i32_val(0x00ffffff));
}

static Value
getMBarrierIssuerPredicate(Location loc, ConversionPatternRewriter &rewriter,
                           const TargetInfoBase &targetInfo,
                           const GSanTargetHooks &hooks, Value opPred,
                           ttg::MemDescType barrierTy, bool leaderOnly,
                           uint32_t sourceBroadcastMask) {
  TritonLLVMOpBuilder b(loc, rewriter);
  Value pred = hooks.emitElectWarp0Predicate(rewriter, loc);
  if (opPred)
    pred = b.and_(pred, opPred);
  if (leaderOnly) {
    if (auto leaderPred = hooks.getLeaderCTAPredicate(rewriter, loc, barrierTy))
      pred = b.and_(pred, *leaderPred);
  }
  if (sourceBroadcastMask != 0) {
    Value ctaRank = targetInfo.getClusterCTAId(rewriter, loc);
    Value rankInGroup = b.and_(ctaRank, b.i32_val(sourceBroadcastMask));
    pred = b.and_(pred, b.icmp_eq(rankInGroup, b.i32_val(0)));
  }
  return pred;
}

struct GSanMBarrierTableInitOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanMBarrierTableInitOp> {
  const TargetInfoBase &targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanMBarrierTableInitOpConversion(
      LLVMTypeConverter &typeConverter, const TargetInfoBase &targetInfo,
      std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern<tti::ExperimentalGSanMBarrierTableInitOp>(
            typeConverter),
        targetInfo(targetInfo), hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanMBarrierTableInitOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    Value elect = hooks->emitElectWarp0Predicate(rewriter, loc);
    Value ctaRank = targetInfo.getClusterCTAId(rewriter, loc);
    Value pred = b.and_(elect, b.icmp_eq(ctaRank, b.i32_val(0)));
    auto runtimeFunc = getOrCreateGSanRuntimeFunction(
        rewriter, kGSanMBarrierTableInitRuntimeFn);
    Value scratch = castToGenericPointer(rewriter, loc, adaptor.getScratch());
    b.call(runtimeFunc, ValueRange{scratch, b.zext(i32_ty, pred),
                                   b.i32_val(op.getCapacity())});
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanMBarrierInitOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanMBarrierInitOp> {
  const TargetInfoBase &targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanMBarrierInitOpConversion(LLVMTypeConverter &typeConverter,
                               const TargetInfoBase &targetInfo,
                               std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern<tti::ExperimentalGSanMBarrierInitOp>(
            typeConverter),
        targetInfo(targetInfo), hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanMBarrierInitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto barrierTy = op.getBarrier().getType();
    Value pred = getMBarrierIssuerPredicate(
        loc, rewriter, targetInfo, *hooks, /*opPred=*/{}, barrierTy,
        /*leaderOnly=*/true, /*sourceBroadcastMask=*/0);
    Value ctaRank = targetInfo.getClusterCTAId(rewriter, loc);
    Value offset = getMBarrierOffset(loc, adaptor.getBarrier(), rewriter);
    Value scratch = castToGenericPointer(rewriter, loc, adaptor.getScratch());
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    auto runtimeFunc =
        getOrCreateGSanRuntimeFunction(rewriter, kGSanMBarrierInitRuntimeFn);
    b.call(runtimeFunc, ValueRange{scratch, offset, b.zext(i32_ty, pred),
                                   ctaRank, b.i32_val(op.getExpectedCount()),
                                   sourceLoc.file, sourceLoc.line});
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanMBarrierArriveOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanMBarrierArriveOp> {
  const TargetInfoBase &targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanMBarrierArriveOpConversion(LLVMTypeConverter &typeConverter,
                                 const TargetInfoBase &targetInfo,
                                 std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern<tti::ExperimentalGSanMBarrierArriveOp>(
            typeConverter),
        targetInfo(targetInfo), hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanMBarrierArriveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    TritonLLVMOpBuilder b(loc, rewriter);
    Value ctaRank = targetInfo.getClusterCTAId(rewriter, loc);
    Value pred = getMBarrierIssuerPredicate(
        loc, rewriter, targetInfo, *hooks, adaptor.getPred(),
        op.getBarrier().getType(),
        /*leaderOnly=*/false, op.getSourceBroadcastMask());
    Value recipientMask;
    if (!op.getMulticast()) {
      uint32_t broadcastMask =
          hooks->getCGABroadcastMask(op.getBarrier().getType());
      Value leaderRank =
          b.and_(ctaRank, b.i32_val(static_cast<uint32_t>(~broadcastMask)));
      recipientMask = b.shl(b.i32_val(1), leaderRank);
    } else {
      for (int32_t mask : op.getMulticastMasks()) {
        Value nextMask = hooks->createMulticastMask(
            rewriter, loc, static_cast<uint16_t>(mask), ctaRank);
        recipientMask =
            recipientMask ? b.or_(recipientMask, nextMask) : nextMask;
      }
      assert(recipientMask && "multicast mbarrier arrival needs recipients");
    }

    Value offset = getMBarrierOffset(loc, adaptor.getBarrier(), rewriter);
    Value scratch = castToGenericPointer(rewriter, loc, adaptor.getScratch());
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    auto runtimeFunc =
        getOrCreateGSanRuntimeFunction(rewriter, kGSanMBarrierArriveRuntimeFn);
    b.call(runtimeFunc, ValueRange{*gsanGlobalStatePtr, scratch, offset,
                                   b.zext(i32_ty, pred), recipientMask,
                                   b.i32_val(op.getCount()), ctaRank,
                                   b.i32_val(op.getPublishClock()),
                                   sourceLoc.file, sourceLoc.line});
    rewriter.eraseOp(op);
    return success();
  }
};

struct GSanMBarrierWaitOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGSanMBarrierWaitOp> {
  const TargetInfoBase &targetInfo;
  std::shared_ptr<const GSanTargetHooks> hooks;

  GSanMBarrierWaitOpConversion(LLVMTypeConverter &typeConverter,
                               const TargetInfoBase &targetInfo,
                               std::shared_ptr<const GSanTargetHooks> hooks)
      : ConvertOpToLLVMPattern<tti::ExperimentalGSanMBarrierWaitOp>(
            typeConverter),
        targetInfo(targetInfo), hooks(std::move(hooks)) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGSanMBarrierWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto gsanGlobalStatePtr = getGSanGlobalStateArg(op, rewriter, loc);
    if (failed(gsanGlobalStatePtr))
      return failure();

    TritonLLVMOpBuilder b(loc, rewriter);
    auto barrierTy = op.getBarrier().getType();
    Value pred = getMBarrierIssuerPredicate(
        loc, rewriter, targetInfo, *hooks, adaptor.getPred(), barrierTy,
        /*leaderOnly=*/true, /*sourceBroadcastMask=*/0);
    Value ctaRank = targetInfo.getClusterCTAId(rewriter, loc);
    Value offset = getMBarrierOffset(loc, adaptor.getBarrier(), rewriter);
    Value scratch = castToGenericPointer(rewriter, loc, adaptor.getScratch());
    auto sourceLoc = materializeSourceLocation(rewriter, loc);
    auto runtimeFunc =
        getOrCreateGSanRuntimeFunction(rewriter, kGSanMBarrierWaitRuntimeFn);
    b.call(runtimeFunc,
           ValueRange{*gsanGlobalStatePtr, scratch, offset,
                      b.zext(i32_ty, pred), ctaRank, adaptor.getPhase(),
                      sourceLoc.file, sourceLoc.line});
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void mlir::triton::populateGSanToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, const TargetInfoBase &targetInfo,
    std::shared_ptr<const GSanTargetHooks> hooks) {
  patterns.add<GSanInitOpConversion>(typeConverter, targetInfo, hooks);
  patterns.add<GSanFenceAsyncGlobalOpConversion>(typeConverter, hooks);
  patterns.add<
      GSanStreamClockOpConversion<tti::ExperimentalGSanKernelExitOp>,
      GSanStreamClockOpConversion<tti::ExperimentalGSanGridDependencyWaitOp>>(
      typeConverter, targetInfo, hooks);
  patterns.add<GSanClusterBarrierInitOpConversion>(typeConverter, targetInfo,
                                                   hooks);
  patterns.add<GSanClusterBarrierSyncOpConversion>(typeConverter, targetInfo,
                                                   hooks);
  patterns.add<GSanMBarrierTableInitOpConversion>(typeConverter, targetInfo,
                                                  hooks);
  patterns.add<GSanMBarrierInitOpConversion>(typeConverter, targetInfo, hooks);
  patterns.add<GSanMBarrierArriveOpConversion>(typeConverter, targetInfo,
                                               hooks);
  patterns.add<GSanMBarrierWaitOpConversion>(typeConverter, targetInfo, hooks);
  patterns.add<
      GSanTensorDescAccessOpConversion<tti::ExperimentalGSanTensorDescAccessOp>,
      GSanTensorDescAccessOpConversion<
          tti::ExperimentalGSanAtomicTensorDescAccessOp>>(typeConverter,
                                                          targetInfo, hooks);
  patterns.add<GSanIndexedTensorDescAccessOpConversion>(typeConverter,
                                                        targetInfo, hooks);
  patterns.add<GSanAtomicLoadOpConversion>(typeConverter, targetInfo, hooks,
                                           axisInfoAnalysis);
  patterns.add<GSanAtomicPollOpConversion>(typeConverter, targetInfo, hooks);
  patterns.add<GSanAtomicStoreOpConversion>(typeConverter, targetInfo, hooks,
                                            axisInfoAnalysis);
  patterns.add<GSanAtomicCASOpConversion>(typeConverter, targetInfo, hooks);
  patterns.add<GSanAtomicRMWOpConversion>(typeConverter, targetInfo, hooks);
  patterns.add<GSanTensorAccessOpConversion>(typeConverter, axisInfoAnalysis,
                                             targetInfo, hooks);
  patterns.add<GSanRangeOpConversion<tti::ExperimentalGSanLoadRangeOp>,
               GSanRangeOpConversion<tti::ExperimentalGSanStoreRangeOp>>(
      typeConverter);
}

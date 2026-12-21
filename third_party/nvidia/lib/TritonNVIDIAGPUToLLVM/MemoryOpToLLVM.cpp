#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonNVIDIAGPUToLLVM/AtomicPTXBuilder.h"
#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"
#include "Utility.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
namespace {

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::NVIDIA;
using namespace mlir::LLVM::NVIDIA;

bool isConstI32OneTensor(Value value) {
  DenseElementsAttr constant;
  return matchPattern(value, m_Constant(&constant)) &&
         constant.getElementType().isInteger(32) &&
         llvm::all_of(constant.getValues<APInt>(),
                      [](const APInt &value) { return value.isOne(); });
}

Value emitSharedInc(ConversionPatternRewriter &rewriter, Location loc,
                    Value ptr, bool returnOld, bool isCluster,
                    Value pred = Value()) {
  if (!pred) {
    TritonLLVMOpBuilder b(loc, rewriter);
    return LLVM::AtomicRMWOp::create(
        rewriter, loc, LLVM::AtomicBinOp::uinc_wrap, ptr, b.i32_val(-1),
        LLVM::AtomicOrdering::monotonic, isCluster ? "cluster" : "block");
  }
  PTXBuilder ptxBuilder;
  // PTX atom/red.inc resets to 0 only when the old value reaches the bound, so
  // using UINT32_MAX makes it equivalent to a wrapping increment-by-1.
  auto *boundOpr = ptxBuilder.newConstantOperand("0xffffffff");
  auto &inc = *ptxBuilder.create(returnOld ? "atom" : "red");
  if (isCluster)
    inc.o("shared::cluster").o("cluster");
  else
    inc.shared().o("cta");
  inc.o("relaxed").o("inc").o("u32");

  if (!returnOld) {
    auto *ptrOpr = ptxBuilder.newAddrOperand(ptr, "r");
    inc(ptrOpr, boundOpr).maybePredicate(pred, "b");
    return ptxBuilder.launch(rewriter, loc, void_ty(rewriter.getContext()));
  }

  auto *dstOpr = ptxBuilder.newOperand("=r", /*init=*/true);
  auto *ptrOpr = ptxBuilder.newAddrOperand(ptr, "r");
  inc(dstOpr, ptrOpr, boundOpr).maybePredicate(pred, "b");
  return ptxBuilder.launch(rewriter, loc, i32_ty);
}

FailureOr<Value> emitSharedAtomicRMW(ConversionPatternRewriter &rewriter,
                                     Location loc, Type valueElemTy, Value ptr,
                                     Value value, RMWOp rmwOp, bool returnOld,
                                     bool isCluster, Value pred,
                                     const NVIDIA::TargetInfo &targetInfo) {
  if (!pred && !usePtxForHalfAdd(rmwOp, valueElemTy, targetInfo)) {
    auto binOp = matchAtomicOp(rmwOp);
    if (!binOp)
      return failure();
    return LLVM::AtomicRMWOp::create(rewriter, loc, *binOp, ptr, value,
                                     LLVM::AtomicOrdering::monotonic,
                                     isCluster ? "cluster" : "block")
        .getResult();
  }
  auto addrSpace = isCluster ? PtxAtomicAddrSpace::SharedCluster
                             : PtxAtomicAddrSpace::Shared;
  // Exchange has no PTX reduction form.
  auto instr = returnOld || rmwOp == RMWOp::XCHG ? PtxAtomicInstr::Atom
                                                 : PtxAtomicInstr::Red;
  return emitPtxAtomicRMWImpl(rewriter, loc, valueElemTy, ptr, value, rmwOp,
                              MemSemantic::RELAXED,
                              isCluster ? "cluster" : "cta", pred, /*vec=*/1,
                              /*packed=*/1, addrSpace, instr);
}

LogicalResult lowerLdStMatrix(
    Location loc, const LinearLayout &regLayout, MemDescType memDescType,
    SmallVector<Value> &vals, // Input for stmatrix, output for ldmatrix
    SharedMemoryObject smemObj, ConversionPatternRewriter &rewriter,
    const NVIDIA::TargetInfo &targetInfo,
    const LLVMTypeConverter *typeConverter, bool uniformInit = false) {
  auto *ctx = loc.getContext();
  assert(regLayout.getFreeVariableMasks().lookup(str_attr("register")) == 0 &&
         "expected register broadcasting to be removed by the caller");
  if (isa<PaddedSharedEncodingAttr>(memDescType.getEncoding())) {
    return failure();
  }
  auto masks = getSharedSubviewMasks(memDescType);
  if (masks.block)
    return failure();
  auto memLayout = toLinearLayout(memDescType);
  auto cvt = regLayout.invertAndCompose(memLayout);
  auto kBlock = str_attr("block");
  // ldmatrix/stmatrix does not support shared::cluster
  auto maybeSublayout = cvt.quotient({kBlock});
  if (!maybeSublayout) {
    return failure();
  }
  cvt = maybeSublayout.value();
  auto smemBase = smemObj.getBase();
  auto affineOffset = smemObj.getShmemOffset(loc, rewriter, memDescType);
  auto llvmElemTy = typeConverter->convertType(memDescType.getElementType());
  // Distribute a uniform initializer in aligned groups of words. When
  // each element has a unique owning warp, the barrier analysis may insert
  // only a warp sync. In that case we cannot move writes between warps.
  auto kOffset = str_attr("offset");
  if (uniformInit && vals.size() == 1 && !cvt.isInjective() &&
      cvt.isSurjective() && cvt.getOutDimSize(kOffset) >= 4 &&
      (cvt.getInDimSize(str_attr("warp")) == 1 || !getWarpOwners(regLayout))) {
    TritonLLVMOpBuilder b(loc, rewriter);
    int words = cvt.getOutDimSize(kOffset);
    int lanes = cvt.getInDimSize(str_attr("lane"));
    int threads = lanes * cvt.getInDimSize(str_attr("warp"));
    // When possible, let a full warp write with a warp-uniform predicate.
    // Smaller initializers can use 128-bit stores from a subset of lanes.
    int width = words < lanes ? 4 : std::min(4, words / lanes);
    int vectors = words / width;
    Value tid = getThreadId(rewriter, loc);
    Value writer;
    if (vectors >= lanes) {
      // For power-of-two sizes, threads - vectors masks off the index
      // within the active group. Share this mask among initializers without
      // keeping it live across unrelated branches on the warp ID.
      PTXBuilder ptx;
      auto *dst = ptx.newOperand("=r");
      auto *id = ptx.newOperand(tid, "r");
      auto *mask = ptx.newConstantOperand(threads - vectors);
      ptx.create("and")->o("b32")(dst, id, mask);
      Value high = ptx.launch(rewriter, loc, rewriter.getI32Type(),
                              /*hasSideEffect=*/false);
      writer = b.icmp_eq(high, b.i32_val(0));
    } else {
      writer = b.icmp_ult(tid, b.i32_val(vectors));
    }
    Value idx = b.and_(tid, b.i32_val(vectors - 1));
    Value offset = b.mul(idx, b.i32_val(width));
    Value ptr = b.gep(smemBase.getType(), llvmElemTy, smemBase, offset,
                      LLVM::GEPNoWrapFlags::inbounds);
    Value splat =
        packLLVector(loc, SmallVector<Value>(width, vals[0]), rewriter);
    targetInfo.storeDShared(rewriter, loc, ptr, Value(), splat, writer,
                            /*mayBeRedundant=*/false);
    return success();
  }
  for (bool transpose : {false, true}) {
    auto result = LLVM::NVIDIA::lowerLdStMatrix(
        loc, cvt, transpose, vals, smemBase, affineOffset, masks.offset,
        llvmElemTy, rewriter, targetInfo);
    if (succeeded(result)) {
      return result;
    }
  }
  return failure();
}

struct LocalLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp> {
public:
  LocalLoadOpConversion(const LLVMTypeConverter &converter,
                        const NVIDIA::TargetInfo &targetInfo,
                        PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalLoadOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getSrc())
      return failure();
    auto *ctx = op.getContext();
    MemDescType memDescType = op.getSrc().getType();
    RankedTensorType dstTy = op.getType();
    Type llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getSrc(), llvmElemTy, rewriter);

    auto *typeConverter = getTypeConverter();
    llvm::SmallVector<Value> values;
    auto regLayout =
        toLinearLayout(dstTy).removeZeroBasesAlongDim(str_attr("register"));
    auto result =
        lowerLdStMatrix(op.getLoc(), regLayout, memDescType, values, smemObj,
                        rewriter, targetInfo, getTypeConverter());
    if (failed(result)) {
      return failure();
    }
    auto value = packUniqueTensorElements(op.getLoc(), typeConverter, values,
                                          rewriter, dstTy);
    rewriter.replaceOp(op, value);
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
};

struct LocalAllocOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalAllocOp> {
  LocalAllocOpConversion(const LLVMTypeConverter &converter,
                         const NVIDIA::TargetInfo &targetInfo,
                         ModuleAxisInfoAnalysis &axisInfoAnalysis,
                         PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalAllocOp>(converter, benefit),
        targetInfo(targetInfo), axisInfoAnalysis(axisInfoAnalysis) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalAllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getSrc())
      return failure();
    auto *ctx = op.getContext();
    MemDescType memDescType = op.getType();
    RankedTensorType regTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(regTy.getElementType());
    Value smemBase =
        LLVM::getSharedMemoryBase(op.getLoc(), rewriter, targetInfo, op);
    auto smemObj = SharedMemoryObject(
        smemBase, llvmElemTy, memDescType.getRank(), op.getLoc(), rewriter);

    auto regLayout =
        toLinearLayout(regTy).removeZeroBasesAlongDim(str_attr("register"));
    auto values =
        unpackUniqueTensorElements(op.getLoc(), adaptor.getSrc(), rewriter);
    auto *info = axisInfoAnalysis.getAxisInfo(op.getSrc());
    auto offset = op->getAttrOfType<IntegerAttr>("allocation.offset");
    bool uniformInit = op.getAlignmentOrDefault() >= 16 && offset &&
                       offset.getInt() % 16 == 0 && llvmElemTy.isIntOrFloat() &&
                       llvmElemTy.getIntOrFloatBitWidth() == 32 && info &&
                       llvm::equal(info->getConstancy(), regTy.getShape());
    auto result =
        lowerLdStMatrix(op.getLoc(), regLayout, memDescType, values, smemObj,
                        rewriter, targetInfo, getTypeConverter(), uniformInit);
    if (failed(result)) {
      return failure();
    }

    auto retVal =
        getStructFromSharedMemoryObject(op.getLoc(), smemObj, rewriter);
    rewriter.replaceOp(op, retVal);
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
  ModuleAxisInfoAnalysis &axisInfoAnalysis;
};

struct LocalStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalStoreOp> {
  LocalStoreOpConversion(const LLVMTypeConverter &converter,
                         const NVIDIA::TargetInfo &targetInfo,
                         PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalStoreOp>(converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *ctx = op.getContext();
    MemDescType memDescType = op.getDst().getType();
    RankedTensorType srcTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
    SharedMemoryObject smemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getDst(), llvmElemTy, rewriter);

    auto regLayout =
        toLinearLayout(srcTy).removeZeroBasesAlongDim(str_attr("register"));
    auto values =
        unpackUniqueTensorElements(op.getLoc(), adaptor.getSrc(), rewriter);
    auto result =
        lowerLdStMatrix(op.getLoc(), regLayout, memDescType, values, smemObj,
                        rewriter, targetInfo, getTypeConverter());
    if (failed(result)) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
};

struct AsyncSharedStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncSharedStoreOp> {
  AsyncSharedStoreOpConversion(const LLVMTypeConverter &converter,
                               const NVIDIA::TargetInfo &targetInfo,
                               PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncSharedStoreOp>(
            converter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncSharedStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!triton::nvidia_gpu::AsyncSharedStoreOp::isSupported(
            targetInfo.getComputeCapability()))
      return op.emitError("requires cluster-capable SM90+");

    auto loc = op.getLoc();
    auto *ctx = op.getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MemDescType dstTy = op.getDst().getType();
    RankedTensorType srcTy = op.getSrc().getType();
    Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getDst(), llvmElemTy, rewriter);
    auto mbarrierTy = op.getMbarrier().getType();
    auto mbarrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getMbarrier(),
        typeConverter->convertType(mbarrierTy.getElementType()), rewriter);

    auto kBlock = str_attr("block");
    auto regLayout = toLinearLayout(srcTy);
    auto freeVarMasks = regLayout.getFreeVariableMasks();
    freeVarMasks[kBlock] = 0;
    Value threadPred =
        emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
    Value mapPred = threadPred ? threadPred : b.true_val();
    regLayout = regLayout.removeZeroBasesAlongDim(str_attr("register"));
    auto sharedLayout = toLinearLayoutIgnoringPadding(dstTy);
    auto cvt = invertAndComposeLocal(sharedLayout, regLayout, {kBlock});
    auto values = unpackUniqueTensorElements(loc, adaptor.getSrc(), rewriter);
    Value currentCTAId = targetInfo.getClusterCTAId(rewriter, loc);
    Value mbarrierPtr = mbarrierMemObj.getBase();
    auto emitStore = [&](RewriterBase &, Location storeLoc,
                         ArrayRef<Value> values, Value shmemAddr, int idx,
                         VectorType vecTy, Value ctaId) -> SmallVector<Value> {
      Value targetCTAId = ctaId ? ctaId : currentCTAId;
      Value dst = targetInfo.mapDShared(rewriter, storeLoc, shmemAddr,
                                        targetCTAId, mapPred);
      Value mbarrier = targetInfo.mapDShared(rewriter, storeLoc, mbarrierPtr,
                                             targetCTAId, mapPred);
      mbarrier = LLVM::NVIDIA::getLeaderAddress(storeLoc, rewriter, mbarrier,
                                                mbarrierTy);

      Type elemTy = vecTy.getElementType();
      unsigned elemBitwidth = getIntOrFloatOrPtrBitWidth(elemTy);
      unsigned storeBitwidth = std::max(32u, elemBitwidth);
      unsigned elemsPerStore = storeBitwidth / elemBitwidth;
      unsigned storeVec = vecTy.getNumElements() / elemsPerStore;
      SmallVector<Value> storeValues;
      for (unsigned i = 0; i < storeVec; ++i) {
        auto elems = values.slice(idx + i * elemsPerStore, elemsPerStore);
        Value value = elems.front();
        if (elemsPerStore > 1)
          value = b.bitcast(packLLVector(storeLoc, elems, rewriter),
                            int_ty(storeBitwidth));
        else if (isa<LLVM::LLVMPointerType>(elemTy))
          value = b.ptrtoint(int_ty(storeBitwidth), value);
        else if (!elemTy.isInteger())
          value = b.bitcast(value, int_ty(storeBitwidth));
        storeValues.push_back(value);
      }

      unsigned totalBitwidth = storeBitwidth * storeVec;
      if (!threadPred && totalBitwidth <= 64) {
        Value storeValue = storeValues.front();
        if (storeVec > 1)
          storeValue = b.bitcast(packLLVector(storeLoc, storeValues, rewriter),
                                 int_ty(totalBitwidth));
        LLVM::createLLVMIntrinsicCallOp(rewriter, storeLoc,
                                        "llvm.nvvm.st.async", TypeRange{},
                                        {dst, storeValue, mbarrier});
        return {};
      }

      // Use vector PTX for 128-bit transfers and preserve instruction
      // predicates.
      PTXBuilder ptxBuilder;
      auto &store = ptxBuilder.create("st.async")
                        ->o("weak")
                        .o("shared::cluster")
                        .o("mbarrier::complete_tx::bytes")
                        .v(storeVec, /*predicate=*/storeVec > 1)
                        .b(storeBitwidth);
      auto *dstOperand = ptxBuilder.newAddrOperand(dst, "r");
      std::string constraint = storeBitwidth == 64 ? "l" : "r";
      PTXBuilder::Operand *valueOperand;
      if (storeVec == 1) {
        valueOperand = ptxBuilder.newOperand(storeValues.front(), constraint);
      } else {
        valueOperand = ptxBuilder.newListOperand();
        for (Value word : storeValues)
          valueOperand->listAppend(ptxBuilder.newOperand(word, constraint));
      }
      auto *barrierOperand = ptxBuilder.newAddrOperand(mbarrier, "r");
      store(dstOperand, valueOperand, barrierOperand)
          .maybePredicate(threadPred, "b");
      ptxBuilder.launch(rewriter, storeLoc, void_ty(rewriter.getContext()));
      return {};
    };
    lowerLocalLdSt(loc, ctx, cvt, values, llvmElemTy, dstTy, dstMemObj,
                   rewriter, targetInfo, emitStore);
    rewriter.eraseOp(op);
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
};

struct LocalAtomicScatterRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::LocalAtomicScatterRMWOp> {
public:
  LocalAtomicScatterRMWOpConversion(const LLVMTypeConverter &converter,
                                    const NVIDIA::TargetInfo &targetInfo,
                                    PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<triton::gpu::LocalAtomicScatterRMWOp>(converter,
                                                                     benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::gpu::LocalAtomicScatterRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lowering = prepareLocalAtomicScatterRMW(
        op, adaptor.getDst(), adaptor.getIndices(), adaptor.getValues(),
        op.getMask() ? adaptor.getMask() : Value(), rewriter, targetInfo,
        getTypeConverter());
    if (failed(lowering))
      return failure();
    LocalAtomicScatterRMWInfo &info = *lowering;

    RMWOp rmwOp = op.getAtomicRmwOp();
    bool isI32Inc = rmwOp == RMWOp::ADD &&
                    info.valuesTy.getElementType().isInteger(32) &&
                    isConstI32OneTensor(op.getValues());
    bool returnOld = !op.getResult().use_empty();

    SmallVector<Value> results;
    if (returnOld)
      results.reserve(info.addrs.size());
    for (auto [i, addrAndValue] :
         llvm::enumerate(llvm::zip(info.addrs, info.values))) {
      auto [addr, value] = addrAndValue;
      Value pred =
          maybeAnd(rewriter, loc, info.threadPred,
                   info.maskValues.empty() ? Value() : info.maskValues[i]);
      bool isCluster = bool(addr.ctaId);
      Value ptr =
          targetInfo.mapDShared(rewriter, loc, addr.ptr, addr.ctaId, pred);
      if (isI32Inc) {
        Value result =
            emitSharedInc(rewriter, loc, ptr, returnOld, isCluster, pred);
        if (returnOld)
          results.push_back(result);
        continue;
      }
      auto old =
          emitSharedAtomicRMW(rewriter, loc, info.llvmElemTy, ptr, value, rmwOp,
                              returnOld, isCluster, pred, targetInfo);
      if (failed(old))
        return failure();
      if (returnOld)
        results.push_back(*old);
    }

    if (!returnOld) {
      rewriter.eraseOp(op);
      return success();
    }

    finalizeAtomicResults(op, rewriter, results, info.threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
};
} // namespace

void mlir::triton::NVIDIA::populateMemoryOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, ModuleAxisInfoAnalysis &axisInfoAnalysis,
    PatternBenefit benefit) {
  // Backend optimized memory ops get higher benefit
  patterns.add<LocalAllocOpConversion>(
      typeConverter, targetInfo, axisInfoAnalysis, benefit.getBenefit() + 1);
  patterns.add<LocalStoreOpConversion>(typeConverter, targetInfo,
                                       benefit.getBenefit() + 1);
  patterns.add<AsyncSharedStoreOpConversion>(typeConverter, targetInfo,
                                             benefit.getBenefit() + 1);
  patterns.add<LocalAtomicScatterRMWOpConversion>(typeConverter, targetInfo,
                                                  benefit.getBenefit() + 1);
  patterns.add<LocalLoadOpConversion>(typeConverter, targetInfo,
                                      benefit.getBenefit() + 1);
  mlir::triton::populateMemoryOpToLLVMPatterns(
      typeConverter, targetInfo, patterns, axisInfoAnalysis, benefit);
}

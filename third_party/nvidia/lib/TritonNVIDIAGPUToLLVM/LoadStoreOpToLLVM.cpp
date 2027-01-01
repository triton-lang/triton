#include "Dialect/NVGPU/IR/Dialect.h"
#include "TargetInfo.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

#include "TritonNVIDIAGPUToLLVM/AtomicPTXBuilder.h"
#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"

#include "PatternTritonGPUOpToLLVM.h"
#include "Utility.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TMAUtils.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallString.h"

#include <cassert>

using namespace mlir;
using namespace mlir::triton;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

using ::mlir::LLVM::delinearize;
using ::mlir::LLVM::getSharedMemoryObjectFromStruct;
using ::mlir::LLVM::linearize;
using ::mlir::triton::gpu::getCGALayout;
using ::mlir::triton::gpu::getUniqueElemsPerThread;
using ::mlir::triton::gpu::NVMMASharedEncodingAttr;

// Toggle this to work around Cooperative Grid Launch ld.acquire optimized path
static constexpr bool disableLDAcquireLowering = false;

namespace {

struct CachePolicy {
  triton::CacheModifier modifier = triton::CacheModifier::NONE;
  triton::EvictionPolicy legacy = triton::EvictionPolicy::NORMAL;
  ttng::CachePolicyAttr detailed;
};

FailureOr<Value> createCachePolicy(CachePolicy cachePolicy,
                                   ConversionPatternRewriter &rewriter,
                                   Location loc, int computeCapability,
                                   Operation *op) {
  // Emit createpolicy.fractional.L2::policy.b64 xx 1.0
  PTXBuilder ptxBuilder;
  const bool hasLegacyL2EvictPolicy =
      cachePolicy.legacy == triton::EvictionPolicy::EVICT_FIRST ||
      cachePolicy.legacy == triton::EvictionPolicy::EVICT_LAST;
  StringRef primary;
  StringRef secondary;
  FloatAttr fraction;
  if (cachePolicy.detailed) {
    auto primaryPriority = cachePolicy.detailed.getL2Primary();
    if (primaryPriority != ttng::CacheEvictionPriority::NONE)
      primary = ttng::stringifyCacheEvictionPriority(primaryPriority);
    auto secondaryPriority = cachePolicy.detailed.getL2Secondary();
    if (secondaryPriority != ttng::CacheEvictionPriority::NONE)
      secondary = ttng::stringifyCacheEvictionPriority(secondaryPriority);
    fraction = cachePolicy.detailed.getL2Fraction();
  }
  const bool hasDetailedL2Policy = !primary.empty();
  Value policyRet;

  const bool hardwareSupport = computeCapability >= 80;
  if (hasDetailedL2Policy && !hardwareSupport) {
    op->emitOpError("fractional L2 cache policy requires compute capability "
                    "80 or newer");
    return failure();
  }

  if ((hasLegacyL2EvictPolicy || hasDetailedL2Policy) && hardwareSupport) {
    if (!hasDetailedL2Policy) {
      primary = cachePolicy.legacy == triton::EvictionPolicy::EVICT_FIRST
                    ? "evict_first"
                    : "evict_last";
    }
    auto &policy = ptxBuilder.create("createpolicy.fractional")
                       ->o("L2::evict_normal", primary == "evict_normal")
                       .o("L2::evict_unchanged", primary == "evict_unchanged")
                       .o("L2::evict_first", primary == "evict_first")
                       .o("L2::evict_last", primary == "evict_last")
                       .o("L2::evict_first", secondary == "evict_first")
                       .b(64);

    const std::string writeConstraint = "=l";
    // prepare asm operands
    auto *dstOpr = ptxBuilder.newOperand(writeConstraint, /*init=*/true);
    SmallString<16> fractionBuffer;
    if (fraction)
      fraction.getValue().toString(fractionBuffer);
    else
      fractionBuffer = "1.0";
    std::string fractionStr = fractionBuffer.str().str();
    // PTX requires a floating-point literal, even for integral fractions.
    if (fractionStr.find_first_of(".eE") == std::string::npos)
      fractionStr += ".0";
    auto *fractionOpr = ptxBuilder.newConstantOperand(fractionStr);
    policy(dstOpr, fractionOpr);

    Type policyRetTy = rewriter.getI64Type();
    policyRet = ptxBuilder.launch(rewriter, loc, policyRetTy,
                                  /*hasSideEffect=*/false);
  }

  return policyRet;
}

StringRef getL1EvictionPriority(CachePolicy cachePolicy) {
  if (cachePolicy.detailed) {
    auto l1 = cachePolicy.detailed.getL1();
    if (l1 != ttng::CacheEvictionPriority::NONE)
      return ttng::stringifyCacheEvictionPriority(l1);
    return {};
  }
  if (cachePolicy.legacy == triton::EvictionPolicy::EVICT_FIRST)
    return "evict_first";
  if (cachePolicy.legacy == triton::EvictionPolicy::EVICT_LAST)
    return "evict_last";
  return {};
}

FailureOr<CachePolicy> getCachePolicy(Operation *op, Attribute attr) {
  CachePolicy cachePolicy;
  if (!attr)
    return cachePolicy;
  if (auto policy = dyn_cast<ttng::CachePolicyAttr>(attr)) {
    cachePolicy.detailed = policy;
    cachePolicy.modifier = policy.getCacheModifier();
    return cachePolicy;
  }
  if (auto policy = dyn_cast<triton::CachePolicyAttr>(attr)) {
    cachePolicy.modifier = policy.getCacheModifier();
    cachePolicy.legacy = policy.getEvictionPolicy();
    return cachePolicy;
  }
  op->emitOpError("unsupported NVIDIA cache policy attribute ") << attr;
  return failure();
}

LogicalResult verifyDetailedCachePolicySupport(Operation *op,
                                               CachePolicy policy,
                                               int computeCapability,
                                               bool supportsPrefetch = true) {
  const bool hasDetailedL1 =
      policy.detailed &&
      policy.detailed.getL1() != ttng::CacheEvictionPriority::NONE;
  if (hasDetailedL1 && computeCapability < 70)
    return op->emitOpError(
        "L1 eviction priority requires compute capability 70 or newer");
  IntegerAttr l2PrefetchSize =
      policy.detailed ? policy.detailed.getL2PrefetchSize() : IntegerAttr();
  if (!supportsPrefetch && l2PrefetchSize)
    return op->emitOpError("L2 prefetch size is only supported on loads");
  if (l2PrefetchSize && computeCapability < 75)
    return op->emitOpError(
        "L2 prefetch size requires compute capability 75 or newer");
  return success();
}

// Contains some helper functions for both Load and Store conversions.
struct LoadStoreConversionBase {
  explicit LoadStoreConversionBase(const NVIDIA::TargetInfo &targetInfo,
                                   ModuleAxisInfoAnalysis &axisAnalysisPass)
      : targetInfo(targetInfo), axisAnalysisPass(axisAnalysisPass) {}

  unsigned getContiguity(Value ptr) const {
    return axisAnalysisPass.getContiguity(ptr);
  }

  unsigned getVectorSize(Value ptr) const {
    auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType());
    if (!tensorTy)
      return 1;
    auto contiguity = getContiguity(ptr);
    auto pointeeBitWidth = triton::getPointeeBitWidth(tensorTy);
    LDBG("getVectorSize contiguity = " << contiguity << " pointeeBitWidth = "
                                       << pointeeBitWidth);
    // Blackwell (sm_100+) with PTX 8.8+ supports 256-bit global load/store.
    unsigned maxVecBits = 128;
    if (targetInfo.getComputeCapability() >= 100 &&
        targetInfo.getPtxVersion() >= 88) {
      maxVecBits = 256;
    }
    return std::min<unsigned>(maxVecBits / pointeeBitWidth, contiguity);
  }

  unsigned getMaskAlignment(Value mask) const {
    return axisAnalysisPass.getMaskAlignment(mask);
  }

  unsigned getScalarizedContiguousRun(Value ptr) const {
    auto type = dyn_cast<RankedTensorType>(ptr.getType());
    if (!type)
      return 1;

    AxisInfo *ptrInfo = axisAnalysisPass.getAxisInfo(ptr);
    if (!ptrInfo)
      return 1;

    unsigned dim = ttg::getOrder(type)[0];
    // Scalar accesses need a consecutive element stride, not vector alignment.
    return std::min<int64_t>(ptrInfo->getContiguity(dim),
                             ttg::getContigPerThread(type)[dim]);
  }

protected:
  const NVIDIA::TargetInfo &targetInfo;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
};

// Scalar loads in a warp scope must agree even when they control a branch.
// Identify them before conversion, while the scope bodies are intact.
DenseSet<Operation *> collectWarpUniformLoads(ModuleOp mod) {
  DenseSet<Operation *> loads;
  mod.walk([&](ttg::WarpScopeOp scope) {
    scope.walk([&](tt::LoadOp load) {
      if (!isa<RankedTensorType>(load.getType()))
        loads.insert(load);
    });
  });
  return loads;
}

struct LoadOpConversion : public ConvertOpToLLVMPattern<triton::LoadOp>,
                          public LoadStoreConversionBase {
  LoadOpConversion(LLVMTypeConverter &converter,
                   const NVIDIA::TargetInfo &targetInfo, int computeCapability,
                   ModuleAxisInfoAnalysis &axisAnalysisPass,
                   DenseSet<Operation *> warpUniformLoads,
                   PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::LoadOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass),
        computeCapability(computeCapability),
        warpUniformLoads(std::move(warpUniformLoads)) {}

  LogicalResult lowerWithLLVM(triton::LoadOp op, ArrayRef<Value> ptrElems,
                              Type valueElemTy, unsigned vec,
                              ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto ctx = getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    unsigned alignment = valueElemNBits * vec / 8;
    // Unpack two-byte loads with shifts to avoid redundant byte permutes.
    bool packedBytes = valueElemNBits == 8 && vec == 2;
    Type loadTy = vec == 1 ? valueElemTy : vec_ty(valueElemTy, vec);
    if (packedBytes)
      loadTy = i16_ty;
    SmallVector<Value> loadedVals;
    for (size_t vecStart = 0; vecStart < ptrElems.size(); vecStart += vec) {
      Value globalPtr = ptrElems[vecStart];
      if (cast<LLVM::LLVMPointerType>(globalPtr.getType()).getAddressSpace() !=
          1)
        globalPtr = b.addrspacecast(ptr_ty(ctx, 1), globalPtr);
      Value loaded = b.load(loadTy, globalPtr, alignment, op.getIsVolatile());
      if (packedBytes) {
        loadedVals.push_back(b.trunc(i8_ty, loaded));
        loadedVals.push_back(b.trunc(i8_ty, b.lshr(loaded, b.i16_val(8))));
      } else {
        auto values = unpackLLVector(loc, loaded, rewriter);
        loadedVals.append(values.begin(), values.end());
      }
    }
    Value resultStruct = packUniqueTensorElements(
        loc, getTypeConverter(), loadedVals, rewriter, op.getType());
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cachePolicy = getCachePolicy(op, op.getCachePolicyAttr());
    if (failed(cachePolicy))
      return failure();
    if (failed(verifyDetailedCachePolicySupport(op, *cachePolicy,
                                                computeCapability)))
      return failure();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto typeConverter = getTypeConverter();

    // original values
    Value ptr = op.getPtr();
    Value mask = op.getMask();
    Value other = op.getOther();
    LDBG("Lower LoadOp for " << ptr);

    // adaptor values
    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // Determine the vectorization size
    Type elemTy = getElementTypeOrSelf(op.getType());
    Type valueElemTy = typeConverter->convertType(elemTy);
    unsigned vec = getVectorSize(ptr);
    unsigned numElems = getUniqueElemsPerThread(ptr.getType());
    unsigned vecOrig = vec;
    if (llMask) {
      LLVM_DEBUG(DBGS() << "vec = " << vec
                        << " mask_alignment = " << getMaskAlignment(mask));
      vec = std::min<size_t>(vec, getMaskAlignment(mask));
      LLVM_DEBUG(llvm::dbgs() << " vec = " << vec << '\n');
    }
    assert(vec <= numElems);

    if (vec == 1 && numElems > 1) {
      int maskValue = !llMask ? -1 : getMaskAlignment(mask);
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " origin vec = " << vecOrig
                       << " numElems = " << numElems << " mask is " << maskValue
                       << "\n";
    }
    // Get the LLVM values for pointers
    auto ptrElems = unpackUniqueTensorElements(loc, llPtr, rewriter);
    assert(ptrElems.size() == numElems);

    // Get the LLVM values for mask
    SmallVector<Value> maskElems;
    if (llMask) {
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(maskElems.size() == numElems);
    }

    // Get the LLVM values for `other`
    std::optional<APInt> otherConstInt;
    SmallVector<Value> otherElems;
    if (other) {
      // Use immediates for proven integer constants.
      // Tying them can add a dependency on a materialized constant register.
      // Check the original type because FP8 can lower to i8.
      if (isa<IntegerType>(elemTy))
        if (auto *otherInfo = axisAnalysisPass.getAxisInfo(other))
          otherConstInt = otherInfo->getConstantValue();
      otherElems = unpackUniqueTensorElements(loc, llOther, rewriter);
    }

    // vectorized iteration through all the pointer/mask/other elements
    const int valueElemNBits =
        std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    const int numVecs = numElems / vec;

    const size_t scalarizedContiguousRun =
        llMask && vec == 1 ? getScalarizedContiguousRun(ptr) : 1;

    LDBG("LoadOp numElems = " << numElems << " vec = " << vec
                              << " valueElemNBits = " << valueElemNBits << " "
                              << op.getType());
    SmallVector<Value> loadedVals;
    // The L2 cache policy register is loop-invariant; create it once instead of
    // re-emitting an identical createpolicy per vectorized load.
    FailureOr<Value> l2Policy =
        createCachePolicy(*cachePolicy, rewriter, loc, computeCapability, op);
    if (failed(l2Policy))
      return failure();
    Value l2PolicyReg = *l2Policy;
    StringRef l1Policy = getL1EvictionPriority(*cachePolicy);
    auto l2PrefetchSizeAttr = cachePolicy->detailed
                                  ? cachePolicy->detailed.getL2PrefetchSize()
                                  : IntegerAttr();
    int64_t l2PrefetchSize =
        l2PrefetchSizeAttr ? l2PrefetchSizeAttr.getInt() : 0;
    // Keep legacy scalar loads to avoid a ptxas 13.4.59 constant-propagation
    // miscompile in FP8 reductions.
    if (isa<RankedTensorType>(op.getType()) &&
        (cachePolicy->modifier == CacheModifier::NONE ||
         cachePolicy->modifier == CacheModifier::CA) &&
        !llMask && l1Policy.empty() && !l2PolicyReg && !l2PrefetchSize &&
        valueElemTy.getIntOrFloatBitWidth() >= 8)
      return lowerWithLLVM(op, ptrElems, valueElemTy, vec, rewriter);

    // Elect one reader per participating warp, including in clusters.
    Value reader;
    if (warpUniformLoads.contains(op))
      reader = b.icmp_eq(getLaneId(rewriter, loc), b.i32_val(0));
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      // TODO: optimization when ptr is GEP with constant offset
      const size_t runStart = vecStart - vecStart % scalarizedContiguousRun;
      const size_t in_off = (vecStart - runStart) * valueElemNBits / 8;

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      const size_t movWidth = width < 16 ? 16 : width;
      assert(movWidth <= 64 && "load words must be at most 64 bits");
      assert(wordNElems * nWords * numVecs == numElems);

      Type unpackedTy = wordNElems == 1
                            ? valueElemTy
                            : LLVM::getVectorType(valueElemTy, wordNElems);
      // Preserve floating-point types across the inline assembly boundary,
      // including packed FP16/BF16 pairs. Returning integer bits introduces
      // bitcasts that can turn floating-point zero comparisons into integer
      // masks and comparisons in InstCombine.
      // B32 also supports v2i16 and v4i8 (including lowered FP8). B16 does not
      // support v2i8, so keep using a scalar i16 for two-byte words.
      bool nativePackedInteger = width == 32 && (valueElemTy.isInteger(16) ||
                                                 valueElemTy.isInteger(8));
      Type wordTy = isa<FloatType>(valueElemTy) || nativePackedInteger
                        ? unpackedTy
                        : IntegerType::get(getContext(), width);

      Value pred = ttg::maybeAnd(rewriter, loc,
                                 mask ? maskElems[vecStart] : Value{}, reader);

      PTXBuilder ptxBuilder;

      const std::string readConstraint =
          (width == 64) ? "l" : ((width == 32) ? "r" : "c");
      const std::string writeConstraint =
          (width == 64) ? "=l" : ((width == 32) ? "=r" : "=c");

      // prepare asm operands
      auto *dstsOpr = ptxBuilder.newListOperand();
      // If there is a `other` value, use it to init.
      bool init = other == nullptr;
      for (size_t wordIdx = 0; wordIdx < nWords; ++wordIdx) {
        auto *opr = ptxBuilder.newOperand(writeConstraint,
                                          init); // =r operations
        dstsOpr->listAppend(opr);
      }

      if (other) {
        for (size_t ii = 0; ii < nWords; ++ii) {
          PTXInstr::Operand *opr{};
          if (otherConstInt) {
            // Pack the declared element bits into their physical slots.
            APInt bits = otherConstInt->zextOrTrunc(valueElemNBits);
            APInt packed = APInt::getSplat(movWidth, bits);
            opr = ptxBuilder.newConstantOperand(
                packed.zextOrTrunc(64).getSExtValue());
          } else {
            auto elems = ArrayRef<Value>(otherElems)
                             .slice(vecStart + ii * wordNElems, wordNElems);
            Value v = wordNElems == 1 ? elems.front()
                                      : packLLVector(loc, elems, rewriter);
            if (v.getType() != wordTy)
              v = b.bitcast(v, wordTy);
            auto tensorType = dyn_cast<RankedTensorType>(op.getType());
            if (tensorType &&
                ((valueElemNBits == 16 && nWords > 1) ||
                 (valueElemNBits == 8 && width == 32 && nWords == 1 &&
                  vec == 4 && tensorType.getRank() == 1 &&
                  isa<FloatType>(tensorType.getElementType())))) {
              // Match each fallback to its destination instead of moving it.
              // Match the packed FP8 fallback to its 32-bit destination.
              ptxBuilder.newOperand(v,
                                    std::to_string(dstsOpr->listGet(ii)->idx));
              continue;
            }
            opr = ptxBuilder.newOperand(v, readConstraint);
          }

          // PTX doesn't support mov.u8, so we need to use mov.u16
          PTXInstr &mov =
              ptxBuilder.create("mov")->o("u" + std::to_string(movWidth));
          mov(dstsOpr->listGet(ii), opr);
        }
      }

      auto *addrOpr =
          ptxBuilder.newAddrOperand(ptrElems[runStart], "l", in_off);

      // Define the instruction opcode
      auto &ld =
          ptxBuilder.create("ld")
              ->o("volatile", op.getIsVolatile())
              .global()
              .o("ca", cachePolicy->modifier == triton::CacheModifier::CA)
              .o("cg", cachePolicy->modifier == triton::CacheModifier::CG)
              .o("cs", cachePolicy->modifier == triton::CacheModifier::CS)
              .o("cv", cachePolicy->modifier == triton::CacheModifier::CV)
              .o("L1::evict_normal", l1Policy == "evict_normal")
              .o("L1::evict_unchanged", l1Policy == "evict_unchanged")
              .o("L1::evict_first", l1Policy == "evict_first")
              .o("L1::evict_last", l1Policy == "evict_last")
              .o("L1::no_allocate", l1Policy == "no_allocate")
              .o("L2::64B", l2PrefetchSize == 64)
              .o("L2::128B", l2PrefetchSize == 128)
              .o("L2::256B", l2PrefetchSize == 256)
              .o("L2::cache_hint", l2PolicyReg != Value())
              .v(nWords)
              .b(width);

      PTXBuilder::Operand *evictOpr = nullptr;
      if (l2PolicyReg)
        evictOpr = ptxBuilder.newOperand(l2PolicyReg, "l");

      if (!evictOpr)
        ld(dstsOpr, addrOpr).maybePredicate(pred, "b");
      else
        ld(dstsOpr, addrOpr, evictOpr).maybePredicate(pred, "b");

      // Create inline ASM signature
      SmallVector<Type> retTys(nWords, wordTy);
      Type retTy = retTys.size() > 1
                       ? LLVM::LLVMStructType::getLiteral(getContext(), retTys)
                       : retTys[0];

      Value ret = ptxBuilder.launch(rewriter, loc, retTy);

      // Extract and store return values
      for (unsigned int ii = 0; ii < nWords; ++ii) {
        Value curr;
        if (isa<LLVM::LLVMStructType>(retTy)) {
          curr = b.extract_val(wordTy, ret, ii);
        } else {
          curr = ret;
        }
        if (curr.getType() != unpackedTy)
          curr = b.bitcast(curr, unpackedTy);
        llvm::append_range(loadedVals, unpackLLVector(loc, curr, rewriter));
      }
    } // end vec

    if (reader)
      loadedVals.front() =
          targetInfo.shuffleIdx(rewriter, loc, loadedVals.front(), 0);
    Value resultStruct = packUniqueTensorElements(
        loc, typeConverter, loadedVals, rewriter, op.getType());
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }

  int computeCapability;
  DenseSet<Operation *> warpUniformLoads;
};

struct StoreOpConversion : public ConvertOpToLLVMPattern<triton::StoreOp>,
                           public LoadStoreConversionBase {
  StoreOpConversion(LLVMTypeConverter &converter,
                    const NVIDIA::TargetInfo &targetInfo, int computeCapability,
                    ModuleAxisInfoAnalysis &axisAnalysisPass,
                    PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::StoreOp>(converter, benefit),
        computeCapability(computeCapability),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult lowerWithLLVM(triton::StoreOp op, ArrayRef<Value> ptrElems,
                              ArrayRef<Value> valueElems, Type valueElemTy,
                              unsigned vec,
                              ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto ctx = getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    unsigned valueElemNBits =
        std::max(1u, valueElemTy.getIntOrFloatBitWidth() / 8) * 8;
    unsigned alignment = valueElemNBits * vec / 8;
    for (size_t vecStart = 0; vecStart < ptrElems.size(); vecStart += vec) {
      Value globalPtr = ptrElems[vecStart];
      if (cast<LLVM::LLVMPointerType>(globalPtr.getType()).getAddressSpace() !=
          1)
        globalPtr = b.addrspacecast(ptr_ty(ctx, 1), globalPtr);
      Value stored =
          vec == 1
              ? valueElems[vecStart]
              : packLLVector(loc, valueElems.slice(vecStart, vec), rewriter);
      if (valueElemNBits == 8 && vec == 2)
        stored = b.bitcast(stored, i16_ty);
      b.store(stored, globalPtr, alignment);
    }
    rewriter.eraseOp(op);
    return success();
  }

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cachePolicy = getCachePolicy(op, op.getCachePolicyAttr());
    if (failed(cachePolicy))
      return failure();
    if (failed(verifyDetailedCachePolicySupport(op, *cachePolicy,
                                                computeCapability,
                                                /*supportsPrefetch=*/false)))
      return failure();
    Value ptr = op.getPtr();
    Value value = op.getValue();

    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llValue = adaptor.getValue();

    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto valueTy = value.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));

    unsigned vec = getVectorSize(ptr);
    unsigned elemsPerThread = getUniqueElemsPerThread(ptr.getType());

    auto ptrElems = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto valueElems = unpackUniqueTensorElements(loc, llValue, rewriter);
    assert(ptrElems.size() == valueElems.size());

    // Determine the vectorization size
    unsigned vecOrig = vec;
    SmallVector<Value> maskElems;
    if (llMask) {
      Value mask = op.getMask();
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(valueElems.size() == maskElems.size());

      unsigned maskAlign = getMaskAlignment(mask);
      vec = std::min(vec, maskAlign);
    }
    assert(vec <= elemsPerThread);

    if (vec == 1 && elemsPerThread > 1) {
      int mask = !llMask ? -1 : getMaskAlignment(op.getMask());
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " origin vec = " << vecOrig
                       << " elemsPerThread = " << elemsPerThread << " mask is "
                       << mask << "\n";
    }

    const size_t dtsize =
        std::max<int>(1, valueElemTy.getIntOrFloatBitWidth() / 8);
    const size_t valueElemNBits = dtsize * 8;

    const size_t scalarizedContiguousRun =
        llMask && vec == 1 ? getScalarizedContiguousRun(ptr) : 1;

    auto freeVarMasks = getFreeVariableMasks(ptr.getType());
    if (op.getIgnoreCta())
      freeVarMasks[str_attr("block")] = 0;
    Value threadPred =
        ttg::emitMemoryThreadPredicate(op, freeVarMasks, rewriter, targetInfo);
    const int numVecs = elemsPerThread / vec;
    // The L2 cache policy register is loop-invariant; create it once instead of
    // re-emitting an identical createpolicy per vectorized store.
    FailureOr<Value> l2Policy =
        createCachePolicy(*cachePolicy, rewriter, loc, computeCapability, op);
    if (failed(l2Policy))
      return failure();
    Value l2PolicyReg = *l2Policy;
    StringRef l1Policy = getL1EvictionPriority(*cachePolicy);
    if ((cachePolicy->modifier == CacheModifier::NONE ||
         cachePolicy->modifier == CacheModifier::WB) &&
        !llMask && !threadPred && l1Policy.empty() && !l2PolicyReg &&
        valueElemTy.getIntOrFloatBitWidth() >= 8)
      return lowerWithLLVM(op, ptrElems, valueElems, valueElemTy, vec,
                           rewriter);

    for (size_t vecStart = 0; vecStart < elemsPerThread; vecStart += vec) {
      // TODO: optimization when ptr is AddPtr with constant offset
      const size_t runStart = vecStart - vecStart % scalarizedContiguousRun;
      const size_t in_off = (vecStart - runStart) * valueElemNBits / 8;

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      assert(wordNElems * nWords * numVecs == elemsPerThread);

      Value pred = threadPred;
      if (llMask)
        pred = ttg::maybeAnd(rewriter, loc, pred, maskElems[vecStart]);

      Type valArgTy = IntegerType::get(ctx, width);
      auto wordTy = vec_ty(valueElemTy, wordNElems);

      SmallVector<std::pair<Value, std::string>> asmArgs;
      for (size_t wordIdx = 0; wordIdx < nWords; ++wordIdx) {
        // llWord is a width-len composition
        Value llWord = b.undef(wordTy);
        // Insert each value element to the composition
        for (size_t elemIdx = 0; elemIdx < wordNElems; ++elemIdx) {
          const size_t elemOffset = vecStart + wordIdx * wordNElems + elemIdx;
          assert(elemOffset < valueElems.size());
          Value elem = valueElems[elemOffset];
          if (elem.getType().isInteger(1))
            elem = b.sext(i8_ty, elem);
          elem = b.bitcast(elem, valueElemTy);

          llWord = b.insert_element(wordTy, llWord, elem, b.i32_val(elemIdx));
        }
        llWord = b.bitcast(llWord, valArgTy);
        std::string constraint =
            (width == 64) ? "l" : ((width == 32) ? "r" : "c");
        asmArgs.emplace_back(llWord, constraint);
      }

      // Prepare the PTX inline asm.
      PTXBuilder ptxBuilder;
      auto *asmArgList = ptxBuilder.newListOperand(asmArgs);

      auto *asmAddr =
          ptxBuilder.newAddrOperand(ptrElems[runStart], "l", in_off);

      auto &ptxStoreInstr =
          ptxBuilder.create("st")
              ->global()
              .o("wb", cachePolicy->modifier == triton::CacheModifier::WB)
              .o("cg", cachePolicy->modifier == triton::CacheModifier::CG)
              .o("cs", cachePolicy->modifier == triton::CacheModifier::CS)
              .o("wt", cachePolicy->modifier == triton::CacheModifier::WT)
              .o("L1::evict_normal", l1Policy == "evict_normal")
              .o("L1::evict_unchanged", l1Policy == "evict_unchanged")
              .o("L1::evict_first", l1Policy == "evict_first")
              .o("L1::evict_last", l1Policy == "evict_last")
              .o("L1::no_allocate", l1Policy == "no_allocate")
              .o("L2::cache_hint", l2PolicyReg != Value())
              .v(nWords)
              .b(width);

      PTXBuilder::Operand *evictOpr = nullptr;
      if (l2PolicyReg)
        evictOpr = ptxBuilder.newOperand(l2PolicyReg, "l");

      if (!evictOpr)
        ptxStoreInstr(asmAddr, asmArgList).maybePredicate(pred, "b");
      else
        ptxStoreInstr(asmAddr, asmArgList, evictOpr).maybePredicate(pred, "b");

      auto asmReturnTy = void_ty(ctx);
      ptxBuilder.launch(rewriter, loc, asmReturnTy);
    }
    rewriter.eraseOp(op);
    return success();
  }

  int computeCapability;
};

struct AtomicCASOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicCASOp>,
      public LoadStoreConversionBase {
  AtomicCASOpConversion(LLVMTypeConverter &converter,
                        const NVIDIA::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::AtomicCASOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    Value llPtr = adaptor.getPtr();
    Value llCmp = adaptor.getCmp();
    Value llVal = adaptor.getVal();

    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto cmpElements = unpackUniqueTensorElements(loc, llCmp, rewriter);
    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);

    Type valueElemTy = valElements.front().getType();
    auto elemsPerThread = getUniqueElemsPerThread(op.getVal().getType());
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred =
        ttg::emitMemoryThreadPredicate(op, freeVarMasks, rewriter, targetInfo);

    SmallVector<Value> resultVals(elemsPerThread);

    for (size_t i = 0; i < elemsPerThread; i += 1) {
      Value casVal = valElements[i];
      Value casCmp = cmpElements[i];
      Value casPtr = ptrElements[i];
      Value old = NVIDIA::emitAtomicCAS(rewriter, loc, valueElemTy, casPtr,
                                        casCmp, casVal, op.getSem(),
                                        op.getScope(), threadPred, targetInfo);

      resultVals[i] = old;
    }

    finalizeAtomicResults(op, rewriter, resultVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct AtomicRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicRMWOp>,
      public LoadStoreConversionBase {
  AtomicRMWOpConversion(LLVMTypeConverter &converter,
                        const NVIDIA::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::AtomicRMWOp>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  bool supportsVectorized(RMWOp opType, Type elementType) const {
    // vectorized atomics are only supported on hopper,
    // and only for specific atomic ops (add, min, max).
    // Note that "packed types" like f16x2 are supported sm60+.
    if (!targetInfo.supportVectorizedAtomics()) {
      return false;
    }

    return opType == RMWOp::FADD &&
           (elementType.isF16() || elementType.isBF16() || elementType.isF32());
  }

  bool isPromotableToNVPTXLD(triton::AtomicRMWOp op) const {
    if (disableLDAcquireLowering)
      return false;

    Type valueTy =
        getTypeConverter()->convertType(getElementTypeOrSelf(op.getType()));

    if (!valueTy.isIntOrFloat())
      return false;
    if (op.getSem() != triton::MemSemantic::ACQUIRE &&
        op.getSem() != triton::MemSemantic::RELAXED)
      return false;
    if (op.getScope() != triton::MemSyncScope::CTA &&
        op.getScope() != triton::MemSyncScope::GPU &&
        op.getScope() != triton::MemSyncScope::SYSTEM)
      return false;

    if (op.getAtomicRmwOp() != RMWOp::ADD && op.getAtomicRmwOp() != RMWOp::FADD)
      return false;
    if (isa<RankedTensorType>(op.getType()))
      return false;
    if (!op.getVal().getDefiningOp())
      return false;
    if (!isa<arith::ConstantOp>(op.getVal().getDefiningOp()))
      return false;

    auto constOp = cast<arith::ConstantOp>(op.getVal().getDefiningOp());
    if (!isa<FloatAttr>(constOp.getValueAttr()) &&
        !isa<IntegerAttr>(constOp.getValueAttr()))
      return false;

    if (auto attr = dyn_cast_or_null<FloatAttr>(constOp.getValueAttr()))
      if (!attr.getValue().isZero())
        return false;

    if (auto attr = dyn_cast_or_null<IntegerAttr>(constOp.getValueAttr()))
      if (!attr.getValue().isZero())
        return false;

    return true;
  }

public:
  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto atomicRmwAttr = op.getAtomicRmwOp();
    const bool useRed = op.getResult().use_empty() &&
                        atomicRmwAttr != RMWOp::XCHG &&
                        (op.getSem() == MemSemantic::RELAXED ||
                         op.getSem() == MemSemantic::RELEASE);

    Value val = op.getVal();
    Value ptr = op.getPtr();

    Value llPtr = adaptor.getPtr();
    Value llVal = adaptor.getVal();
    Value llMask = adaptor.getMask();

    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);
    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    SmallVector<Value> maskElements;
    if (llMask)
      maskElements = unpackUniqueTensorElements(loc, llMask, rewriter);

    auto valueTy = op.getType();
    auto tensorTy = dyn_cast<RankedTensorType>(valueTy);
    Type valueElemTy =
        tensorTy ? getTypeConverter()->convertType(tensorTy.getElementType())
                 : valueTy;
    const size_t valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    auto elemsPerThread = getUniqueElemsPerThread(val.getType());
    // packed: e.g. packed=2 for f16x2
    // vec: e.g. .v2, .v4, .v8 version of atom instruction.
    unsigned vec, vecOrig;
    int numElems, packed;
    if (tensorTy) {
      // Atomics support at most 128 bits, including on Blackwell.
      vec = std::min<unsigned>(getVectorSize(ptr), 128 / valueElemNBits);
      if (llMask) {
        vec = std::min<unsigned>(vec, getMaskAlignment(op.getMask()));
      }
      assert(vec <= elemsPerThread);
      vecOrig = vec;
      packed = 1;
      auto valTy = cast<RankedTensorType>(val.getType());
      if (!supportsVectorized(atomicRmwAttr, valTy.getElementType())) {
        packed =
            std::min<unsigned>(vecOrig, valTy.getElementType().isF16() ? 2 : 1);
        vec = 1;
      }
      numElems = tensorTy.getNumElements();
    } else {
      // scalar
      vec = 1;
      vecOrig = 1;
      numElems = 1;
      packed = 1;
    }
    assert((packed == 1 || vec == 1) && "packed or vec must be 1");

    if (vec * packed == 1 && numElems > 1)
      op->emitRemark() << "Warning: vectorization fails vec = " << vec
                       << " packed = " << packed << " origin vec = " << vecOrig
                       << " numElems = " << numElems;

    auto freeVarMasks = getFreeVariableMasks(ptr.getType());
    Value threadPred =
        ttg::emitMemoryThreadPredicate(op, freeVarMasks, rewriter, targetInfo);
    Value resultPred = threadPred;

    SmallVector<Value> resultVals(elemsPerThread);

    // Lower AtomicRMWOp to a ld.acquire if possible
    std::unordered_map<triton::MemSyncScope, triton::nvgpu::MemSyncScope>
        ScopeMap = {
            {triton::MemSyncScope::CTA, triton::nvgpu::MemSyncScope::CTA},
            {triton::MemSyncScope::GPU, triton::nvgpu::MemSyncScope::GPU},
            {triton::MemSyncScope::SYSTEM,
             triton::nvgpu::MemSyncScope::SYSTEM}};
    const bool doPTXLDPromotion = !useRed && isPromotableToNVPTXLD(op) &&
                                  vec == 1 && packed == 1 &&
                                  ScopeMap.contains(op.getScope());

    for (size_t i = 0; i < elemsPerThread; i += vec * packed) {
      Value rmwPtr = ptrElements[i];
      Value pred =
          llMask ? ttg::maybeAnd(rewriter, loc, threadPred, maskElements[i])
                 : threadPred;

      if (doPTXLDPromotion) {
        Type convertedValueTy =
            getTypeConverter()->convertType(getElementTypeOrSelf(op.getType()));
        auto loadAcquireOp = triton::nvgpu::LoadAcquireOp::create(
            rewriter, op.getLoc(), convertedValueTy, rmwPtr, pred,
            op.getSem() == triton::MemSemantic::ACQUIRE
                ? triton::nvgpu::MemSemantic::ACQUIRE
                : triton::nvgpu::MemSemantic::RELAXED,
            ScopeMap[op.getScope()]);

        resultVals[i] = loadAcquireOp;
        finalizeAtomicResults(op, rewriter, resultVals, pred, targetInfo,
                              getTypeConverter());
        return success();
      }

      // LLVM's atomicrmw is unconditional. Branch so only active lanes enter
      // the CAS loop for BF16 add.
      if (pred && valueElemTy.isBF16() &&
          !targetInfo.supportNativeBF16AtomicAdd()) {
        assert(vec == 1 && packed == 1);
        // Lower atomic bin-op and sem to LLVM
        auto llvmAtomicBinOp = matchAtomicOp(atomicRmwAttr);
        auto llvmAtomicMemOrdering = getMemoryOrdering(op.getSem());

        // Generate dominating undef
        Value undefVal = b.undef(valueElemTy);

        // Create basic block and branch to handle mask
        auto *curBlock = rewriter.getInsertionBlock();
        auto *endBlock = curBlock->splitBlock(rewriter.getInsertionPoint());
        auto *atomicBlock = rewriter.createBlock(
            curBlock->getParent(), std::next(Region::iterator(curBlock)));

        // Setup the BlockArgument to return the result
        endBlock->addArgument({valueElemTy}, {loc});

        // Enter into predicate block
        rewriter.setInsertionPointToEnd(curBlock);
        LLVM::CondBrOp::create(rewriter, loc, pred, atomicBlock, endBlock,
                               undefVal);

        // Codegen the atomic-rmw instruction(s)
        rewriter.setInsertionPointToEnd(atomicBlock);
        Value atom = LLVM::AtomicRMWOp::create(
                         rewriter, loc, *llvmAtomicBinOp, rmwPtr,
                         valElements[i], *llvmAtomicMemOrdering,
                         targetInfo.getAtomicSyncScope(op.getScope()))
                         .getResult();
        LLVM::BrOp::create(rewriter, loc, atom, endBlock);
        rewriter.setInsertionPointToStart(endBlock);
        resultVals[i] = endBlock->getArgument(0);
        continue;
      }

      SmallVector<Value> rmwVals;
      rmwVals.reserve(vec > 1 ? vec : packed);
      for (unsigned ii = 0; ii < (vec > 1 ? vec : packed); ++ii)
        rmwVals.push_back(valElements[i + ii]);
      auto old = NVIDIA::emitAtomicRMW(
          rewriter, loc, valueElemTy, rmwPtr, rmwVals, atomicRmwAttr,
          op.getSem(), op.getScope(), pred, targetInfo, vec, packed, !useRed);
      if (failed(old))
        return failure();
      if (useRed)
        continue;
      if (tensorTy) {
        Value ret = *old;
        if (vec > 1) {
          for (unsigned ii = 0; ii < vec; ++ii) {
            resultVals[i + ii] = b.extract_val(valueElemTy, ret, ii);
          }
        } else if (packed > 1) {
          for (unsigned ii = 0; ii < packed; ++ii) {
            resultVals[i + ii] =
                b.extract_element(valueElemTy, ret, b.i32_val(ii));
          }
        } else {
          resultVals[i] = ret;
        }
      } else {
        resultVals[i] = *old;
        resultPred = pred;
      }
    }
    if (useRed) {
      rewriter.eraseOp(op);
      return success();
    }
    finalizeAtomicResults(op, rewriter, resultVals, resultPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct AsyncCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
      public LoadStoreConversionBase {
  AsyncCopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                     const NVIDIA::TargetInfo &targetInfo,
                                     ModuleAxisInfoAnalysis &axisAnalysisPass,
                                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncCopyGlobalToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    int computeCapability = targetInfo.getComputeCapability();
    auto cachePolicy = getCachePolicy(op, op.getCachePolicyAttr());
    if (failed(cachePolicy))
      return failure();
    if (failed(verifyDetailedCachePolicySupport(op, *cachePolicy,
                                                computeCapability)))
      return failure();
    auto ctx = getContext();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value mask = op.getMask();

    auto srcTy = op.getSrc().getType();
    auto dstTy = op.getResult().getType();
    auto resElemTy = getTypeConverter()->convertType(dstTy.getElementType());

    Value llDst = adaptor.getResult();
    Value llSrc = adaptor.getSrc();
    Value llMask = adaptor.getMask();

    // %src
    auto srcElems = unpackUniqueTensorElements(loc, llSrc, rewriter);

    // %mask
    SmallVector<Value> maskElems;
    if (llMask) {
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
      assert(srcElems.size() == maskElems.size());
    }

    // We assume other = 0, see XXX(Keren) below
    // %other
    // SmallVector<Value> otherElems;
    // if (llOther) {
    //   otherElems = unpackTensorElements(loc, llOther, rewriter);
    //   assert(srcElems.size() == otherElems.size());
    // }

    // zip(src, mask)
    SmallVector<Value> vals;
    auto ptrTy = srcElems[0].getType();
    auto structTy =
        LLVM::LLVMStructType::getLiteral(ctx, ArrayRef<Type>{ptrTy, i1_ty});
    for (int i = 0; i < srcElems.size(); i++) {
      Value packedArr = LLVM::UndefOp::create(rewriter, loc, structTy);
      packedArr = b.insert_val(packedArr, srcElems[i], 0);
      auto maskElem = llMask ? maskElems[i] : b.false_val();
      packedArr = b.insert_val(packedArr, maskElem, 1);
      vals.push_back(packedArr);
    }

    // Remove broadcasted registers
    auto srcLayout = ttg::toLinearLayout(srcTy);
    srcLayout = srcLayout.removeZeroBasesAlongDim(str_attr("register"));

    // We can load N elements at a time if:
    //  1. Every group of N source pointers are contiguous.  For example, if
    //     N=2, then the pointers should be [x, x+1, y, y+1, ...].
    //  2. The mask (if present) has "alignment" N, meaning that each group of N
    //     mask bits are the same.  For example if N=2, the mask must be
    //     [x, x, y, y, ...].
    unsigned maxVec = getContiguity(op.getSrc());
    if (mask) {
      maxVec = std::min(maxVec, getMaskAlignment(mask));
    }
    // If the op has a contiguity hint use it to increase the vector size.
    maxVec = std::max(maxVec, op.getContiguity());
    // The maximum vector size is 128 bits on NVIDIA GPUs.
    maxVec = std::min(maxVec, 128 / resElemTy.getIntOrFloatBitWidth());

    int vecBytes = maxVec * resElemTy.getIntOrFloatBitWidth() / 8;
    if (vecBytes < 4) {
      return emitError(loc, "cp.async does not support transfers smaller than "
                            "4 bytes; calculated this as ")
             << vecBytes << " bytes";
    }
    assert(vecBytes == 16 || vecBytes == 8 || vecBytes == 4);

    auto freeVarMasks = getFreeVariableMasks(srcTy);
    // NOTE(@peterbell10): We load redundant data on different CTAs, so the data
    // is available in each CTAs respective shared memory. Otherwise, we would
    // need an additional broadcast step to copy the data between CTAs.
    freeVarMasks[str_attr("block")] = 0;
    Value threadPred = ttg::emitRedundantThreadPredicate(freeVarMasks, rewriter,
                                                         loc, targetInfo);

    Value l2PolicyReg;
    // Older ptxas versions miscompile cp.async with a fractional L2 policy.
    // PTX 9.4 is a proxy for the fixed CUDA 13.4 toolchain.
    if (targetInfo.getPtxVersion() >= 94) {
      FailureOr<Value> l2Policy =
          createCachePolicy(*cachePolicy, rewriter, loc, computeCapability, op);
      if (failed(l2Policy))
        return failure();
      l2PolicyReg = *l2Policy;
    }
    auto l2PrefetchSizeAttr = cachePolicy->detailed
                                  ? cachePolicy->detailed.getL2PrefetchSize()
                                  : IntegerAttr();
    int64_t l2PrefetchSize =
        l2PrefetchSizeAttr ? l2PrefetchSizeAttr.getInt() : 0;
    // Keep the mask as PTX's ignore-source predicate. NVVM only accepts an
    // integer source byte count.
    bool useIntrinsic =
        !llMask && !l2PolicyReg && !l2PrefetchSize && !threadPred;

    auto emitCpAsync = [&b, threadPred, ptrTy, l2PolicyReg, l2PrefetchSize,
                        useIntrinsic, cacheModifier = cachePolicy->modifier,
                        hasMask =
                            bool(llMask)](RewriterBase &rewriter, Location loc,
                                          ArrayRef<Value> vals, Value shmemAddr,
                                          int startIdx, VectorType vecTy,
                                          Value ctaId) -> SmallVector<Value> {
      assert(!ctaId && "cp.async does not support cross-cta loads");
      assert(isa<VectorType>(vecTy));
      auto *ctx = rewriter.getContext();
      auto elemTy = vecTy.getElementType();
      auto nBytes = vecTy.getNumElements() * elemTy.getIntOrFloatBitWidth() / 8;
      assert(nBytes == 16 || nBytes == 8 || nBytes == 4);
      // Prefer CG for 16-byte copies unless CA was explicitly requested.
      // Smaller copies must use CA because CG only supports 16-byte transfers.
      CacheModifier srcCacheModifier =
          nBytes == 16 && cacheModifier != CacheModifier::CA
              ? CacheModifier::CG
              : CacheModifier::CA;

      auto structElem = vals[startIdx];
      auto srcElem = b.extract_val(ptrTy, structElem, 0);
      auto maskElem = b.extract_val(i1_ty, structElem, 1);

      // NVVM supports copies without instruction predicates or cache hints.
      if (useIntrinsic) {
        Value globalPtr = srcElem;
        if (cast<LLVM::LLVMPointerType>(srcElem.getType()).getAddressSpace() !=
            1)
          globalPtr = b.addrspacecast(ptr_ty(ctx, 1), srcElem);
        auto modifier = srcCacheModifier == CacheModifier::CG
                            ? NVVM::LoadCacheModifierKind::CG
                            : NVVM::LoadCacheModifierKind::CA;
        NVVM::CpAsyncOp::create(rewriter, loc, shmemAddr, globalPtr, nBytes,
                                modifier, Value());
        return {};
      }

      PTXBuilder ptxBuilder;
      auto &copyAsyncOp =
          *ptxBuilder.create<PTXCpAsyncLoadInstr>(srcCacheModifier);
      copyAsyncOp.o("L2::64B", l2PrefetchSize == 64)
          .o("L2::128B", l2PrefetchSize == 128)
          .o("L2::256B", l2PrefetchSize == 256)
          .o("L2::cache_hint", l2PolicyReg != Value());
      auto *dstOperand = ptxBuilder.newAddrOperand(shmemAddr, "r");
      auto *srcOperand = ptxBuilder.newAddrOperand(srcElem, "l");
      auto *copySize = ptxBuilder.newConstantOperand(nBytes);
      auto *srcSize = copySize;
      if (hasMask) {
        // We avoid predicating on the copy mask because it pessimizes ptxas.
        // A masked copy still writes zeros to its shared-memory destination.
        // XXX(Keren): Always assume other = 0 for now.
        // When 'other != 0' is supported, we will need to fold the
        // op.getMask() and redundantDataMask() into the same predicate, the
        // way it is done for LoadOp.
        auto ignoreSrc = b.xor_(maskElem, b.true_val());
        srcSize = ptxBuilder.newOperand(ignoreSrc, "b");
      }
      if (l2PolicyReg) {
        auto *policyOperand = ptxBuilder.newOperand(l2PolicyReg, "l");
        copyAsyncOp(dstOperand, srcOperand, copySize, srcSize, policyOperand)
            .maybePredicate(threadPred);
      } else {
        copyAsyncOp(dstOperand, srcOperand, copySize, srcSize)
            .maybePredicate(threadPred);
      }
      ptxBuilder.launch(rewriter, loc, void_ty(ctx));
      return {};
    };

    // %dst
    auto smemObj =
        getSharedMemoryObjectFromStruct(loc, llDst, resElemTy, rewriter);
    auto smemLayout = ttg::toLinearLayout(dstTy);
    auto cvt = srcLayout.invertAndCompose(smemLayout);
    if (!cvt.isTrivialOver({str_attr("block")})) {
      return emitError(loc,
                       "cp.async does not support non-trivial block dimension");
    }
    auto affineOffset = smemObj.getShmemOffset(loc, rewriter, dstTy);
    auto maskSpanAffineOffset = ttg::getSharedSubviewMasks(dstTy).offset;
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    lowerLdSt(loc, ctx, cvt, vals, resElemTy, smemObj.getBase(),
              /*paddingShifts=*/{}, affineOffset, maskSpanAffineOffset,
              /*affineBlockOffset=*/Value(), /*maskSpanAffineBlock=*/0, laneId,
              warpId, rewriter, targetInfo, maxVec, emitCpAsync);

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }
};

FailureOr<Value> createTMACachePolicy(Operation *op, Attribute attr,
                                      ConversionPatternRewriter &rewriter,
                                      int computeCapability,
                                      int minimumCapability) {
  auto cachePolicy = getCachePolicy(op, attr);
  if (failed(cachePolicy))
    return failure();
  bool hasL2Policy =
      cachePolicy->legacy != triton::EvictionPolicy::NORMAL ||
      (cachePolicy->detailed && cachePolicy->detailed.getL2Primary() !=
                                    ttng::CacheEvictionPriority::NONE);
  if (hasL2Policy && computeCapability < minimumCapability) {
    op->emitOpError("TMA L2 cache policies require compute capability ")
        << minimumCapability << " or newer";
    return failure();
  }
  return createCachePolicy(*cachePolicy, rewriter, op->getLoc(),
                           computeCapability, op);
}

struct PrefetchBulkOpConversion
    : public ConvertOpToLLVMPattern<ttng::PrefetchBulkOp> {
  const NVIDIA::TargetInfo &targetInfo;

  PrefetchBulkOpConversion(LLVMTypeConverter &converter,
                           const NVIDIA::TargetInfo &targetInfo,
                           PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(ttng::PrefetchBulkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (targetInfo.getComputeCapability() < 90)
      return op.emitError(
          "bulk prefetch requires compute capability 9.0 or newer");
    if (targetInfo.getPtxVersion() < 80)
      return op.emitError("bulk prefetch requires PTX 8.0 or newer");

    auto loc = op.getLoc();
    auto ptrs = unpackUniqueTensorElements(loc, adaptor.getPtr(), rewriter);
    auto sizes =
        unpackUniqueTensorElements(loc, adaptor.getNumBytes(), rewriter);
    auto preds = unpackUniqueTensorElements(loc, adaptor.getPred(), rewriter);
    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value issuer =
        ttg::emitMemoryThreadPredicate(op, freeVarMasks, rewriter, targetInfo);
    for (auto [ptr, size, pred] : llvm::zip_equal(ptrs, sizes, preds)) {
      PTXBuilder ptx;
      auto &prefetch = *ptx.create("cp.async.bulk.prefetch.L2.global");
      prefetch(ptx.newAddrOperand(ptr, "l"), ptx.newOperand(size, "r"))
          .predicate(ttg::maybeAnd(rewriter, loc, issuer, pred));
      ptx.launch(rewriter, loc, void_ty(op.getContext()));
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncBulkCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<ttng::AsyncBulkCopyGlobalToLocalOp> {
  const NVIDIA::TargetInfo &targetInfo;

  AsyncBulkCopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                         const NVIDIA::TargetInfo &targetInfo,
                                         PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(ttng::AsyncBulkCopyGlobalToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isSupported(targetInfo.getComputeCapability()))
      return op.emitError(
          "linear bulk copy requires compute capability 9.0 or newer");
    if (targetInfo.getPtxVersion() < 86)
      return op.emitError("linear bulk copy requires PTX 8.6 or newer");
    auto loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto dst = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getDst(),
        getTypeConverter()->convertType(op.getDst().getType().getElementType()),
        rewriter);
    auto barrier = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        getTypeConverter()->convertType(
            op.getBarrier().getType().getElementType()),
        rewriter);
    // Issue once per warp-specialized partition, matching barrier_expect.
    Value issuer = b.icmp_eq(getThreadId(rewriter, loc), b.i32_val(0));
    Value pred = b.and_(adaptor.getPred(), issuer);
    auto layout = ttng::getBulkCopyLayout(op.getDst().getType());
    Value ctaId = targetInfo.getClusterCTAId(rewriter, loc);
    Value sourceOffset = b.i32_val(0);
    unsigned tileBytes = op.getNumBytesPerCTA();
    for (unsigned bit = 1; bit <= layout.splitMask; bit <<= 1) {
      if (!(layout.splitMask & bit))
        continue;
      Value set = b.icmp_ne(b.and_(ctaId, b.i32_val(bit)), b.i32_val(0));
      sourceOffset = b.add(sourceOffset,
                           b.select(set, b.i32_val(tileBytes), b.i32_val(0)));
      tileBytes *= 2;
    }
    Value src = b.gep(adaptor.getSrc().getType(), i8_ty, adaptor.getSrc(),
                      sourceOffset);
    if (op.getMulticast()) {
      Value leader = b.icmp_eq(b.and_(ctaId, b.i32_val(layout.broadcastMask)),
                               b.i32_val(0));
      pred = b.and_(pred, leader);
    }
    Value barrierPtr = barrier.getBase();
    bool cluster = op.getMulticast();
    PTXBuilder ptx;
    auto &copy = *ptx.create(std::string("cp.async.bulk.shared::") +
                             (cluster ? "cluster" : "cta") +
                             ".global.mbarrier::complete_tx::bytes" +
                             (op.getMulticast() ? ".multicast::cluster" : ""));
    SmallVector<PTXBuilder::Operand *> args = {
        ptx.newAddrOperand(
            dst.getShmemAffineBase(loc, rewriter, op.getDst().getType()), "r"),
        ptx.newAddrOperand(src, "l"),
        ptx.newConstantOperand(op.getNumBytesPerCTA()),
        ptx.newAddrOperand(barrierPtr, "r")};
    if (op.getMulticast())
      args.push_back(
          ptx.newOperand(LLVM::NVIDIA::createMulticastMask(
                             loc, rewriter, layout.broadcastMask, ctaId),
                         "h"));
    copy(args).predicate(pred);
    ptx.launch(rewriter, loc, void_ty(op.getContext()));
    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncBulkCopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<ttng::AsyncBulkCopyLocalToGlobalOp> {
  const NVIDIA::TargetInfo &targetInfo;

  AsyncBulkCopyLocalToGlobalOpConversion(LLVMTypeConverter &converter,
                                         const NVIDIA::TargetInfo &targetInfo,
                                         PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(ttng::AsyncBulkCopyLocalToGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.isSupported(targetInfo.getComputeCapability()))
      return op.emitError(
          "linear bulk copy requires compute capability 9.0 or newer");
    if (targetInfo.getPtxVersion() < 80)
      return op.emitError("linear bulk copy requires PTX 8.0 or newer");
    auto loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto src = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(),
        getTypeConverter()->convertType(op.getSrc().getType().getElementType()),
        rewriter);
    // Issue from thread zero of the current warp-specialized partition.
    Value issuer = b.icmp_eq(getThreadId(rewriter, loc), b.i32_val(0));
    Value pred = b.and_(adaptor.getPred(), issuer);
    auto layout = ttng::getBulkCopyLayout(op.getSrc().getType());
    Value ctaId = targetInfo.getClusterCTAId(rewriter, loc);
    Value destinationOffset = b.i32_val(0);
    unsigned tileBytes = op.getNumBytesPerCTA();
    for (unsigned bit = 1; bit <= layout.splitMask; bit <<= 1) {
      if (!(layout.splitMask & bit))
        continue;
      Value set = b.icmp_ne(b.and_(ctaId, b.i32_val(bit)), b.i32_val(0));
      destinationOffset = b.add(
          destinationOffset, b.select(set, b.i32_val(tileBytes), b.i32_val(0)));
      tileBytes *= 2;
    }
    Value dst = b.gep(adaptor.getDst().getType(), i8_ty, adaptor.getDst(),
                      destinationOffset);
    Value leader =
        b.icmp_eq(b.and_(ctaId, b.i32_val(layout.broadcastMask)), b.i32_val(0));
    pred = b.and_(pred, leader);
    PTXBuilder ptx;
    auto &copy = *ptx.create("cp.async.bulk.global.shared::cta.bulk_group");
    copy(ptx.newAddrOperand(dst, "l"),
         ptx.newAddrOperand(
             src.getShmemAffineBase(loc, rewriter, op.getSrc().getType()), "r"),
         ptx.newConstantOperand(op.getNumBytesPerCTA()))
        .predicate(pred);
    // Match TMA's per-thread group numbering, including threads that did not
    // issue this copy. A disabled store must not advance any thread's queue.
    auto &commit = *ptx.create("cp.async.bulk.commit_group");
    commit().predicate(adaptor.getPred());
    ptx.launch(rewriter, loc, void_ty(op.getContext()));
    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTMACopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp> {
  AsyncTMACopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                        int computeCapability,
                                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  int computeCapability;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto l2Policy = createTMACachePolicy(op, op.getCachePolicyAttr(), rewriter,
                                         computeCapability, 90);
    if (failed(l2Policy))
      return failure();
    Value l2PolicyReg = *l2Policy;

    // Determine the TMA mode based on the descriptor type
    auto descType = op.getDesc().getType();
    bool isIm2Col = isa<ttng::TensorDescIm2ColType>(descType);
    ttg::TMAMode tmaMode =
        isIm2Col ? ttg::TMAMode::Im2Col : ttg::TMAMode::Tiled;

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    ttg::MemDescType dstTy = op.getResult().getType();
    Type llvmElemTy = typeConverter->convertType(dstTy.getElementType());
    auto barrierTy = op.getBarrier().getType();
    auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);
    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getResult(), llvmElemTy, rewriter);
    uint64_t affineBlockMask = ttg::getSharedSubviewMasks(dstTy).block;

    auto voidTy = void_ty(op->getContext());
    auto id = getThreadId(rewriter, loc);

    auto mod = op->getParentOfType<ModuleOp>();
    int numWarps = ttg::lookupNumWarps(op);
    int warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
    Value warpID = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
    Value pred = adaptor.getPred();
    // Select just one thread for the TMA copy. This also helps the compiler to
    // figure out that the op is uniform.
    pred = b.and_(pred, LLVM::NVIDIA::createElectPredicate(loc, rewriter));

    auto smemTy = op.getResult().getType();

    int rank = op.getCoord().size();

    auto ctx = op.getContext();
    auto kBlock = str_attr("block");
    auto layouts = ttng::getTMAMessageLayouts(smemTy, tmaMode);
    auto &msgToShared = layouts.messageToShared;
    auto &msgToOffset = layouts.messageToOffset;
    auto smemLayout = ttg::toLinearLayoutIgnoringPadding(smemTy);

    auto kMsg = str_attr("msg");
    const auto numCopies = msgToOffset.getInDimSize(kMsg);
    auto ctaId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
    // We multicast if the flag is on and the block layout has broadcasting
    bool multicast = op.getMulticast();
    uint32_t maskCGABroadcast =
        smemLayout.getFreeVariableMasks().lookup(kBlock);
    Value barrierPtr = barrierMemObj.getBase();
    if (multicast) {
      // If we multicast, we emit the full message from the representative CTA
      // meaning the CTA with the lowest CTA id in a multicast group.
      auto ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
      pred = b.and_(pred, b.icmp_eq(ctaIdInGroup, b.i32_val(0)));
    }

    uint32_t barrierMask =
        toLinearLayout(barrierTy).getFreeVariableMasks().lookup(kBlock);
    // Use a cross-CTA mbarrier pointer when the barrier mask is set.
    bool crossCTABarrier = barrierMask != 0;
    if (crossCTABarrier) {
      barrierPtr =
          LLVM::NVIDIA::getLeaderAddress(loc, rewriter, barrierPtr, barrierTy);
    }

    std::string ctaGroup;
    if (getModuleTwoCTAs(op)) {
      auto oneCTACGALayout = ttg::CGAEncodingAttr::get1DLayout(
          op->getContext(), ttg::lookupNumCTAs(op));
      bool oneCTABarrier =
          getCGALayout(barrierTy.getEncoding()) == oneCTACGALayout;
      ctaGroup = oneCTABarrier ? "cta_group::1." : "cta_group::2.";
    }
    if (affineBlockMask)
      ctaGroup = "cta_group::2.";

    // The bounding box inner dimension must be less than or equal to the
    // swizzle size.
    // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7
    // We clamp the block size and the codegen will emit multiple copy
    // operations.

    for (int copyIdx = 0; copyIdx < numCopies; copyIdx += numWarps) {
      int numWarpsToCopy = std::min(numCopies - copyIdx, numWarps);
      if (numWarpsToCopy == 1)
        warpID = b.i32_val(0);
      Value boxPred =
          b.and_(pred, b.icmp_ult(id, b.i32_val(numWarpsToCopy * warpSize)));
      ::mlir::triton::PTXBuilder ptxBuilderTMA;
      Value copyIdxVal = b.add(warpID, b.i32_val(copyIdx));
      auto sharedAddress = applyLinearLayout(
          loc, rewriter, msgToShared, {{kMsg, copyIdxVal}, {kBlock, ctaId}});
      auto [shMemPtr, targetCTA] = materializeLocalAddrs(
          loc, dstTy, dstMemObj, llvmElemTy,
          {{sharedAddress[0].second, sharedAddress[1].second}}, rewriter)[0];
      if (affineBlockMask) {
        shMemPtr = NVVM::MapaOp::create(rewriter, loc,
                                        ptr_ty(rewriter.getContext(), 7),
                                        shMemPtr, targetCTA);
      }
      SmallVector<PTXBuilder::Operand *> operands = {
          ptxBuilderTMA.newOperand(boxPred, "b"),
          ptxBuilderTMA.newOperand(shMemPtr, "r"),
          ptxBuilderTMA.newOperand(adaptor.getDesc(), "l")};
      std::string tmaInst =
          "@$0 cp.async.bulk.tensor." + std::to_string(rank) + "d." + ctaGroup +
          "shared::" +
          ((crossCTABarrier || multicast || affineBlockMask) ? "cluster"
                                                             : "cta") +
          ".global" + (isIm2Col ? ".im2col" : "") +
          ".mbarrier::complete_tx::bytes";
      if (op.getReportValidity() == ReportValidity::PER_16B_FP32) {
        tmaInst += ".mbarrier::report::validity::per_16bytes::80000000";
      } else if (op.getReportValidity() == ReportValidity::PER_16B_FP16) {
        tmaInst += ".mbarrier::report::validity::per_16bytes::8000";
      } else if (op.getReportValidity() == ReportValidity::PER_16B_FP8) {
        tmaInst += ".mbarrier::report::validity::per_16bytes::80";
      } else if (op.getReportValidity() == ReportValidity::PER_16B_FP4) {
        tmaInst += ".mbarrier::report::validity::per_16bytes::8";
      } else if (op.getReportValidity() == ReportValidity::PER_ELEM_1B) {
        tmaInst += ".mbarrier::report::validity::per_element::ff";
      } else if (op.getReportValidity() != ReportValidity::NONE) {
        llvm_unreachable("unsupported TMA report-validity mode");
      }
      if (multicast)
        tmaInst += ".multicast::cluster";
      if (l2PolicyReg)
        tmaInst += ".L2::cache_hint";
      tmaInst += " [$1], [$2, {";

      auto offsets = applyLinearLayout(loc, rewriter, msgToOffset,
                                       {{kMsg, copyIdxVal}, {kBlock, ctaId}});
      int operandIdx = 3;
      auto encoding = op.getDesc().getType().getSharedLayout();
      bool fp4Padded = nvidia_gpu::isFp4Padded(encoding);
      for (int i = 0; i < rank; i++) {
        Value coord = adaptor.getCoord()[rank - i - 1];
        if (fp4Padded && i == 0) {
          coord = b.mul(coord, b.i32_val(2));
        }
        if (i < offsets.size())
          coord = b.add(coord, offsets[offsets.size() - i - 1].second);

        operands.push_back(ptxBuilderTMA.newOperand(coord, "r"));
        tmaInst += "$" + std::to_string(operandIdx++);
        if (i != rank - 1)
          tmaInst += ", ";
      }
      operands.push_back(ptxBuilderTMA.newOperand(barrierPtr, "r"));
      tmaInst += "}], [$" + std::to_string(operandIdx++) + "]";
      if (isIm2Col) {
        auto im2colOffsets = adaptor.getOffsets();
        if (!im2colOffsets.empty()) {
          tmaInst += ", {";
          for (size_t i = 0; i < im2colOffsets.size(); i++) {
            // Reverse the order: im2colOffsets[size - 1 - i]
            operands.push_back(ptxBuilderTMA.newOperand(
                im2colOffsets[im2colOffsets.size() - 1 - i], "h"));
            tmaInst += "$" + std::to_string(operandIdx++);
            if (i != im2colOffsets.size() - 1)
              tmaInst += ", ";
          }
          tmaInst += "}";
        }
      }
      if (multicast) {
        auto multicastMask = LLVM::NVIDIA::createMulticastMask(
            loc, rewriter, maskCGABroadcast, targetCTA);
        operands.push_back(ptxBuilderTMA.newOperand(multicastMask, "h"));
        tmaInst += ", $" + std::to_string(operandIdx++);
      }
      if (l2PolicyReg) {
        operands.push_back(ptxBuilderTMA.newOperand(l2PolicyReg, "l"));
        tmaInst += ", $" + std::to_string(operandIdx++);
      }
      tmaInst += ";";

      auto &tma = *ptxBuilderTMA.create(tmaInst);
      tma(operands, /*onlyAttachMLIRArgs=*/true);
      ptxBuilderTMA.launch(rewriter, loc, voidTy);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

LogicalResult
convertTMAStoreLikeOp(Operation *op, const TypeConverter *typeConverter,
                      ConversionPatternRewriter &rewriter, Value tmaPtr,
                      ttg::MemDescType srcTy, Value src, ValueRange coords,
                      const std::string &tmaInst, Value l2Policy = {}) {
  auto loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type llvmElemTy = typeConverter->convertType(srcTy.getElementType());
  auto dstMemObj =
      LLVM::getSharedMemoryObjectFromStruct(loc, src, llvmElemTy, rewriter);
  Value dstBase = dstMemObj.getShmemAffineBase(loc, rewriter, srcTy);
  auto voidTy = void_ty(op->getContext());
  auto id = getThreadId(rewriter, loc);
  // Select just one thread for the TMA copy. This also helps the compiler to
  // figure out that the op is uniform.
  Value pred = LLVM::NVIDIA::createElectPredicate(loc, rewriter);

  auto mod = op->getParentOfType<ModuleOp>();
  int numWarps = ttg::lookupNumWarps(op);
  int warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
  Value warpID = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);

  auto rank = coords.size();

  auto layouts = ttng::getTMAMessageLayouts(srcTy, ttg::TMAMode::Tiled);
  auto smemLayout = ttg::toLinearLayout(srcTy);
  const auto &msgToShared = layouts.messageToShared;
  auto &msgToOffset = layouts.messageToOffset;

  auto ctx = op->getContext();
  auto kMsg = str_attr("msg");
  auto kBlock = str_attr("block");
  auto numCopies = msgToOffset.getInDimSize(kMsg);
  auto zero = b.i32_val(0);
  auto ctaId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
  uint32_t maskCGABroadcast = smemLayout.getFreeVariableMasks().lookup(kBlock);
  if (maskCGABroadcast != 0) {
    // Stores and reductions operate from CTA-local shared memory, so if the
    // source tile is broadcast across CTAs only the lead CTA should issue the
    // TMA message.
    Value ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
    pred = b.and_(pred, b.icmp_eq(ctaIdInGroup, zero));
  }

  for (int copyIdx = 0; copyIdx < numCopies; copyIdx += numWarps) {
    int numWarpsToCopy = std::min(numCopies - copyIdx, numWarps);
    if (numWarpsToCopy == 1)
      warpID = b.i32_val(0);
    Value boxPred =
        b.and_(pred, b.icmp_ult(id, b.i32_val(numWarpsToCopy * warpSize)));
    ::mlir::triton::PTXBuilder ptxBuilderTMA;
    Type elemPtrTy = ptr_ty(rewriter.getContext(), 3);
    Value copyIdxVal = b.add(warpID, b.i32_val(copyIdx));
    Value shMemOffset =
        applyLinearLayout(loc, rewriter, msgToShared,
                          {{kMsg, copyIdxVal}, {kBlock, ctaId}})[0]
            .second;
    Value shMemPtr = b.gep(elemPtrTy, llvmElemTy, dstBase, shMemOffset);
    SmallVector<PTXBuilder::Operand *> operands = {
        ptxBuilderTMA.newOperand(boxPred, "b"),
        ptxBuilderTMA.newOperand(tmaPtr, "l")};

    auto offsets = applyLinearLayout(loc, rewriter, msgToOffset,
                                     {{kMsg, copyIdxVal}, {kBlock, ctaId}});
    for (int i = 0; i < rank; i++) {
      Value coord = coords[rank - i - 1];
      if (i < offsets.size())
        coord = b.add(coord, offsets[offsets.size() - i - 1].second);
      operands.push_back(ptxBuilderTMA.newOperand(coord, "r"));
    }
    operands.push_back(ptxBuilderTMA.newOperand(shMemPtr, "r"));
    if (l2Policy)
      operands.push_back(ptxBuilderTMA.newOperand(l2Policy, "l"));
    auto &tma = *ptxBuilderTMA.create(tmaInst);
    tma(operands, /*onlyAttachMLIRArgs=*/true);
    ptxBuilderTMA.launch(rewriter, loc, voidTy);
  }

  // TODO: Separate the syncronizations operations into separate TTGIR ops to
  // be able to schedule them at the high level.
  NVVM::CpAsyncBulkCommitGroupOp::create(rewriter, loc);

  // The token has no runtime value; the resolve pass has already turned
  // token waits into pending counts.
  rewriter.replaceOp(op, b.i32_val(0));
  return success();
};

struct AsyncTMACopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp> {
  AsyncTMACopyLocalToGlobalOpConversion(LLVMTypeConverter &converter,
                                        int computeCapability,
                                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  int computeCapability;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMACopyLocalToGlobalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto descTy = op.getDesc().getType();
    auto layout = cast<ttg::NVMMASharedEncodingAttr>(descTy.getSharedLayout());
    if (computeCapability != 103 && layout.isPaddedFp6() &&
        ttng::getTMABlockShape(descTy, /*packedSize=*/false,
                               ttg::TMAMode::Tiled)
                .back() == 64)
      return op.emitOpError("64-value FP6 TMA stores require SM103");
    auto l2Policy = createTMACachePolicy(op, op.getCachePolicyAttr(), rewriter,
                                         computeCapability, 90);
    if (failed(l2Policy))
      return failure();
    std::ostringstream tmaInst;
    auto rank = op.getCoord().size();
    tmaInst << "@$0 cp.async.bulk.tensor." << rank;
    tmaInst << "d.global.shared::cta.bulk_group";
    if (*l2Policy)
      tmaInst << ".L2::cache_hint";
    tmaInst << " [$1, {";
    int operandIdx = 2;
    for (int i = 0; i < rank; i++) {
      tmaInst << "$" << operandIdx++;
      if (i != rank - 1)
        tmaInst << ", ";
    }
    tmaInst << "}], [$" << (operandIdx++) << "]";
    if (*l2Policy)
      tmaInst << ", $" << operandIdx++;
    tmaInst << ";";
    return convertTMAStoreLikeOp(op, typeConverter, rewriter, adaptor.getDesc(),
                                 op.getSrc().getType(), adaptor.getSrc(),
                                 adaptor.getCoord(), tmaInst.str(), *l2Policy);
  }
};

struct AsyncTMAReduceOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncTMAReduceOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMAReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::ostringstream tmaInst;
    auto rank = op.getCoord().size();
    auto kind = stringifyDescriptorReduceKind(op.getKind());
    tmaInst << "@$0 cp.reduce.async.bulk.tensor." << rank;
    tmaInst << "d.global.shared::cta." << kind.str() << ".bulk_group [$1, {";
    int operandIdx = 2;
    for (int i = 0; i < rank; i++) {
      tmaInst << "$" << operandIdx++;
      if (i != rank - 1)
        tmaInst << ", ";
    }
    tmaInst << "}], [$" << (operandIdx++) << "];";
    return convertTMAStoreLikeOp(op, typeConverter, rewriter, adaptor.getDesc(),
                                 op.getSrc().getType(), adaptor.getSrc(),
                                 adaptor.getCoord(), tmaInst.str());
  }
};

// Iterates groups of four consecutive x-offset entries and their column
// messages. Calls callback(pred, shMemPtr, targetCTA, yOffset, xOffsets) for
// each message.
static void iterateGatherScatterIndices(
    Operation *op, ConversionPatternRewriter &rewriter,
    const TypeConverter &typeConverter,
    mlir::TypedValue<RankedTensorType> xCoords,
    mlir::TypedValue<ttg::MemDescType> smem, Value smemObjValue,
    Value xOffsetsValue, Value yOffsetValue, Value pred,
    function_ref<void(Value, Value, Value, Value, ArrayRef<Value>)> callback) {
  MLIRContext *ctx = op->getContext();
  Location loc = op->getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  StringAttr kDim1 = str_attr("dim1");
  StringAttr kMsg = str_attr("msg");
  StringAttr kRegister = str_attr("register");
  StringAttr kLane = str_attr("lane");
  StringAttr kWarp = str_attr("warp");
  StringAttr kBlock = str_attr("block");

  auto layouts =
      ttng::getTMAGatherScatterLayouts(xCoords.getType(), smem.getType());
  auto &msgToOffset = layouts.messageToPackedOffset;
  auto &msgToShared = layouts.messageToShared;
  unsigned numMessagesPerRow = layouts.numMessagesPerRow;
  unsigned msgSize = layouts.messageSize;
  unsigned warpMask = layouts.warpBroadcastMask;

  auto smemType = smem.getType();
  Type llvmElemTy = typeConverter.convertType(smemType.getElementType());
  auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, smemObjValue,
                                                       llvmElemTy, rewriter);
  bool crossCTA = ttg::getSharedSubviewMasks(smemType).block;

  Value warpId = mlir::triton::gpu::WarpIdOp::create(rewriter, loc);
  Value blockId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
  auto ctaOffsets = applyLinearLayout(
      loc, rewriter, msgToOffset, {{kMsg, b.i32_val(0)}, {kBlock, blockId}});
  assert(ctaOffsets.size() == 2 && ctaOffsets.back().first == kDim1);
  yOffsetValue = b.add(yOffsetValue, ctaOffsets.back().second);

  // Mask out warps with redundant x offsets.
  pred = b.and_(pred,
                b.icmp_eq(b.i32_val(0), b.and_(warpId, b.i32_val(warpMask))));
  // Select one thread in each warp to issue the gather4 messages.
  pred = b.and_(pred, LLVM::NVIDIA::createElectPredicate(loc, rewriter));

  SmallVector<Value> xOffsets =
      unpackUniqueTensorElements(loc, xOffsetsValue, rewriter);
  // Lane ID doesn't matter.
  Value laneId = b.i32_val(0);
  for (auto regId : seq<unsigned>(0, xOffsets.size(), 4)) {
    Value regIdVal = b.i32_val(regId);

    for (auto msgId : llvm::seq(numMessagesPerRow)) {
      Value msgIdVal = b.i32_val(msgId);

      auto result = applyLinearLayout(loc, rewriter, msgToShared,
                                      {{kRegister, regIdVal},
                                       {kLane, laneId},
                                       {kWarp, warpId},
                                       {kBlock, blockId},
                                       {kMsg, msgIdVal}});
      assert(result.size() == 2 && result.front().first == "offset" &&
             result.back().first == "block");
      auto [shMemPtr, targetCTA] = materializeLocalAddrs(
          loc, smemType, smemObj, llvmElemTy,
          {{result.front().second, result.back().second}}, rewriter)[0];
      if (crossCTA) {
        shMemPtr = NVVM::MapaOp::create(rewriter, loc, ptr_ty(ctx, 7), shMemPtr,
                                        targetCTA);
      }
      Value yOffset = b.add(yOffsetValue, b.i32_val(msgId * msgSize));

      callback(pred, shMemPtr, targetCTA, yOffset,
               ArrayRef(xOffsets).slice(regId, 4));
    };
  }
}

struct AsyncTMAGatherOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncTMAGatherOp> {
  AsyncTMAGatherOpConversion(LLVMTypeConverter &converter,
                             int computeCapability, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  int computeCapability;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMAGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

LogicalResult AsyncTMAGatherOpConversion::matchAndRewrite(
    triton::nvidia_gpu::AsyncTMAGatherOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto l2Policy = createTMACachePolicy(op, op.getCachePolicyAttr(), rewriter,
                                       computeCapability, 100);
  if (failed(l2Policy))
    return failure();
  Location loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  LLVM::LLVMVoidType voidTy = void_ty(op->getContext());
  auto barrierTy = op.getBarrier().getType();
  auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
      loc, adaptor.getBarrier(),
      typeConverter->convertType(barrierTy.getElementType()), rewriter);

  auto kBlock = StringAttr::get(op.getContext(), "block");
  bool multicast = op.getMulticast();
  Value pred = adaptor.getPred();
  uint32_t maskCGABroadcast = 0;
  if (multicast) {
    maskCGABroadcast = ttg::toLinearLayout(op.getResult().getType())
                           .getFreeVariableMasks()
                           .lookup(kBlock);
    Value ctaId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
    Value ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
    pred = b.and_(pred, b.icmp_eq(ctaIdInGroup, b.i32_val(0)));
  }

  Value barrierPtr = barrierMemObj.getBase();
  bool crossCTABarrier =
      toLinearLayout(barrierTy).getFreeVariableMasks().lookup(kBlock) != 0;
  if (crossCTABarrier) {
    barrierPtr =
        LLVM::NVIDIA::getLeaderAddress(loc, rewriter, barrierPtr, barrierTy);
  }
  bool crossCTA = ttg::getSharedSubviewMasks(op.getResult().getType()).block;

  std::string ctaGroup;
  if (getModuleTwoCTAs(op)) {
    auto oneCTACGALayout = ttg::CGAEncodingAttr::get1DLayout(
        op->getContext(), ttg::lookupNumCTAs(op));
    bool oneCTABarrier =
        getCGALayout(barrierTy.getEncoding()) == oneCTACGALayout;
    ctaGroup = oneCTABarrier ? ".cta_group::1" : ".cta_group::2";
  }
  if (crossCTA)
    ctaGroup = ".cta_group::2";

  // Callback to generate the gather4 instruction.
  auto callback = [&](Value pred, Value shMemPtr, Value targetCTA,
                      Value yOffset, ArrayRef<Value> xOffsets) {
    std::string tmaInst = "@$0 cp.async.bulk.tensor.2d.tile::gather4";
    tmaInst += ctaGroup;
    tmaInst += ".shared::";
    tmaInst += (crossCTABarrier || multicast || crossCTA) ? "cluster" : "cta";
    tmaInst += ".global.mbarrier::complete_tx::bytes";
    if (multicast)
      tmaInst += ".multicast::cluster";
    if (*l2Policy)
      tmaInst += ".L2::cache_hint";
    tmaInst += " [$1], [$2, {$3, $4, $5, $6, $7}], [$8]";
    if (multicast)
      tmaInst += ", $9";
    if (*l2Policy)
      tmaInst += multicast ? ", $10" : ", $9";
    tmaInst += ";";

    PTXBuilder ptxBuilder;
    SmallVector<PTXBuilder::Operand *, 9> operands{
        // clang-format off
        ptxBuilder.newOperand(pred, "b"),
        ptxBuilder.newOperand(shMemPtr, "r"),
        ptxBuilder.newOperand(adaptor.getDesc(), "l"),
        ptxBuilder.newOperand(yOffset, "r")
        // clang-format on
    };
    for (Value xOffset : xOffsets)
      operands.push_back(ptxBuilder.newOperand(xOffset, "r"));
    operands.push_back(ptxBuilder.newOperand(barrierPtr, "r"));
    if (multicast) {
      auto multicastMask = LLVM::NVIDIA::createMulticastMask(
          loc, rewriter, maskCGABroadcast, targetCTA);
      operands.push_back(ptxBuilder.newOperand(multicastMask, "h"));
    }
    if (*l2Policy)
      operands.push_back(ptxBuilder.newOperand(*l2Policy, "l"));

    auto &tma = *ptxBuilder.create(tmaInst);
    tma(operands, /*attachOnlyMLIRArgs=*/true);
    ptxBuilder.launch(rewriter, loc, voidTy);
  };

  iterateGatherScatterIndices(op, rewriter, *getTypeConverter(),
                              op.getXOffsets(), op.getResult(),
                              adaptor.getResult(), adaptor.getXOffsets(),
                              adaptor.getYOffset(), pred, callback);

  rewriter.eraseOp(op);
  return success();
}

struct AsyncTMAScatterOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::AsyncTMAScatterOp> {
  AsyncTMAScatterOpConversion(LLVMTypeConverter &converter,
                              int computeCapability, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        computeCapability(computeCapability) {}

  int computeCapability;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::AsyncTMAScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

LogicalResult AsyncTMAScatterOpConversion::matchAndRewrite(
    triton::nvidia_gpu::AsyncTMAScatterOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto l2Policy = createTMACachePolicy(op, op.getCachePolicyAttr(), rewriter,
                                       computeCapability, 100);
  if (failed(l2Policy))
    return failure();
  Location loc = op.getLoc();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  LLVM::LLVMVoidType voidTy = void_ty(op->getContext());
  auto kBlock = StringAttr::get(op.getContext(), "block");
  Value pred = b.true_val();
  uint32_t maskCGABroadcast = ttg::toLinearLayout(op.getSrc().getType())
                                  .getFreeVariableMasks()
                                  .lookup(kBlock);
  if (maskCGABroadcast != 0) {
    // `scatter4` only reads from the current CTA's shared memory, so if the
    // source is broadcast across CTAs only the lead CTA should issue it.
    Value ctaId = nvgpu::ClusterCTAIdOp::create(rewriter, loc);
    Value ctaIdInGroup = b.and_(ctaId, b.i32_val(maskCGABroadcast));
    pred = b.icmp_eq(ctaIdInGroup, b.i32_val(0));
  }

  // Callback to generate the scatter4 instruction.
  auto callback = [&](Value pred, Value shMemPtr, Value, Value yOffset,
                      ArrayRef<Value> xOffsets) {
    std::string tmaInst = "@$0 cp.async.bulk.tensor.2d.tile::scatter4.global"
                          ".shared::cta.bulk_group";
    if (*l2Policy)
      tmaInst += ".L2::cache_hint";
    tmaInst += " [$1, {$2, $3, $4, $5, $6}], [$7]";
    if (*l2Policy)
      tmaInst += ", $8";
    tmaInst += ";";

    PTXBuilder ptxBuilder;
    SmallVector<PTXBuilder::Operand *, 8> operands{
        // clang-format off
        ptxBuilder.newOperand(pred, "b"),
        ptxBuilder.newOperand(adaptor.getDesc(), "l"),
        ptxBuilder.newOperand(yOffset, "r")
        // clang-format on
    };
    for (Value xOffset : xOffsets)
      operands.push_back(ptxBuilder.newOperand(xOffset, "r"));
    operands.push_back(ptxBuilder.newOperand(shMemPtr, "r"));
    if (*l2Policy)
      operands.push_back(ptxBuilder.newOperand(*l2Policy, "l"));

    auto &tma = *ptxBuilder.create(tmaInst);
    tma(operands, /*attachOnlyMLIRArgs=*/true);
    ptxBuilder.launch(rewriter, loc, voidTy);
  };

  iterateGatherScatterIndices(op, rewriter, *getTypeConverter(),
                              op.getXOffsets(), op.getSrc(), adaptor.getSrc(),
                              adaptor.getXOffsets(), adaptor.getYOffset(), pred,
                              callback);

  // TODO: Separate the syncronizations operations into separate TTGIR ops to
  // be able to schedule them at the high level.
  NVVM::CpAsyncBulkCommitGroupOp::create(rewriter, loc);

  rewriter.replaceOp(op, b.i32_val(0));
  return success();
}

struct AsyncCopyMbarrierArriveOpConversion
    : public ConvertOpToLLVMPattern<ttng::AsyncCopyMbarrierArriveOp> {
  using ConvertOpToLLVMPattern<
      ttng::AsyncCopyMbarrierArriveOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(ttng::AsyncCopyMbarrierArriveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto noinc = op.getNoIncrement();
    auto barrierMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        typeConverter->convertType(op.getBarrier().getType().getElementType()),
        rewriter);
    NVVM::CpAsyncMBarrierArriveOp::create(rewriter, loc,
                                          barrierMemObj.getBase(), noinc);
    op->erase();
    return success();
  }
};

struct AsyncWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncWaitOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::AsyncWaitOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto num = op->getAttrOfType<IntegerAttr>("num");
    NVVM::CpAsyncWaitGroupOp::create(rewriter, loc, num);

    // Drop the result token.
    TritonLLVMOpBuilder b(loc, rewriter);
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }
};

struct AsyncCommitGroupOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncCommitGroupOp> {
  using ConvertOpToLLVMPattern<
      triton::gpu::AsyncCommitGroupOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncCommitGroupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    NVVM::CpAsyncCommitGroupOp::create(rewriter, loc);

    // Drop the result token.
    TritonLLVMOpBuilder b(loc, rewriter);
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }
};

struct TMAStoreWaitOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::TMAStoreWaitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::TMAStoreWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getPendingsAttr())
      return op.emitOpError("TMA store tokens must be resolved to a pending "
                            "count before LLVM lowering");
    rewriter.replaceOpWithNewOp<NVVM::CpAsyncBulkWaitGroupOp>(
        op, op.getPendingsAttr(), op.getReadOnlyAttr());
    return success();
  }
};

} // namespace

void mlir::triton::NVIDIA::populateLoadStoreOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    int computeCapability, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, PatternBenefit benefit) {
  patterns.add<AsyncCopyGlobalToLocalOpConversion, AtomicCASOpConversion,
               AtomicRMWOpConversion>(typeConverter, targetInfo,
                                      axisInfoAnalysis, benefit);
  patterns.add<PrefetchBulkOpConversion, AsyncBulkCopyGlobalToLocalOpConversion,
               AsyncBulkCopyLocalToGlobalOpConversion>(typeConverter,
                                                       targetInfo, benefit);
  patterns.add<LoadOpConversion>(
      typeConverter, targetInfo, computeCapability, axisInfoAnalysis,
      collectWarpUniformLoads(axisInfoAnalysis.getModuleOp()), benefit);
  patterns.add<StoreOpConversion>(typeConverter, targetInfo, computeCapability,
                                  axisInfoAnalysis, benefit);
  patterns.add<AsyncCommitGroupOpConversion, AsyncWaitOpConversion,
               AsyncCopyMbarrierArriveOpConversion>(typeConverter, benefit);
  patterns.add<AsyncTMACopyGlobalToLocalOpConversion,
               AsyncTMACopyLocalToGlobalOpConversion,
               AsyncTMAGatherOpConversion, AsyncTMAScatterOpConversion>(
      typeConverter, computeCapability, benefit);
  patterns.add<AsyncTMAReduceOpConversion, TMAStoreWaitOpConversion>(
      typeConverter, benefit);
}

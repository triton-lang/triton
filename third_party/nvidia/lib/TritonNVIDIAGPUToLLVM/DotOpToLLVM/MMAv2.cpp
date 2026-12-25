#include "MMAv2.h"
#include "Utility.h"

#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/MLIRTypes.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Intrinsics.h"

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::NVIDIA::mmaV2;

using ::mlir::triton::gpu::DotOperandEncodingAttr;
using ::mlir::triton::gpu::getOrderForDotOperand;
using ::mlir::triton::gpu::NvidiaMmaEncodingAttr;

namespace {

SmallVector<Value> loadC(Value tensor, Value llTensor, Location loc,
                         ConversionPatternRewriter &rewriter) {
  auto tensorTy = cast<RankedTensorType>(tensor.getType());
  assert(isa<NvidiaMmaEncodingAttr>(tensorTy.getEncoding()) &&
         "Currently, we only support $c with a mma layout.");
  auto elems = unpackTensorElements(loc, llTensor, rewriter, tensorTy);
  assert(elems.size() == triton::gpu::getTotalElemsPerThread(tensorTy));

  if (!tensorTy.getElementType().isF16())
    return elems;

  SmallVector<Value> packed;
  for (size_t i = 0; i < elems.size(); i += 2)
    packed.push_back(packLLVector(loc, ArrayRef(elems).slice(i, 2), rewriter));
  return packed;
}

} // namespace

ValueTableV2 mlir::triton::NVIDIA::mmaV2::getMmaOperandTable(
    const LLVMTypeConverter *typeConverter, Location loc,
    ConversionPatternRewriter &rewriter, ArrayRef<Value> uniqueElems, int batch,
    int repOuter, int repK, RankedTensorType type,
    const NumRegisters &numRegisters, bool padFP4) {
  auto ctx = rewriter.getContext();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto eltTy = typeConverter->convertType(type.getElementType());
  auto bitwidth = eltTy.getIntOrFloatBitWidth();
  int numElemsPerVec = padFP4 ? 2 : std::max(32 / bitwidth, 1u);

  auto dot = cast<DotOperandEncodingAttr>(type.getEncoding());
  int kWidth = dot.getKWidth();
  assert((!padFP4 || (bitwidth == 8 && kWidth == 2)) &&
         "mixed MMA packs two FP4 bytes per register");
  int outerRegs = dot.getOpIdx() == 0 ? numRegisters.m : numRegisters.n;

  auto reg = str_attr("register");
  auto srcLayout = triton::gpu::toLinearLayout(type);

  // Size the source groups using only unique registers.
  auto elemsPerThread = triton::gpu::LinearEncodingTrait::basesPerDim(
      srcLayout, reg, /*skipBroadcast=*/true);
  auto order =
      getOrderForDotOperand(dot.getOpIdx(), type.getRank(), /*kContig=*/true);
  int outerSize = std::min<int>(outerRegs, elemsPerThread[order[1]]);
  int kTileSize =
      std::min<int>(numRegisters.k, elemsPerThread[order[0]] / kWidth);

  int size = uniqueElems.size();
  // Reorder scalar entries in elems into MMA operand registers:
  //   element: scalar within a packed operand (32 bits, or 64 bits for fp64).
  //   k: packed operand position within a contiguous kWidth group.
  //   outer: operand along M for A, or N for B, within one MMA.
  //   kTiles: K operand from another kWidth group, for the same MMA.
  //   tile: group of MMAs, repeated along K, then M/N, then batch.
  //
  // Example: A, fp16, kWidth=4, shape=[16,64], one warp. Entries index the
  // unique elems for one lane. Each pair is (element=0, element=1), packed
  // into one 32-bit operand:
  //
  //                         kTiles=0                 kTiles=1
  //                      k=0       k=1            k=0       k=1
  //   tile=0  outer=0    (0,1)     (2,3)           (8,9)    (10,11)
  //           outer=1    (4,5)     (6,7)          (12,13)   (14,15)
  //   tile=1  outer=0   (16,17)   (18,19)         (24,25)   (26,27)
  //           outer=1   (20,21)   (22,23)         (28,29)   (30,31)
  //
  // Read one k column from both outer rows and both kTiles groups per MMA:
  //   tile=0, k=0 -> [(0,1), (4,5),  (8,9),  (12,13)]
  //   tile=0, k=1 -> [(2,3), (6,7), (10,11), (14,15)]
  //   tile=1 uses the same pattern, adding 16 to each scalar index.
  auto mapping =
      LinearLayout::identity1D(size, reg, reg)
          .reshapeIns(
              {{str_attr("element"), numElemsPerVec},
               {str_attr("k"), kWidth / numElemsPerVec},
               {str_attr("outer"), outerSize},
               {str_attr("kTiles"), kTileSize},
               {str_attr("tile"), size / (kWidth * outerSize * kTileSize)}})
          .transposeIns({str_attr("element"), str_attr("outer"),
                         str_attr("kTiles"), str_attr("k"), str_attr("tile")})
          .reshapeIns({{reg, size}});

  SmallVector<Value> packed;
  for (int i = 0; i < size; i += numElemsPerVec) {
    SmallVector<Value> group;
    for (int j = 0; j < numElemsPerVec; ++j)
      group.push_back(uniqueElems[mapping.apply({{reg, i + j}})[0].second]);
    if (padFP4) {
      // mxf8f6f4 expects E2M1 in bits [5:2] of each byte. Place the
      // two packed bytes in separate halfwords and spread both pairs.
      Value bytes = b.bitcast(packLLVector(loc, group, rewriter), i16_ty);
      Value x = LLVM::NVIDIA::permute(loc, rewriter, b.zext(i32_ty, bytes),
                                      b.i32_val(0), b.i32_val(0x4140));
      Value lo = b.shl(x, b.i32_val(2));
      Value hi = b.shl(x, b.i32_val(6));
      packed.push_back(b.and_(b.or_(lo, hi), b.i32_val(0x3c3c3c3c)));
      continue;
    }
    Value vec = packLLVector(loc, group, rewriter);
    packed.push_back(bitwidth == 64 ? vec : b.bitcast(vec, i32_ty));
  }

  assert(packed.size() == batch * repOuter * repK * numRegisters.k * outerSize);
  ValueTableV2 vals;
  int offset = 0;
  for (int batchIdx = 0; batchIdx < batch; ++batchIdx)
    for (int outer = 0; outer < repOuter; ++outer)
      for (int k = 0; k < repK; ++k)
        for (int vk = 0; vk < numRegisters.k; ++vk) {
          // For M=8, m16n8 needs two A row registers but only one is unique.
          // The modulo supplies that register to both slots in this K group.
          for (int vo = 0; vo < outerRegs; ++vo)
            vals[{batchIdx, outer * outerRegs + vo, k * numRegisters.k + vk}] =
                packed[offset + vo % outerSize];
          offset += outerSize;
        }
  return vals;
}

namespace {

enum class TensorCoreType : uint8_t {
  // floating-point tensor core instr
  FP32_FP16_FP16_FP32 = 0, // default
  FP32_BF16_BF16_FP32,
  FP32_TF32_TF32_FP32,
  FP16_FP16_FP16_FP16,
  // fp32 accumulator, fp8 operand
  FP32_FP8E5M2_FP8E5M2_FP32,
  FP32_FP8E5M2_FP8E4M3FN_FP32,
  FP32_FP8E4M3FN_FP8E5M2_FP32,
  FP32_FP8E4M3FN_FP8E4M3FN_FP32,
  // fp16 accumulator, fp8 operand
  FP16_FP8E5M2_FP8E5M2_FP16,
  FP16_FP8E5M2_FP8E4M3FN_FP16,
  FP16_FP8E4M3FN_FP8E5M2_FP16,
  FP16_FP8E4M3FN_FP8E4M3FN_FP16,
  // integer tensor core instr
  INT32_INT8_INT8_INT32,
  // double precision tensor core instr
  FP64_FP64_FP64_FP64,
  // scaled mxfp8 x mxfp8 matmul
  FP32_FP8E5M2_FP8E5M2_FP32_SCALE_VEC_1X,
  FP32_FP8E5M2_FP8E4M3FN_FP32_SCALE_VEC_1X,
  FP32_FP8E4M3FN_FP8E5M2_FP32_SCALE_VEC_1X,
  FP32_FP8E4M3FN_FP8E4M3FN_FP32_SCALE_VEC_1X,
  //
  FP32_MIXED_FP8_FP4_FP32_SCALE_VEC_1X,
  FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X,
  FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X,
  //
  NOT_APPLICABLE,
};

static TensorCoreType getMmaTypeDotScaled(DotScaledOp op, RankedTensorType aTy,
                                          RankedTensorType bTy,
                                          RankedTensorType dTy) {
  if (dTy.getElementType().isF32()) {
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType())) {
      return TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32_SCALE_VEC_1X;
    }
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType())) {
      return TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32_SCALE_VEC_1X;
    }
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType())) {
      return TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32_SCALE_VEC_1X;
    }
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType())) {
      return TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32_SCALE_VEC_1X;
    }
    auto isFP8 = [](ScaleDotElemType fmt) {
      return fmt == ScaleDotElemType::E4M3 || fmt == ScaleDotElemType::E5M2;
    };
    if (getIntOrFloatOrPtrBitWidth(aTy.getElementType()) == 8 &&
        getIntOrFloatOrPtrBitWidth(bTy.getElementType()) == 8 &&
        ((isFP8(op.getAElemType()) &&
          op.getBElemType() == ScaleDotElemType::E2M1) ||
         (isFP8(op.getBElemType()) &&
          op.getAElemType() == ScaleDotElemType::E2M1)))
      return TensorCoreType::FP32_MIXED_FP8_FP4_FP32_SCALE_VEC_1X;
    if (op.getBElemType() == ScaleDotElemType::E2M1 &&
        op.getAElemType() == ScaleDotElemType::E2M1) {
      if (isa<mlir::Float8E4M3FNType>(
              op.getBScale().getType().getElementType())) {
        return TensorCoreType::FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X;
      } else {
        return TensorCoreType::FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X;
      }
    }
  }
  return TensorCoreType::NOT_APPLICABLE;
}

static TensorCoreType getMmaTypeDot(DotOp op, RankedTensorType aTy,
                                    RankedTensorType bTy,
                                    RankedTensorType dTy) {
  if (dTy.getElementType().isF32()) {
    if (aTy.getElementType().isF16() && bTy.getElementType().isF16())
      return TensorCoreType::FP32_FP16_FP16_FP32;
    if (aTy.getElementType().isBF16() && bTy.getElementType().isBF16())
      return TensorCoreType::FP32_BF16_BF16_FP32;
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType()))
      return TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32;
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType()))
      return TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32;
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType()))
      return TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32;
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType()))
      return TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32;
    if (aTy.getElementType().isF32() && bTy.getElementType().isF32() &&
        op.getInputPrecision() == InputPrecision::TF32)
      return TensorCoreType::FP32_TF32_TF32_FP32;
  } else if (dTy.getElementType().isInteger(32)) {
    if (aTy.getElementType().isInteger(8) && bTy.getElementType().isInteger(8))
      return TensorCoreType::INT32_INT8_INT8_INT32;
  } else if (dTy.getElementType().isF16()) {
    if (aTy.getElementType().isF16() && bTy.getElementType().isF16())
      return TensorCoreType::FP16_FP16_FP16_FP16;
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType()))
      return TensorCoreType::FP16_FP8E5M2_FP8E5M2_FP16;
    if (llvm::isa<Float8E5M2Type>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType()))
      return TensorCoreType::FP16_FP8E5M2_FP8E4M3FN_FP16;
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E5M2Type>(bTy.getElementType()))
      return TensorCoreType::FP16_FP8E4M3FN_FP8E5M2_FP16;
    if (llvm::isa<Float8E4M3FNType>(aTy.getElementType()) &&
        llvm::isa<Float8E4M3FNType>(bTy.getElementType()))
      return TensorCoreType::FP16_FP8E4M3FN_FP8E4M3FN_FP16;
  } else if (dTy.getElementType().isF64()) {
    if (aTy.getElementType().isF64() && bTy.getElementType().isF64())
      return TensorCoreType::FP64_FP64_FP64_FP64;
  }

  return TensorCoreType::NOT_APPLICABLE;
}

static NVVM::MMATypes getMmaPtxType(Type type) {
  if (type.isF16())
    return NVVM::MMATypes::f16;
  if (type.isBF16())
    return NVVM::MMATypes::bf16;
  if (type.isF32())
    return NVVM::MMATypes::tf32;
  if (type.isF64())
    return NVVM::MMATypes::f64;
  if (type.isInteger(8))
    return NVVM::MMATypes::s8;
  if (isa<Float8E5M2Type>(type))
    return NVVM::MMATypes::e5m2;
  if (isa<Float8E4M3FNType>(type))
    return NVVM::MMATypes::e4m3;
  llvm_unreachable("unsupported MMA operand type");
}

} // namespace

std::array<SmallVector<Value>, 2> mlir::triton::NVIDIA::mmaV2::getMmaInputs(
    Location loc, ConversionPatternRewriter &rewriter, int batch,
    const BaseOffset &base, const NumRegisters &numRegisters, Type operandTy,
    const ValueTableV2 &ha, const ValueTableV2 &hb) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  std::array<SmallVector<Value>, 2> operands;
  for (int k = 0; k < numRegisters.k; ++k)
    for (int m = 0; m < numRegisters.m; ++m)
      operands[0].push_back(
          b.bitcast(ha.at({batch, base.m + m, base.k + k}), operandTy));
  for (int k = 0; k < numRegisters.k; ++k)
    operands[1].push_back(
        b.bitcast(hb.at({batch, base.n, base.k + k}), operandTy));

  return operands;
}

namespace {

static std::array<SmallVector<Value>, 3>
getMmaOperands(Location loc, ConversionPatternRewriter &rewriter, int batch,
               const BaseOffset &base, const NumRegisters &numRegisters,
               unsigned numMmaRets, unsigned colsPerThread,
               unsigned batchOffset, Type operandTy, const ValueTableV2 &ha,
               const ValueTableV2 &hb, ArrayRef<Value> accumulators) {
  auto [a, b] =
      getMmaInputs(loc, rewriter, batch, base, numRegisters, operandTy, ha, hb);
  int numCPackedElem = operandTy.isF64() ? 1 : 4 / numMmaRets;
  int offset = (base.m * colsPerThread + numMmaRets * numCPackedElem * base.n) /
                   numCPackedElem +
               batchOffset * batch;
  return {std::move(a), std::move(b),
          llvm::to_vector(accumulators.slice(offset, numMmaRets))};
}

static void declareConvergentMma(Operation *mma, llvm::Intrinsic::ID intrinsic,
                                 ConversionPatternRewriter &rewriter) {
  // The pinned LLVM MMA intrinsics omit convergence. Their typed NVVM ops
  // inherit it from this declaration when translated to LLVM IR.
  auto func = triton::gpu::appendOrGetExternFuncOp(
      rewriter, mma, llvm::Intrinsic::getName(intrinsic),
      triton::gpu::getFunctionType(mma->getResult(0).getType(),
                                   mma->getOperands()));
  func.setConvergent(true);
}

static void declareConvergentMma(NVVM::MmaOp mma, ArrayRef<int64_t> shape,
                                 ConversionPatternRewriter &rewriter) {
  auto intrinsic = NVVM::MmaOp::getIntrinsicID(
      shape[0], shape[1], shape[2], mma.getB1Op(), mma.getIntOverflowBehavior(),
      mma.getLayoutA(), mma.getLayoutB(), *mma.getMultiplicandAPtxType(),
      *mma.getMultiplicandBPtxType(), mma.accumPtxType(), mma.resultPtxType());
  declareConvergentMma(mma.getOperation(), intrinsic, rewriter);
}

using EmitMmaCallback = std::function<Value(
    int b, int m, int n, int k, unsigned numMmaRets, unsigned colsPerThread,
    unsigned batchOffset, const ValueTableV2 &ha, const ValueTableV2 &hb,
    ArrayRef<Value> fc, Type resultTy, int repK)>;

LogicalResult
convertMMAImpl(DotOpInterface op, Value llvmA, Value llvmB, Value llvmC,
               const LLVMTypeConverter *typeConverter,
               ConversionPatternRewriter &rewriter,
               const NumRegisters &numRegisters, const EmitMmaCallback &emitMma,
               std::optional<unsigned> paddedOperand = std::nullopt) {
  auto loc = op.getLoc();
  auto aTensorTy = cast<RankedTensorType>(op.getA().getType());
  auto bTensorTy = cast<RankedTensorType>(op.getB().getType());
  auto dTensorTy = cast<RankedTensorType>(op.getD().getType());
  auto fc = loadC(op->getOperand(2), llvmC, loc, rewriter);

  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  auto aShapePerCTA = triton::gpu::getShapePerCTA(aTensorTy);
  auto bShapePerCTA = triton::gpu::getShapePerCTA(bTensorTy);
  // Count m16n8k32 repetitions in logical K elements, not packed bytes.
  if (paddedOperand == 0)
    aShapePerCTA.back() *= 2;
  if (paddedOperand == 1)
    bShapePerCTA[bShapePerCTA.size() - 2] *= 2;

  int bitwidth = getIntOrFloatOrPtrBitWidth(aTensorTy.getElementType());
  int kPerInstr = 4 * numRegisters.k * std::max(32 / bitwidth, 1);
  if (aShapePerCTA.back() < kPerInstr)
    return op.emitOpError(
        "K tile is too small for the selected MMA instruction");
  auto dotOpA = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
  auto dotOpB = cast<DotOperandEncodingAttr>(bTensorTy.getEncoding());
  int kWidth = dotOpA.getKWidth() * (paddedOperand == 0 ? 2 : 1);
  if (paddedOperand &&
      (kWidth != 4 || dotOpB.getKWidth() * (paddedOperand == 1 ? 2 : 1) != 4))
    return op.emitOpError("mixed FP8/FP4 MMA requires kWidth=4 for FP8 and "
                          "kWidth=2 for packed FP4");
  auto repA =
      cast<NvidiaMmaEncodingAttr>(dotOpA.getParent())
          .getRepForOperand(aShapePerCTA, bitwidth, kWidth, dotOpA.getOpIdx());
  auto repB =
      cast<NvidiaMmaEncodingAttr>(dotOpB.getParent())
          .getRepForOperand(bShapePerCTA, bitwidth, kWidth, dotOpB.getOpIdx());

  assert(repA[2] == repB[1]);
  assert(repA[0] == repB[0]);
  int repM = repA[1], repN = repB[2], repK = repA[2];
  int repBatch = repA[0];

  // We can reuse the same iteration order in
  // getMmaOperandTable as both a and b are K-major
  assert(dotOpA.getRepOrder() == getOrderForDotOperand(dotOpA.getOpIdx(),
                                                       aShapePerCTA.size(),
                                                       /*kContig=*/true));
  auto ha = getMmaOperandTable(typeConverter, loc, rewriter,
                               unpackUniqueTensorElements(loc, llvmA, rewriter),
                               repBatch, repM, repK, aTensorTy, numRegisters,
                               paddedOperand == 0);

  assert(dotOpB.getRepOrder() == getOrderForDotOperand(dotOpB.getOpIdx(),
                                                       bShapePerCTA.size(),
                                                       /*kContig=*/true));
  auto hb = getMmaOperandTable(typeConverter, loc, rewriter,
                               unpackUniqueTensorElements(loc, llvmB, rewriter),
                               repBatch, repN, repK, bTensorTy, numRegisters,
                               paddedOperand == 1);

  Type resElemTy = dTensorTy.getElementType();
  unsigned numMmaRets = resElemTy.isF16() || resElemTy.isF64() ? 2 : 4;
  int numCPackedElem = resElemTy.isF16() ? 2 : 1;
  Type regTy = fc.front().getType();
  auto resultTy = LLVM::LLVMStructType::getLiteral(
      op->getContext(), SmallVector<Type>(numMmaRets, regTy));

  // Include replicated accumulator registers for small M/N dimensions and any
  // packing performed by loadC.
  unsigned batchOffset = fc.size() / repBatch;
  auto callMma = [&](unsigned b, unsigned m, unsigned n, unsigned k) {
    unsigned colsPerThread = repN * 2;
    Value mmaOut = emitMma(b, static_cast<int>(m), static_cast<int>(n),
                           static_cast<int>(k), numMmaRets, colsPerThread,
                           batchOffset, ha, hb, fc, resultTy, repK);

    for (int i = 0; i < numMmaRets; ++i) {
      fc[(numRegisters.m * static_cast<int>(m) * colsPerThread +
          numMmaRets * numCPackedElem * numRegisters.n * static_cast<int>(n)) /
             numCPackedElem +
         i + batchOffset * b] = tb.extract_val(regTy, mmaOut, i);
    }
  };

  for (int b = 0; b < repBatch; ++b)
    for (int k = 0; k < repK; ++k)
      for (int m = 0; m < repM; ++m)
        for (int n = 0; n < repN; ++n) {
          callMma(b, m, n, k);
        }

  // replace with new packed result
  SmallVector<Value> results(fc.size() * numCPackedElem);
  for (int i = 0; i < fc.size(); ++i) {
    for (int j = 0; j < numCPackedElem; ++j) {
      results[i * numCPackedElem + j] =
          numCPackedElem > 1
              ? tb.bitcast(tb.extract_element(fc[i], tb.i32_val(j)), resElemTy)
              : tb.bitcast(fc[i], resElemTy);
    }
  }
  Value res =
      packTensorElements(loc, typeConverter, results, rewriter, dTensorTy);

  rewriter.replaceOp(op, res);

  return success();
}

LogicalResult convertMMAWithType(
    DotOpInterface op, Value llvmA, Value llvmB, Value llvmC,
    const LLVMTypeConverter *typeConverter, ConversionPatternRewriter &rewriter,
    std::optional<std::array<bool, 2>> signedBytes = std::nullopt) {
  auto aTy = cast<RankedTensorType>(op.getA().getType());
  auto bTy = cast<RankedTensorType>(op.getB().getType());
  auto aElemTy = aTy.getElementType();
  auto bElemTy = bTy.getElementType();
  int bitwidth = aElemTy.getIntOrFloatBitWidth();
  int instrM = aElemTy.isF64() ? 8 : 16;
  int64_t k = aTy.getShape().back();
  int instrK = 256 / bitwidth;
  // Some cases use smaller size tiles:
  // 1. FPSan can produce K=16 i8 dots
  // 2. bf16x3 FP32 dot can product K=8 bf16 dots
  if ((signedBytes && k == 16) || (aElemTy.isBF16() && k == 8))
    instrK = k;
  std::array<int64_t, 3> shape{instrM, 8, instrK};
  // In each 8-row slice of A or 8-column slice of B, laneId / 4 selects
  // the row or column. Its four lanes each cover instrK / 4 distinct K indices.
  int elemsPerRegister = std::max(32 / bitwidth, 1);
  NumRegisters numRegisters{instrM / 8, 1, instrK / (4 * elemsPerRegister)};

  std::array<NVVM::MMATypes, 2> ptxTypes = {getMmaPtxType(aElemTy),
                                            getMmaPtxType(bElemTy)};
  std::optional<NVVM::MMAIntOverflow> intOverflow;
  if (aElemTy.isInteger(8))
    intOverflow = NVVM::MMAIntOverflow::wrapped;
  if (signedBytes)
    for (unsigned i = 0; i < 2; ++i)
      ptxTypes[i] = (*signedBytes)[i] ? NVVM::MMATypes::s8 : NVVM::MMATypes::u8;
  Type operandTy = rewriter.getI32Type();
  if (aElemTy.isF64())
    operandTy = rewriter.getF64Type();
  else if (aElemTy.isF16())
    operandTy = vec_ty(rewriter.getF16Type(), 2);

  EmitMmaCallback emit = [&](int b, int m, int n, int k, unsigned numMmaRets,
                             unsigned colsPerThread, unsigned batchOffset,
                             const ValueTableV2 &ha, const ValueTableV2 &hb,
                             ArrayRef<Value> fc, Type resultTy, int /*repK*/) {
    BaseOffset base{numRegisters.m * m, numRegisters.n * n, numRegisters.k * k};
    auto [aOperands, bOperands, cOperands] =
        getMmaOperands(op.getLoc(), rewriter, b, base, numRegisters, numMmaRets,
                       colsPerThread, batchOffset, operandTy, ha, hb, fc);
    return emitMma(op.getLoc(), rewriter, resultTy, aOperands, bOperands,
                   cOperands, shape, intOverflow, ptxTypes);
  };

  return convertMMAImpl(op, llvmA, llvmB, llvmC, typeConverter, rewriter,
                        numRegisters, emit);
}

} // namespace

LogicalResult convertMMA(triton::DotOp op, triton::DotOp::Adaptor adaptor,
                         const LLVMTypeConverter *typeConverter,
                         ConversionPatternRewriter &rewriter) {
  auto aTensorTy = op.getA().getType();
  auto bTensorTy = op.getB().getType();
  auto dTensorTy = op.getD().getType();

  TensorCoreType mmaType = getMmaTypeDot(op, aTensorTy, bTensorTy, dTensorTy);
  if (mmaType == TensorCoreType::NOT_APPLICABLE)
    return op.emitError(
        "unsupported MMA instruction for the given operand/result types");

  return convertMMAWithType(op, adaptor.getA(), adaptor.getB(), adaptor.getC(),
                            typeConverter, rewriter);
}

namespace mlir::triton::NVIDIA::mmaV2 {

Value emitMma(Location loc, ConversionPatternRewriter &rewriter, Type resultTy,
              ValueRange a, ValueRange b, ValueRange c, ArrayRef<int64_t> shape,
              std::optional<NVVM::MMAIntOverflow> overflow,
              std::array<NVVM::MMATypes, 2> types) {
  auto mma = NVVM::MmaOp::create(rewriter, loc, resultTy, a, b, c, shape,
                                 std::nullopt, overflow, types, std::nullopt);
  declareConvergentMma(mma, shape, rewriter);
  return mma.getResult();
}

LogicalResult convertByteDot(DotOpInterface op, Value a, Value b, Value c,
                             bool aSigned, bool bSigned,
                             const LLVMTypeConverter *typeConverter,
                             ConversionPatternRewriter &rewriter) {
  return convertMMAWithType(op, a, b, c, typeConverter, rewriter,
                            std::array<bool, 2>{aSigned, bSigned});
}

} // namespace mlir::triton::NVIDIA::mmaV2

LogicalResult convertMMADotScaled(triton::DotScaledOp op,
                                  triton::DotScaledOp::Adaptor adaptor,
                                  const LLVMTypeConverter *typeConverter,
                                  ConversionPatternRewriter &rewriter) {
  auto aTensorTy = cast<RankedTensorType>(op.getA().getType());
  auto bTensorTy = cast<RankedTensorType>(op.getB().getType());
  auto dTensorTy = cast<RankedTensorType>(op.getD().getType());

  TensorCoreType mmaType =
      getMmaTypeDotScaled(op, aTensorTy, bTensorTy, dTensorTy);
  if (mmaType == TensorCoreType::NOT_APPLICABLE)
    return op.emitError(
        "unsupported MMA instruction for the given operand/result types");

  SmallVector<Value> unpackedAScale = unpackTensorElements(
      op.getLoc(), adaptor.getAScale(), rewriter, op.getAScale().getType());
  SmallVector<Value> unpackedBScale = unpackTensorElements(
      op.getLoc(), adaptor.getBScale(), rewriter, op.getBScale().getType());

  std::optional<unsigned> paddedOperand;
  std::array<NVVM::MMATypes, 2> ptxTypes;
  bool isFp4 = op.getAElemType() == ScaleDotElemType::E2M1 &&
               op.getBElemType() == ScaleDotElemType::E2M1;
  if (mmaType == TensorCoreType::FP32_MIXED_FP8_FP4_FP32_SCALE_VEC_1X) {
    // The FP8 format is explicit even when the operand is stored as i8.
    bool lhsFP4 = op.getAElemType() == ScaleDotElemType::E2M1;
    auto fp8 = lhsFP4 ? op.getBElemType() : op.getAElemType();
    auto fp8Type = fp8 == ScaleDotElemType::E4M3 ? NVVM::MMATypes::e4m3
                                                 : NVVM::MMATypes::e5m2;
    paddedOperand = lhsFP4 ? 0 : 1;
    ptxTypes = {lhsFP4 ? NVVM::MMATypes::e2m1 : fp8Type,
                lhsFP4 ? fp8Type : NVVM::MMATypes::e2m1};
  } else {
    ptxTypes = {isFp4 ? NVVM::MMATypes::e2m1
                      : getMmaPtxType(aTensorTy.getElementType()),
                isFp4 ? NVVM::MMATypes::e2m1
                      : getMmaPtxType(bTensorTy.getElementType())};
  }
  int scaleVecMode = 1;
  auto scaleVecSize = NVVM::ScaleVecSize::X1;
  auto scaleFormat = NVVM::BlockScaleFormat::UE8M0;
  if (mmaType == TensorCoreType::FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X) {
    scaleVecMode = 2;
    scaleVecSize = NVVM::ScaleVecSize::X2;
  } else if (mmaType == TensorCoreType::FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X) {
    scaleVecMode = 4;
    scaleVecSize = NVVM::ScaleVecSize::X4;
    scaleFormat = NVVM::BlockScaleFormat::UE4M3;
  }
  auto kind = isFp4 ? NVVM::MMABlockScaleKind::MXF4NVF4
                    : NVVM::MMABlockScaleKind::MXF8F6F4;
  std::array<int64_t, 3> shape = {16, 8, isFp4 ? 64 : 32};
  NumRegisters numRegisters = {2, 1, 2};
  EmitMmaCallback emit = [&](int b, int m, int n, int k, unsigned numMmaRets,
                             unsigned colsPerThread, unsigned batchOffset,
                             const ValueTableV2 &aTable,
                             const ValueTableV2 &bTable,
                             ArrayRef<Value> cValues, Type resultTy, int repK) {
    auto tb = TritonLLVMOpBuilder(op.getLoc(), rewriter);
    auto i32 = IntegerType::get(op->getContext(), 32);

    auto packElements = [&](ArrayRef<Value> bytes, int loc,
                            int numBytes) -> Value {
      Value packed = tb.zext(i32, bytes[loc]);
      for (int i = 1; i < numBytes; ++i) {
        Value byte = tb.zext(i32, bytes[loc + i]);
        Value shifted = tb.shl(byte, tb.i32_val(i * 8));
        packed = tb.or_(packed, shifted);
      }
      return packed;
    };

    Value aScaleValue =
        packElements(unpackedAScale, m * repK * scaleVecMode + k * scaleVecMode,
                     scaleVecMode);
    Value bScaleValue =
        packElements(unpackedBScale, n * repK * scaleVecMode + k * scaleVecMode,
                     scaleVecMode);

    BaseOffset base{numRegisters.m * m, numRegisters.n * n, numRegisters.k * k};
    auto [aOperands, bOperands, cOperands] = getMmaOperands(
        op.getLoc(), rewriter, b, base, numRegisters, numMmaRets, colsPerThread,
        batchOffset, i32, aTable, bTable, cValues);
    Value zero = tb.int_val(16, 0);
    auto mma = NVVM::MmaBlockScaleOp::create(
        rewriter, op.getLoc(), resultTy, aOperands, bOperands, cOperands,
        aScaleValue, zero, zero, bScaleValue, zero, zero, shape, ptxTypes,
        scaleVecSize, scaleFormat, kind);
    auto intrinsic = NVVM::MmaBlockScaleOp::getIntrinsicID(
        shape[0], shape[1], shape[2], *mma.getMultiplicandAPtxType(),
        *mma.getMultiplicandBPtxType(), NVVM::MMATypes::f32,
        mma.getScaleVecSize(), mma.getBlockScaleFormat(), mma.getKind());
    declareConvergentMma(mma, intrinsic, rewriter);
    return mma.getResult();
  };

  return convertMMAImpl(op, adaptor.getA(), adaptor.getB(), adaptor.getC(),
                        typeConverter, rewriter, numRegisters, emit,
                        paddedOperand);
}

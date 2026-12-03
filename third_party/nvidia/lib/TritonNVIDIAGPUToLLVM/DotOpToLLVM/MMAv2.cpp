#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/MLIRTypes.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/FpSan.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Intrinsics.h"
#include <map>

using namespace mlir;
using namespace mlir::triton;

using ::mlir::triton::gpu::DotOperandEncodingAttr;
using ::mlir::triton::gpu::getOrderForDotOperand;
using ::mlir::triton::gpu::NvidiaMmaEncodingAttr;

namespace {

using ValueTableV2 = std::map<std::array<int, 3>, Value>;

SmallVector<Value> loadC(Value tensor, Value llTensor, Location loc,
                         ConversionPatternRewriter &rewriter) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto tensorTy = cast<RankedTensorType>(tensor.getType());
  size_t fcSize = triton::gpu::getTotalElemsPerThread(tensor.getType());

  assert(isa<NvidiaMmaEncodingAttr>(tensorTy.getEncoding()) &&
         "Currently, we only support $c with a mma layout.");
  auto elems = unpackTensorElements(loc, llTensor, rewriter, tensorTy);
  assert(elems.size() == fcSize);

  auto numMmaRets = tensorTy.getElementType().getIntOrFloatBitWidth() / 8;
  assert(numMmaRets == 8 || numMmaRets == 4 || numMmaRets == 2);
  if (numMmaRets == 8 || numMmaRets == 4) {
    return elems;
  } else if (numMmaRets == 2) {
    auto cPack = SmallVector<Value>();
    auto cElemTy = tensorTy.getElementType();
    int numCPackedElem = 4 / numMmaRets;
    Type cPackTy = vec_ty(cElemTy, numCPackedElem);
    for (int i = 0; i < fcSize; i += numCPackedElem) {
      Value pack = LLVM::UndefOp::create(rewriter, loc, cPackTy);
      for (int j = 0; j < numCPackedElem; ++j) {
        pack = b.insert_element(cPackTy, pack, elems[i + j], b.i32_val(j));
      }
      cPack.push_back(pack);
    }

    return cPack;
  }

  return elems;
}

// Per-thread MMA operand register counts along m, n, k. Registers hold 32 bits,
// or 64 bits for fp64. For m16n8k32 with i8 inputs, the counts are {2, 1, 2},
// with four i8 elements per register.
struct NumRegisters {
  int m;
  int n;
  int k;
};

// Base indices into the per-thread A/B tiles for one MMA.
// BaseOffset::m = NumRegisters.m * m where 0 <= m < repM.
// (Similarly for n and k.)
struct BaseOffset {
  int m;
  int n;
  int k;
};

ValueTableV2 getMmaOperandTable(const LLVMTypeConverter *typeConverter,
                                Location loc,
                                ConversionPatternRewriter &rewriter,
                                SmallVector<Value> elems, int batch,
                                int repOuter, int repK, RankedTensorType type,
                                const NumRegisters &numRegisters) {
  auto ctx = rewriter.getContext();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto eltTy = typeConverter->convertType(type.getElementType());
  auto bitwidth = eltTy.getIntOrFloatBitWidth();
  int numElemsPerVec = std::max(32 / bitwidth, 1u);

  auto dot = cast<DotOperandEncodingAttr>(type.getEncoding());
  int kWidth = dot.getKWidth();
  int outerRegs = dot.getOpIdx() == 0 ? numRegisters.m : numRegisters.n;

  auto reg = str_attr("register");
  auto srcLayout = triton::gpu::toLinearLayout(type);
  auto removeBroadcast = actionRemoveBroadcastedRegs(srcLayout);
  srcLayout = removeBroadcast.apply(srcLayout);
  elems = removeBroadcast.apply(elems);

  // Size the source groups using only the registers that remain.
  auto elemsPerThread = triton::gpu::LinearEncodingTrait::basesPerDim(
      srcLayout, reg, /*skipBroadcast=*/true);
  auto order =
      getOrderForDotOperand(dot.getOpIdx(), type.getRank(), /*kContig=*/true);
  int outerSize = std::min<int>(outerRegs, elemsPerThread[order[1]]);
  int kTileSize =
      std::min<int>(numRegisters.k, elemsPerThread[order[0]] / kWidth);

  int size = elems.size();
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

  SmallVector<Value> mmaElems;
  for (int i = 0; i < size; ++i)
    mmaElems.push_back(elems[mapping.apply({{reg, i}})[0].second]);

  // Restore only the repeated slots required by the native MMA operands.
  dot = DotOperandEncodingAttr::get(ctx, dot.getOpIdx(), dot.getParent(),
                                    numElemsPerVec);
  elems =
      broadcastAs(mmaElems, triton::gpu::toLinearLayout(type.getShape(), dot));

  ValueTableV2 vals;
  int offset = 0;
  auto packVec = [&](std::array<int, 3> dstIdx) {
    Value vec = b.undef(vec_ty(eltTy, numElemsPerVec));
    for (int i = 0; i < numElemsPerVec; ++i)
      vec = b.insert_element(vec, b.bitcast(elems[offset + i], eltTy),
                             b.i32_val(i));
    vals[dstIdx] = bitwidth == 64 ? vec : b.bitcast(vec, i32_ty);
    offset += numElemsPerVec;
  };

  for (int batchIdx = 0; batchIdx < batch; ++batchIdx)
    for (int outer = 0; outer < repOuter; ++outer)
      for (int k = 0; k < repK; ++k)
        for (int vk = 0; vk < numRegisters.k; ++vk)
          for (int vo = 0; vo < outerRegs; ++vo)
            packVec(
                {batchIdx, outer * outerRegs + vo, k * numRegisters.k + vk});
  return vals;
}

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
  INT32_INT1_INT1_INT32, // Not implemented
  INT32_INT4_INT4_INT32, // Not implemented
  INT32_INT8_INT8_INT32, // Not implemented
  // double precision tensor core instr
  FP64_FP64_FP64_FP64,
  // scaled mxfp8 x mxfp8 matmul
  FP32_FP8E5M2_FP8E5M2_FP32_SCALE_VEC_1X,
  FP32_FP8E5M2_FP8E4M3FN_FP32_SCALE_VEC_1X,
  FP32_FP8E4M3FN_FP8E5M2_FP32_SCALE_VEC_1X,
  FP32_FP8E4M3FN_FP8E4M3FN_FP32_SCALE_VEC_1X,
  //
  FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X,
  FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X,
  //
  NOT_APPLICABLE,
};

static Type getMmaRetType(TensorCoreType mmaType, MLIRContext *ctx) {
  Type fp64Ty = type::f64Ty(ctx);
  Type fp32Ty = type::f32Ty(ctx);
  Type fp16Ty = type::f16Ty(ctx);
  Type i32Ty = type::i32Ty(ctx);
  Type fp64x2Ty =
      LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(2, fp64Ty));
  Type fp32x4Ty =
      LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(4, fp32Ty));
  Type i32x4Ty =
      LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(4, i32Ty));
  Type fp16x2Pack2Ty = LLVM::LLVMStructType::getLiteral(
      ctx, SmallVector<Type>(2, vec_ty(fp16Ty, 2)));
  switch (mmaType) {
  case TensorCoreType::FP32_FP16_FP16_FP32:
    return fp32x4Ty;
  case TensorCoreType::FP32_BF16_BF16_FP32:
    return fp32x4Ty;
  case TensorCoreType::FP32_TF32_TF32_FP32:
    return fp32x4Ty;
  case TensorCoreType::FP16_FP16_FP16_FP16:
    return fp16x2Pack2Ty;
  case TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32:
  case TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32:
  case TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32:
  case TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32:
    return fp32x4Ty;
  case TensorCoreType::FP16_FP8E5M2_FP8E5M2_FP16:
  case TensorCoreType::FP16_FP8E5M2_FP8E4M3FN_FP16:
  case TensorCoreType::FP16_FP8E4M3FN_FP8E5M2_FP16:
  case TensorCoreType::FP16_FP8E4M3FN_FP8E4M3FN_FP16:
    return fp16x2Pack2Ty;
  case TensorCoreType::INT32_INT8_INT8_INT32:
    return i32x4Ty;
  case TensorCoreType::FP64_FP64_FP64_FP64:
    return fp64x2Ty;
  case TensorCoreType::FP32_FP8E5M2_FP8E5M2_FP32_SCALE_VEC_1X:
  case TensorCoreType::FP32_FP8E5M2_FP8E4M3FN_FP32_SCALE_VEC_1X:
  case TensorCoreType::FP32_FP8E4M3FN_FP8E5M2_FP32_SCALE_VEC_1X:
  case TensorCoreType::FP32_FP8E4M3FN_FP8E4M3FN_FP32_SCALE_VEC_1X:
  case TensorCoreType::FP32_FP4E2M1_FP4E2M1_FP32_SCALE_VEC_2X:
  case TensorCoreType::FP32_NVFP4_NVFP4_FP32_SCALE_VEC_4X:
    return fp32x4Ty;
  default:
    llvm::report_fatal_error("Unsupported mma type found");
  }

  return Type{};
}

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

static std::array<SmallVector<Value>, 2>
getMmaInputs(Location loc, ConversionPatternRewriter &rewriter, int batch,
             const BaseOffset &base, const NumRegisters &numRegisters,
             Type operandTy, ValueTableV2 &ha, ValueTableV2 &hb) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  std::array<SmallVector<Value>, 2> operands;
  for (int k = 0; k < numRegisters.k; ++k)
    for (int m = 0; m < numRegisters.m; ++m)
      operands[0].push_back(
          b.bitcast(ha[{batch, base.m + m, base.k + k}], operandTy));
  for (int k = 0; k < numRegisters.k; ++k)
    operands[1].push_back(
        b.bitcast(hb[{batch, base.n, base.k + k}], operandTy));

  return operands;
}

static std::array<SmallVector<Value>, 3>
getMmaOperands(Location loc, ConversionPatternRewriter &rewriter, int batch,
               const BaseOffset &base, const NumRegisters &numRegisters,
               unsigned numMmaRets, unsigned colsPerThread,
               unsigned batchOffset, Type operandTy, ValueTableV2 &ha,
               ValueTableV2 &hb, ArrayRef<Value> accumulators) {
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
    unsigned batchOffset, ValueTableV2 &ha, ValueTableV2 &hb,
    ArrayRef<Value> fc, Type resultTy, int repK)>;

LogicalResult convertMMAImpl(DotOpInterface op, Value llvmA, Value llvmB,
                             Value llvmC,
                             const LLVMTypeConverter *typeConverter,
                             ConversionPatternRewriter &rewriter,
                             TensorCoreType mmaType,
                             const NumRegisters &numRegisters,
                             const EmitMmaCallback &emitMma) {
  auto loc = op.getLoc();
  auto aType = cast<RankedTensorType>(op.getA().getType());
  auto bType = cast<RankedTensorType>(op.getB().getType());
  assert(mlir::isa<DotOperandEncodingAttr>(aType.getEncoding()) &&
         mlir::isa<DotOperandEncodingAttr>(bType.getEncoding()) &&
         "Both $a and %b should be DotOperand layout.");

  Value cOperand = op->getOperand(2);
  auto fc = loadC(cOperand, llvmC, loc, rewriter);

  auto tb = TritonLLVMOpBuilder(loc, rewriter);
  auto aTensorTy = cast<RankedTensorType>(op.getA().getType());
  auto bTensorTy = cast<RankedTensorType>(op.getB().getType());
  auto dTensorTy = cast<RankedTensorType>(op.getD().getType());

  auto aShapePerCTA = triton::gpu::getShapePerCTA(aTensorTy);
  auto bShapePerCTA = triton::gpu::getShapePerCTA(bTensorTy);
  auto dShapePerCTA = triton::gpu::getShapePerCTA(dTensorTy);

  int bitwidth = getIntOrFloatOrPtrBitWidth(aTensorTy.getElementType());
  auto dotOpA = cast<DotOperandEncodingAttr>(aTensorTy.getEncoding());
  int kWidth = dotOpA.getKWidth();
  auto repA =
      cast<NvidiaMmaEncodingAttr>(dotOpA.getParent())
          .getRepForOperand(aShapePerCTA, bitwidth, kWidth, dotOpA.getOpIdx());
  auto dotOpB = cast<DotOperandEncodingAttr>(bTensorTy.getEncoding());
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
  auto ha =
      getMmaOperandTable(typeConverter, loc, rewriter,
                         unpackTensorElements(loc, llvmA, rewriter, aTensorTy),
                         repBatch, repM, repK, aTensorTy, numRegisters);

  assert(dotOpB.getRepOrder() == getOrderForDotOperand(dotOpB.getOpIdx(),
                                                       bShapePerCTA.size(),
                                                       /*kContig=*/true));
  auto hb =
      getMmaOperandTable(typeConverter, loc, rewriter,
                         unpackTensorElements(loc, llvmB, rewriter, bTensorTy),
                         repBatch, repN, repK, bTensorTy, numRegisters);

  int bitwidthRet = dTensorTy.getElementType().getIntOrFloatBitWidth();
  auto numMmaRets = bitwidthRet == 64 ? 2 : bitwidthRet / 8;
  int numCPackedElem = bitwidthRet == 64 ? 1 : 4 / numMmaRets;

  // Include replicated accumulator registers for small M/N dimensions and any
  // packing performed by loadC.
  unsigned batchOffset = fc.size() / repBatch;
  Type resultTy = getMmaRetType(mmaType, op->getContext());
  auto callMma = [&](unsigned b, unsigned m, unsigned n, unsigned k) {
    unsigned colsPerThread = repN * 2;
    Value mmaOut = emitMma(b, static_cast<int>(m), static_cast<int>(n),
                           static_cast<int>(k), numMmaRets, colsPerThread,
                           batchOffset, ha, hb, fc, resultTy, repK);

    Type elemTy = cast<LLVM::LLVMStructType>(mmaOut.getType()).getBody()[0];
    for (int i = 0; i < numMmaRets; ++i) {
      fc[(numRegisters.m * static_cast<int>(m) * colsPerThread +
          numMmaRets * numCPackedElem * numRegisters.n * static_cast<int>(n)) /
             numCPackedElem +
         i + batchOffset * b] = tb.extract_val(elemTy, mmaOut, i);
    }
  };

  for (int b = 0; b < repBatch; ++b)
    for (int k = 0; k < repK; ++k)
      for (int m = 0; m < repM; ++m)
        for (int n = 0; n < repN; ++n) {
          callMma(b, m, n, k);
        }

  Type resElemTy = dTensorTy.getElementType();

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

LogicalResult convertMMAWithType(DotOpInterface op, Value llvmA, Value llvmB,
                                 Value llvmC,
                                 const LLVMTypeConverter *typeConverter,
                                 ConversionPatternRewriter &rewriter,
                                 TensorCoreType mmaType) {
  auto aElemTy = cast<RankedTensorType>(op.getA().getType()).getElementType();
  auto bElemTy = cast<RankedTensorType>(op.getB().getType()).getElementType();
  std::array<NVVM::MMATypes, 2> ptxTypes = {getMmaPtxType(aElemTy),
                                            getMmaPtxType(bElemTy)};
  std::optional<NVVM::MMAIntOverflow> intOverflow;
  if (aElemTy.isInteger(8))
    intOverflow = NVVM::MMAIntOverflow::satfinite;
  if (auto dotI8 = dyn_cast<triton::instrument::DotI8Op>(op.getOperation())) {
    ptxTypes = {dotI8.getASigned() ? NVVM::MMATypes::s8 : NVVM::MMATypes::u8,
                dotI8.getBSigned() ? NVVM::MMATypes::s8 : NVVM::MMATypes::u8};
    intOverflow = NVVM::MMAIntOverflow::wrapped;
  }
  std::array<int64_t, 3> shape = {aElemTy.isF64() ? 8 : 16, 8,
                                  256 / aElemTy.getIntOrFloatBitWidth()};
  NumRegisters numRegisters = (mmaType == TensorCoreType::FP64_FP64_FP64_FP64)
                                  ? NumRegisters{1, 1, 1}
                                  : NumRegisters{2, 1, 2};

  // A K=16 FPSan byte dot fits the shorter IMMA instruction exactly.
  // The dot layout still contains both groups (the second is a broadcast).
  // Unpack the standard layout, but pass only the first group to the
  // instruction.
  auto instRegisters = numRegisters;
  if (isa<triton::instrument::DotI8Op>(op.getOperation()) &&
      cast<RankedTensorType>(op.getA().getType()).getShape().back() == 16) {
    shape[2] = 16;
    instRegisters.k = 1;
  }

  EmitMmaCallback emit = [&](int b, int m, int n, int k, unsigned numMmaRets,
                             unsigned colsPerThread, unsigned batchOffset,
                             ValueTableV2 &ha, ValueTableV2 &hb,
                             ArrayRef<Value> fc, Type resultTy, int /*repK*/) {
    auto dTy = cast<RankedTensorType>(op.getD().getType());
    bool isFp64MMA = dTy.getElementType().isF64();
    BaseOffset base{numRegisters.m * m, numRegisters.n * n, numRegisters.k * k};
    Type operandTy = rewriter.getI32Type();
    if (isFp64MMA)
      operandTy = rewriter.getF64Type();
    else if (mmaType == TensorCoreType::FP32_FP16_FP16_FP32 ||
             mmaType == TensorCoreType::FP16_FP16_FP16_FP16)
      operandTy = vec_ty(rewriter.getF16Type(), 2);
    auto [aOperands, bOperands, cOperands] = getMmaOperands(
        op.getLoc(), rewriter, b, base, instRegisters, numMmaRets,
        colsPerThread, batchOffset, operandTy, ha, hb, fc);
    auto mma = NVVM::MmaOp::create(rewriter, op.getLoc(), resultTy, aOperands,
                                   bOperands, cOperands, shape, std::nullopt,
                                   intOverflow, ptxTypes, std::nullopt);
    declareConvergentMma(mma, shape, rewriter);
    return mma.getResult();
  };

  return convertMMAImpl(op, llvmA, llvmB, llvmC, typeConverter, rewriter,
                        mmaType, numRegisters, emit);
}

// For a signed i16 write x = l + 256h, with l unsigned and h signed.
// Three half-precision products suffice. If P, Q, R are the dots of l,
// l+h, h respectively, the integer result is
//   P + 256(Q - P - R) + 65536 R  (mod 2^32).
// Every input to the MMA is an exactly representable small integer,
// independent of the floating-point bit pattern that FPSan encoded.
using HalfPlanes = std::array<ValueTableV2, 3>;

// Convert one word of signed bytes to two pairs of f16 values. Flip each
// sign bit to bias by 128. The f16 spacing at 1024 is one, so insert the
// biased bytes into the mantissa of 1024 and subtract 1152.
static constexpr char expandSignedBytesPTX[] =
    "{ "
    ".reg .b32 x, l, h, bias; "
    "xor.b32 x, $2, 0x80808080; "
    "prmt.b32 l, x, 0x64646464, 0x4140; "
    "prmt.b32 h, x, 0x64646464, 0x4342; "
    "mov.b32 bias, 0x64806480; "
    "sub.f16x2 $0, l, bias; "
    "sub.f16x2 $1, h, bias; "
    "}";

// Split two signed words into f16 low and high bytes. Only the high
// byte is signed, so only it needs the sign flip and extra bias.
static constexpr char splitI16PTX[] = "{ "
                                      ".reg .b32 l, h, bias, signedBias; "
                                      "mov.b32 bias, 0x64006400; "
                                      "mov.b32 signedBias, 0x64806480; "
                                      "prmt.b32 l, $2, 0x64646464, 0x4240; "
                                      "prmt.b32 h, $2, 0x64646464, 0x4341; "
                                      "xor.b32 h, h, 0x00800080; "
                                      "sub.f16x2 $0, l, bias; "
                                      "sub.f16x2 $1, h, signedBias; "
                                      "}";

// Expand four adjacent bytes before the MMA fragment permutation so they
// share the XOR and neither pair needs zero-extension and repacking.
static void expandSignedBytes(Location loc, ConversionPatternRewriter &rw,
                              SmallVectorImpl<Value> &elems) {
  auto b = TritonLLVMOpBuilder(loc, rw);
  auto i32 = rw.getI32Type();
  auto pair = vec_ty(rw.getI16Type(), 2);
  auto both = LLVM::LLVMStructType::getLiteral(rw.getContext(), {i32, i32});
  size_t count = elems.size();
  // Pad only the temporary word. The MMA mapping consumes the original count.
  if (count % 4)
    elems.resize(llvm::alignTo(count, 4), elems.front());
  for (size_t i = 0; i < count; i += 4) {
    Value word = b.bitcast(
        packLLVector(loc, ArrayRef<Value>(elems).slice(i, 4), rw), i32);
    auto parts = LLVM::InlineAsmOp::create(
        rw, loc, both, ValueRange{word}, expandSignedBytesPTX, "=r,=r,r", false,
        false, LLVM::TailCallKind::None, false,
        LLVM::AsmDialectAttr::get(rw.getContext(), LLVM::AsmDialect::AD_ATT),
        ArrayAttr());
    for (unsigned j = 0; j < 2; ++j) {
      Value bits = b.extract_val(i32, parts.getResult(0), j);
      auto lanes = unpackLLVector(loc, b.bitcast(bits, pair), rw);
      llvm::copy(lanes, elems.begin() + i + 2 * j);
    }
  }
  elems.resize(count);
}

static HalfPlanes getHalfPlanes(Location loc, ConversionPatternRewriter &rw,
                                const LLVMTypeConverter *tc, Value operand,
                                RankedTensorType ty, int batches, int outer,
                                int repK, bool mixed) {
  auto b = TritonLLVMOpBuilder(loc, rw);
  auto i32 = rw.getI32Type();
  auto elems = unpackTensorElements(loc, operand, rw, ty);
  // A masked-off element must not poison its packed neighbour.
  for (Value &v : elems)
    v = LLVM::FreezeOp::create(rw, loc, v.getType(), v);
  bool narrow = ty.getElementType().isInteger(8);
  if (narrow) {
    expandSignedBytes(loc, rw, elems);
    ty = ty.clone(rw.getI16Type());
  }
  auto pairs = getMmaOperandTable(tc, loc, rw, std::move(elems), batches, outer,
                                  repK, ty, NumRegisters{2, 1, 2});
  auto halves = LLVM::LLVMStructType::getLiteral(rw.getContext(), {i32, i32});
  HalfPlanes planes;
  for (auto &[index, pair] : pairs) {
    if (narrow) {
      // Multiply this signed byte by both halves of the wide operand.
      planes[0][index] = planes[1][index] = pair;
      continue;
    }
    // The low byte is unsigned. Only the high byte needs the sign flip.
    auto parts = LLVM::InlineAsmOp::create(
        rw, loc, halves, ValueRange{pair}, splitI16PTX, "=r,=r,r", false, false,
        LLVM::TailCallKind::None, false,
        LLVM::AsmDialectAttr::get(rw.getContext(), LLVM::AsmDialect::AD_ATT),
        ArrayAttr());
    Value lo = b.extract_val(i32, parts.getResult(0), 0);
    Value hi = b.extract_val(i32, parts.getResult(0), 1);
    planes[0][index] = lo;
    if (mixed) {
      planes[1][index] = hi;
    } else {
      auto f16x2 = vec_ty(rw.getF16Type(), 2);
      Value sum = LLVM::FAddOp::create(rw, loc, b.bitcast(lo, f16x2),
                                       b.bitcast(hi, f16x2));
      planes[1][index] = b.bitcast(sum, i32);
      planes[2][index] = hi;
    }
  }
  return planes;
}

// Keep every partial sum in a binade with unit spacing (magnitude
// between 2^23 and 2^24). A bitcast gives the seed bits plus the dot
// product for a positive seed, or minus it for a negative seed. Choose
// weights that cancel the seeds modulo 2^32.
// The arbitrary incoming i32 accumulator stays outside the floating dots.
static void emitHalfProducts(Location loc, ConversionPatternRewriter &rw,
                             HalfPlanes &a, HalfPlanes &b, int batch, int m,
                             int n, int repK, MutableArrayRef<Value> acc) {
  constexpr uint32_t fullWeights[] = {1u - 256, 256, 65536 - 256};
  constexpr uint32_t full[] = {0x4b400000, 0x4b34c000, 0x4b400000};
  static_assert(fullWeights[0] * full[0] + fullWeights[1] * full[1] +
                    fullWeights[2] * full[2] ==
                0);
  // Bound every prefix of at most 32 products. Each factor is at least
  // -128. For the negative seed both factors are signed bytes, so the
  // bounds on the magnitude change are symmetric.
  constexpr auto fits = [](uint32_t seed, int aMax, int bMax) {
    int offset = (seed & 0x7fffffffu) - 0x4b000000;
    return offset >= 32 * 128 * std::max(aMax, bMax) &&
           offset + 32 * aMax * bMax <= (1 << 23);
  };
  static_assert(fits(full[0], 255, 255) && fits(full[1], 382, 382) &&
                fits(full[2], 255, 255));
  // For byte x times (lo + 256 * hi), compute just x * lo and x * hi.
  // A negative seed for the latter lets the two biases cancel exactly.
  constexpr uint32_t mixed[] = {0x4b400000, 0xcb4b4000};
  constexpr uint32_t mixedWeights[] = {1u, 0u - 256};
  static_assert(mixedWeights[0] * mixed[0] + mixedWeights[1] * mixed[1] == 0);
  static_assert(fits(mixed[0], 128, 255) && fits(mixed[1], 128, 128));
  bool isMixed = a[2].empty();
  assert(isMixed == b[2].empty());
  ArrayRef<uint32_t> seeds = isMixed ? ArrayRef(mixed) : ArrayRef(full);
  ArrayRef<uint32_t> factors =
      isMixed ? ArrayRef(mixedWeights) : ArrayRef(fullWeights);
  assert((repK == 1 || repK == 2) && "at most 32 terms per biased dot");
  auto builder = TritonLLVMOpBuilder(loc, rw);
  auto f32 = rw.getF32Type();
  auto pair = vec_ty(rw.getF16Type(), 2);
  auto outTy =
      getMmaRetType(TensorCoreType::FP32_FP16_FP16_FP32, rw.getContext());
  const std::array<int64_t, 3> shape = {16, 8, 16};
  const std::array<NVVM::MMATypes, 2> types = {NVVM::MMATypes::f16,
                                               NVVM::MMATypes::f16};
  for (unsigned i = 0; i < seeds.size(); ++i) {
    SmallVector<Value> dot(4, builder.bitcast(builder.i32_val(seeds[i]), f32));
    for (int k = 0; k < repK; ++k) {
      auto inputs = getMmaInputs(loc, rw, batch, BaseOffset{2 * m, n, 2 * k},
                                 NumRegisters{2, 1, 2}, pair, a[i], b[i]);
      auto mma =
          NVVM::MmaOp::create(rw, loc, outTy, inputs[0], inputs[1], dot, shape,
                              std::nullopt, std::nullopt, types, std::nullopt);
      declareConvergentMma(mma, shape, rw);
      for (unsigned j = 0; j < 4; ++j)
        dot[j] = builder.extract_val(f32, mma.getResult(), j);
    }
    // Keep each modular weighted add as one instruction. Expanding the
    // multiplies and adds costs LLVM time on every register of every tile.
    std::string mad =
        "mad.lo.u32 $0, $1, " + std::to_string(factors[i]) + ", $2;";
    for (unsigned j = 0; j < 4; ++j) {
      Value bits = builder.bitcast(dot[j], rw.getI32Type());
      acc[j] = LLVM::InlineAsmOp::create(
                   rw, loc, rw.getI32Type(), ValueRange{bits, acc[j]}, mad,
                   "=r,r,r", false, false, LLVM::TailCallKind::None, false,
                   LLVM::AsmDialectAttr::get(rw.getContext(),
                                             LLVM::AsmDialect::AD_ATT),
                   ArrayAttr())
                   .getResult(0);
    }
  }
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
                            typeConverter, rewriter, mmaType);
}

LogicalResult convertMMA(triton::instrument::DotI8Op op,
                         triton::instrument::DotI8Op::Adaptor adaptor,
                         const LLVMTypeConverter *typeConverter,
                         ConversionPatternRewriter &rewriter) {
  return convertMMAWithType(op, adaptor.getA(), adaptor.getB(), adaptor.getC(),
                            typeConverter, rewriter,
                            TensorCoreType::INT32_INT8_INT8_INT32);
}

LogicalResult convertMMA(triton::instrument::DotI16Op op,
                         triton::instrument::DotI16Op::Adaptor adaptor,
                         const LLVMTypeConverter *tc,
                         ConversionPatternRewriter &rw) {
  auto loc = op.getLoc();
  auto aTy = op.getA().getType();
  auto bTy = op.getB().getType();
  auto dTy = op.getD().getType();
  auto mma = cast<NvidiaMmaEncodingAttr>(dTy.getEncoding());
  auto repA = mma.getRepForOperand(triton::gpu::getShapePerCTA(aTy), 8, 4, 0);
  auto repB = mma.getRepForOperand(triton::gpu::getShapePerCTA(bTy), 8, 4, 1);
  assert(repA[0] == repB[0] && repA[2] == repB[1]);
  int batches = repA[0], repM = repA[1], repN = repB[2], repK = repA[2];
  auto fc = loadC(op.getC(), adaptor.getC(), loc, rw);
  if (aTy.getShape().back() <= 32 &&
      triton::instrument::preferFpSanHalfProducts(
          op->getParentOfType<ModuleOp>())) {
    int halves = aTy.getShape().back() / 16;
    bool mixed =
        aTy.getElementType().isInteger(8) || bTy.getElementType().isInteger(8);
    auto a = getHalfPlanes(loc, rw, tc, adaptor.getA(), aTy, batches, repM,
                           halves, mixed);
    auto b = getHalfPlanes(loc, rw, tc, adaptor.getB(), bTy, batches, repN,
                           halves, mixed);
    for (int batch = 0; batch < batches; ++batch)
      for (int m = 0; m < repM; ++m)
        for (int n = 0; n < repN; ++n)
          emitHalfProducts(loc, rw, a, b, batch, m, n, halves,
                           MutableArrayRef<Value>(fc).slice(
                               4 * ((batch * repM + m) * repN + n), 4));
    rw.replaceOp(op, packTensorElements(loc, tc, fc, rw, dTy));
    return success();
  }
  NumRegisters regs{2, 1, 2};
  auto split = [&](Value v, RankedTensorType ty, int rep) {
    auto tb = TritonLLVMOpBuilder(loc, rw);
    auto i8 = rw.getI8Type();
    auto byteTy = ty.clone(i8);
    auto elements = unpackTensorElements(loc, v, rw, ty);
    SmallVector<Value> lo, hi;
    for (Value e : elements) {
      lo.push_back(tb.trunc(i8, e));
      hi.push_back(tb.trunc(i8, tb.lshr(e, tb.i16_val(8))));
    }
    return std::pair{getMmaOperandTable(tc, loc, rw, std::move(lo), batches,
                                        rep, repK, byteTy, regs),
                     getMmaOperandTable(tc, loc, rw, std::move(hi), batches,
                                        rep, repK, byteTy, regs)};
  };
  auto [al, ah] = split(adaptor.getA(), aTy, repM);
  auto [bl, bh] = split(adaptor.getB(), bTy, repN);
  auto outTy =
      getMmaRetType(TensorCoreType::INT32_INT8_INT8_INT32, op->getContext());
  auto b = TritonLLVMOpBuilder(loc, rw);
  auto i32 = rw.getI32Type();
  int64_t kSize = aTy.getShape().back() == 16 ? 16 : 32;
  std::array<int64_t, 3> shape = {16, 8, kSize};
  // The table uses the usual two K registers even when K=16 replicates
  // the second register. The short instruction only consumes the first.
  if (kSize == 16)
    regs.k = 1;
  // a = al + 256*ah, with al unsigned and ah signed (likewise for b).
  // Reconstruct four outputs at a time, keeping only this fragment's
  // intermediate diagonals live. All arithmetic wraps modulo 2^32.
  for (int batch = 0; batch < batches; ++batch)
    for (int m = 0; m < repM; ++m)
      for (int n = 0; n < repN; ++n) {
        unsigned off = 4 * ((batch * repM + m) * repN + n);
        SmallVector<Value> lo(fc.begin() + off, fc.begin() + off + 4);
        SmallVector<Value> mid(4, b.i32_val(0)), hi = mid;
        auto emit = [&](int k, bool sa, bool sb, SmallVector<Value> &acc) {
          std::array<NVVM::MMATypes, 2> ptx = {
              sa ? NVVM::MMATypes::s8 : NVVM::MMATypes::u8,
              sb ? NVVM::MMATypes::s8 : NVVM::MMATypes::u8};
          auto operands =
              getMmaInputs(loc, rw, batch, BaseOffset{2 * m, n, 2 * k}, regs,
                           i32, sa ? ah : al, sb ? bh : bl);
          auto inst = NVVM::MmaOp::create(rw, loc, outTy, operands[0],
                                          operands[1], acc, shape, std::nullopt,
                                          std::optional<NVVM::MMAIntOverflow>(
                                              NVVM::MMAIntOverflow::wrapped),
                                          ptx, std::nullopt);
          declareConvergentMma(inst, shape, rw);
          for (int i = 0; i < 4; ++i)
            acc[i] = b.extract_val(i32, inst.getResult(), i);
        };
        for (int k = 0; k < repK; ++k)
          emit(k, false, false, lo);
        for (int k = 0; k < repK; ++k)
          emit(k, false, true, mid);
        for (int k = 0; k < repK; ++k)
          emit(k, true, false, mid);
        for (int i = 0; i < 4; ++i)
          lo[i] = b.add(lo[i], b.shl(mid[i], b.i32_val(8)));
        for (int k = 0; k < repK; ++k)
          emit(k, true, true, hi);
        for (int i = 0; i < 4; ++i)
          fc[off + i] = b.add(lo[i], b.shl(hi[i], b.i32_val(16)));
      }
  rw.replaceOp(op, packTensorElements(loc, tc, fc, rw, dTy));
  return success();
}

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

  bool isFp4 = op.getAElemType() == ScaleDotElemType::E2M1;
  std::array<NVVM::MMATypes, 2> ptxTypes = {
      isFp4 ? NVVM::MMATypes::e2m1 : getMmaPtxType(aTensorTy.getElementType()),
      isFp4 ? NVVM::MMATypes::e2m1 : getMmaPtxType(bTensorTy.getElementType())};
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
                             ValueTableV2 &aTable, ValueTableV2 &bTable,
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
                        typeConverter, rewriter, mmaType, numRegisters, emit);
}

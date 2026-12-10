#include "triton/Conversion/TritonGPUToLLVM/FpToFpOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

namespace mlir::triton::gpu::fptofp {

bool matchesRounding(Rounding accepted, std::optional<RoundingMode> rounding) {
  switch (accepted) {
  case Rounding::RTNE:
    return rounding == RoundingMode::RTNE;
  case Rounding::RTZ:
    return rounding == RoundingMode::RTZ;
  case Rounding::Exact:
    return true;
  }
  llvm_unreachable("unknown Rounding");
}

// Whether every finite value of `srcTy` is exactly representable in `dstTy`,
// so the conversion never rounds. Unlike APFloat::isRepresentableBy, this
// accounts for source normals that land in the destination's subnormal range
// (e.g. f8E5M2FNUZ -> f16).
bool isExactConversion(Type srcTy, Type dstTy) {
  const llvm::fltSemantics &src = cast<FloatType>(srcTy).getFloatSemantics();
  const llvm::fltSemantics &dst = cast<FloatType>(dstTy).getFloatSemantics();
  // Exponent of the smallest subnormal.
  auto minUlpExponent = [](const llvm::fltSemantics &sem) {
    return llvm::APFloat::semanticsMinExponent(sem) -
           static_cast<int>(llvm::APFloat::semanticsPrecision(sem)) + 1;
  };
  return llvm::APFloat::semanticsMaxExponent(src) <=
             llvm::APFloat::semanticsMaxExponent(dst) &&
         llvm::APFloat::semanticsPrecision(src) <=
             llvm::APFloat::semanticsPrecision(dst) &&
         minUlpExponent(src) >= minUlpExponent(dst);
}

Value fp16ToFp32(Location loc, ConversionPatternRewriter &rewriter,
                 Value value) {
  return LLVM::FPExtOp::create(rewriter, loc, f32_ty, value);
}

InFlightDiagnostic emitUnsupportedConversion(FpToFpOp op) {
  auto diag = op.emitError("Unsupported conversion from ");
  diag << getElementTypeOrSelf(op.getSrc()) << " to "
       << getElementTypeOrSelf(op.getResult());
  if (auto rounding = op.getRounding())
    diag << " with rounding mode " << stringifyRoundingMode(*rounding);
  return diag;
}

OpConversion::OpConversion(LLVMTypeConverter &typeConverter,
                           ModuleAxisInfoAnalysis &axisInfoAnalysis,
                           SelectConverter selectConverter,
                           PatternBenefit benefit)
    : ElementwiseOpConversionPattern(typeConverter, axisInfoAnalysis, benefit),
      selectConverter(std::move(selectConverter)) {}

static SmallVector<Value> convertBatch(Location loc,
                                       ConversionPatternRewriter &rewriter,
                                       MultipleOperandsRange operands,
                                       const Converter &converter) {
  size_t numInputs = std::min(converter.numElements, operands.size());
  assert(numInputs > 0 && "expected a nonempty conversion batch");
  SmallVector<Value> inputs;
  inputs.reserve(converter.numElements);
  for (size_t i = 0; i < numInputs; ++i) {
    Value input = operands[i][0];
    if (converter.prepareInput)
      input = converter.prepareInput(loc, rewriter, input);
    inputs.push_back(input);
  }
  if (numInputs < converter.numElements) {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    inputs.resize(converter.numElements, b.undef(inputs.front().getType()));
  }

  SmallVector<Value> outputs = converter.convert(loc, rewriter, inputs);
  assert(outputs.size() == inputs.size());
  outputs.resize(numInputs);
  if (converter.finishOutput)
    for (Value &output : outputs)
      output = converter.finishOutput(loc, rewriter, output);
  return outputs;
}

LogicalResult
OpConversion::matchAndRewrite(FpToFpOp op, OpAdaptor adaptor,
                              ConversionPatternRewriter &rewriter) const {
  Type srcType = getElementTypeOrSelf(op.getSrc());
  Type dstType = getElementTypeOrSelf(op.getResult());
  auto rounding = op.getRounding();
  // FP16 <-> BF16 defaults to RTNE.
  if (!rounding && ((srcType.isF16() && dstType.isBF16()) ||
                    (srcType.isBF16() && dstType.isF16())))
    rounding = RoundingMode::RTNE;

  FailureOr<Converter> converter =
      selectConverter(op, srcType, dstType, rounding);
  if (failed(converter))
    return failure();

  return rewriteElements(
      op, adaptor, rewriter,
      [&](Type, MultipleOperandsRange operands, Location loc) {
        return convertBatch(loc, rewriter, operands, *converter);
      });
}

SmallVector<Value> getFp16HighBytes(Location loc,
                                    ConversionPatternRewriter &rewriter,
                                    Value packedFp16) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned width = cast<VectorType>(packedFp16.getType()).getNumElements();
  Value bytes = b.bitcast(packedFp16, vec_ty(i8_ty, 2 * width));
  SmallVector<int32_t, 4> indices;
  for (unsigned i = 0; i < width; ++i)
    indices.push_back(2 * i + 1);
  Value highBytes = LLVM::ShuffleVectorOp::create(
      rewriter, loc, bytes, b.undef(bytes.getType()), indices);
  return unpackLLVector(loc, highBytes, rewriter);
}

} // namespace mlir::triton::gpu::fptofp

#ifndef TRITON_CONVERSION_TRITONGPUTOLLVM_FPTOFPOPTOLLVM_H
#define TRITON_CONVERSION_TRITONGPUTOLLVM_FPTOFPOPTOLLVM_H

#include "triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h"
#include <functional>

namespace mlir::triton::gpu::fptofp {

struct Converter {
  using Convert = std::function<SmallVector<Value>(
      Location, ConversionPatternRewriter &, ArrayRef<Value>)>;
  using ConvertElement =
      std::function<Value(Location, ConversionPatternRewriter &, Value)>;

  size_t numElements;
  Convert convert;
  // If present, converts live inputs before padding the resulting type.
  ConvertElement prepareInput = {};
  // If present, converts only the outputs corresponding to live inputs.
  ConvertElement finishOutput = {};
};

enum class Rounding { RTNE, RTZ, Exact };

using CvtImpl = SmallVector<Value> (*)(Location, ConversionPatternRewriter &,
                                       ArrayRef<Value>);
using ScalarCvtImpl = Value (*)(Location, ConversionPatternRewriter &, Value);

template <ScalarCvtImpl Convert>
SmallVector<Value> perElement(Location loc, ConversionPatternRewriter &rewriter,
                              ArrayRef<Value> values) {
  return llvm::map_to_vector(
      values, [&](Value value) { return Convert(loc, rewriter, value); });
}

template <CvtImpl First, CvtImpl Second>
SmallVector<Value> chain(Location loc, ConversionPatternRewriter &rewriter,
                         ArrayRef<Value> values) {
  return Second(loc, rewriter, First(loc, rewriter, values));
}

template <typename Target> struct Rule {
  using Feature = bool (Target::*)() const;

  TypeID srcTy;
  TypeID dstTy;
  Rounding rounding;
  Feature feature;
  size_t numElements;
  CvtImpl convert;
  // A profitability gate. Packs smaller than numElements are padded.
  bool needsContiguousElements;
  ScalarCvtImpl prepareInput;
  ScalarCvtImpl finishOutput;
};

template <typename Src, typename Dst, typename Target>
Rule<Target> rule(Rounding rounding, bool (Target::*feature)() const,
                  size_t numElements, CvtImpl convert,
                  bool needsContiguousElements = false,
                  ScalarCvtImpl prepareInput = nullptr,
                  ScalarCvtImpl finishOutput = nullptr) {
  return {TypeID::get<Src>(),
          TypeID::get<Dst>(),
          rounding,
          feature,
          numElements,
          convert,
          needsContiguousElements,
          prepareInput,
          finishOutput};
}

bool matchesRounding(Rounding accepted, std::optional<RoundingMode> rounding);
bool isExactConversion(Type srcTy, Type dstTy);

// Earlier rules take priority over later rules.
template <typename Target>
FailureOr<Converter> selectRule(ArrayRef<Rule<Target>> rules,
                                const Target &target, Type srcTy, Type dstTy,
                                std::optional<RoundingMode> rounding,
                                size_t contiguousElements = 1) {
  for (const auto &rule : rules) {
    if (rule.srcTy != srcTy.getTypeID() || rule.dstTy != dstTy.getTypeID() ||
        !matchesRounding(rule.rounding, rounding))
      continue;
    if (rule.feature && !(target.*rule.feature)())
      continue;
    if (rule.needsContiguousElements && contiguousElements < rule.numElements)
      continue;
    assert(
        (rule.rounding != Rounding::Exact || isExactConversion(srcTy, dstTy)) &&
        "rule accepting any rounding mode must be an exact conversion");
    return Converter{rule.numElements, rule.convert, rule.prepareInput,
                     rule.finishOutput};
  }
  return failure();
}

Value fp16ToFp32(Location loc, ConversionPatternRewriter &rewriter,
                 Value value);
InFlightDiagnostic emitUnsupportedConversion(FpToFpOp op);

class OpConversion : public ElementwiseOpConversionPattern<FpToFpOp> {
public:
  using SelectConverter = std::function<FailureOr<Converter>(
      FpToFpOp, Type, Type, std::optional<RoundingMode>)>;

  OpConversion(LLVMTypeConverter &typeConverter,
               ModuleAxisInfoAnalysis &axisInfoAnalysis,
               SelectConverter selectConverter, PatternBenefit benefit);

  LogicalResult
  matchAndRewrite(FpToFpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  SelectConverter selectConverter;
};

// OCP E5M2 occupies the high byte of the corresponding FP16 encoding.
SmallVector<Value> getFp16HighBytes(Location loc,
                                    ConversionPatternRewriter &rewriter,
                                    Value packedFp16);

} // namespace mlir::triton::gpu::fptofp

#endif

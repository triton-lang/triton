#ifndef TRITON_CONVERSION_TRITONGPUTOLLVM_FPTOFPOPTOLLVM_H
#define TRITON_CONVERSION_TRITONGPUTOLLVM_FPTOFPOPTOLLVM_H

#include "triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h"
#include <functional>

namespace mlir::triton::gpu::fptofp {

using ScalarCvtImpl = Value (*)(Location, ConversionPatternRewriter &, Value);
using CvtImpl = SmallVector<Value> (*)(Location, ConversionPatternRewriter &,
                                       ArrayRef<Value>);

// The convert callback takes numElements inputs and returns one result per
// input in order. Short batches are padded with undef.
class Converter {
public:
  using Convert = std::function<SmallVector<Value>(
      Location, ConversionPatternRewriter &, ArrayRef<Value>)>;

  Converter(size_t numElements, Convert convert,
            ScalarCvtImpl prepareInput = nullptr,
            ScalarCvtImpl finishOutput = nullptr);

  SmallVector<Value> convertBatch(Location loc,
                                  ConversionPatternRewriter &rewriter,
                                  MultipleOperandsRange operands) const;

private:
  size_t numElements;
  Convert convert;
  // Optionally converts each input before the batch is padded.
  ScalarCvtImpl prepareInput;
  // Optionally converts each result after dropping padded elements.
  ScalarCvtImpl finishOutput;
};

enum class Rounding { RTNE, RTZ, Exact };

struct ConversionSignature {
  TypeID srcTy;
  TypeID dstTy;
  Rounding rounding;

  bool matches(Type src, Type dst, std::optional<RoundingMode> mode) const;
};

// One backend implementation of a conversion and the conditions for using it.
template <typename Target> struct Rule {
  using Feature = bool (Target::*)() const;

  ConversionSignature signature;
  Feature feature;
  size_t numElements;
  CvtImpl convert;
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
  return {{TypeID::get<Src>(), TypeID::get<Dst>(), rounding},
          feature,
          numElements,
          convert,
          needsContiguousElements,
          prepareInput,
          finishOutput};
}

// Earlier rules take priority over later rules.
template <typename Target>
FailureOr<Converter> selectRule(ArrayRef<Rule<Target>> rules,
                                const Target &target, Type srcTy, Type dstTy,
                                std::optional<RoundingMode> rounding,
                                size_t contiguousElements = 1) {
  for (const auto &rule : rules) {
    if (!rule.signature.matches(srcTy, dstTy, rounding))
      continue;
    if (rule.feature && !(target.*rule.feature)())
      continue;
    if (rule.needsContiguousElements && contiguousElements < rule.numElements)
      continue;
    return Converter{rule.numElements, rule.convert, rule.prepareInput,
                     rule.finishOutput};
  }
  return failure();
}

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

InFlightDiagnostic emitUnsupportedConversion(FpToFpOp op);

// Helpers for implementing conversion rules.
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

Value fp16ToFp32(Location loc, ConversionPatternRewriter &rewriter,
                 Value value);

// OCP E5M2 occupies the high byte of the corresponding FP16 encoding.
SmallVector<Value> getFp16HighBytes(Location loc,
                                    ConversionPatternRewriter &rewriter,
                                    Value packedFp16);

} // namespace mlir::triton::gpu::fptofp

#endif

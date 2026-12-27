#ifndef TRITON_CONVERSION_TRITONGPUTOLLVM_FPTOFPOPTOLLVM_H
#define TRITON_CONVERSION_TRITONGPUTOLLVM_FPTOFPOPTOLLVM_H

#include "triton/Conversion/TritonGPUToLLVM/ElementwiseOpToLLVMBase.h"
#include <optional>

namespace mlir::triton::gpu::fptofp {

using ScalarCvtImpl = Value (*)(Location, ConversionPatternRewriter &, Value);
using CvtImpl = SmallVector<Value> (*)(Location, ConversionPatternRewriter &,
                                       ArrayRef<Value>);

// The convert callback takes numElements inputs and returns one result per
// input in order. Short batches are padded with undef.
struct Converter {
  size_t numElements;
  CvtImpl convert;
  // Optionally converts each input before the batch is padded.
  ScalarCvtImpl prepareInput = nullptr;
  // Optionally converts each result after dropping padded elements.
  ScalarCvtImpl finishOutput = nullptr;

  SmallVector<Value> convertBatch(Location loc,
                                  ConversionPatternRewriter &rewriter,
                                  MultipleOperandsRange operands) const;
};

struct ConversionSignature {
  TypeID srcTy;
  TypeID dstTy;
  // Exact conversions accept any rounding mode and leave this field empty.
  std::optional<RoundingMode> requiredRounding;

  bool matches(Type src, Type dst, std::optional<RoundingMode> mode) const;
};

// Wrapper class to pack a converter with it's required conversion signature and
// required target features.
template <typename Target> struct Rule {
  using Feature = bool (Target::*)() const;

  ConversionSignature signature;
  Feature requiredFeature;
  size_t minContiguousElements;
  Converter converter;
};

struct RuleOptions {
  // Prefer this rule only when a full batch is contiguous.
  bool needsContiguousElements = false;
  ScalarCvtImpl prepareInput = nullptr;
  ScalarCvtImpl finishOutput = nullptr;
};

// Convenience builder for a Rule.
template <typename Src, typename Dst, typename Target>
Rule<Target> rule(std::optional<RoundingMode> rounding,
                  bool (Target::*requiredFeature)() const, size_t numElements,
                  CvtImpl convert, RuleOptions options = {}) {
  return {{TypeID::get<Src>(), TypeID::get<Dst>(), rounding},
          requiredFeature,
          options.needsContiguousElements ? numElements : 0,
          {numElements, convert, options.prepareInput, options.finishOutput}};
}

class OpConversion : public ElementwiseOpConversionPattern<FpToFpOp> {
public:
  using ElementwiseOpConversionPattern::ElementwiseOpConversionPattern;

  LogicalResult
  matchAndRewrite(FpToFpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final;

protected:
  // Earlier rules take priority over later rules.
  template <typename Target>
  static FailureOr<Converter>
  selectRule(FpToFpOp op, ArrayRef<Rule<Target>> rules, const Target &target,
             size_t contiguousElements = 1) {
    Type src = getElementTypeOrSelf(op.getSrc());
    Type dst = getElementTypeOrSelf(op.getResult());
    auto rounding = op.getRounding();

    for (const auto &rule : rules) {
      if (!rule.signature.matches(src, dst, rounding))
        continue;
      if (rule.requiredFeature && !(target.*rule.requiredFeature)())
        continue;
      if (contiguousElements < rule.minContiguousElements)
        continue;
      return rule.converter;
    }
    return emitUnsupportedConversion(op);
  }

private:
  virtual FailureOr<Converter> selectConverter(FpToFpOp op) const = 0;
  static InFlightDiagnostic emitUnsupportedConversion(FpToFpOp op);
};

// Helpers for implementing conversion rules.
template <ScalarCvtImpl Convert>
SmallVector<Value> perElement(Location loc, ConversionPatternRewriter &rewriter,
                              ArrayRef<Value> values) {
  return llvm::map_to_vector(
      values, [&](Value value) { return Convert(loc, rewriter, value); });
}

Value fp16ToFp32(Location loc, ConversionPatternRewriter &rewriter,
                 Value value);

SmallVector<Value> getFp16HighBytes(Location loc,
                                    ConversionPatternRewriter &rewriter,
                                    Value packedFp16);

} // namespace mlir::triton::gpu::fptofp

#endif

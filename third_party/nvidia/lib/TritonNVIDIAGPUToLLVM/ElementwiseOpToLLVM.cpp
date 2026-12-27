#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonNVIDIAGPUToLLVM/AtomicPTXBuilder.h"
#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"
#include "Utility.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Support/LLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/FpToFpOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include <type_traits>

using namespace mlir::triton::gpu;

namespace mlir::triton {

namespace gpu {
namespace {

// The caller has proved that every FP32 value is exactly representable in BF16.
static SmallVector<Value>
truncateExactFp32ToBf16(Location loc, ConversionPatternRewriter &rewriter,
                        Value input) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  if (input.getType().isF32()) {
    Value bits = b.bitcast(input, i32_ty);
    Value highHalf = b.trunc(i16_ty, b.lshr(bits, b.i32_val(16)));
    return {b.bitcast(highHalf, bf16_ty)};
  }
  Value halves = b.bitcast(input, vec_ty(i16_ty, 8));
  Value highHalves = LLVM::ShuffleVectorOp::create(
      rewriter, loc, halves, b.undef(halves.getType()),
      ArrayRef<int32_t>{1, 3, 5, 7});
  return unpackLLVector(loc, b.bitcast(highHalves, vec_ty(bf16_ty, 4)),
                        rewriter);
}

// Keep the bit-trick conversion on SM90+, where cvt has low throughput, while
// exposing its arithmetic to LLVM's known-bits optimizations.
static SmallVector<Value> convertS8ToBf16(Location loc,
                                          ConversionPatternRewriter &rewriter,
                                          ArrayRef<Value> values) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  // Unpack to shifted bf16.
  Value input = packLLVector(loc, values, rewriter);
  Value exponent = b.i8_val(0x43);
  Value exponents =
      packLLVector(loc, {exponent, exponent, exponent, exponent}, rewriter);
  Value bytes =
      LLVM::ShuffleVectorOp::create(rewriter, loc, input, exponents,
                                    ArrayRef<int32_t>{0, 4, 1, 4, 2, 4, 3, 4});
  Value bits = b.bitcast(bytes, vec_ty(i16_ty, 4));
  // Zero the least exp bit.
  Value mantissaMask = b.i16_val(0xff7f);
  Value lhsMask = packLLVector(
      loc, {mantissaMask, mantissaMask, mantissaMask, mantissaMask}, rewriter);
  Value lhs = b.bitcast(b.and_(bits, lhsMask), vec_ty(bf16_ty, 4));
  // Zero the mantissa.
  Value exponentMask = b.i16_val(0xff80);
  Value rhsMask = packLLVector(
      loc, {exponentMask, exponentMask, exponentMask, exponentMask}, rewriter);
  Value rhs = b.bitcast(b.and_(bits, rhsMask), vec_ty(bf16_ty, 4));
  // Subtract the offset.
  Value converted = LLVM::FSubOp::create(rewriter, loc, lhs, rhs);
  return unpackLLVector(loc, converted, rewriter);
}

template <bool toFp16> static constexpr fptofp::CvtImpl makeE5M2F16Converter() {
  return [](Location loc, ConversionPatternRewriter &rewriter,
            ArrayRef<Value> values) -> SmallVector<Value> {
    assert(values.size() == 4 && "expected four packed elements");
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value input = packLLVector(loc, values, rewriter);
    Value result;
    if constexpr (toFp16) {
      // E5M2 occupies the high byte of the corresponding FP16 value.
      Value zero = b.bitcast(b.i32_val(0), vec_ty(i8_ty, 4));
      result = LLVM::ShuffleVectorOp::create(
          rewriter, loc, input, zero,
          ArrayRef<int32_t>{4, 0, 4, 1, 4, 2, 4, 3});
      result = b.bitcast(result, vec_ty(f16_ty, 4));
    } else {
      return fptofp::getFp16HighBytes(loc, rewriter, input);
    }
    return unpackLLVector(loc, result, rewriter);
  };
}

static SmallVector<Value>
convertF16ToE5M2RtzPacked(Location loc, ConversionPatternRewriter &rewriter,
                          ArrayRef<Value> values) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value input =
      b.bitcast(packLLVector(loc, values, rewriter), vec_ty(i32_ty, 2));
  // Keep the four high bytes packed for strided stores on SM90+.
  Value result = LLVM::NVIDIA::permute(
      loc, rewriter, b.extract_element(input, b.i32_val(0)),
      b.extract_element(input, b.i32_val(1)), b.i32_val(0x7531));
  return unpackLLVector(loc, b.bitcast(result, vec_ty(i8_ty, 4)), rewriter);
}

template <bool fromFp32>
static constexpr fptofp::CvtImpl makeSoftwareE5M2Converter() {
  return [](Location loc, ConversionPatternRewriter &rewriter,
            ArrayRef<Value> values) -> SmallVector<Value> {
    assert(values.size() == 4 && "expected four packed elements");
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    SmallVector<Value> rounded;
    for (int i = 0; i < 2; ++i) {
      Value halves;
      if constexpr (fromFp32) {
        SmallVector<Value> inputs;
        for (Value value : values.slice(2 * i, 2)) {
          // Preserve which side of an E5M2 midpoint the FP32 input lies on
          // before truncating to FP16. Every midpoint has 20 low zero bits,
          // and FP16 truncation discards at most 16 bits at these midpoints.
          Value bits = b.bitcast(value, i32_ty);
          Value sticky =
              b.and_(b.add(bits, b.i32_val(0xffff)), b.i32_val(0x10000));
          inputs.push_back(b.bitcast(b.or_(bits, sticky), f32_ty));
        }
        halves = NVVM::ConvertF32x2ToF16x2Op::create(
            rewriter, loc, vec_ty(f16_ty, 2), inputs[1], inputs[0], Value(),
            NVVM::FPRoundingMode::RZ, NVVM::SaturationMode::NONE, false);
      } else {
        halves = packLLVector(loc, values.slice(2 * i, 2), rewriter);
      }
      Value bits = b.bitcast(halves, i32_ty);
      Value magnitude = b.and_(bits, b.i32_val(0x7fff7fff));

      // LLVM comparisons need separate predicate-to-mask conversions. Packed
      // set.nan returns 1.0 per NaN lane, restoring NaNs after the numeric
      // clamp.
      PTXBuilder builder;
      auto *nan = builder.newOperand("=r");
      auto *input = builder.newOperand(magnitude, "r");
      (*builder.create("set.nan.f16x2.f16x2"))(nan, input, input);
      Value nanBits = builder.launch(rewriter, loc, i32_ty, false);
      Value maximum = b.bitcast(b.i32_val(0x7b007b00), vec_ty(f16_ty, 2));
      Value clamped = LLVM::createLLVMIntrinsicCallOp(
                          rewriter, loc, "llvm.minimumnum", vec_ty(f16_ty, 2),
                          {b.bitcast(magnitude, vec_ty(f16_ty, 2)), maximum})
                          .getResult(0);
      magnitude = b.bitcast(clamped, i32_ty);
      // Saturation prevents either rounding addition from carrying across
      // lanes.
      Value lsb =
          b.and_(b.lshr(magnitude, b.i32_val(8)), b.i32_val(0x00010001));
      magnitude = b.add(b.add(magnitude, b.i32_val(0x007f007f)), lsb);
      magnitude = b.or_(magnitude, nanBits);
      Value signedHalves = LLVM::CopySignOp::create(
          rewriter, loc, vec_ty(f16_ty, 2),
          b.bitcast(magnitude, vec_ty(f16_ty, 2)), halves);
      rounded.push_back(b.bitcast(signedHalves, i32_ty));
    }
    Value bytes =
        b.bitcast(packLLVector(loc, rounded, rewriter), vec_ty(i8_ty, 8));
    Value result = LLVM::ShuffleVectorOp::create(rewriter, loc, bytes,
                                                 b.undef(bytes.getType()),
                                                 ArrayRef<int32_t>{1, 3, 5, 7});
    return unpackLLVector(loc, result, rewriter);
  };
}

template <typename Src, typename Dst,
          bool useFp32 = std::is_same_v<Src, Float32Type>>
static constexpr fptofp::CvtImpl makeNativeFp8Converter() {
  return [](Location loc, ConversionPatternRewriter &rewriter,
            ArrayRef<Value> values) -> SmallVector<Value> {
    Type srcTy = Src::get(rewriter.getContext());
    Type dstTy = Dst::get(rewriter.getContext());
    assert(values.size() == 2 && "expected a packed conversion");
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value result;
    if (useFp32) {
      Value lo = values[0];
      Value hi = values[1];
      if (!srcTy.isF32()) {
        lo = b.fpext(f32_ty, lo);
        hi = b.fpext(f32_ty, hi);
      }
      // The first scalar operand fills the high half of the packed result.
      result = NVVM::ConvertF32x2ToF8x2Op::create(
          rewriter, loc, vec_ty(i8_ty, 2), hi, lo, NVVM::FPRoundingMode::RN,
          NVVM::SaturationMode::SATFINITE, false, dstTy);
    } else {
      Value packed = packLLVector(loc, values, rewriter);
      if (srcTy.isF16()) {
        result = NVVM::ConvertF16x2ToF8x2Op::create(
            rewriter, loc, vec_ty(i8_ty, 2), packed, false, dstTy);
      } else if (srcTy.isBF16()) {
        result = NVVM::ConvertBF16x2ToF8x2Op::create(
            rewriter, loc, vec_ty(i8_ty, 2), packed, NVVM::FPRoundingMode::RN,
            NVVM::SaturationMode::SATFINITE, false, dstTy);
      } else {
        result = NVVM::ConvertF8x2ToF16x2Op::create(
            rewriter, loc, vec_ty(f16_ty, 2), packed, srcTy, false);
      }
    }
    return unpackLLVector(loc, result, rewriter);
  };
}

static StringRef stringifyLLVMRoundingMode(triton::RoundingMode rounding) {
  // clang-format off
  switch (rounding) {
  case triton::RoundingMode::RTNE: return "round.tonearest";
  case triton::RoundingMode::RTZ: return "round.towardzero";
  }
  // clang-format on
  llvm_unreachable("unknown rounding mode");
}

// Keep the rounding mode visible to LLVM so it can select native conversions
// and fold an f32 intermediate in f16 <-> bf16 conversions.
static Value convertFpTrunc(Location loc, ConversionPatternRewriter &rewriter,
                            Type dstType, Value value,
                            triton::RoundingMode rounding) {
  StringRef mode = stringifyLLVMRoundingMode(rounding);
  Value metadata = LLVM::MetadataAsValueOp::create(
      rewriter, loc,
      LLVM::MDStringAttr::get(rewriter.getContext(),
                              rewriter.getStringAttr(mode)));
  return LLVM::createLLVMIntrinsicCallOp(rewriter, loc, "llvm.fptrunc.round",
                                         dstType, {value, metadata})
      .getResult(0);
}

// BF16 is exact in FP16 throughout E5M2's nonzero rounding range.
static Value bf16ToFp16ForE5M2(Location loc,
                               ConversionPatternRewriter &rewriter,
                               Value value) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return convertFpTrunc(loc, rewriter, f16_ty, b.fpext(f32_ty, value),
                        RoundingMode::RTNE);
}

static SmallVector<Value> identityCast(Location, ConversionPatternRewriter &,
                                       ArrayRef<Value> values) {
  return {values.front()};
}

template <typename Dst>
static Value extendTo(Location loc, ConversionPatternRewriter &rewriter,
                      Value value) {
  return LLVM::FPExtOp::create(rewriter, loc, Dst::get(rewriter.getContext()),
                               value);
}

template <typename Dst, RoundingMode mode>
static Value truncateTo(Location loc, ConversionPatternRewriter &rewriter,
                        Value value) {
  return convertFpTrunc(loc, rewriter, Dst::get(rewriter.getContext()), value,
                        mode);
}

static SmallVector<Value>
convertSoftwareE5M2ToBf16(Location loc, ConversionPatternRewriter &rewriter,
                          ArrayRef<Value> values) {
  auto convert = makeE5M2F16Converter<true>();
  auto halves = convert(loc, rewriter, values);
  Value widened = LLVM::FPExtOp::create(rewriter, loc, vec_ty(f32_ty, 4),
                                        packLLVector(loc, halves, rewriter));
  return truncateExactFp32ToBf16(loc, rewriter, widened);
}

template <typename Src, bool hasPackedBf16>
static SmallVector<Value>
convertNativeFp8ToBf16(Location loc, ConversionPatternRewriter &rewriter,
                       ArrayRef<Value> values) {
  if constexpr (hasPackedBf16) {
    // An omitted scale factor supplies 1.0 for both elements.
    Value packed = NVVM::ConvertF8x2ToBF16x2Op::create(
        rewriter, loc, vec_ty(bf16_ty, 2), packLLVector(loc, values, rewriter),
        Value(), Src::get(rewriter.getContext()), NVVM::SaturationMode::NONE,
        false);
    return unpackLLVector(loc, packed, rewriter);
  }
  auto convert = makeNativeFp8Converter<Src, Float16Type>();
  auto halves = convert(loc, rewriter, values);
  for (Value &value : halves) {
    Value widened = fptofp::fp16ToFp32(loc, rewriter, value);
    value = convertFpTrunc(loc, rewriter, bf16_ty, widened, RoundingMode::RTNE);
  }
  return halves;
}

// Use packed conversions where the target supports them.
class FpToFpOpConversion : public fptofp::OpConversion {
public:
  FpToFpOpConversion(LLVMTypeConverter &typeConverter,
                     ModuleAxisInfoAnalysis &axisInfoAnalysis,
                     int computeCapability, int ptxVersion,
                     PatternBenefit benefit)
      : OpConversion(typeConverter, axisInfoAnalysis, benefit),
        computeCapability(computeCapability), ptxVersion(ptxVersion) {}

private:
  FailureOr<fptofp::Converter> selectConverter(FpToFpOp op) const override {
    if (!supportsPackedFp8() &&
        (isa<Float8E4M3FNType>(getElementTypeOrSelf(op.getSrc())) ||
         isa<Float8E4M3FNType>(getElementTypeOrSelf(op.getResult())))) {
      return op.emitError("Conversion from/to f8e4m3nv is only supported "
                          "on compute capability >= 89");
    }
    return selectRule(op, getConversionRules(), *this);
  }

  bool supportsF64ToBf16() const { return computeCapability >= 90; }
  bool supportsPackedFp8() const { return computeCapability >= 89; }
  bool supportsPackedRtzStore() const { return computeCapability >= 90; }
  // PTX 9.2 supports both directions of the direct BF16 conversion.
  bool supportsPackedBf16() const {
    return computeCapability >= 100 && ptxVersion >= 92;
  }

  using Rule = fptofp::Rule<FpToFpOpConversion>;

  template <typename Src, typename Dst, RoundingMode mode>
  static Rule truncRule(Rule::Feature feature,
                        fptofp::ScalarCvtImpl prepareInput = nullptr) {
    return fptofp::rule<Src, Dst>(mode, feature, 1,
                                  fptofp::perElement<truncateTo<Dst, mode>>,
                                  {.prepareInput = prepareInput});
  }

  static ArrayRef<Rule> getConversionRules() {
    using F64 = Float64Type;
    using F32 = Float32Type;
    using F16 = Float16Type;
    using BF16 = BFloat16Type;
    using E4M3 = Float8E4M3FNType;
    using E5M2 = Float8E5M2Type;
    constexpr Rule::Feature Always = nullptr;
    constexpr auto Packed = &FpToFpOpConversion::supportsPackedFp8;
    constexpr auto PackedBf16 = &FpToFpOpConversion::supportsPackedBf16;
    constexpr auto PackedRtz = &FpToFpOpConversion::supportsPackedRtzStore;
    constexpr auto F64ToBf16 = &FpToFpOpConversion::supportsF64ToBf16;
    constexpr auto Exact = std::nullopt;
    using fptofp::perElement;
    using fptofp::rule;
    using enum RoundingMode;

    static const Rule rules[] = {
        rule<F16, E4M3>(RTNE, Packed, 2, makeNativeFp8Converter<F16, E4M3>()),
        rule<F16, E5M2>(RTNE, Packed, 2, makeNativeFp8Converter<F16, E5M2>()),
        rule<F16, E5M2>(RTNE, Always, 4, makeSoftwareE5M2Converter<false>()),
        rule<F32, E4M3>(RTNE, Packed, 2, makeNativeFp8Converter<F32, E4M3>()),
        rule<F32, E5M2>(RTNE, Packed, 2, makeNativeFp8Converter<F32, E5M2>()),
        rule<F32, E5M2>(RTNE, Always, 4, makeSoftwareE5M2Converter<true>()),
        rule<F32, E5M2>(RTZ, PackedRtz, 4, convertF16ToE5M2RtzPacked,
                        {.prepareInput = truncateTo<F16, RTZ>}),
        rule<F32, E5M2>(RTZ, Always, 4, makeE5M2F16Converter<false>(),
                        {.prepareInput = truncateTo<F16, RTZ>}),
        rule<BF16, E4M3>(RTNE, PackedBf16, 2,
                         makeNativeFp8Converter<BF16, E4M3>()),
        rule<BF16, E4M3>(RTNE, Packed, 2,
                         makeNativeFp8Converter<BF16, E4M3, true>()),
        rule<BF16, E5M2>(RTNE, PackedBf16, 2,
                         makeNativeFp8Converter<BF16, E5M2>()),
        rule<BF16, E5M2>(RTNE, Packed, 2,
                         makeNativeFp8Converter<BF16, E5M2, true>()),
        rule<BF16, E5M2>(RTNE, Always, 4, makeSoftwareE5M2Converter<false>(),
                         {.prepareInput = bf16ToFp16ForE5M2}),

        rule<E4M3, F16>(Exact, Packed, 2, makeNativeFp8Converter<E4M3, F16>()),
        rule<E5M2, F16>(Exact, Packed, 2, makeNativeFp8Converter<E5M2, F16>()),
        rule<E5M2, F16>(Exact, Always, 4, makeE5M2F16Converter<true>()),
        rule<E4M3, F32>(Exact, Packed, 2, makeNativeFp8Converter<E4M3, F16>(),
                        {.finishOutput = fptofp::fp16ToFp32}),
        rule<E5M2, F32>(Exact, Packed, 2, makeNativeFp8Converter<E5M2, F16>(),
                        {.finishOutput = fptofp::fp16ToFp32}),
        rule<E5M2, F32>(Exact, Always, 4, makeE5M2F16Converter<true>(),
                        {.finishOutput = fptofp::fp16ToFp32}),

        rule<E4M3, BF16>(Exact, PackedBf16, 2,
                         convertNativeFp8ToBf16<E4M3, true>),
        rule<E4M3, BF16>(Exact, Packed, 2, convertNativeFp8ToBf16<E4M3, false>),
        rule<E5M2, BF16>(Exact, PackedBf16, 2,
                         convertNativeFp8ToBf16<E5M2, true>),
        rule<E5M2, BF16>(Exact, Packed, 2, convertNativeFp8ToBf16<E5M2, false>),
        rule<E5M2, BF16>(Exact, Always, 4, convertSoftwareE5M2ToBf16),

        rule<F16, F16>(Exact, Always, 1, identityCast),
        rule<BF16, BF16>(Exact, Always, 1, identityCast),
        rule<F32, F32>(Exact, Always, 1, identityCast),
        rule<F64, F64>(Exact, Always, 1, identityCast),

        rule<F16, F32>(Exact, Always, 1, perElement<fptofp::fp16ToFp32>),
        rule<BF16, F32>(Exact, Always, 1, perElement<extendTo<F32>>),
        rule<F16, F64>(Exact, Always, 1, perElement<extendTo<F64>>),
        rule<BF16, F64>(Exact, Always, 1, perElement<extendTo<F64>>),
        rule<F32, F64>(Exact, Always, 1, perElement<extendTo<F64>>),

        // LLVM casts require different bit widths. Expose the F32 intermediate
        // so NVPTX can select a direct F16 <-> BF16 conversion.
        truncRule<F16, BF16, RTNE>(Always, fptofp::fp16ToFp32),
        truncRule<F16, BF16, RTZ>(Always, fptofp::fp16ToFp32),
        truncRule<BF16, F16, RTNE>(Always, extendTo<F32>),
        truncRule<BF16, F16, RTZ>(Always, extendTo<F32>),

        truncRule<F32, F16, RTNE>(Always),
        truncRule<F32, F16, RTZ>(Always),
        truncRule<F32, BF16, RTNE>(Always),
        truncRule<F32, BF16, RTZ>(Always),
        truncRule<F64, F32, RTNE>(Always),
        truncRule<F64, F32, RTZ>(Always),
        truncRule<F64, F16, RTNE>(Always),
        truncRule<F64, F16, RTZ>(Always),
        truncRule<F64, BF16, RTNE>(Always),
        truncRule<F64, BF16, RTZ>(F64ToBf16),
        // Before SM90, RTZ can go through F32 because it represents every BF16
        // value exactly. NVPTX expands RTNE without double rounding.
        truncRule<F64, BF16, RTZ>(Always, truncateTo<F32, RTZ>),
    };
    return rules;
  }

  int computeCapability;
  int ptxVersion;
};

struct ExtFOpConversion
    : ElementwiseOpConversionBase<arith::ExtFOp, ExtFOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::ExtFOp, ExtFOpConversion>;
  using OpAdaptor = typename Base::OpAdaptor;

  explicit ExtFOpConversion(LLVMTypeConverter &typeConverter,
                            ModuleAxisInfoAnalysis &axisAnalysisPass,
                            int computeCapability,
                            PatternBenefit benefit = patternBenefitDefault)
      : Base(typeConverter, axisAnalysisPass, benefit),
        computeCapability(computeCapability) {}

  SmallVector<Value> createDestOps(arith::ExtFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    // Keep FPExt on Blackwell so LLVM can select mixed BF16 arithmetic.
    if (computeCapability < 100 && elemTy.isF32() &&
        getElementTypeOrSelf(op.getIn()).isBF16()) {
      auto b = TritonLLVMOpBuilder(loc, rewriter);
      Value bits = b.zext(i32_ty, b.bitcast(operands[0][0], i16_ty));
      return {b.bitcast(b.shl(bits, b.i32_val(16)), f32_ty)};
    }
    return {LLVM::FPExtOp::create(rewriter, loc, elemTy, operands[0],
                                  adaptor.getAttributes().getValue())};
  }

private:
  int computeCapability;
};

struct FDivOpConversion
    : ElementwiseOpConversionBase<arith::DivFOp, FDivOpConversion> {
  using Base = ElementwiseOpConversionBase<arith::DivFOp, FDivOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(arith::DivFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    if (!elemTy.isF32() && !elemTy.isF64())
      llvm::report_fatal_error("Unsupported bitwidth");
    return {NVVM::DivFOp::create(
        rewriter, loc, elemTy, operands[0][0], operands[0][1],
        elemTy.isF32() ? NVVM::FPRoundingMode::NONE : NVVM::FPRoundingMode::RN,
        /*ftz=*/false, /*approx=*/false, /*full=*/elemTy.isF32())};
  }
};

struct FmaOpConversion
    : ElementwiseOpConversionBase<math::FmaOp, FmaOpConversion> {
  using Base = ElementwiseOpConversionBase<math::FmaOp, FmaOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::FmaOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    std::optional<arith::RoundingMode> rounding = op.getRoundingmode();
    if (!rounding.has_value() ||
        rounding.value() == arith::RoundingMode::to_nearest_even) {
      return {LLVM::FMAOp::create(rewriter, loc, elemTy, operands[0][0],
                                  operands[0][1], operands[0][2])};
    }
    // The NVPTX backend ignores the rounding mode of the constrained FMA
    // intrinsic (it always emits fma.rn), so use the NVVM operation, which
    // carries the rounding mode into PTX (fma.rz/fma.rm/fma.rp).
    NVVM::FPRoundingMode nvvmRounding;
    switch (rounding.value()) {
    case arith::RoundingMode::toward_zero:
      nvvmRounding = NVVM::FPRoundingMode::RZ;
      break;
    case arith::RoundingMode::downward:
      nvvmRounding = NVVM::FPRoundingMode::RM;
      break;
    case arith::RoundingMode::upward:
      nvvmRounding = NVVM::FPRoundingMode::RP;
      break;
    default:
      return {};
    }
    return {NVVM::FmaOp::create(rewriter, loc, elemTy, operands[0][0],
                                operands[0][1], operands[0][2], nvvmRounding)};
  }
};

template <typename SourceOp>
struct IntToFPOpConversion
    : ElementwiseOpConversionBase<SourceOp, IntToFPOpConversion<SourceOp>> {
  using Base =
      ElementwiseOpConversionBase<SourceOp, IntToFPOpConversion<SourceOp>>;
  using OpAdaptor = typename Base::OpAdaptor;
  static constexpr bool isSigned = std::is_same_v<SourceOp, arith::SIToFPOp>;
  using DestOp = std::conditional_t<isSigned, LLVM::SIToFPOp, LLVM::UIToFPOp>;

  explicit IntToFPOpConversion(LLVMTypeConverter &typeConverter,
                               ModuleAxisInfoAnalysis &axisAnalysisPass,
                               int computeCapability,
                               PatternBenefit benefit = patternBenefitDefault)
      : Base(typeConverter, axisAnalysisPass, benefit),
        computeCapability(computeCapability) {}

  SmallVector<Value> createDestOps(SourceOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Type inElemTy = getElementTypeOrSelf(op.getIn());
    Type outElemTy = getElementTypeOrSelf(op.getOut());
    // BF16 selects increase register use on SM8x.
    bool useBf16Select = outElemTy.isBF16() &&
                         (computeCapability < 80 || computeCapability >= 90);
    if (inElemTy.isInteger(1) && (outElemTy.isF16() || useBf16Select)) {
      // Signed i1 represents 0 or -1; select the exact floating-point values.
      Value one = LLVM::ConstantOp::create(
          rewriter, loc, elemTy,
          rewriter.getFloatAttr(elemTy, isSigned ? -1.0 : 1.0));
      Value zero = LLVM::ConstantOp::create(rewriter, loc, elemTy,
                                            rewriter.getFloatAttr(elemTy, 0.0));
      return {LLVM::SelectOp::create(rewriter, loc, operands[0][0], one, zero)};
    }
    if (isSigned && outElemTy.isBF16() && inElemTy.isInteger(8) &&
        (operands.size() >= 4 || computeCapability >= 90)) {
      // Every signed byte is exact in BF16, so no rounding is needed.
      if (operands.size() < 4) {
        Value converted =
            LLVM::SIToFPOp::create(rewriter, loc, f32_ty, operands[0][0]);
        return truncateExactFp32ToBf16(loc, rewriter, converted);
      }
      SmallVector<Value> inVals = {operands[0][0], operands[1][0],
                                   operands[2][0], operands[3][0]};
      if (computeCapability >= 90)
        return convertS8ToBf16(loc, rewriter, inVals);
      Value converted =
          LLVM::SIToFPOp::create(rewriter, loc, vec_ty(f32_ty, 4),
                                 packLLVector(loc, inVals, rewriter));
      return truncateExactFp32ToBf16(loc, rewriter, converted);
    }
    auto result = DestOp::create(rewriter, loc, elemTy, operands[0],
                                 adaptor.getAttributes().getValue());
    if constexpr (!isSigned)
      result.setNonNeg(adaptor.getNonNeg());
    return {result};
  }

private:
  int computeCapability;
};

// Preserve native narrow EX2 operations as scalar LLVM intrinsics. Let the
// target-aware LLVM vectorizer decide whether pairing them is profitable.
struct Exp2OpConversion
    : ElementwiseOpConversionBase<math::Exp2Op, Exp2OpConversion> {
  using Base = ElementwiseOpConversionBase<math::Exp2Op, Exp2OpConversion>;
  using Adaptor = typename Base::OpAdaptor;

  Exp2OpConversion(LLVMTypeConverter &typeConverter,
                   ModuleAxisInfoAnalysis &axisAnalysisPass,
                   int computeCapability, PatternBenefit benefit)
      : Base(typeConverter, axisAnalysisPass, benefit),
        computeCapability(computeCapability) {}

  SmallVector<Value> createDestOps(math::Exp2Op op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elementType,
                                   MultipleOperandsRange operands,
                                   Location loc) const {
    if ((!elementType.isF16() || computeCapability < 75) &&
        (!elementType.isBF16() || computeCapability < 90))
      return {};
    return {LLVM::Exp2Op::create(rewriter, loc, elementType, operands[0][0])};
  }

private:
  int computeCapability;
};

struct ExpOpConversionApprox
    : ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox> {
  using Base = ElementwiseOpConversionBase<math::ExpOp, ExpOpConversionApprox>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  SmallVector<Value> createDestOps(math::ExpOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // For non-FP32 input, call __nv_expf for higher-precision calculation
    if (getIntOrFloatOrPtrBitWidth(elemTy) != 32)
      return {};

    const double log2e = 1.4426950408889634;
    Value prod = b.fmul(f32_ty, operands[0][0], b.f32_val(log2e));

    return {NVVM::Ex2Op::create(rewriter, loc, f32_ty, prod, /*ftz=*/false)};
  }
};

struct PackedArithOpConversion
    : ConvertOpToLLVMPattern<nvidia_gpu::PackedArithOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(nvidia_gpu::PackedArithOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto tensorType = op.getResult().getType();
    auto spec = nvidia_gpu::getPackedArithInstructionSpec(op);
    const auto &resultInfo = *spec.result;
    unsigned packWidth = resultInfo.lanes;
    bool isHomogeneousFloat = spec.operandSuffixes == 0;
    SmallVector<SmallVector<Value>> operandValues;
    for (Value operand : adaptor.getOperands())
      operandValues.push_back(
          unpackUniqueTensorElements(loc, operand, rewriter));
    unsigned packCount =
        operandValues.front().size() / spec.operands.front()->storageLanes();

    Type resultRegisterType = int_ty(resultInfo.registerBits);
    Type resultVectorType =
        vec_ty(getTypeConverter()->convertType(tensorType.getElementType()),
               packWidth);
    TritonLLVMOpBuilder b(loc, rewriter);
    SmallVector<Value> packedResults;
    packedResults.reserve(packCount * packWidth);
    for (unsigned packIndex = 0; packIndex < packCount; ++packIndex) {
      SmallVector<Value> packedOperands;
      for (auto [index, values] : llvm::enumerate(operandValues)) {
        const auto &info = *spec.operands[index];
        unsigned width = info.storageLanes();
        auto lanes = ArrayRef(values).slice(packIndex * width, width);
        packedOperands.push_back(packLLVector(loc, lanes, rewriter));
      }
      Value resultVector;
      if (isHomogeneousFloat) {
        switch (op.getOpKind()) {
        case nvidia_gpu::PackedArithOpKind::ADD:
          resultVector =
              LLVM::FAddOp::create(rewriter, loc, resultVectorType,
                                   packedOperands[0], packedOperands[1]);
          break;
        case nvidia_gpu::PackedArithOpKind::SUB:
          resultVector =
              LLVM::FSubOp::create(rewriter, loc, resultVectorType,
                                   packedOperands[0], packedOperands[1]);
          break;
        case nvidia_gpu::PackedArithOpKind::MUL:
          resultVector =
              LLVM::FMulOp::create(rewriter, loc, resultVectorType,
                                   packedOperands[0], packedOperands[1]);
          break;
        case nvidia_gpu::PackedArithOpKind::FMA:
          // Keep FP32 FMA opaque so sinking cannot extend the lifetime of
          // contiguous TMEM register tuples and cause spills.
          if (resultInfo.suffix == "f32x2")
            break;
          resultVector = LLVM::FMAOp::create(
              rewriter, loc, resultVectorType, packedOperands[0],
              packedOperands[1], packedOperands[2]);
          break;
        case nvidia_gpu::PackedArithOpKind::MIN:
        case nvidia_gpu::PackedArithOpKind::MAX: {
          StringRef name = op.getOpKind() == nvidia_gpu::PackedArithOpKind::MIN
                               ? "llvm.minimumnum"
                               : "llvm.maximumnum";
          // Preserve numeric results for sNaNs and the ordering of signed
          // zeros.
          resultVector =
              LLVM::createLLVMIntrinsicCallOp(rewriter, loc, name,
                                              resultVectorType, packedOperands)
                  .getResult(0);
          break;
        }
        default:
          break;
        }
      }
      if (!resultVector) {
        PTXBuilder ptxBuilder;
        SmallVector<PTXBuilder::Operand *> asmOperands;
        asmOperands.push_back(ptxBuilder.newOperand(
            "=" +
            NVIDIA::getPtxRegisterSizeCode(resultInfo.registerBits, false)));
        for (auto [index, packed] : llvm::enumerate(packedOperands)) {
          unsigned bits = spec.operands[index]->registerBits;
          asmOperands.push_back(ptxBuilder.newOperand(
              b.bitcast(packed, int_ty(bits)),
              NVIDIA::getPtxRegisterSizeCode(bits, false)));
        }
        auto &instruction = *ptxBuilder.create(
            stringifyPackedArithOpKind(op.getOpKind()).str());
        instruction.o(spec.modifiers.str(), !spec.modifiers.empty())
            .o(resultInfo.suffix.str());
        for (const auto *info :
             ArrayRef(spec.operands).take_front(spec.operandSuffixes))
          instruction.o(info->suffix.str());
        instruction(asmOperands);

        Value packedResult =
            ptxBuilder.launch(rewriter, loc, resultRegisterType,
                              /*hasSideEffect=*/false);
        resultVector = b.bitcast(packedResult, resultVectorType);
      }
      llvm::append_range(packedResults,
                         unpackLLVector(loc, resultVector, rewriter));
    }

    rewriter.replaceOp(op, packUniqueTensorElements(loc, getTypeConverter(),
                                                    packedResults, rewriter,
                                                    tensorType));
    return success();
  }
};

struct ClampFOpConversion
    : ElementwiseOpConversionBase<ClampFOp, ClampFOpConversion> {
  using Base = ElementwiseOpConversionBase<ClampFOp, ClampFOpConversion>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  explicit ClampFOpConversion(LLVMTypeConverter &typeConverter,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              int computeCapability,
                              PatternBenefit benefit = patternBenefitDefault)
      : ElementwiseOpConversionBase(typeConverter, axisAnalysisPass, benefit),
        computeCapability(computeCapability) {}

  bool isClipPattern(ClampFOp op, Type elemTy) const {
    // Use min.xorsign.abs for f16, bf16, and f32 on SM90+.
    if (computeCapability < 90 ||
        !(elemTy.isF32() || elemTy.isF16() || elemTy.isBF16())) {
      return false;
    }

    // Pattern matching the sequence of clamp(x, -limit, limit) to generate
    // more efficient PTX code. NOTE: This pattern matching is not general
    // enough, but it is sufficient. We detect only two cases here:
    // 1. where the "-limit" is computed as 0 - limit:
    //   %cst = arith.constant dense<0.000000e+00>
    //   %8 = tt.load %7, %2
    //   %11 = arith.subf %cst, %8
    //   %12 = tt.clamp %5, %11, %8
    // 2. where "-limit" and "limit" are constants.
    //   %cst_6 = arith.constant dense<-6.0000e+00>
    //   %cst_7 = arith.constant dense<6.0000e+00>
    //   %160 = tt.clamp %158, %cst_6, %cst_7

    auto getSplatInitializer = [](Value v) -> std::optional<double> {
      DenseTypedElementsAttr denseAttr;
      if (matchPattern(v, m_Constant(&denseAttr))) {
        if (denseAttr.isSplat()) {
          return denseAttr.getSplatValue<APFloat>().convertToDouble();
        }
        return std::nullopt;
      }
      FloatAttr floatAttr;
      if (matchPattern(v, m_Constant(&floatAttr))) {
        return floatAttr.getValue().convertToDouble();
      }
      return std::nullopt;
    };

    // clampf %x (negf %max) %max
    if (auto negOp = op.getOperand(1).getDefiningOp<arith::NegFOp>()) {
      if (negOp.getOperand() == op.getOperand(2)) {
        return true;
      }
    }
    auto lowerSplat = op.getOperand(1).getDefiningOp<SplatOp>();
    auto upperSplat = op.getOperand(2).getDefiningOp<SplatOp>();
    if (lowerSplat && upperSplat) {
      auto negOp = lowerSplat.getSrc().getDefiningOp<arith::NegFOp>();
      if (negOp && negOp.getOperand() == upperSplat.getSrc())
        return true;
    }

    // clampf %x (sub 0.0 %max) %max
    if (auto subOp = op.getOperand(1).getDefiningOp<arith::SubFOp>()) {
      if (subOp.getOperand(1) == op.getOperand(2)) {
        auto initializer = getSplatInitializer(subOp.getOperand(0));
        if (initializer.has_value() && initializer.value() == 0.0) {
          return true;
        }
      }
    }

    // clampf %x, %min, %max (where min = -max = constant)
    auto initializer1 = getSplatInitializer(op.getOperand(1));
    auto initializer2 = getSplatInitializer(op.getOperand(2));
    if (initializer1.has_value() && initializer2.has_value() &&
        initializer1.value() == -initializer2.value()) {
      return true;
    }
    return false;
  }

  SmallVector<Value> emitOptimization(ClampFOp op,
                                      ConversionPatternRewriter &rewriter,
                                      Type elemTy,
                                      MultipleOperandsRange operands,
                                      Location loc) const {
    std::string name = "llvm.nvvm.fmin";
    if (op.getPropagateNan() == PropagateNan::ALL) {
      name += ".nan";
    }
    name += ".xorsign.abs";
    if (elemTy.isF32()) {
      name += ".f";
    } else if (elemTy.isF16()) {
      name += ".f16";
    } else if (elemTy.isBF16()) {
      name += ".bf16";
    }

    Type resultTy = operands[0][0].getType();
    Value args[] = {operands[0][0], operands[0][2]};
    auto callOp =
        LLVM::createLLVMIntrinsicCallOp(rewriter, loc, name, resultTy, args);
    return {callOp.getResult(0)};
  }

  SmallVector<Value> createDestOps(ClampFOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    if (isClipPattern(op, elemTy)) {
      return emitOptimization(op, rewriter, elemTy, operands, loc);
    }
    return {};
  }

private:
  int computeCapability;
};

template <typename TritonOp>
struct OpToExternCallConversion
    : public ElementwiseOpConversionBase<TritonOp,
                                         OpToExternCallConversion<TritonOp>> {
  using Base =
      ElementwiseOpConversionBase<TritonOp, OpToExternCallConversion<TritonOp>>;
  using Base::Base;
  using Adaptor = typename Base::OpAdaptor;

  explicit OpToExternCallConversion(LLVMTypeConverter &typeConverter,
                                    ModuleAxisInfoAnalysis &axisAnalysisPass,
                                    StringRef externFuncName,
                                    PatternBenefit benefit)
      : Base::ElementwiseOpConversionBase(typeConverter, axisAnalysisPass,
                                          benefit),
        funcName(externFuncName) {}

  SmallVector<Value> createDestOps(TritonOp op, Adaptor adaptor,
                                   ConversionPatternRewriter &rewriter,
                                   Type elemTy, MultipleOperandsRange operands,
                                   Location loc) const {
    Type funcType = getFunctionType(elemTy, operands[0]);
    LLVM::LLVMFuncOp funcOp =
        appendOrGetExternFuncOp(rewriter, op, funcName, funcType);
    return {
        LLVM::createLLVMCallOp(rewriter, loc, funcOp, operands[0]).getResult()};
  }

private:
  StringRef funcName;
};

} // namespace
} // namespace gpu

} // namespace mlir::triton

void mlir::triton::NVIDIA::populateElementwiseOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, int computeCapability,
    const TargetInfo &targetInfo, PatternBenefit benefit) {
  using namespace mlir::triton::gpu;

  mlir::triton::populateElementwiseOpToLLVMPatterns(typeConverter, patterns,
                                                    axisInfoAnalysis, benefit);

  // Preserve mul.hi selection when InstCombine turns input extensions into
  // masks.
  patterns.add<ElementwiseOpConversion<MulhiUIOp, LLVM::UMulHOp>>(
      typeConverter, axisInfoAnalysis, benefit.getBenefit() + 1);

  patterns.add<Exp2OpConversion>(typeConverter, axisInfoAnalysis,
                                 computeCapability,
                                 PatternBenefit(benefit.getBenefit() + 1));

#define POPULATE_OP(SRC_OP, DST_OP, ...)                                       \
  patterns.add<                                                                \
      ElementwiseOpConversion<SRC_OP, DST_OP __VA_OPT__(, ) __VA_ARGS__>>(     \
      typeConverter, axisInfoAnalysis, benefit)

  POPULATE_OP(arith::SubFOp, LLVM::FSubOp);
  POPULATE_OP(arith::AddFOp, LLVM::FAddOp);
  POPULATE_OP(arith::MulFOp, LLVM::FMulOp);
  POPULATE_OP(triton::PreciseDivFOp, LLVM::FDivOp);
  POPULATE_OP(triton::PreciseSqrtOp, LLVM::SqrtOp);
  POPULATE_OP(math::SqrtOp, LLVM::SqrtOp, [](LLVM::SqrtOp op) {
    op.setFastmathFlags(LLVM::FastmathFlags::afn);
  });
  POPULATE_OP(math::RsqrtOp, NVVM::RsqrtOp);
  POPULATE_OP(triton::ApproxDivFOp, LLVM::FDivOp, [](LLVM::FDivOp op) {
    op.setFastmathFlags(LLVM::FastmathFlags::afn);
  });

  POPULATE_OP(arith::TruncFOp, LLVM::FPTruncOp);
  POPULATE_OP(arith::FPToSIOp, LLVM::FPToSIOp);

#undef POPULATE_OP

  patterns.add<FDivOpConversion>(typeConverter, axisInfoAnalysis, benefit);
  patterns.add<FmaOpConversion>(typeConverter, axisInfoAnalysis,
                                benefit.getBenefit() + 1);
  patterns.add<ExtFOpConversion>(typeConverter, axisInfoAnalysis,
                                 computeCapability, benefit);
  patterns.add<IntToFPOpConversion<arith::SIToFPOp>,
               IntToFPOpConversion<arith::UIToFPOp>>(
      typeConverter, axisInfoAnalysis, computeCapability, benefit);
  patterns.add<FpToFpOpConversion>(typeConverter, axisInfoAnalysis,
                                   computeCapability,
                                   targetInfo.getPtxVersion(), benefit);
  patterns.add<PackedArithOpConversion>(typeConverter, benefit);

  // ExpOpConversionApprox will try using ex2.approx if the input type is
  // FP32. For other input types, ExpOpConversionApprox will return failure and
  // ElementwiseOpConversion<math::ExpOp, math::ExpOp> defined below will call
  // __nv_expf for higher-precision calculation
  patterns.add<ExpOpConversionApprox>(typeConverter, axisInfoAnalysis, benefit);
  bool hwNanPropagationSupported = computeCapability >= 80;
  mlir::triton::populateMinMaxFOpToLLVMPattern(
      typeConverter, patterns, axisInfoAnalysis, hwNanPropagationSupported,
      benefit);
  mlir::triton::populateClampFOpToLLVMPattern(
      typeConverter, patterns, axisInfoAnalysis, targetInfo, benefit);
}

void mlir::triton::NVIDIA::populateClampFOpToLLVMPattern(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    ModuleAxisInfoAnalysis &axisInfoAnalysis, int computeCapability,
    PatternBenefit benefit) {
  using namespace mlir::triton::gpu;

  patterns.add<ClampFOpConversion>(typeConverter, axisInfoAnalysis,
                                   computeCapability, benefit);
}

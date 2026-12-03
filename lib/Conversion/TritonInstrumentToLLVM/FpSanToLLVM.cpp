#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/bit.h"
#include <cassert>

using namespace mlir;
using namespace mlir::triton;

namespace {

namespace tti = mlir::triton::instrument;

uint64_t invOddU64(uint64_t a) {
  assert((a & 1) == 1);
  uint64_t x = 2 - a;
  for (unsigned correctBits = 2; correctBits < 64; correctBits *= 2)
    x *= 2 - a * x;
  return x;
}

uint64_t getOneBitPattern(FloatType floatTy) {
  llvm::APFloat one(1.0);
  bool losesInfo = false;
  one.convert(floatTy.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven,
              &losesInfo);
  return one.bitcastToAPInt().getZExtValue();
}

// The sign is a tag. Both multiplications are modulo the magnitude
// range, and a negative tag negates the second multiplier. Inverting
// the map reverses the steps and uses the modular inverses.
FpSanMix getMix(FloatType ty, bool inverse) {
  unsigned width = ty.getWidth();
  assert(width > 1 && width <= 64);
  uint64_t mask = (uint64_t{1} << (width - 1)) - 1;
  uint64_t one = getOneBitPattern(ty);
  assert(one && !(one & 1));
  unsigned shift = llvm::countr_zero(one);

  // The first odd multiplier mixes common model constants. Choose the
  // second so that the floating-point encoding of 1 maps to integer 1.
  uint64_t a = 14940041u & mask;
  uint64_t mixed = (one * a) & mask;
  uint64_t b = invOddU64(mixed ^ (mixed >> shift)) & mask;
  if (inverse) {
    a = invOddU64(a) & mask;
    b = invOddU64(b) & mask;
  }
  return {width, shift, a, b, inverse};
}

Value mixScalar(ConversionPatternRewriter &rw, Location loc, Value bits,
                const FpSanMix &mix) {
  TritonLLVMOpBuilder b(loc, rw);
  auto ty = cast<IntegerType>(bits.getType());
  auto c = [&](uint64_t v) -> Value {
    auto attr = rw.getIntegerAttr(ty, APInt(mix.width, v));
    return LLVM::ConstantOp::create(rw, loc, ty, attr);
  };
  uint64_t sign = uint64_t{1} << (mix.width - 1);
  Value negative = b.icmp_ne(b.and_(bits, c(sign)), c(0));
  Value a = c(mix.mulA);
  // Negate modulo the magnitude range before building the narrow APInt.
  Value signedB = b.select(negative, c(sign - mix.mulB), c(mix.mulB));
  Value x = b.and_(b.mul(bits, mix.inverse ? signedB : a), c(sign - 1));
  for (unsigned s = mix.shift; s < mix.width - 1; s *= 2) {
    x = b.xor_(x, b.lshr(x, c(s)));
    if (!mix.inverse)
      break;
  }
  x = b.mul(x, mix.inverse ? a : signedB);
  return b.xor_(b.and_(x, c(sign - 1)), b.select(negative, c(sign), c(0)));
}

Value bitcastIfNeeded(ConversionPatternRewriter &rewriter, Location loc,
                      Value value, Type dstTy) {
  if (value.getType() == dstTy)
    return value;
  return TritonLLVMOpBuilder(loc, rewriter).bitcast(value, dstTy);
}

// Pack complete words for the target, leaving scalar tails and unsupported
// widths to the portable path. Freeze each narrow element before packing so
// that a masked-out poison lane cannot poison its neighbours.
unsigned mixPacked(ConversionPatternRewriter &rw, Location loc,
                   ArrayRef<Value> inputs, Type dstElem, const FpSanMix &mix,
                   FpSanMixWords mixWords, SmallVectorImpl<Value> &out) {
  if (!mixWords || (mix.width != 8 && mix.width != 16 && mix.width != 32))
    return 0;
  unsigned lanes = 32 / mix.width;
  SmallVector<Value> words;
  words.reserve(inputs.size() / lanes);
  auto i32 = rw.getI32Type();
  for (unsigned i = 0; i + lanes <= inputs.size(); i += lanes) {
    if (lanes == 1) {
      words.push_back(bitcastIfNeeded(rw, loc, inputs[i], i32));
      continue;
    }
    SmallVector<Value, 4> elems;
    for (Value x : inputs.slice(i, lanes))
      elems.push_back(LLVM::FreezeOp::create(rw, loc, x.getType(), x));
    words.push_back(
        bitcastIfNeeded(rw, loc, packLLVector(loc, elems, rw), i32));
  }
  if (words.empty())
    return 0;
  mixWords(rw, loc, mix, words);
  auto vecTy = VectorType::get({lanes}, dstElem);
  for (Value word : words) {
    if (lanes == 1)
      out.push_back(bitcastIfNeeded(rw, loc, word, dstElem));
    else
      llvm::append_range(
          out, unpackLLVector(loc, bitcastIfNeeded(rw, loc, word, vecTy), rw));
  }
  return words.size() * lanes;
}

template <typename Op> struct MixConversion : ConvertOpToLLVMPattern<Op> {
  MixConversion(LLVMTypeConverter &converter, FpSanMixWords mixWords)
      : ConvertOpToLLVMPattern<Op>(converter), mixWords(mixWords) {}

  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    constexpr bool inverse =
        std::is_same_v<Op, tti::ExperimentalFPSanUnembedOp>;
    auto loc = op.getLoc();
    auto floatTy = cast<FloatType>(
        getElementTypeOrSelf(inverse ? op.getType() : op.getVal().getType()));
    auto mix = getMix(floatTy, inverse);
    auto intTy = rw.getIntegerType(mix.width);
    Type dst =
        inverse ? this->getTypeConverter()->convertType(floatTy) : Type(intTy);
    auto inputs = unpackUniqueTensorElements(loc, adaptor.getVal(), rw);
    SmallVector<Value> out;
    out.reserve(inputs.size());
    unsigned first = mixPacked(rw, loc, inputs, dst, mix, mixWords, out);
    for (Value x : ArrayRef<Value>(inputs).drop_front(first)) {
      Value bits = bitcastIfNeeded(rw, loc, x, intTy);
      out.push_back(
          bitcastIfNeeded(rw, loc, mixScalar(rw, loc, bits, mix), dst));
    }
    rw.replaceOp(op, packUniqueTensorElements(loc, this->getTypeConverter(),
                                              out, rw, op.getType()));
    return success();
  }
  FpSanMixWords mixWords;
};
} // namespace

void mlir::triton::populateFpSanToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                               RewritePatternSet &patterns,
                                               FpSanMixWords mixWords) {
  patterns.add<MixConversion<tti::ExperimentalFPSanEmbedOp>,
               MixConversion<tti::ExperimentalFPSanUnembedOp>>(typeConverter,
                                                               mixWords);
}

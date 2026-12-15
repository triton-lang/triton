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

struct PayloadMixConfig {
  unsigned bitWidth;
  unsigned shift;
  uint64_t signMask;
  uint64_t magMask;
  uint64_t mulA;
  uint64_t mulAInv;
  uint64_t mulBPos;
  uint64_t mulBNeg;
  uint64_t mulBPosInv;
  uint64_t mulBNegInv;
};

PayloadMixConfig getPayloadMixConfig(FloatType floatTy) {
  unsigned bitWidth = floatTy.getWidth();
  assert(bitWidth > 1 && bitWidth <= 64);
  uint64_t signMask = uint64_t{1} << (bitWidth - 1);
  uint64_t magMask = signMask - 1;

  uint64_t oneBits = getOneBitPattern(floatTy);
  assert(oneBits != 0 && "expected non-zero 1.0 bit pattern");
  unsigned shift = llvm::countr_zero(oneBits);
  assert(shift != 0 && "expected even 1.0 bit pattern");

  // This odd multiplier reduces trailing zeros for common model constants
  // while mixing low bits into high bits invertibly:
  uint64_t mulA = 14940041u & magMask;
  uint64_t oneMixed = (oneBits * mulA) & magMask;
  oneMixed ^= oneMixed >> shift;
  assert((oneMixed & 1) == 1 && "expected odd mixed 1.0");

  // the second multiplier is chosen so that the entire payload mixing
  // operation maps the float 1.0 to the integer 1:
  uint64_t mulBPos = invOddU64(oneMixed) & magMask;
  uint64_t mulBNeg = (mulBPos * magMask) & magMask;
  return PayloadMixConfig{
      bitWidth,
      shift,
      signMask,
      magMask,
      mulA,
      invOddU64(mulA) & magMask,
      mulBPos,
      mulBNeg,
      invOddU64(mulBPos) & magMask,
      invOddU64(mulBNeg) & magMask,
  };
}

Value createUIntConstant(ConversionPatternRewriter &rewriter, Location loc,
                         Type intTy, uint64_t value) {
  auto intType = cast<IntegerType>(intTy);
  auto attr = IntegerAttr::get(intType, llvm::APInt(intType.getWidth(), value));
  return LLVM::ConstantOp::create(rewriter, loc, intType, attr);
}

Value selectUIntConstantOnSign(ConversionPatternRewriter &rewriter,
                               Location loc, Value signSource,
                               uint64_t signMaskValue,
                               uint64_t nonNegativeValue,
                               uint64_t negativeValue) {
  TritonLLVMOpBuilder b(loc, rewriter);
  auto intTy = signSource.getType();
  Value signMask = createUIntConstant(rewriter, loc, intTy, signMaskValue);
  Value zero = createUIntConstant(rewriter, loc, intTy, 0u);
  Value sign = b.and_(signSource, signMask);
  Value isNeg = b.icmp_ne(sign, zero);
  Value nonNeg = createUIntConstant(rewriter, loc, intTy, nonNegativeValue);
  Value neg = createUIntConstant(rewriter, loc, intTy, negativeValue);
  return b.select(isNeg, neg, nonNeg);
}

Value xorShiftRight(ConversionPatternRewriter &rewriter, Location loc, Value v,
                    unsigned shift) {
  TritonLLVMOpBuilder b(loc, rewriter);
  Value shiftValue = createUIntConstant(rewriter, loc, v.getType(), shift);
  Value shifted = b.lshr(v, shiftValue);
  return b.xor_(v, shifted);
}

Value inverseXorShiftRight(ConversionPatternRewriter &rewriter, Location loc,
                           Value v, const PayloadMixConfig &cfg) {
  for (unsigned shift = cfg.shift; shift < cfg.bitWidth; shift *= 2)
    v = xorShiftRight(rewriter, loc, v, shift);
  return v;
}

Value mixFloatToInt(ConversionPatternRewriter &rewriter, Location loc, Value u,
                    FloatType floatTy, FpSanCopySign copySign) {
  TritonLLVMOpBuilder b(loc, rewriter);
  PayloadMixConfig cfg = getPayloadMixConfig(floatTy);
  Value mulA = createUIntConstant(rewriter, loc, u.getType(), cfg.mulA);
  Value magMask = createUIntConstant(rewriter, loc, u.getType(), cfg.magMask);
  // Avoid patterns that InstCombine rewrites to `llvm.fabs`. LLVM specifies
  // that `llvm.fabs` preserves the NaN quiet/signaling bit and payload, but
  // NVPTX lowers it to PTX `abs.f32`, whose NaN result is unspecified. On
  // Blackwell, `abs.f32` is observed to canonicalize signaling NaNs, corrupting
  // FPSan payloads.
  Value yMul = b.mul(u, mulA);
  Value y = b.and_(yMul, magMask);
  Value z = xorShiftRight(rewriter, loc, y, cfg.shift);
  if (copySign && cfg.bitWidth == 32) {
    // The negative multiplier equals -mulBPos modulo the magnitude mask.
    Value sign = LLVM::AShrOp::create(rewriter, loc, u, b.i32_val(31));
    Value factor =
        b.add(b.mul(sign, b.i32_val(2 * cfg.mulBPos)), b.i32_val(cfg.mulBPos));
    return copySign(rewriter, loc, b.mul(z, factor), u);
  }
  Value mulB = selectUIntConstantOnSign(rewriter, loc, u, cfg.signMask,
                                        cfg.mulBPos, cfg.mulBNeg);
  Value wMul = b.mul(z, mulB);
  Value signFlip =
      selectUIntConstantOnSign(rewriter, loc, u, cfg.signMask, 0, cfg.signMask);
  Value w = b.and_(wMul, magMask);
  return b.xor_(w, signFlip);
}

Value unmixIntToFloat(ConversionPatternRewriter &rewriter, Location loc,
                      Value v, FloatType floatTy, FpSanCopySign copySign) {
  TritonLLVMOpBuilder b(loc, rewriter);
  PayloadMixConfig cfg = getPayloadMixConfig(floatTy);
  Value magMask = createUIntConstant(rewriter, loc, v.getType(), cfg.magMask);
  Value mulBInv = selectUIntConstantOnSign(rewriter, loc, v, cfg.signMask,
                                           cfg.mulBPosInv, cfg.mulBNegInv);
  Value zMul = b.mul(v, mulBInv);
  Value z = b.and_(zMul, magMask);
  Value y = inverseXorShiftRight(rewriter, loc, z, cfg);
  Value mulAInv = createUIntConstant(rewriter, loc, v.getType(), cfg.mulAInv);
  Value xMul = b.mul(y, mulAInv);
  if (copySign && cfg.bitWidth == 32)
    return copySign(rewriter, loc, xMul, v);
  Value signFlip =
      selectUIntConstantOnSign(rewriter, loc, v, cfg.signMask, 0, cfg.signMask);
  Value x = b.and_(xMul, magMask);
  return b.xor_(x, signFlip);
}

Value bitcastIfNeeded(ConversionPatternRewriter &rewriter, Location loc,
                      Value value, Type dstTy) {
  if (value.getType() == dstTy)
    return value;
  TritonLLVMOpBuilder b(loc, rewriter);
  return b.bitcast(value, dstTy);
}

// Mix four byte payloads in parallel, with each byte's sign bit as a
// guard against carries from addition/subtraction in the adjacent byte.
Value mixBytes(ConversionPatternRewriter &rw, Location loc, Value x,
               const PayloadMixConfig &cfg) {
  TritonLLVMOpBuilder b(loc, rw);
  auto c = [&](uint32_t v) { return b.i32_val(v); };
  auto mag = c(0x7f7f7f7f), sign = c(0x80808080);
  Value s = b.and_(x, sign);
  // mulA is 9 modulo 128. The masked shift implements 8*x per byte.
  Value y = b.add(b.and_(x, mag), b.and_(b.shl(x, c(3)), c(0x78787878)));
  y = b.and_(y, mag);
  Value z = b.xor_(
      y, b.and_(b.lshr(y, c(cfg.shift)), c(0x01010101u * (0x7f >> cfg.shift))));
  Value one = b.lshr(s, c(7));
  Value v = b.add(b.xor_(z, b.sub(s, one)), one);
  // Multiply alternating bytes in 16-bit lanes to contain the products.
  auto pairs = [&](Value v) -> Value {
    return b.and_(b.mul(b.and_(v, c(0x00ff00ff)), c(cfg.mulBPos)),
                  c(0x007f007f));
  };
  Value out = b.or_(pairs(v), b.shl(pairs(b.lshr(v, c(8))), c(8)));
  return b.or_(out, s);
}

// Each 16-bit lane is mixed independently. Use the high bit of each
// halfword as a guard when conditionally negating modulo 2^15.
Value mixHalfwords(ConversionPatternRewriter &rw, Location loc, Value input,
                   const PayloadMixConfig &cfg, bool inverse) {
  TritonLLVMOpBuilder b(loc, rw);
  auto c = [&](uint32_t v) { return b.i32_val(v); };
  Value mag = c(0x7fff7fff), sign = c(0x80008000);
  auto multiply = [&](Value x, uint32_t factor) -> Value {
    Value lo = b.mul(x, c(factor));
    Value hi = b.mul(b.lshr(x, c(16)), c(factor));
    return b.or_(b.and_(lo, c(0xffff)), b.shl(hi, c(16)));
  };
  auto applySign = [&](Value x) -> Value {
    Value s = b.and_(input, sign);
    Value one = b.lshr(s, c(15));
    return b.add(b.xor_(b.and_(x, mag), b.sub(s, one)), one);
  };
  auto shiftXor = [&](Value x, unsigned shift) -> Value {
    return b.xor_(x,
                  b.and_(b.lshr(x, c(shift)), c((0x7fff >> shift) * 0x10001u)));
  };
  Value result;
  if (!inverse) {
    Value y = multiply(input, cfg.mulA);
    result = multiply(applySign(shiftXor(y, cfg.shift)), cfg.mulBPos);
  } else {
    Value z = multiply(applySign(input), cfg.mulBPosInv);
    for (unsigned shift = cfg.shift; shift < 15; shift *= 2)
      z = shiftXor(z, shift);
    result = multiply(z, cfg.mulAInv);
  }
  return b.or_(b.and_(result, mag), b.and_(input, sign));
}

// Process complete words, leaving any scalar suffix to the original mixer.
// Freeze per element before the bitcast. A masked-out poison lane must not
// poison its neighbours when they share a word.
unsigned mixPacked(ConversionPatternRewriter &rw, Location loc,
                   ArrayRef<Value> inputs, FloatType ty, Type dstElem,
                   bool inverse, SmallVectorImpl<Value> &out) {
  unsigned width = ty.getWidth();
  if (width != 16 && (width != 8 || inverse))
    return 0;
  auto cfg = getPayloadMixConfig(ty);
  if (width == 8 && cfg.mulA != 9)
    return 0;
  TritonLLVMOpBuilder b(loc, rw);
  int lanes = 32 / width;
  auto vecTy = VectorType::get({lanes}, dstElem);
  unsigned i = 0;
  for (; i + lanes <= inputs.size(); i += lanes) {
    SmallVector<Value, 4> elems;
    for (Value x : inputs.slice(i, lanes))
      elems.push_back(LLVM::FreezeOp::create(rw, loc, x.getType(), x));
    Value word = b.bitcast(packLLVector(loc, elems, rw), rw.getI32Type());
    Value result = width == 8 ? mixBytes(rw, loc, word, cfg)
                              : mixHalfwords(rw, loc, word, cfg, inverse);
    llvm::append_range(out, unpackLLVector(loc, b.bitcast(result, vecTy), rw));
  }
  return i;
}

struct ExperimentalFPSanEmbedOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalFPSanEmbedOp> {
  ExperimentalFPSanEmbedOpConversion(LLVMTypeConverter &converter,
                                     FpSanLoweringOptions options)
      : ConvertOpToLLVMPattern<tti::ExperimentalFPSanEmbedOp>(converter),
        options(options) {}
  FpSanLoweringOptions options;

  LogicalResult
  matchAndRewrite(tti::ExperimentalFPSanEmbedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto floatTy = cast<FloatType>(getElementTypeOrSelf(op.getVal().getType()));
    Type intTy = rewriter.getIntegerType(floatTy.getWidth());

    SmallVector<Value> resultVals;
    auto inputs = unpackUniqueTensorElements(loc, adaptor.getVal(), rewriter);
    unsigned first = options.packNarrowPayloads
                         ? mixPacked(rewriter, loc, inputs, floatTy, intTy,
                                     false, resultVals)
                         : 0;
    for (Value elem : ArrayRef<Value>(inputs).drop_front(first)) {
      Value raw = bitcastIfNeeded(rewriter, loc, elem, intTy);
      resultVals.push_back(
          mixFloatToInt(rewriter, loc, raw, floatTy, options.copySign));
    }

    Value result = packUniqueTensorElements(loc, getTypeConverter(), resultVals,
                                            rewriter, op.getType());
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct ExperimentalFPSanUnembedOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalFPSanUnembedOp> {
  ExperimentalFPSanUnembedOpConversion(LLVMTypeConverter &converter,
                                       FpSanLoweringOptions options)
      : ConvertOpToLLVMPattern<tti::ExperimentalFPSanUnembedOp>(converter),
        options(options) {}
  FpSanLoweringOptions options;

  LogicalResult
  matchAndRewrite(tti::ExperimentalFPSanUnembedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto floatTy = cast<FloatType>(getElementTypeOrSelf(op.getType()));
    Type resultElemTy = getTypeConverter()->convertType(floatTy);

    SmallVector<Value> resultVals;
    auto inputs = unpackUniqueTensorElements(loc, adaptor.getVal(), rewriter);
    unsigned first = options.packNarrowPayloads
                         ? mixPacked(rewriter, loc, inputs, floatTy,
                                     resultElemTy, true, resultVals)
                         : 0;
    for (Value elem : ArrayRef<Value>(inputs).drop_front(first)) {
      Value raw =
          unmixIntToFloat(rewriter, loc, elem, floatTy, options.copySign);
      resultVals.push_back(bitcastIfNeeded(rewriter, loc, raw, resultElemTy));
    }

    Value result = packUniqueTensorElements(loc, getTypeConverter(), resultVals,
                                            rewriter, op.getType());
    rewriter.replaceOp(op, result);
    return success();
  }
};

} // namespace

void mlir::triton::populateFpSanToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                               RewritePatternSet &patterns,
                                               FpSanLoweringOptions options) {
  patterns.add<ExperimentalFPSanEmbedOpConversion,
               ExperimentalFPSanUnembedOpConversion>(typeConverter, options);
}

#include "../DotOpToLLVM/MMAv2.h"
#include "../PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/FpSan.h"

namespace mlir::triton::NVIDIA {
namespace {
using namespace mmaV2;
using gpu::isPermutationMatrixLayout;
using gpu::NvidiaMmaEncodingAttr;
using gpu::toLinearLayout;

LogicalResult convertMMA(instrument::DotI8Op op,
                         instrument::DotI8Op::Adaptor adaptor,
                         const LLVMTypeConverter *tc,
                         ConversionPatternRewriter &rw) {
  return convertByteDot(op, adaptor.getA(), adaptor.getB(), adaptor.getC(),
                        op.getASigned(), op.getBSigned(), tc, rw);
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
  auto outTy = LLVM::LLVMStructType::getLiteral(rw.getContext(),
                                                SmallVector<Type>(4, f32));
  const std::array<int64_t, 3> shape = {16, 8, 16};
  const std::array<NVVM::MMATypes, 2> types = {NVVM::MMATypes::f16,
                                               NVVM::MMATypes::f16};
  for (unsigned i = 0; i < seeds.size(); ++i) {
    SmallVector<Value> dot(4, builder.bitcast(builder.i32_val(seeds[i]), f32));
    for (int k = 0; k < repK; ++k) {
      auto inputs = getMmaInputs(loc, rw, batch, BaseOffset{2 * m, n, 2 * k},
                                 NumRegisters{2, 1, 2}, pair, a[i], b[i]);
      Value result = emitMma(loc, rw, outTy, inputs[0], inputs[1], dot, shape,
                             std::nullopt, types);
      for (unsigned j = 0; j < 4; ++j)
        dot[j] = builder.extract_val(f32, result, j);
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

LogicalResult convertMMA(instrument::DotI16Op op,
                         instrument::DotI16Op::Adaptor adaptor,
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
  auto fc = unpackTensorElements(loc, adaptor.getC(), rw, dTy);
  if (aTy.getShape().back() <= 32 &&
      instrument::preferFpSanHalfProducts(op->getParentOfType<ModuleOp>())) {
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
  auto outTy = LLVM::LLVMStructType::getLiteral(
      op.getContext(), SmallVector<Type>(4, rw.getI32Type()));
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
          Value result = emitMma(loc, rw, outTy, operands[0], operands[1], acc,
                                 shape, NVVM::MMAIntOverflow::wrapped, ptx);
          for (int i = 0; i < 4; ++i)
            acc[i] = b.extract_val(i32, result, i);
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

template <typename Op>
struct IntegerDotOpConversion : public ConvertOpToLLVMPattern<Op> {
  IntegerDotOpConversion(LLVMTypeConverter &converter, PatternBenefit benefit)
      : ConvertOpToLLVMPattern<Op>(converter, benefit) {}

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto dType = op.getD().getType();
    auto dEncoding = dType.getEncoding();
    if (!isPermutationMatrixLayout(toLinearLayout(dType.getShape(), dEncoding)))
      return rewriter.notifyMatchFailure(
          op,
          "integer dot result encoding must have a permutation-matrix linear "
          "layout");

    auto mmaLayout = dyn_cast<NvidiaMmaEncodingAttr>(dEncoding);
    if (!mmaLayout || mmaLayout.getVersionMajor() != 2 || mmaLayout.isTuring())
      return rewriter.notifyMatchFailure(
          op, "integer dot requires an Ampere MMA layout");
    return convertMMA(op, adaptor, this->getTypeConverter(), rewriter);
  }
};

} // namespace

void populateFPSanDotToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                    RewritePatternSet &patterns,
                                    PatternBenefit benefit) {
  patterns.add<IntegerDotOpConversion<instrument::DotI8Op>,
               IntegerDotOpConversion<instrument::DotI16Op>>(typeConverter,
                                                             benefit);
}

} // namespace mlir::triton::NVIDIA

#include "../DotOpToLLVM/MMAv2.h"
#include "../PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"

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
  int repM = repA[1], repN = repB[2], repK = repA[2];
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
    return std::pair{getMmaOperandTable(tc, loc, rw, std::move(lo), 1, rep,
                                        repK, byteTy, regs),
                     getMmaOperandTable(tc, loc, rw, std::move(hi), 1, rep,
                                        repK, byteTy, regs)};
  };
  auto [al, ah] = split(adaptor.getA(), aTy, repM);
  auto [bl, bh] = split(adaptor.getB(), bTy, repN);
  auto fc = unpackTensorElements(loc, adaptor.getC(), rw, dTy);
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
  for (int m = 0; m < repM; ++m)
    for (int n = 0; n < repN; ++n) {
      unsigned off = 4 * (m * repN + n);
      SmallVector<Value> lo(fc.begin() + off, fc.begin() + off + 4);
      SmallVector<Value> mid(4, b.i32_val(0)), hi = mid;
      auto emit = [&](int k, bool sa, bool sb, SmallVector<Value> &acc) {
        std::array<NVVM::MMATypes, 2> ptx = {
            sa ? NVVM::MMATypes::s8 : NVVM::MMATypes::u8,
            sb ? NVVM::MMATypes::s8 : NVVM::MMATypes::u8};
        auto operands = getMmaInputs(loc, rw, 0, BaseOffset{2 * m, n, 2 * k},
                                     regs, i32, sa ? ah : al, sb ? bh : bl);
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

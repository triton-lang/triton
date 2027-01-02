#include "../DotOpToLLVM/MMAv2.h"
#include "../PatternTritonGPUOpToLLVM.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"

namespace mlir::triton::NVIDIA {
namespace {
using gpu::isPermutationMatrixLayout;
using gpu::NvidiaMmaEncodingAttr;
using gpu::toLinearLayout;

struct DotI8OpConversion : public ConvertOpToLLVMPattern<instrument::DotI8Op> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(instrument::DotI8Op op, OpAdaptor adaptor,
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
    return mmaV2::convertByteDot(op, adaptor.getA(), adaptor.getB(),
                                 adaptor.getC(), op.getASigned(),
                                 op.getBSigned(), getTypeConverter(), rewriter);
  }
};

} // namespace

void populateFPSanDotToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                    RewritePatternSet &patterns,
                                    PatternBenefit benefit) {
  patterns.add<DotI8OpConversion>(typeConverter, benefit);
}

} // namespace mlir::triton::NVIDIA

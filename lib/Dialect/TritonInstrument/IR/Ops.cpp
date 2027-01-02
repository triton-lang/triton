#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Utility.h"

#define GET_OP_CLASSES
#include "triton/Dialect/TritonInstrument/IR/Ops.cpp.inc"

#include "triton/Dialect/TritonInstrument/IR/OpsEnums.cpp.inc"

namespace mlir {
namespace triton {
namespace instrument {

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

LogicalResult ExperimentalFPSanProbabilityCastOp::verify() {
  if (getSrc().getType().getElementType().isF32() ==
      getType().getElementType().isF32())
    return emitOpError("expected conversion between FP32 and FP8");
  return success();
}

LogicalResult DotI8Op::verify() {
  auto aEnc =
      dyn_cast<ttg::DotOperandEncodingAttr>(getA().getType().getEncoding());
  auto bEnc =
      dyn_cast<ttg::DotOperandEncodingAttr>(getB().getType().getEncoding());
  if (!aEnc || !bEnc)
    return emitError("requires dot operand encodings for A and B");

  auto aMma = dyn_cast<ttg::NvidiaMmaEncodingAttr>(aEnc.getParent());
  auto bMma = dyn_cast<ttg::NvidiaMmaEncodingAttr>(bEnc.getParent());
  auto dMma =
      dyn_cast<ttg::NvidiaMmaEncodingAttr>(getD().getType().getEncoding());
  if (!aMma || !bMma || !dMma || aMma.getVersionMajor() != 2 ||
      bMma.getVersionMajor() != 2 || dMma.getVersionMajor() != 2)
    return emitError("requires NVIDIA MMAv2 operand and result layouts");
  if (aMma != bMma || aMma != dMma)
    return emitError("requires matching NVIDIA MMAv2 layouts");

  auto layoutInterface =
      cast<tt::DialectInferLayoutInterface>(&dMma.getDialect());
  return layoutInterface->verifyDotOpEncodingCompatibility(getOperation(), aEnc,
                                                           bEnc);
}

LogicalResult ExperimentalLocalLoadTileOp::verify() {
  auto src = getSrc().getType();
  auto dst = getResult().getType();
  if (!isa_and_nonnull<ttg::SharedEncodingTrait>(src.getEncoding()) ||
      ttg::NVMMASharedEncodingAttr::isPackedFp6(src.getEncoding()))
    return emitOpError(
        "expected shared memory with individually addressable elements");
  if (src.getRank() != 2 || dst.getRank() != 2 || getTiles().size() != 2)
    return emitOpError(
        "expected a rank-two source, result and two tile indices");
  if (src.getElementType() != dst.getElementType())
    return emitOpError("result element type must match source element type");
  if (!isa_and_nonnull<ttg::DistributedEncodingTrait>(dst.getEncoding()))
    return emitOpError("expected a distributed result layout");
  if (ttg::getNumCTAs(src.getEncoding()) != ttg::getNumCTAs(dst.getEncoding()))
    return emitOpError("source and result must have the same number of CTAs");
  for (auto [extent, tile] : llvm::zip(src.getShape(), dst.getShape()))
    if (!llvm::isPowerOf2_64(tile) || extent % tile != 0)
      return emitOpError(
          "tile dimensions must be powers of two dividing the source");
  return success();
}

template <typename ViewOp, typename FPSanOp>
struct PushFPSanThroughViewPattern : public OpRewritePattern<ViewOp> {
  using OpRewritePattern<ViewOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ViewOp view,
                                PatternRewriter &rewriter) const override {
    auto fpsan = view->getOperand(0).template getDefiningOp<FPSanOp>();
    if (!fpsan)
      return failure();

    auto resultTy = dyn_cast<RankedTensorType>(view->getResult(0).getType());
    auto payloadTy = dyn_cast<RankedTensorType>(fpsan.getVal().getType());
    if (!resultTy || !payloadTy)
      return failure();

    auto payloadViewTy = resultTy.clone(payloadTy.getElementType());
    OperationState state(view.getLoc(), view->getName());
    state.addOperands(fpsan.getVal());
    state.addTypes(payloadViewTy);
    state.addAttributes(view->getAttrs());
    Operation *payloadView = rewriter.create(state);
    auto moved = FPSanOp::create(rewriter, view.getLoc(), resultTy,
                                 payloadView->getResult(0));
    rewriter.replaceOp(view, moved->getResults());
    return success();
  }
};

template <typename FPSanOp>
void addPushFPSanThroughViewPatterns(RewritePatternSet &patterns,
                                     MLIRContext *context) {
  patterns.add<PushFPSanThroughViewPattern<ttg::ConvertLayoutOp, FPSanOp>,
               PushFPSanThroughViewPattern<tt::TransOp, FPSanOp>,
               PushFPSanThroughViewPattern<tt::ReshapeOp, FPSanOp>,
               PushFPSanThroughViewPattern<tt::ExpandDimsOp, FPSanOp>>(context);
}

// Keep the mixer on the compact side of a broadcast or splat. This also
// exposes inverse embed/unembed pairs across reductions followed by a splat.
template <typename ExpandOp>
struct EmbedBeforeBroadcast : OpRewritePattern<ExperimentalFPSanEmbedOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ExperimentalFPSanEmbedOp op,
                                PatternRewriter &rewriter) const override {
    auto expand = op.getVal().getDefiningOp<ExpandOp>();
    if (!expand)
      return failure();
    Value src = expand->getOperand(0);
    auto dstTy = cast<RankedTensorType>(op.getType());
    Type payloadTy = dstTy.getElementType();
    if (auto srcTy = dyn_cast<RankedTensorType>(src.getType()))
      payloadTy = srcTy.clone(payloadTy);
    auto payload =
        ExperimentalFPSanEmbedOp::create(rewriter, op.getLoc(), payloadTy, src);
    rewriter.replaceOpWithNewOp<ExpandOp>(op, dstTy, payload);
    return success();
  }
};

void ExperimentalFPSanEmbedOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<EmbedBeforeBroadcast<tt::BroadcastOp>,
               EmbedBeforeBroadcast<tt::SplatOp>>(context);
  // view(embed(x)) -> embed(view(x))
  addPushFPSanThroughViewPatterns<ExperimentalFPSanEmbedOp>(patterns, context);
}

OpFoldResult ExperimentalFPSanEmbedOp::fold(FoldAdaptor adaptor) {
  if (auto unembed = getVal().getDefiningOp<ExperimentalFPSanUnembedOp>())
    if (unembed.getVal().getType() == getType())
      return unembed.getVal();
  return {};
}

void ExperimentalFPSanUnembedOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<
      PushFPSanThroughViewPattern<tt::BroadcastOp, ExperimentalFPSanUnembedOp>>(
      context);
  // view(unembed(x)) -> unembed(view(x))
  addPushFPSanThroughViewPatterns<ExperimentalFPSanUnembedOp>(patterns,
                                                              context);
}

OpFoldResult ExperimentalFPSanUnembedOp::fold(FoldAdaptor adaptor) {
  if (auto embed = getVal().getDefiningOp<ExperimentalFPSanEmbedOp>())
    if (embed.getVal().getType() == getType())
      return embed.getVal();
  return {};
}

} // namespace instrument
} // namespace triton
} // namespace mlir

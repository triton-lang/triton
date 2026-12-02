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

template <typename Op> static LogicalResult verifyIntegerDot(Op op) {
  auto aEnc =
      dyn_cast<ttg::DotOperandEncodingAttr>(op.getA().getType().getEncoding());
  auto bEnc =
      dyn_cast<ttg::DotOperandEncodingAttr>(op.getB().getType().getEncoding());
  if (!aEnc || !bEnc)
    return op.emitError("requires dot operand encodings for A and B");

  auto aMma = dyn_cast<ttg::NvidiaMmaEncodingAttr>(aEnc.getParent());
  auto bMma = dyn_cast<ttg::NvidiaMmaEncodingAttr>(bEnc.getParent());
  auto dMma =
      dyn_cast<ttg::NvidiaMmaEncodingAttr>(op.getD().getType().getEncoding());
  if (!aMma || !bMma || !dMma || aMma.getVersionMajor() != 2 ||
      bMma.getVersionMajor() != 2 || dMma.getVersionMajor() != 2)
    return op.emitError("requires NVIDIA MMAv2 operand and result layouts");
  if (aMma != bMma || aMma != dMma)
    return op.emitError("requires matching NVIDIA MMAv2 layouts");

  return success();
}

LogicalResult DotI8Op::verify() {
  if (failed(verifyIntegerDot(*this)))
    return failure();
  auto aEnc = cast<ttg::DotOperandEncodingAttr>(getA().getType().getEncoding());
  auto bEnc = cast<ttg::DotOperandEncodingAttr>(getB().getType().getEncoding());
  auto dMma = cast<ttg::NvidiaMmaEncodingAttr>(getD().getType().getEncoding());
  auto layoutInterface =
      cast<tt::DialectInferLayoutInterface>(&dMma.getDialect());
  return layoutInterface->verifyDotOpEncodingCompatibility(getOperation(), aEnc,
                                                           bEnc);
}

LogicalResult DotI16Op::verify() {
  if (failed(verifyIntegerDot(*this)))
    return failure();
  // The generic dot verifier checks for a native MMA of the operand
  // type. Here each signed i16 input is split into two i8 planes instead.
  if (ttg::lookupNumCTAs(*this) != 1)
    return emitOpError("expected a single CTA");
  auto a = getA().getType(), b = getB().getType();
  auto aEnc = cast<ttg::DotOperandEncodingAttr>(a.getEncoding());
  auto bEnc = cast<ttg::DotOperandEncodingAttr>(b.getEncoding());
  auto mma = cast<ttg::NvidiaMmaEncodingAttr>(aEnc.getParent());
  if (mma.isTuring() || mma.getInstrShape() != ArrayRef<unsigned>({16, 8}))
    return emitOpError("expected an Ampere m16n8 layout");
  if (aEnc.getOpIdx() != 0 || bEnc.getOpIdx() != 1)
    return emitOpError("expected operand indices 0 and 1");
  if (a.getRank() != 2 || b.getRank() != 2 || aEnc.getKWidth() != 4 ||
      bEnc.getKWidth() != 4)
    return emitOpError("expected rank-two MMAv2 operands with kWidth = 4");
  auto k = a.getShape().back();
  if (k != 16 && (k < 32 || k % 32 != 0))
    return emitOpError("expected K = 16 or a positive multiple of 32");
  return success();
}

LogicalResult ExperimentalLocalLoadTileOp::verify() {
  auto src = getSrc().getType();
  auto dst = getResult().getType();
  auto shared = dyn_cast<ttg::NVMMASharedEncodingAttr>(src.getEncoding());
  if (!shared || shared.isPaddedFp6() || ttg::lookupNumCTAs(*this) != 1)
    return emitOpError(
        "requires a single-CTA NVIDIA MMA shared layout without FP6 padding");
  if (src.getRank() != 2 || dst.getRank() != 2 || getTiles().size() != 2)
    return emitOpError(
        "expected a rank-two source, result and two tile indices");
  if (src.getElementType() != dst.getElementType())
    return emitOpError("result element type must match source element type");
  if (!isa_and_nonnull<ttg::DistributedEncodingTrait>(dst.getEncoding()) ||
      ttg::getNumCTAs(dst.getEncoding()) != 1 || ttg::getNumCTAs(shared) != 1)
    return emitOpError("expected a distributed result layout");
  for (auto [extent, tile] : llvm::zip(src.getShape(), dst.getShape()))
    if (!llvm::isPowerOf2_64(tile) || extent % tile != 0)
      return emitOpError(
          "tile dimensions must be powers of two dividing the source");
  return success();
}

LogicalResult ExperimentalLocalGatherOp::verify() {
  auto srcTy = getSrc().getType();
  auto indicesTy = cast<RankedTensorType>(getIndices().getType());
  auto dstTy = cast<RankedTensorType>(getType());
  unsigned axis = getAxis();

  if (!isa<ttg::SharedEncodingTrait>(srcTy.getEncoding()))
    return emitError("source must have shared memory encoding");

  if (!indicesTy.getElementType().isInteger())
    return emitError("indices must have integer element type");

  if (dstTy.getShape() != indicesTy.getShape())
    return emitError("result shape must match indices shape");

  if (srcTy.getRank() != indicesTy.getRank())
    return emitError("source and indices must have the same rank");

  if (axis >= srcTy.getRank())
    return emitError("axis ")
           << axis << " is out of bounds for source rank " << srcTy.getRank();

  if (srcTy.getElementType() != dstTy.getElementType())
    return emitError("result element type must match source element type");

  if (indicesTy.getEncoding() != dstTy.getEncoding())
    return emitError("indices and result must have the same layout");

  if (static_cast<int64_t>(getOffsets().size()) != srcTy.getRank())
    return emitError("offset count must match source rank");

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

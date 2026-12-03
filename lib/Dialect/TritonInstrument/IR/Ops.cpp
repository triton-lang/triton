#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/FpSan.h"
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
  // There is no native i16 MMA. Validate the layouts used by the
  // decomposition instead of checking for a native instruction.
  auto a = getA().getType(), b = getB().getType();
  auto aEnc = cast<ttg::DotOperandEncodingAttr>(a.getEncoding());
  auto bEnc = cast<ttg::DotOperandEncodingAttr>(b.getEncoding());
  auto mma = cast<ttg::NvidiaMmaEncodingAttr>(aEnc.getParent());
  auto instr = mma.getInstrShape();
  if (mma.isTuring() || a.getRank() != b.getRank() ||
      !((a.getRank() == 2 && instr == ArrayRef<unsigned>({16, 8})) ||
        (a.getRank() == 3 && instr == ArrayRef<unsigned>({1, 16, 8}))))
    return emitOpError("expected an Ampere m16n8 layout");
  if (aEnc.getOpIdx() != 0 || bEnc.getOpIdx() != 1)
    return emitOpError("expected operand indices 0 and 1");
  auto k = a.getShape().back();
  if (k != 16 && (k < 32 || k % 32 != 0))
    return emitOpError("expected K = 16 or a positive multiple of 32");
  bool halfProducts =
      k <= 32 && preferFpSanHalfProducts((*this)->getParentOfType<ModuleOp>());
  bool narrowA = a.getElementType().isInteger(8);
  bool narrowB = b.getElementType().isInteger(8);
  if (narrowA && narrowB)
    return emitOpError("expected at least one i16 operand");
  if ((narrowA || narrowB) && !halfProducts)
    return emitOpError("mixed widths require the exact half product lowering");
  unsigned width = aEnc.getKWidth();
  if (width != bEnc.getKWidth() ||
      (width != 4 && !(width == 2 && halfProducts)))
    return emitOpError("expected matching kWidth = 4, or 2 for half products");
  return success();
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
    // All supported views have one operand. Both tt.split results have
    // the same type and can fold independently with their users.
    state.addTypes(SmallVector<Type>(view->getNumResults(), payloadViewTy));
    state.addAttributes(view->getAttrs());
    Operation *payloadView = rewriter.create(state);
    SmallVector<Value> results;
    for (Value part : payloadView->getResults())
      results.push_back(
          FPSanOp::create(rewriter, view.getLoc(), resultTy, part));
    rewriter.replaceOp(view, results);
    return success();
  }
};

template <typename FPSanOp>
void addPushFPSanThroughViewPatterns(RewritePatternSet &patterns,
                                     MLIRContext *context) {
  patterns.add<PushFPSanThroughViewPattern<ttg::ConvertLayoutOp, FPSanOp>,
               PushFPSanThroughViewPattern<tt::SplitOp, FPSanOp>,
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

// A mask often selects between two splats. Mix those uniform values
// before the select, so each element only has to choose a payload.
// An unembed is cheap here too because it cancels the new embed.
struct EmbedBeforeSelect : OpRewritePattern<ExperimentalFPSanEmbedOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ExperimentalFPSanEmbedOp op,
                                PatternRewriter &rw) const override {
    auto select = op.getVal().getDefiningOp<arith::SelectOp>();
    if (!select || !isa<RankedTensorType>(select.getCondition().getType()))
      return failure();
    auto cheap = [](Value value) {
      Attribute attr;
      return value.getDefiningOp<ExperimentalFPSanUnembedOp>() ||
             (matchPattern(value, m_Constant(&attr)) &&
              isa<SplatElementsAttr>(attr));
    };
    if (!cheap(select.getTrueValue()) || !cheap(select.getFalseValue()))
      return failure();
    auto embed = [&](Value value) {
      return ExperimentalFPSanEmbedOp::create(rw, op.getLoc(), op.getType(),
                                              value)
          .getResult();
    };
    Value lhs = embed(select.getTrueValue());
    Value rhs = embed(select.getFalseValue());
    rw.replaceOpWithNewOp<arith::SelectOp>(op, select.getCondition(), lhs, rhs);
    return success();
  }
};

void ExperimentalFPSanEmbedOp::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<EmbedBeforeSelect, EmbedBeforeBroadcast<tt::BroadcastOp>,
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

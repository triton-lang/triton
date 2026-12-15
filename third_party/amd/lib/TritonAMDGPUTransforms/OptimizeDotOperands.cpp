#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "amd/lib/TritonAMDGPUTransforms/Pipeliner/LDSEncoding.h"
#include "amd/lib/TritonAMDGPUTransforms/Utility.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "third_party/amd/include/Analysis/AxisInfoExt.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include <memory>

#define DEBUG_TYPE "tritonamdgpu-optimize-dot-operands"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace mlir {

namespace {

// This pattern creates LocalAllocOp and LocalLoadOp with unswizzled shared
// layout for the scale operand used in ScaledUpcastFp4Op/ScaledUpcastFp8Op.
// The AMD pipeliner will respect the layout created here and pipeline ops
// according to the need.
//
// It matches
// tt.load -> ... -> amdg.scaled_upcast_x
//
// And rewrites it to
// tt.load -> ttg.local_alloc -> ttg.local_load -> ... -> amdg.scaled_upcast_x
template <typename OpTy>
class AllocSharedMemForUpcastedScales : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;

  AllocSharedMemForUpcastedScales(MLIRContext *context, bool targetIsCDNA4)
      : OpRewritePattern<OpTy>(context), targetIsCDNA4(targetIsCDNA4) {}

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (!targetIsCDNA4)
      return rewriter.notifyMatchFailure(op, "NYI: Only supported on CDNA4");

    auto forOp = op->template getParentOfType<scf::ForOp>();
    if (!forOp)
      return rewriter.notifyMatchFailure(op,
                                         "Don't alloc lds outside for loop");

    BackwardSliceOptions options;
    options.omitBlockArguments = true;
    SetVector<Operation *> slice;
    (void)getBackwardSlice(op.getOperand(1), &slice, options);
    tt::LoadOp loadOp;
    unsigned cnt = 0;
    bool hasAllocatedLDS = false;
    for (auto &op : slice) {
      if (isa<tt::LoadOp>(op)) {
        loadOp = dyn_cast<tt::LoadOp>(op);
        cnt++;
      } else if (isa<ttg::LocalLoadOp>(op)) {
        hasAllocatedLDS = true;
        break;
      }
    }

    if (hasAllocatedLDS)
      return rewriter.notifyMatchFailure(
          op, "There's already lds allocation in the def chain.");

    if (!loadOp || cnt != 1)
      return rewriter.notifyMatchFailure(
          op, "Require exactly 1 load in the def chain.");

    LDBG("Found load of scale: " << loadOp << " for ScaleUpcast: " << op);
    auto srcTy = dyn_cast<RankedTensorType>(loadOp.getType());
    auto sharedOrder = ttg::getOrderForMemory(srcTy);
    auto cgaLayout = ttg::getCGALayout(srcTy.getEncoding());

    auto ctx = loadOp.getContext();
    auto attr = ttg::SwizzledSharedEncodingAttr::get(ctx, 1, 1, 1, sharedOrder,
                                                     cgaLayout);
    Location loc = loadOp.getLoc();
    auto sharedMemorySpace = ttg::SharedMemorySpaceAttr::get(ctx);
    rewriter.setInsertionPointAfter(loadOp);
    auto alloc = ttg::LocalAllocOp::create(
        rewriter, loc,
        ttg::MemDescType::get(srcTy.getShape(), srcTy.getElementType(), attr,
                              sharedMemorySpace),
        loadOp.getResult());
    LDBG("Create alloc: " << alloc);

    auto localLoad = ttg::LocalLoadOp::create(rewriter, loc, srcTy, alloc);
    LDBG("Create localload: " << localLoad);

    rewriter.replaceAllUsesExcept(loadOp.getResult(), localLoad, alloc);
    return success();
  }

private:
  bool targetIsCDNA4;
};

// Folds the transpose of a loaded tile feeding a dot operand into the
// operand's shared-memory layout, so the operand is read from LDS with the
// transposed-read instructions (e.g. ds_read_b64_tr_b16 on CDNA4) instead of
// being transposed in registers with v_perm_b32.
//
// It matches
//   %a = tt.load ... : tensor<MxK, #blocked>
//   %c = ttg.convert_layout %a             (optional)
//   %t = tt.trans %c {order = [1, 0]} : -> tensor<KxM, #ttg.dot_op<...>>
//   tt.dot %t, ...
//
// and rewrites it to
//   %a = tt.load ... : tensor<MxK, #blocked>
//   %c = ttg.convert_layout %a             (now unused; erased as dead code)
//   %alloc = ttg.local_alloc %a : memdesc<MxK, transpose(#padded)>
//   %v = ttg.memdesc_trans %alloc {order = [1, 0]} : memdesc<KxM, #padded>
//   %t = ttg.local_load %v : tensor<KxM, #ttg.dot_op<...>>
//
// #padded is the same encoding the operand gets when the transposed tile is
// loaded directly instead of via tl.trans (see Pipeliner/LDSEncoding.cpp).
// The AMD pipeliner respects the encoding of a local_alloc that directly
// consumes the load and folds the alloc into the pipeline buffer when it
// multibuffers the load.
class FoldTransOfLoadIntoSharedEncoding : public OpRewritePattern<tt::TransOp> {
public:
  FoldTransOfLoadIntoSharedEncoding(
      MLIRContext *context, const tt::amdgpu::TargetFeatures &targetFeatures,
      const tt::AMD::TargetInfo &targetInfo,
      tt::ModuleAxisInfoAnalysis &axisInfoAnalysis)
      : OpRewritePattern(context), targetFeatures(targetFeatures),
        targetInfo(targetInfo), axisInfoAnalysis(axisInfoAnalysis) {}

  LogicalResult matchAndRewrite(tt::TransOp transOp,
                                PatternRewriter &rewriter) const override {
    if (!targetFeatures.isCDNA4())
      return rewriter.notifyMatchFailure(
          transOp, "NYI: only supported on CDNA4 (padded MFMA dot-operand "
                   "layouts)");

    if (transOp.getOrder() != ArrayRef<int32_t>({1, 0}))
      return rewriter.notifyMatchFailure(transOp, "expected 2D transpose");

    auto dstTy = cast<RankedTensorType>(transOp.getType());
    auto dotOpEnc = dyn_cast<ttg::DotOperandEncodingAttr>(dstTy.getEncoding());
    if (!dotOpEnc || dotOpEnc.getOpIdx() >= 2 ||
        !isa<ttg::AMDMfmaEncodingAttr>(dotOpEnc.getParent()))
      return rewriter.notifyMatchFailure(transOp, "not an MFMA dot operand");
    if (!llvm::any_of(transOp->getUsers(), [](Operation *op) {
          return isa<tt::DotOpInterface>(op);
        }))
      return rewriter.notifyMatchFailure(transOp, "no dot user");

    // Find the defining load, looking through layout conversions. Require
    // single-use chains so we don't add an LDS round trip for values that
    // are also consumed in registers elsewhere.
    Value src = transOp.getSrc();
    while (auto cvt = src.getDefiningOp<ttg::ConvertLayoutOp>()) {
      if (!cvt->hasOneUse())
        return rewriter.notifyMatchFailure(transOp, "convert has other uses");
      src = cvt.getSrc();
    }
    auto loadOp = src.getDefiningOp<tt::LoadOp>();
    if (!loadOp || !loadOp->hasOneUse())
      return rewriter.notifyMatchFailure(transOp,
                                         "source is not a single-use load");
    auto srcTy = cast<RankedTensorType>(src.getType());

    // Memory order of the tile seen through the transpose.
    auto preOrder = ttg::getOrderForMemory(srcTy);
    SmallVector<unsigned> postOrder{1 - preOrder[0], 1 - preOrder[1]};

    // Probe like the pipeliner does (numBuffers=2) so the operand gets the
    // same padded encoding as a direct load of the transposed tile.
    bool canUseAsyncCopy =
        canBeConvertedToAsyncLoad(2, loadOp, {}, axisInfoAnalysis, targetInfo);
    ttg::PaddedSharedEncodingAttr paddedEnc = composePaddedLayout(
        targetFeatures, dotOpEnc.getOpIdx(), dotOpEnc.getKWidth(),
        cast<ttg::TensorOrMemDesc>(transOp.getType()), postOrder, dotOpEnc,
        canUseAsyncCopy);
    if (!paddedEnc)
      return rewriter.notifyMatchFailure(transOp, "no padded layout");

    // The alloc stores the tile as loaded, so transpose the encoding back.
    auto *inferIface =
        cast<tt::DialectInferLayoutInterface>(&paddedEnc.getDialect());
    Attribute allocEnc;
    if (failed(inferIface->inferTransOpEncoding(paddedEnc, srcTy.getShape(),
                                                transOp.getOrder(), allocEnc,
                                                transOp.getLoc())))
      return rewriter.notifyMatchFailure(transOp, "cannot transpose encoding");

    Location loc = transOp.getLoc();
    auto sharedMemorySpace = ttg::SharedMemorySpaceAttr::get(getContext());
    rewriter.setInsertionPointAfter(loadOp);
    auto alloc = ttg::LocalAllocOp::create(
        rewriter, loc,
        ttg::MemDescType::get(srcTy.getShape(), srcTy.getElementType(),
                              allocEnc, sharedMemorySpace),
        loadOp.getResult());
    auto memDescTrans = ttg::MemDescTransOp::create(rewriter, loc, alloc,
                                                    ArrayRef<int32_t>({1, 0}));
    rewriter.setInsertionPoint(transOp);
    rewriter.replaceOpWithNewOp<ttg::LocalLoadOp>(transOp, dstTy, memDescTrans);
    return success();
  }

private:
  tt::amdgpu::TargetFeatures targetFeatures;
  const tt::AMD::TargetInfo &targetInfo;
  tt::ModuleAxisInfoAnalysis &axisInfoAnalysis;
};
} // namespace

#define GEN_PASS_DEF_TRITONAMDGPUOPTIMIZEDOTOPERANDS
#include "TritonAMDGPUTransforms/Passes.h.inc"

struct TritonAMDGPUOptimizeDotOperandsPass
    : impl::TritonAMDGPUOptimizeDotOperandsBase<
          TritonAMDGPUOptimizeDotOperandsPass> {
  using Base::Base;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    mlir::RewritePatternSet patterns(context);
    triton::amdgpu::TargetFeatures targetFeatures{llvm::StringRef(gfxArch)};
    patterns
        .add<AllocSharedMemForUpcastedScales<tt::amdgpu::ScaledUpcastFp8Op>,
             AllocSharedMemForUpcastedScales<tt::amdgpu::ScaledUpcastFp4Op>>(
            context, targetFeatures.isCDNA4());
    triton::AMD::TargetInfo targetInfo{llvm::StringRef(gfxArch)};
    triton::AMD::ModuleAxisInfoAnalysis axisInfoAnalysis(m);
    patterns.add<FoldTransOfLoadIntoSharedEncoding>(
        context, targetFeatures, targetInfo, axisInfoAnalysis);
    ttg::ConvertLayoutOp::getCanonicalizationPatterns(patterns, context);
    if (failed(applyPatternsGreedily(m, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace mlir

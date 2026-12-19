#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "triton/Tools/Sys/GetEnv.h"

namespace ttg = mlir::triton::gpu;

namespace mlir {
namespace triton {
namespace nvidia_gpu {

#define GEN_PASS_DEF_TRITONNVIDIAGPUPROMOTELHSTOTMEMPASS
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h.inc"

namespace {
// Hoisting may either initialize the TMEM allocation directly or insert a
// store before the loop. Follow the token from that initialization to the final
// load and reject other accumulator users.
static bool hasSingleAccumulator(scf::ForOp loop, TCGen5MMAOp mma,
                                 TMEMAllocOp alloc) {
  auto dep = dyn_cast_if_present<BlockArgument>(mma.getAccDep());
  if (!dep || dep.getOwner() != loop.getBody() || !dep.hasOneUse() ||
      !mma.getToken() || !mma.getToken().hasOneUse())
    return false;
  unsigned idx = dep.getArgNumber() - loop.getNumInductionVars();
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  if (yield.getOperand(idx) != mma.getToken())
    return false;
  // Accumulator initialization can also introduce one loop-carried useD bit.
  for (auto arg : loop.getRegionIterArgs())
    if (arg != dep && arg != mma.getUseD())
      return false;
  Value init = loop.getInitArgs()[idx];
  auto store = init.getDefiningOp<TMEMStoreOp>();
  if (store && store.getDst() == alloc.getResult())
    init = store.getDep();
  if (!alloc.getToken() || init != alloc.getToken() || !init.hasOneUse())
    return false;
  Value result = loop.getResult(idx);
  if (!result.hasOneUse())
    return false;
  auto load = dyn_cast<TMEMLoadOp>(*result.getUsers().begin());
  return load && load.getSrc() == alloc.getResult() &&
         llvm::all_of(alloc.getResult().getUsers(), [&](Operation *user) {
           return user == mma || user == load || user == store;
         });
}

// The fixed reshapes and offsets require these tile sizes. Each 64-BF16
// activation half spans one complete 128-byte swizzle atom.
static bool hasSupportedTileLayouts(ttg::MemDescType a, ttg::MemDescType b,
                                    ttg::MemDescType dTy, DescriptorLoadOp act,
                                    DescriptorLoadOp weights) {
  auto *ctx = a.getContext();
  auto cga = ttg::CGAEncodingAttr::get1CTALayout(ctx, 2);
  auto sharedLayout = [&](unsigned bits) {
    return ttg::NVMMASharedEncodingAttr::get(ctx, 128,
                                             /*transposed=*/false, bits,
                                             /*fp4Padded=*/false, cga);
  };
  auto shared = ttg::SharedMemorySpaceAttr::get(ctx);
  auto bf16 = BFloat16Type::get(ctx);
  auto aTy = ttg::MemDescType::get({128, 128}, bf16, sharedLayout(16), shared);
  auto bTy = ttg::MemDescType::get({128, 256}, bf16, sharedLayout(16), shared);
  auto dEnc = dyn_cast<TensorMemoryEncodingAttr>(dTy.getEncoding());
  auto weightTy = weights.getType();
  return a == aTy && b == bTy &&
         isa<Float8E4M3FNType>(weightTy.getElementType()) &&
         act.getDesc().getType().getSharedLayout() == aTy.getEncoding() &&
         weights.getDesc().getType().getSharedLayout() == sharedLayout(8) &&
         act.getDesc().getType().getShape() == aTy.getShape() &&
         weights.getDesc().getType().getShape() == bTy.getShape() &&
         dTy.getShape() == ArrayRef<int64_t>{128, 256} &&
         dTy.getElementType().isF32() && dEnc && dEnc.getBlockM() == 128 &&
         dEnc.getBlockN() == 256 && dEnc.getColStride() == 1 &&
         !dEnc.getTwoCTAs();
}

// Performance policy for the launch configurations enabled by the backend.
// Extra staging allocations or other MMAs can change the shared memory budget.
// Only the straight-line, two-stage warp-specialized pipeline was measured.
static bool isProfitableToSplit(scf::ForOp loop, TMEMAllocOp accumulator,
                                ArrayRef<Operation *> pipeline) {
  if (!isa<FuncOp>(loop->getParentOp()) ||
      !loop->hasAttr(kWarpSpecializeAttrName) ||
      getNumStagesOrDefault(loop, /*defaultNumStages=*/2) != 2)
    return false;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (llvm::is_contained(pipeline, &op))
      continue;
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::ConstantOp>(
            op) ||
        !isa<IntegerType>(op.getResult(0).getType()))
      return false;
  }
  auto walk = loop->getParentOp()->walk([&](Operation *op) {
    if (isa<ttg::LocalAllocOp, TMEMAllocOp, DescriptorOpInterface,
            MMAv5OpInterface, scf::ForOp, scf::WhileOp>(op) &&
        op != accumulator && op != loop && !llvm::is_contained(pipeline, op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return !walk.wasInterrupted();
}

// Two 32 KiB weight buffers let conversion overlap MMA while the two
// activation views keep sharing the original allocation.
class SplitConvertedWeight : public OpRewritePattern<TCGen5MMAOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TCGen5MMAOp mma,
                                PatternRewriter &rewriter) const override {
    // Require a synchronous MMA with a single accumulator chain and
    // exclusive use of the operations that will be replaced.
    auto loop = dyn_cast<scf::ForOp>(mma->getParentOp());
    if (!loop || mma.getTwoCtas() || mma.getIsAsync() || mma.getMulticast() ||
        mma.getAType() || mma.getBType() || !mma.getBarriers().empty())
      return failure();

    auto a = mma.getA().getDefiningOp<ttg::LocalAllocOp>();
    auto b = mma.getB().getDefiningOp<ttg::LocalAllocOp>();
    auto d = mma.getD().getDefiningOp<TMEMAllocOp>();
    if (!a || !b || !d || !a.getSrc() || !b.getSrc() || !a->hasOneUse() ||
        !b->hasOneUse() || d->getBlock() != loop->getBlock())
      return failure();
    auto act = a.getSrc().getDefiningOp<DescriptorLoadOp>();
    auto castWeights = b.getSrc().getDefiningOp<FpToFpOp>();
    if (!act || !act->hasOneUse() || !castWeights || !castWeights->hasOneUse())
      return failure();
    auto weights = castWeights.getSrc().getDefiningOp<DescriptorLoadOp>();
    if (!weights || !weights->hasOneUse() ||
        !hasSingleAccumulator(loop, mma, d))
      return failure();

    Operation *pipeline[] = {act, weights, castWeights, a, b, mma};
    if (!llvm::all_of(pipeline, [&](Operation *op) {
          return op->getBlock() == loop.getBody();
        }))
      return failure();

    auto aTy = a.getType();
    auto bTy = b.getType();
    if (!hasSupportedTileLayouts(aTy, bTy, mma.getD().getType(), act, weights))
      return rewriter.notifyMatchFailure(mma, "unsupported tile or layout");
    if (!isProfitableToSplit(loop, d, pipeline))
      return rewriter.notifyMatchFailure(mma, "outside measured pipeline");

    // Infer all distributed weight layouts before making any changes.
    auto weightTy = weights.getType();
    auto enc = weightTy.getEncoding();
    auto *infer = dyn_cast<DialectInferLayoutInterface>(&enc.getDialect());
    Attribute reshaped, transposed, half;
    if (!infer ||
        failed(infer->inferReshapeOpEncoding(weightTy.getShape(), enc,
                                             {2, 64, 256}, reshaped, {})) ||
        failed(infer->inferTransOpEncoding(reshaped, {2, 64, 256}, {1, 2, 0},
                                           transposed, {})) ||
        failed(infer->inferSplitOpEncoding(transposed, half, {64, 256, 2}, {})))
      return failure();
    auto loc = castWeights.getLoc();
    auto type = [&](ArrayRef<int64_t> shape, Attribute layout) {
      return RankedTensorType::get(shape, weightTy.getElementType(), layout);
    };
    Value reshape =
        ReshapeOp::create(rewriter, loc, type({2, 64, 256}, reshaped), weights,
                          /*efficientLayout=*/false);
    Value trans = TransOp::create(rewriter, loc, type({64, 256, 2}, transposed),
                                  reshape, ArrayRef<int32_t>{1, 2, 0});
    auto halfTy = type({64, 256}, half);
    auto split = SplitOp::create(rewriter, loc, halfTy, halfTy, trans);
    auto bf16 = rewriter.getBF16Type();
    auto aHalf = aTy.cloneWith(ArrayRef<int64_t>{128, 64}, bf16);
    auto bHalf = ttg::MemDescType::get({64, 256}, bf16, bTy.getEncoding(),
                                       bTy.getMemorySpace());
    Value token = mma.getAccDep();
    Value useD = mma.getUseD();
    Value accumulate =
        arith::ConstantIntOp::create(rewriter, mma.getLoc(), 1, 1);
    for (auto [i, tile] : llvm::enumerate(split.getResults())) {
      Value view = ttg::MemDescSubsliceOp::create(
          rewriter, mma.getLoc(), aHalf, a,
          ArrayRef<int32_t>{0, static_cast<int32_t>(i * 64)});
      Value converted = FpToFpOp::create(rewriter, loc, halfTy.clone(bf16),
                                         tile, castWeights.getRoundingAttr());
      Value buffer =
          ttg::LocalAllocOp::create(rewriter, b.getLoc(), bHalf, converted);
      auto dot =
          TCGen5MMAOp::create(rewriter, mma.getLoc(), token.getType(), view,
                              buffer, mma.getD(), token, useD, mma.getPred());
      token = dot.getToken();
      useD = accumulate;
    }
    rewriter.replaceOp(mma, token);
    rewriter.eraseOp(b);
    rewriter.eraseOp(castWeights);
    return success();
  }
};

template <class MMAOpTy>
Attribute getLHSTMemLayout(MMAOpTy tcGen5MMAOp, gpu::MemDescType lhsTMEMType) {
  int numWarps = ttg::lookupNumWarps(tcGen5MMAOp);
  return nvidia_gpu::getDefaultLayoutForTmemLdSt(lhsTMEMType, numWarps);
}

template <class MMAOpTy> class LHSToTMem : public OpRewritePattern<MMAOpTy> {
public:
  using OpRewritePattern<MMAOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(MMAOpTy tcGen5MMAOp,
                                PatternRewriter &rewriter) const override {
    MLIRContext *context = tcGen5MMAOp->getContext();
    Location loc = tcGen5MMAOp.getLoc();
    auto lhs = tcGen5MMAOp.getA();
    auto localAllocOp = lhs.template getDefiningOp<ttg::LocalAllocOp>();
    if (!localAllocOp)
      return failure();
    // Limit the liverange of the TMem allocations to single block.
    if (localAllocOp->getParentRegion() != tcGen5MMAOp->getParentRegion())
      return failure();
    Value src = localAllocOp.getSrc();
    auto srcType = cast<RankedTensorType>(src.getType());
    auto srcLayout = srcType.getEncoding();
    auto accType = tcGen5MMAOp.getD().getType();
    auto accEnc = cast<TensorMemoryEncodingAttr>(accType.getEncoding());
    auto cgaLayout = triton::gpu::getCGALayout(lhs.getType().getEncoding());
    unsigned elemBitWidth = lhs.getType().getElementTypeBitWidth();
    if (!llvm::is_contained({8, 16, 32}, elemBitWidth)) {
      return failure();
    }
    // Padded fp4 operand cannot be trivially promoted to TMEM.
    if (isFp4Padded(lhs.getType().getEncoding())) {
      return failure();
    }
    unsigned blockM = accEnc.getBlockM();
    bool twoCTAs = accEnc.getTwoCTAs();
    int64_t blockN = lhs.getType().getDimSize(1);
    // Each 64-row half computes a different part of N and needs all of K.
    if (twoCTAs && blockM == 64)
      blockN *= 2;
    if (blockN > kMaxTMemBlockN)
      return failure();
    auto aTMemEncoding = TensorMemoryEncodingAttr::get(
        context, blockM, blockN, /*colStride=*/1, cgaLayout, twoCTAs);
    Attribute tensorMemorySpace =
        triton::nvidia_gpu::TensorMemorySpaceAttr::get(context);
    ttg::MemDescType lhsMemDescType = ttg::MemDescType::get(
        lhs.getType().getShape(), lhs.getType().getElementType(), aTMemEncoding,
        tensorMemorySpace,
        /*mutableMemory=*/false);
    if (!areTMemRowsAligned(lhsMemDescType, accType))
      return failure();
    bool layoutTmemCompatible =
        isDistributedLayoutTMemCompatible(tcGen5MMAOp, srcType, lhsMemDescType);
    Attribute newLayout = srcLayout;
    if (!layoutTmemCompatible) {
      if (!comesFromLoadOrBlockArg(src) ||
          triton::tools::getBoolEnv("ALLOW_LHS_TMEM_LAYOUT_CONVERSION")) {
        newLayout = getLHSTMemLayout(tcGen5MMAOp, lhsMemDescType);
      } else {
        return failure();
      }
    }
    rewriter.setInsertionPointAfter(localAllocOp);
    if (newLayout != srcLayout) {
      auto ty = cast<RankedTensorType>(src.getType());
      auto newTy = ty.cloneWithEncoding(newLayout);
      src = ttg::ConvertLayoutOp::create(rewriter, loc, newTy, src);
    }
    Value tMemAlloc = TMEMAllocOp::create(rewriter, loc, lhsMemDescType, src);
    tcGen5MMAOp.getAMutable().assign(tMemAlloc);
    return success();
  }
};
} // namespace

class TritonNvidiaGPUPromoteLHSToTMemPass
    : public impl::TritonNvidiaGPUPromoteLHSToTMemPassBase<
          TritonNvidiaGPUPromoteLHSToTMemPass> {
public:
  using TritonNvidiaGPUPromoteLHSToTMemPassBase<
      TritonNvidiaGPUPromoteLHSToTMemPass>::
      TritonNvidiaGPUPromoteLHSToTMemPassBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    RewritePatternSet patterns(context);
    // Try the split before ordinary LHS promotion (benefit 1), which would
    // remove the shared activation needed for the two views.
    if (splitWeights)
      patterns.add<SplitConvertedWeight>(context, PatternBenefit(2));
    patterns.add<LHSToTMem<TCGen5MMAOp>>(context);
    patterns.add<LHSToTMem<TCGen5MMAScaledOp>>(context);
    if (applyPatternsGreedily(m, std::move(patterns)).failed()) {
      signalPassFailure();
    }
  }
};

} // namespace nvidia_gpu
} // namespace triton
} // namespace mlir

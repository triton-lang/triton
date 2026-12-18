#include "LDSEncoding.h"
#include "amd/lib/TritonAMDGPUToLLVM/AsyncUtility.h"
#include "amd/lib/TritonAMDGPUTransforms/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/CGAEncodingAttr.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/Support/Debug.h"

#undef DEBUG_TYPE
#define DEBUG_TYPE "tritonamdgpu-pipeline-lower-loops"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using mlir::triton::amdgpu::TargetFeatures;

namespace mlir {

// On targets without direct-to-LDS scatter support, a direct-to-LDS copy
// requires enough data per CTA for each lane to write at least 32 bits into
// LDS. The source layout itself may still be suboptimal here; CoalesceAsyncCopy
// can rewrite it before the final direct-to-LDS lowering checks coalescing
// legality.
static bool
hasEnoughCTABytesForDirectToLds(tt::LoadOp loadOp,
                                const tt::AMD::TargetInfo &targetInfo) {
  if (targetInfo.supportsDirectToLdsScatter())
    return true;

  auto srcTy = dyn_cast<RankedTensorType>(loadOp.getResult().getType());
  if (!srcTy)
    return true;

  int64_t ctaTileBits = mlir::product(ttg::getShapePerCTA(srcTy)) *
                        getIntOrFloatOrPtrBitWidth(srcTy.getElementType());
  return ctaTileBits >= 32 * targetInfo.getWarpSize();
}

bool canBeConvertedToAsyncLoad(unsigned numBuffers, tt::LoadOp loadOp,
                               ttg::SharedEncodingTrait sharedEnc,
                               tt::ModuleAxisInfoAnalysis &axisInfoAnalysis,
                               const tt::AMD::TargetInfo &targetInfo) {
  // If we have a single buffer we would require another barrier after the
  // local_reads so instead we fall back to pipeline with registers
  // Removing this check will create incorrect IR, see
  // MembarUtility.h:membarFilter
  if (numBuffers <= 1)
    return false;

  // Checks whether the global pointer's contiguity and mask alignment allows
  // for at least 32 bit wide loads.
  if (!triton::canBeConvertedToAsyncLoad(loadOp, axisInfoAnalysis))
    return false;

  using tt::amdgpu::ISAFamily;
  bool hasDirectToLdsPath =
      llvm::is_contained({ISAFamily::CDNA3, ISAFamily::CDNA4, ISAFamily::CDNA5},
                         targetInfo.getISAFamily());

  // On targets without scatter support, reject CTA tiles that are too small to
  // provide one 32-bit direct-to-LDS write per lane. Layout-specific coalescing
  // is checked later, after CoalesceAsyncCopy has a chance to rewrite the src.
  if (hasDirectToLdsPath &&
      !hasEnoughCTABytesForDirectToLds(loadOp, targetInfo))
    return false;

  if (sharedEnc && hasDirectToLdsPath) {
    // Compute the final vecSize we can use for the combination of
    // sourceEncoding and sharedEncoding. We can only use AsyncCopy if the
    // target supports the requested or a smaller vecSize because we cannot
    // stride when loading directly to lds on GFX9
    auto srcTy = cast<RankedTensorType>(loadOp.getPtr().getType());
    auto regLayout = triton::gpu::toLinearLayout(srcTy);
    // It's the allocation so we trim the multibuffer dimension
    auto srcShape = srcTy.getShape();
    triton::LinearLayout sharedLayout;
    auto paddedEnc = dyn_cast<triton::gpu::PaddedSharedEncodingAttr>(sharedEnc);
    if (paddedEnc) {
      sharedLayout = paddedEnc.getLinearComponent();
    } else {
      sharedLayout = triton::gpu::toLinearLayout(srcShape, sharedEnc);
    }
    auto regToSharedLayout = regLayout.invertAndCompose(sharedLayout);

    unsigned elemBitWidth = tt::getPointeeBitWidth(srcTy);
    unsigned vecSize = regToSharedLayout.getNumConsecutiveInOut();
    if (paddedEnc)
      vecSize = std::min(vecSize, paddedEnc.getMinInterval());

    if (fitToValidDirectToLdsVecSize(vecSize, elemBitWidth, targetInfo) == 0)
      return false;
  }

  return true;
}

// Returns the vectorization of `regTy`'s layout if it holds an MFMA dot
// operand of `mfmaEnc` in transposed orientation, and 0 otherwise. The
// layout is transposed iff it contains a single MFMA operand tile
// transposed into the loaded tile's orientation.
static unsigned getVecIfTransposedOperand(RankedTensorType regTy,
                                          ttg::AMDMfmaEncodingAttr mfmaEnc,
                                          unsigned opIdx) {
  if (regTy.getRank() != 2 || opIdx >= 2 ||
      mfmaEnc.getRank() != regTy.getRank())
    return 0;
  auto regLL = ttg::toLinearLayout(regTy);

  // In the loaded tile's orientation the operand's K dim is dim 0 for operand
  // A and dim 1 for operand B. The register contiguity along it gives the
  // operand's kWidth.
  auto outNames = llvm::to_vector(regLL.getOutDimNames());
  auto measured =
      opIdx == 0 ? regLL : regLL.transposeOuts({outNames[1], outNames[0]});
  unsigned kWidth = measured.getNumConsecutiveInOut();
  if (kWidth < 2)
    return 0;

  auto instrShape = mfmaEnc.getInstrShape();
  SmallVector<int64_t> tileShape =
      opIdx == 0 ? SmallVector<int64_t>{instrShape[0], instrShape[2]}
                 : SmallVector<int64_t>{instrShape[2], instrShape[1]};
  auto *ctx = regTy.getContext();
  auto tileDotEnc =
      ttg::DotOperandEncodingAttr::get(ctx, opIdx, mfmaEnc, kWidth);
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto tileLL = ttg::toLinearLayout(tileShape, tileDotEnc)
                    .sublayout({kReg, kLane}, outNames);
  auto transposedTileLL = transposeLinearLayout(tileLL, {1, 0});
  if (!divideLeft(regLL, transposedTileLL).has_value())
    return 0;
  return kWidth;
}

std::optional<ttg::SharedEncodingTrait> getSharedEncIfAllUsersAreDotEnc(
    Operation *loadOp, tt::ModuleAxisInfoAnalysis &axisInfoAnalysis,
    const TargetFeatures &targetFeatures, const tt::AMD::TargetInfo &targetInfo,
    bool useAsyncCopy) {
  assert(loadOp);
  Value loadedValue = loadOp->getResult(0);
  llvm::SmallVector<ttg::SharedEncodingTrait> sharedEncs;
  for (Operation *user : loadedValue.getUsers()) {
    LDBG(" getSharedEncIfAllUsersAreDotEnc current user: " << *user);
    if (user->getNumResults() != 1)
      return std::nullopt;

    ttg::SharedEncodingTrait tempAttr;
    Value userResult = user->getResult(0);
    Type userResType = userResult.getType();
    if (auto memDesc = dyn_cast<ttg::MemDescType>(userResType)) {
      // First time we find a shared encoding in the chain, save it and try to
      // use it if it is compatible with the other users.
      tempAttr = cast<ttg::SharedEncodingTrait>(memDesc.getEncoding());
      // If the immediate user is ttg::LocalAllocOp, likely it's created in
      // TritonAMDGPUOptimizeDotOperands. We should just respect it.
      if (!isa<ttg::LocalAllocOp>(user) &&
          !getSharedEncIfAllUsersAreDotEnc(user, axisInfoAnalysis,
                                           targetFeatures, targetInfo,
                                           useAsyncCopy)) {
        return std::nullopt;
      }
      LDBG("Deduced shared encoding candidate from memDesc: " << tempAttr);
      sharedEncs.push_back(tempAttr);
    } else {
      if (!(isa<ttg::ConvertLayoutOp>(user) ||
            user->hasTrait<OpTrait::LocalLoadTrait>()))
        return std::nullopt;

      auto srcTy = cast<ttg::TensorOrMemDesc>(loadedValue.getType());
      auto cgaLayout = ttg::getCGALayout(srcTy.getEncoding());

      auto order = getOrderForMemory(srcTy);
      if (useAsyncCopy && !targetInfo.supportsDirectToLdsScatter()) {
        // For architectures that don't support scattering into LDS we must
        // ensure that each warp writes a contiguous memory chunk. This requires
        // the shared memory order to follow the thread order, while preserving
        // the fastest dimension from the memory order if it's contiguous > 1 to
        // keep vectorization.
        auto srcTensorTy = cast<RankedTensorType>(srcTy);
        auto regOrder = triton::gpu::getOrder(srcTensorTy);
        auto threadOrder = triton::gpu::getThreadOrder(srcTensorTy);

        SetVector<unsigned> orderSet;

        auto regContig =
            triton::gpu::getContigPerThread(srcTensorTy)[regOrder[0]];
        unsigned elemBitWidth =
            getIntOrFloatOrPtrBitWidth(srcTy.getElementType());
        unsigned finalRegContig =
            fitToValidDirectToLdsVecSize(regContig, elemBitWidth, targetInfo);
        // We only apply the order change if we find a vector size which works
        // for async copy.
        if (finalRegContig > 0) {
          // Preserve the fastest reg dim for contig > 1 to keep vectorization.
          if (finalRegContig > 1)
            orderSet.insert(order[0]);
          orderSet.insert(threadOrder.begin(), threadOrder.end());
          order = orderSet.takeVector();
        }
      }

      unsigned bitWidth = getIntOrFloatOrPtrBitWidth(srcTy.getElementType());
      SmallVector<unsigned> sharedOrder;
      int rank = order.size();
      // TODO rework this when shared -> dotOperand conversions support
      // arbitrary shared memory ordering
      if (rank == 3) {
        // Move the batch dimension (dim #0) to be the last so that it will be
        // the slowest varying dimension.
        for (unsigned i = 0; i < rank; ++i)
          if (order[i] != 0)
            sharedOrder.emplace_back(order[i]);
        sharedOrder.emplace_back(0);
      } else {
        sharedOrder = order;
      }

      auto userResEnc = cast<ttg::TensorOrMemDesc>(userResType).getEncoding();
      if (auto dotOpEnc = dyn_cast<ttg::DotOperandEncodingAttr>(userResEnc)) {
        // Determine if we can use padded layouts and fallback to swizzled
        // layouts if not
        bool canUseAsyncCopy = false;
        if (useAsyncCopy && isa<tt::LoadOp>(loadOp)) {
          // We pass numBuffers=2 because we assume the schedule will not
          // determine a single buffer (which does not work with AsyncCopy)
          canUseAsyncCopy = canBeConvertedToAsyncLoad(
              2, cast<tt::LoadOp>(loadOp), {}, axisInfoAnalysis, targetInfo);
        }
        tempAttr = composePaddedLayout(targetFeatures, dotOpEnc.getOpIdx(),
                                       dotOpEnc.getKWidth(), srcTy, sharedOrder,
                                       dotOpEnc, canUseAsyncCopy);
        if (!tempAttr) {
          tempAttr = ttg::SwizzledSharedEncodingAttr::get(
              loadedValue.getContext(), dotOpEnc, srcTy.getShape(), sharedOrder,
              cgaLayout, bitWidth, /*needTrans=*/false);
        }
        LDBG("Deduced shared encoding candidate from dot layout: " << tempAttr);
        sharedEncs.push_back(tempAttr);
      } else if (auto llEnc = dyn_cast<ttg::LinearEncodingAttr>(userResEnc)) {
        // We use linear layout directly for scaled dot fp8 operands. For such
        // cases, we need to look further down the def-use chain to find the dot
        // op for the mfma layout to deduce operand index and other information.
        unsigned opIdx;
        unsigned vecSize;
        if (auto mfmaEnc = getDotEncoding<ttg::AMDMfmaEncodingAttr>(
                userResult, &opIdx, &vecSize)) {
          LDBG("deduced opIdx: " << opIdx << "; deduced vecSize: " << vecSize);
          // If the dot consumes the loaded tile transposed (e.g. through
          // tl.trans), compose the shared layout for the transposed operand
          // with its vectorization.
          bool needTrans = false;
          if (unsigned transVec = getVecIfTransposedOperand(
                  cast<RankedTensorType>(userResType), mfmaEnc, opIdx)) {
            needTrans = true;
            vecSize = transVec;
          }
          tempAttr = mfmaEnc.composeSharedLayoutForOperand(
              cgaLayout, opIdx, srcTy.getShape(), order, vecSize, bitWidth,
              needTrans);
          LDBG("Deduced shared encoding candidate from mfma layout: "
               << tempAttr);
          sharedEncs.push_back(tempAttr);
        } else if (auto dotEnc = getDotEncoding<ttg::AMDWmmaEncodingAttr>(
                       userResult, &opIdx, &vecSize)) {
          LDBG("deduced opIdx: " << opIdx << "; deduced vecSize: " << vecSize);
          tempAttr = dotEnc.composeSharedLayoutForOperand(
              cgaLayout, opIdx, srcTy.getShape(), order, vecSize, bitWidth,
              /*needTrans=*/false);
          LDBG("Deduced shared encoding candidate from wmma layout: "
               << tempAttr);
          sharedEncs.push_back(tempAttr);
        }
      }
    }
  }

  auto equalSharedEncIgnoreVec = [](ttg::SwizzledSharedEncodingAttr a,
                                    ttg::SwizzledSharedEncodingAttr b) {
    if (!a || !b)
      return false;
    return (a.getPerPhase() == b.getPerPhase() &&
            a.getMaxPhase() == b.getMaxPhase() &&
            a.getOrder() == b.getOrder() &&
            a.getCGALayout() == b.getCGALayout());
  };
  if (sharedEncs.empty() || !sharedEncs.front())
    return std::nullopt;
  auto maxVecSharedEnc = sharedEncs.front();

  // TODO add support for padded layouts. Right now they will use a separate
  // allocation
  for (auto sharedEnc : llvm::drop_begin(sharedEncs, 1)) {
    auto maybeSwizzShared =
        dyn_cast<ttg::SwizzledSharedEncodingAttr>(sharedEnc);
    auto maybeSwizzMaxVec =
        dyn_cast<ttg::SwizzledSharedEncodingAttr>(maxVecSharedEnc);

    if (!equalSharedEncIgnoreVec(maybeSwizzShared, maybeSwizzMaxVec)) {
      LDBG("Incompatible shared encodings");
      return std::nullopt;
    }
    if (maybeSwizzShared.getVec() > maybeSwizzMaxVec.getVec()) {
      maxVecSharedEnc = sharedEnc;
    }
  }

  LDBG("Deduced shared encoding: " << maxVecSharedEnc);

  return maxVecSharedEnc;
}

} // namespace mlir

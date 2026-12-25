#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "Dialect/TritonAMDGPU/Utility/CommonUtils.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/Support/MathExtras.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

// A local_load whose only user is a tt.trans, whose users in turn write the
// result back to shared memory along the dimension that was not contiguous in
// the source buffer, moves a transpose through registers. With the default
// layouts one side of that move is narrow: either the load or the store
// accesses one element at a time.
//
// When the target has a transposing LDS load (ds_read_tr / ds_load_tr), give
// the local_load a layout that the instruction can produce directly and whose
// transpose holds a full 128-bit vector per thread along the store's
// contiguous dimension. Both the load and the store are then vectorized and
// no layout conversion is needed.

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUOPTIMIZETRANSPOSEDLOCALLOAD
#include "TritonAMDGPUTransforms/Passes.h.inc"

namespace {

using triton::LinearLayout;

// The tensor dimension along which consecutive (unpadded) shared memory
// offsets advance, if there is a single such dimension.
std::optional<unsigned> getContiguousDim(ttg::MemDescType ty) {
  LinearLayout ll = ttg::toLinearLayoutIgnoringPadding(ty);
  auto kOffset = StringAttr::get(ty.getContext(), "offset");
  if (!ll.hasInDim(kOffset) || ll.getInDimSizeLog2(kOffset) == 0)
    return std::nullopt;
  std::optional<unsigned> dim;
  for (auto [i, v] : llvm::enumerate(ll.getBasis(kOffset, 0))) {
    if (v == 0)
      continue;
    if (dim || v != 1)
      return std::nullopt;
    dim = i;
  }
  return dim;
}

// Whether a local_load from `srcTy` to a tensor with layout `dstLL` lowers to
// a transposing LDS load.
bool canLowerToTransposedLoad(
    const LinearLayout &dstLL, ttg::MemDescType srcTy,
    const tt::amdgpu::TargetFeatures::LDSTransLoadParams &params,
    unsigned bitWidth) {
  if (!tt::AMD::canUseDsReadTrOnSource(srcTy, params, bitWidth))
    return false;
  auto kBlock = StringAttr::get(srcTy.getContext(), "block");
  auto cvt = dstLL.invertAndCompose(ttg::toLinearLayoutIgnoringPadding(srcTy))
                 .quotient({kBlock});
  return cvt && tt::AMD::divideByDsReadTrTile(
                    *cvt, params, ttg::getSharedSubviewMasks(srcTy).offset);
}

// Builds a layout for the loaded (pre-transpose) tensor:
//   - `vec` registers along `vecDim`, so that after the transpose each thread
//     holds a contiguous vector along the store's contiguous dimension;
//   - the first log2(tileSize) lane bases along `contigDim`, the source
//     buffer's contiguous dimension, as the transposing load requires;
//   - the remaining lanes, the warps and the remaining registers spread over
//     the rest of the tensor.
// Returns nullopt if the tensor is too small to give every lane and warp
// distinct elements.
std::optional<LinearLayout>
buildTransposedLoadLayout(MLIRContext *ctx, ArrayRef<int64_t> shape,
                          unsigned contigDim, unsigned vecDim, unsigned vec,
                          unsigned tileSize, unsigned lanesPerWarp,
                          unsigned numWarps) {
  unsigned rank = shape.size();
  SmallVector<unsigned> capacity, used(rank, 0);
  for (int64_t s : shape) {
    if (!llvm::isPowerOf2_64(s))
      return std::nullopt;
    capacity.push_back(llvm::Log2_64(s));
  }

  using Bases = std::vector<std::vector<int32_t>>;
  auto take = [&](Bases &bases, unsigned dim) {
    std::vector<int32_t> basis(rank, 0);
    basis[dim] = 1 << used[dim]++;
    bases.push_back(std::move(basis));
  };
  // Takes `count` bases, filling the dimensions in `prefs` in order.
  auto fill = [&](Bases &bases, unsigned count,
                  ArrayRef<unsigned> prefs) -> bool {
    for (unsigned i = 0; i < count; ++i) {
      auto it = llvm::find_if(
          prefs, [&](unsigned d) { return used[d] < capacity[d]; });
      if (it == prefs.end())
        return false;
      take(bases, *it);
    }
    return true;
  };

  SmallVector<unsigned> otherDims;
  for (unsigned d = 0; d < rank; ++d)
    if (d != contigDim && d != vecDim)
      otherDims.push_back(d);
  SmallVector<unsigned> vecFirst{vecDim, contigDim};
  vecFirst.append(otherDims);

  Bases regBases, laneBases, warpBases;
  if (!fill(regBases, llvm::Log2_32(vec), {vecDim}) ||
      !fill(laneBases, llvm::Log2_32(tileSize), {contigDim}) ||
      !fill(laneBases, llvm::Log2_32(lanesPerWarp) - llvm::Log2_32(tileSize),
            vecFirst) ||
      !fill(warpBases, llvm::Log2_32(numWarps), vecFirst))
    return std::nullopt;
  unsigned remaining = 0;
  for (unsigned d = 0; d < rank; ++d)
    remaining += capacity[d] - used[d];
  if (!fill(regBases, remaining, vecFirst))
    return std::nullopt;

  SmallVector<std::pair<StringAttr, int32_t>> outDims;
  for (unsigned d = 0; d < rank; ++d)
    outDims.push_back({StringAttr::get(ctx, "dim" + Twine(d)),
                       static_cast<int32_t>(shape[d])});
  LinearLayout::BasesT bases;
  bases[StringAttr::get(ctx, "register")] = std::move(regBases);
  bases[StringAttr::get(ctx, "lane")] = std::move(laneBases);
  bases[StringAttr::get(ctx, "warp")] = std::move(warpBases);
  bases[StringAttr::get(ctx, "block")] = {};
  return LinearLayout(std::move(bases), outDims, /*requireSurjective=*/true);
}

void optimizeTransposedLocalLoad(ttg::LocalLoadOp load,
                                 const tt::amdgpu::TargetFeatures &features) {
  if (!load->hasOneUse())
    return;
  auto trans = dyn_cast<tt::TransOp>(*load->user_begin());
  if (!trans)
    return;

  ttg::MemDescType srcTy = load.getSrc().getType();
  RankedTensorType dstTy = load.getType();
  if (!dstTy.getElementType().isIntOrFloat())
    return;
  unsigned bitWidth = dstTy.getElementTypeBitWidth();
  auto params = features.queryLDSTransLoadParams(bitWidth);
  if (!params)
    return;

  // Every user of the transpose must write it to shared memory, along the
  // same dimension.
  std::optional<unsigned> storeDim;
  for (OpOperand &use : trans->getUses()) {
    Operation *user = use.getOwner();
    ttg::MemDescType memTy;
    if (auto alloc = dyn_cast<ttg::LocalAllocOp>(user))
      memTy = alloc.getType();
    else if (auto store = dyn_cast<ttg::LocalStoreOp>(user);
             store && store.getSrc() == trans.getResult())
      memTy = store.getDst().getType();
    else
      return;
    auto dim = getContiguousDim(memTy);
    if (!dim || (storeDim && *storeDim != *dim))
      return;
    storeDim = dim;
  }
  if (!storeDim)
    return;

  auto contigDim = getContiguousDim(srcTy);
  if (!contigDim)
    return;
  // The dimension of the loaded tensor that becomes the store's contiguous
  // dimension after the transpose.
  unsigned vecDim = trans.getOrder()[*storeDim];
  if (vecDim == *contigDim)
    return;

  MLIRContext *ctx = load.getContext();
  LinearLayout curLL = ttg::toLinearLayout(dstTy);
  auto kLane = StringAttr::get(ctx, "lane");
  auto kWarp = StringAttr::get(ctx, "warp");
  auto kBlock = StringAttr::get(ctx, "block");
  if (curLL.getInDimSize(kBlock) != 1)
    return;
  if (canLowerToTransposedLoad(curLL, srcTy, *params, bitWidth))
    return;

  ArrayRef<int64_t> shape = dstTy.getShape();
  unsigned vec = std::min<int64_t>(128 / bitWidth, shape[vecDim]);
  auto newLL = buildTransposedLoadLayout(
      ctx, shape, *contigDim, vecDim, vec, params->tileSize,
      curLL.getInDimSize(kLane), curLL.getInDimSize(kWarp));
  if (!newLL || !canLowerToTransposedLoad(*newLL, srcTy, *params, bitWidth))
    return;

  OpBuilder builder(trans);
  auto newTy =
      dstTy.cloneWithEncoding(ttg::LinearEncodingAttr::get(ctx, *newLL));
  auto newLoad = cast<ttg::LocalLoadOp>(builder.clone(*load));
  newLoad.getResult().setType(newTy);
  Value newTrans = tt::TransOp::create(builder, trans.getLoc(),
                                       newLoad.getResult(), trans.getOrder());
  trans.getResult().replaceAllUsesWith(newTrans);
  trans->erase();
  load->erase();
}

} // namespace

struct TritonAMDGPUOptimizeTransposedLocalLoadPass
    : impl::TritonAMDGPUOptimizeTransposedLocalLoadBase<
          TritonAMDGPUOptimizeTransposedLocalLoadPass> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    auto features = tt::amdgpu::TargetFeatures::fromModuleOp(mod);
    SmallVector<ttg::LocalLoadOp> loads;
    mod.walk([&](ttg::LocalLoadOp load) { loads.push_back(load); });
    for (ttg::LocalLoadOp load : loads)
      optimizeTransposedLocalLoad(load, features);
  }
};

} // namespace mlir

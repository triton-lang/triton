#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "Dialect/TritonAMDGPU/Utility/CommonUtils.h"
#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/Support/MathExtras.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

// A local_load followed by a tt.trans moves a transpose through registers.
// When the transposed value is stored along the dimension that was not
// contiguous in the source buffer, either directly or after element-wise ops,
// the default layouts make one side narrow: either the shared memory load or
// the store accesses one element at a time.
//
// When the target has a transposing LDS load (ds_read_tr / ds_load_tr), give
// the local_load a layout that the instruction can produce directly and whose
// transpose holds a 128-bit vector per thread along the stores' contiguous
// dimension. The element-wise ops in between, and global loads feeding them,
// take the transposed layout as well. Stores can go to shared memory
// (local_alloc / local_store) or to global memory (tt.store). Both the load
// and the stores are then vectorized.
//
// Pointer, mask and constant operands of the rewritten ops are converted to
// the new layout; RemoveLayoutConversions, which runs after this pass,
// recomputes them in it.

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
//   - the remaining lanes along `vecDim` first, then registers until `vecDim`
//     is covered, so that each warp holds whole rows along it;
//   - the warps and the remaining registers spread over the rest.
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

  auto remaining = [&] {
    unsigned n = 0;
    for (unsigned d = 0; d < rank; ++d)
      n += capacity[d] - used[d];
    return n;
  };
  unsigned warpBits = llvm::Log2_32(numWarps);
  Bases regBases, laneBases, warpBases;
  if (!fill(regBases, llvm::Log2_32(vec), {vecDim}) ||
      !fill(laneBases, llvm::Log2_32(tileSize), {contigDim}) ||
      !fill(laneBases, llvm::Log2_32(lanesPerWarp) - llvm::Log2_32(tileSize),
            vecFirst) ||
      remaining() < warpBits)
    return std::nullopt;
  // Cover the rest of `vecDim` with registers before splitting the tensor
  // across warps, so that each warp stores whole rows.
  fill(regBases,
       std::min(capacity[vecDim] - used[vecDim], remaining() - warpBits),
       {vecDim});
  if (!fill(warpBases, warpBits, vecFirst) ||
      !fill(regBases, remaining(), vecFirst))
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

// Element-wise ops take any distributed layout, as long as all their tensor
// operands and results share it.
bool isElementwise(Operation *op) {
  return op->getNumRegions() == 0 && op->getNumResults() > 0 &&
         op->hasTrait<OpTrait::Elementwise>() &&
         llvm::all_of(op->getResultTypes(),
                      [](Type t) { return isa<RankedTensorType>(t); });
}

// Whether `root` is computed only from constants and index or pointer
// arithmetic, which RemoveLayoutConversions can recompute in another layout
// instead of converting it.
bool isCheapToRelayout(Value root) {
  SmallVector<Value> worklist{root};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!isa<RankedTensorType>(v.getType()) || !seen.insert(v).second)
      continue;
    Operation *def = v.getDefiningOp();
    if (!def)
      return false;
    if (!isa<arith::ConstantOp, tt::MakeRangeOp, tt::SplatOp, tt::ExpandDimsOp,
             tt::BroadcastOp, tt::AddPtrOp>(def) &&
        !(isElementwise(def) && isMemoryEffectFree(def)))
      return false;
    llvm::append_range(worklist, def->getOperands());
  }
  return true;
}

// The pointer tensor type of a global load or store, if it has one.
RankedTensorType getGlobalPtrType(Operation *op) {
  return dyn_cast<RankedTensorType>(op->getOperand(0).getType());
}

// Whether each thread of a global load or store accesses at least `vec`
// consecutive elements along `dim`, capped at 128 bits.
bool accessesVector(Operation *op, unsigned dim, unsigned vec) {
  RankedTensorType ptrTy = getGlobalPtrType(op);
  auto pointeeTy =
      cast<tt::PointerType>(ptrTy.getElementType()).getPointeeType();
  if (!pointeeTy.isIntOrFloat())
    return false;
  unsigned maxVec = 128 / std::max(8u, pointeeTy.getIntOrFloatBitWidth());
  return ttg::getContigPerThread(ptrTy)[dim] >= std::min(vec, maxVec);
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

  // Collect the values that will take the transposed layout: the transpose,
  // the element-wise ops computing from it, and the global loads feeding
  // those ops. They must end in shared memory or global stores.
  SetVector<Value> values;
  SetVector<Operation *> ops;
  SmallVector<ttg::MemDescType> sharedDsts;
  SmallVector<Operation *> globalOps;
  SmallVector<Value> worklist;
  auto addValue = [&](Value v) {
    if (values.insert(v))
      worklist.push_back(v);
  };
  addValue(trans.getResult());
  for (size_t opIdx = 0; !worklist.empty() || opIdx < ops.size();) {
    if (!worklist.empty()) {
      Value v = worklist.pop_back_val();
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        if (auto alloc = dyn_cast<ttg::LocalAllocOp>(user)) {
          sharedDsts.push_back(alloc.getType());
          continue;
        }
        if (auto store = dyn_cast<ttg::LocalStoreOp>(user);
            store && store.getSrc() == v) {
          sharedDsts.push_back(store.getDst().getType());
          continue;
        }
        // A conversion between blocked or linear layouts becomes a no-op.
        if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(user)) {
          if (!isa<ttg::BlockedEncodingAttr, ttg::LinearEncodingAttr>(
                  cvt.getType().getEncoding()))
            return;
          addValue(cvt.getResult());
          continue;
        }
        if (!isa<tt::StoreOp>(user) && !isElementwise(user))
          return;
        if (!ops.insert(user))
          continue;
        if (isa<tt::StoreOp>(user))
          globalOps.push_back(user);
        for (Value result : user->getResults())
          addValue(result);
      }
      continue;
    }
    // Operands computed from memory, by global loads and element-wise ops,
    // take the new layout as well, so that no conversion is needed between
    // them. Pointer, mask and constant computations stay as they are.
    Operation *op = ops[opIdx++];
    for (Value operand : op->getOperands()) {
      if (!isa<RankedTensorType>(operand.getType()) ||
          values.contains(operand) || isCheapToRelayout(operand))
        continue;
      Operation *def = operand.getDefiningOp();
      bool isGlobalLoad = isa_and_nonnull<tt::LoadOp>(def);
      if (!isGlobalLoad &&
          !(def && isElementwise(def) && isMemoryEffectFree(def)))
        return;
      if (!ops.insert(def))
        continue;
      if (isGlobalLoad)
        globalOps.push_back(def);
      for (Value result : def->getResults())
        addValue(result);
    }
  }

  // The remaining tensor operands are converted to the new layout;
  // RemoveLayoutConversions then recomputes them in it.
  SmallVector<OpOperand *> sideInputs;
  for (Operation *op : ops)
    for (OpOperand &operand : op->getOpOperands())
      if (isa<RankedTensorType>(operand.get().getType()) &&
          !values.contains(operand.get()))
        sideInputs.push_back(&operand);

  auto contigDim = getContiguousDim(srcTy);
  if (!contigDim)
    return;
  ArrayRef<int64_t> shape = dstTy.getShape();
  ArrayRef<int32_t> order = trans.getOrder();

  // All stores must be contiguous along the same dimension of the transposed
  // tensor. The matching dimension of the loaded tensor is the one each thread
  // should hold a vector of.
  std::optional<unsigned> storeDim;
  auto addStoreDim = [&](std::optional<unsigned> dim) {
    if (!dim || (storeDim && *storeDim != *dim))
      return false;
    storeDim = dim;
    return true;
  };
  for (ttg::MemDescType memTy : sharedDsts)
    if (!addStoreDim(getContiguousDim(memTy)))
      return;
  for (Operation *op : globalOps) {
    RankedTensorType ptrTy = getGlobalPtrType(op);
    if (!ptrTy || !addStoreDim(ttg::getOrder(ptrTy)[0]))
      return;
  }
  if (!storeDim)
    return;
  unsigned vecDim = order[*storeDim];
  if (vecDim == *contigDim)
    return;
  unsigned vec = std::min<int64_t>(128 / bitWidth, shape[vecDim]);
  // Global accesses must already be that wide; otherwise the new layout would
  // spread each access over more cache lines.
  for (Operation *op : globalOps)
    if (!accessesVector(op, *storeDim, vec))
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
  Value newTrans =
      tt::TransOp::create(builder, trans.getLoc(), newLoad.getResult(), order);
  Attribute newEnc = cast<RankedTensorType>(newTrans.getType()).getEncoding();

  for (OpOperand *operand : sideInputs) {
    OpBuilder b(operand->getOwner());
    auto ty = cast<RankedTensorType>(operand->get().getType());
    operand->set(ttg::ConvertLayoutOp::create(b, operand->getOwner()->getLoc(),
                                              ty.cloneWithEncoding(newEnc),
                                              operand->get()));
  }
  for (Value v : values) {
    if (v != trans.getResult())
      v.setType(cast<RankedTensorType>(v.getType()).cloneWithEncoding(newEnc));
  }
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

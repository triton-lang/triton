#include <memory>

#include "Allocation.h"
#include "TargetInfo.h"
#include "TritonNVIDIAGPUToLLVM/Passes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonInstrument/IR/ConSanConstants.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"

using namespace mlir;
using namespace mlir::triton;

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_ALLOCATESHAREDMEMORYNV
#include "TritonNVIDIAGPUToLLVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

namespace {
// SM80 has 164 KiB of shared memory per SM, with 1 KiB reserved per CTA.
constexpr size_t sm80MaxSharedPerCTA = 163 * 1024;

bool sinkOverflowingLocalAllocs(ModuleOp mod, ModuleAllocation &allocation) {
  bool changed = false;
  mod.walk([&](FunctionOpInterface func) {
    auto *info = allocation.getFuncData(func);
    if (info->getSharedMemorySize() <= sm80MaxSharedPerCTA)
      return;
    func.walk([&](gpu::LocalLoadOp load) {
      auto alloc = load.getSrc().getDefiningOp<gpu::LocalAllocOp>();
      // Before assigning offsets, an immutable local_alloc merely stages its
      // SSA input. Leave the producer, including any global load, in place.
      if (!alloc || !isMemoryEffectFree(alloc) || !alloc->hasOneUse() ||
          alloc->getBlock() != load->getBlock() ||
          alloc->getNextNode() == load.getOperation())
        return;
      if (llvm::none_of(info->getBufferIds(alloc.getResult()),
                        [&](Allocation::BufferId id) {
                          return info->getAllocatedInterval(id).end() >
                                 sm80MaxSharedPerCTA;
                        }))
        return;
      alloc->moveBefore(load);
      changed = true;
    });
  });
  return changed;
}

struct AllocateSharedMemoryNv
    : public mlir::triton::impl::AllocateSharedMemoryNvBase<
          AllocateSharedMemoryNv> {
  using AllocateSharedMemoryNvBase::AllocateSharedMemoryNvBase;

  AllocateSharedMemoryNv(int32_t computeCapability, int32_t ptxVersion)
      : AllocateSharedMemoryNvBase({computeCapability, ptxVersion}) {}

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    mlir::triton::NVIDIA::TargetInfo targetInfo(computeCapability, ptxVersion);
    auto scratch =
        nvidia_gpu::getNvidiaAllocationAnalysisScratchSizeFn(targetInfo);
    ModuleAllocation allocation(mod, scratch);
    if (computeCapability == 80 &&
        allocation.getSharedMemorySize() > sm80MaxSharedPerCTA &&
        sinkOverflowingLocalAllocs(mod, allocation))
      allocation = ModuleAllocation(mod, scratch);
    mlir::triton::gpu::attachAllocationSizeAndOffsetAttr(mod, allocation);
  }
};

} // namespace

namespace mlir::triton::nvidia_gpu {

static unsigned getNumScratchElemsSwizzledCvt(RankedTensorType srcTy,
                                              RankedTensorType dstTy,
                                              TargetInfoBase &targetInfo) {
  auto *ctx = srcTy.getContext();
  auto srcLayout = triton::gpu::toLinearLayout(srcTy);
  auto dstLayout = triton::gpu::toLinearLayout(dstTy);
  srcLayout = actionRemoveBroadcastedRegs(srcLayout).apply(srcLayout);
  dstLayout = actionRemoveBroadcastedRegs(dstLayout).apply(dstLayout);
  auto bitwidth = getBitwidth(srcTy);
  auto kBlock = StringAttr::get(ctx, "block");
  bool crossCTA =
      !dstLayout.invertAndCompose(srcLayout).isTrivialOver({kBlock});
  auto [srcTiles, dstTiles] =
      gpu::getSrcDstTiles(targetInfo, bitwidth, crossCTA);
  auto [smem, _] = triton::gpu::optimalSwizzling(srcLayout, dstLayout, srcTiles,
                                                 dstTiles, bitwidth);
  auto reps = smem.getInDimSize(StringAttr::get(ctx, "reps"));
  // The smem has the same CGA layout as srcLayout, so use that instead.
  // Remove the number of elements duplicated in the CGA layout.
  auto nBlocks = product(
      triton::gpu::getCTASplitNum(srcTy.getEncoding(), srcTy.getShape()));
  return smem.getTotalOutDimSize() / (reps * nBlocks);
}

std::function<unsigned(Operation *)>
getNvidiaAllocationAnalysisScratchSizeFn(TargetInfoBase &targetInfo) {
  auto allocation = [&targetInfo](Operation *op) -> unsigned {
    if (auto cvtOp = dyn_cast<triton::gpu::ConvertLayoutOp>(op)) {
      auto srcTy = cvtOp.getSrc().getType();
      auto dstTy = cvtOp.getType();
      if (!cvtNeedsSharedMemory(cvtOp))
        return 0;
      // In cuda we always swizzle
      auto elems = getNumScratchElemsSwizzledCvt(srcTy, dstTy, targetInfo);
      return elems * getBitwidth(srcTy) / 8;
    }
    if (auto ws = dyn_cast<triton::gpu::WarpSpecializeOp>(op)) {
      unsigned captureSize = defaultAllocationAnalysisScratchSizeFn(op);
      // ConSan adds captures after allocation; reserve space pre-computed by
      // the common TritonInstrumentPrepareConSanCaptures pass.
      if (auto extra = ws->getAttrOfType<IntegerAttr>(
              mlir::triton::instrument::kConSanExtraCaptureBytesAttr))
        captureSize += extra.getInt();
      return captureSize;
    }
    return defaultAllocationAnalysisScratchSizeFn(op);
  };
  return allocation;
}
} // namespace mlir::triton::nvidia_gpu

namespace mlir::triton {
std::unique_ptr<OperationPass<ModuleOp>>
createAllocateSharedMemoryNvPass(int32_t computeCapability,
                                 int32_t ptxVersion) {
  return std::make_unique<AllocateSharedMemoryNv>(computeCapability,
                                                  ptxVersion);
}
} // namespace mlir::triton

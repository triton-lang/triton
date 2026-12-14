#include "TritonNVIDIAGPUToLLVM/Passes.h"
#include "TritonNVIDIAGPUToLLVM/Utility.h"

#include "Allocation.h"
#include "TargetInfo.h"

#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Membar/MBarrierArrivals.h"
#include "triton/Analysis/Membar/Pass.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

#include <functional>

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONNVIDIAGPUMEMBAR
#include "TritonNVIDIAGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

namespace mlir::triton {
namespace {

namespace ttng = mlir::triton::nvidia_gpu;

struct TritonNvidiaGPUMembar
    : public impl::TritonNvidiaGPUMembarBase<TritonNvidiaGPUMembar> {
  using TritonNvidiaGPUMembarBase::TritonNvidiaGPUMembarBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    NVIDIA::TargetInfo targetInfo(computeCapability, ptxVersion);
    ModuleAllocation allocation(
        mod, ttng::getNvidiaAllocationAnalysisScratchSizeFn(targetInfo));
    auto solver = createDataFlowSolver();
    auto *regions = solver->load<triton::BufferRegionAnalysis>(
        triton::BufferRegionAnalysis::Mode::AllMemory, &allocation);
    if (failed(solver->initializeAndRun(mod))) {
      signalPassFailure();
      return;
    }

    // Synchronization insertion and arrival attributes preserve this geometry.
    if (failed(membar::placeClusterBarriers(allocation, *regions)))
      return signalPassFailure();
    if (failed(membar::placeBarriersAndArrivals(
            allocation, *regions, NVIDIA::canSkipBarSync, computeCapability)))
      return signalPassFailure();
    if (inferOrdering)
      membar::inferMBarrierOrdering(allocation, *regions, ptxVersion);
  }
};

} // namespace

// MembarFilterFn takes an Allocation for AMD's async-copy alias checks.
bool NVIDIA::canSkipBarSync(const membar::SMemAccess &source,
                            const membar::SMemAccess &sink, Allocation &) {
  Operation *before = source.issuer;
  Operation *after = sink.issuer;
  // Init and inval execute synchronously on the same lane within a region.
  // They change the counter's lifetime and must still be ordered with waits.
  if (isa<ttng::InitBarrierOp, ttng::InvalBarrierOp>(before) &&
      isa<ttng::InitBarrierOp, ttng::InvalBarrierOp>(after))
    return true;

  // The program must wait for the relevant read or write before a conflicting
  // use of the live payload. This covers overwriting a tcgen05 input as well
  // as consuming a TMA result. The allocator can still reuse the same bytes
  // for a different allocation, which the program cannot anticipate.
  if (!source.isMBarrier &&
      source.completion == membar::SMemAccess::Completion::MBarrier)
    return !mayOverlap(source.footprint, sink.footprint,
                       std::not_fn(BufferRegionView::sameAllocation));

  if (source.isMBarrier && sink.isMBarrier) {
    // A wait can observe a live counter concurrently with signals or waits.
    if (isa<ttng::WaitBarrierOp>(after))
      return true;

    // Thread ordering covers every contributing warp. Ordering a wait with an
    // arrive with `from_cta` requires explicit cross-CTA synchronization.
    if (isa<ttng::WaitBarrierOp>(before))
      return isa<ttng::ArriveBarrierOp, ttng::BarrierExpectOp>(after);

    // The remaining contributions commute on a live counter. Check payload
    // hazards separately. An incrementing cp.async arrival must register
    // before the last contribution can complete the phase.
    auto doesNotIncrement = [](Operation *op) {
      auto arrive = dyn_cast<ttng::AsyncCopyMbarrierArriveOp>(op);
      return !arrive || arrive.getNoIncrement();
    };
    return doesNotIncrement(before) && doesNotIncrement(after);
  }

  // Identical commutative atomics can be reordered when their results
  // are unused.
  auto beforeAtomic = dyn_cast<triton::gpu::LocalAtomicScatterRMWOp>(before);
  auto afterAtomic = dyn_cast<triton::gpu::LocalAtomicScatterRMWOp>(after);
  return beforeAtomic && afterAtomic && beforeAtomic.isCommutative() &&
         afterAtomic.isCommutative() &&
         beforeAtomic.getAtomicRmwOp() == afterAtomic.getAtomicRmwOp() &&
         beforeAtomic.getDst().getType().getElementType() ==
             afterAtomic.getDst().getType().getElementType();
}

} // namespace mlir::triton

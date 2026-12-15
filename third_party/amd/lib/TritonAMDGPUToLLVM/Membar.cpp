#include "TritonAMDGPUToLLVM/Passes.h"

#include "AsyncUtility.h"
#include "ScheduleMembar.h"
#include "TargetInfo.h"
#include "TritonAMDGPUToLLVM/MembarUtility.h"
#include "third_party/amd/include/Analysis/AMDGPUAllocation.h"
#include "third_party/amd/include/Analysis/Membar.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Membar/Pass.h"
#include "triton/Analysis/Utility.h"

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONAMDGPUMEMBAR
#include "TritonAMDGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

namespace mlir::triton {
namespace {

struct TritonAMDGPUMembar
    : public impl::TritonAMDGPUMembarBase<TritonAMDGPUMembar> {
  using TritonAMDGPUMembarBase::TritonAMDGPUMembarBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    AMD::TargetInfo targetInfo(gfxArch);
    if (targetInfo.getISAFamily() == amdgpu::ISAFamily::Unknown) {
      mod.emitError("unsupported target: '") << gfxArch << "'";
      signalPassFailure();
      return;
    }

    auto allocationFn = [&targetInfo](Operation *op) {
      return AMD::AMDAllocationAnalysisScratchSizeFn(op, targetInfo);
    };
    ModuleAllocation allocation(mod, allocationFn,
                                targetInfo.getSharedMemoryPartitionSize());

    if (targetInfo.requiresAliasInfoForAsyncOps())
      AMD::annotateLocalLoadsSyncedViaAsyncWait(mod);

    auto solver = createDataFlowSolver();
    auto *regions = solver->load<BufferRegionAnalysis>(
        BufferRegionAnalysis::Mode::AllMemory, &allocation);
    if (failed(solver->initializeAndRun(mod)))
      llvm::report_fatal_error("failed to analyze allocated buffer regions");

    // Phase-shifted waves rendezvous at different static pipeline stages.
    if (mod.walk([](amdgpu::CondBarrierOp) { return WalkResult::interrupt(); })
            .wasInterrupted()) {
      AMD::ModuleMembarAnalysis(allocation, AMD::membarFilter).run(*regions);
    } else if (failed(membar::placeBarriers(allocation, *regions,
                                            AMD::membarFilter,
                                            membar::PlacementMode::Shared))) {
      return signalPassFailure();
    }
    // Reschedule local rendezvous while waits and memory effects are explicit,
    // before ConSan and LLVM lowering.
    AMD::scheduleMembarBarriers(mod);
  }
};

} // namespace
} // namespace mlir::triton

#ifndef TRITON_ANALYSIS_MEMBAR_MBARRIERARRIVALS_H
#define TRITON_ANALYSIS_MEMBAR_MBARRIERARRIVALS_H

#include "triton/Analysis/Membar/SmemModel.h"

namespace mlir::triton::membar {

/// Choose notification modes while placing barriers, then scale each counter.
/// A nonzero syncRestrictPtxVersion enables inference for Gluon on targets
/// supporting both relaxed mbarriers and restricted fences.
LogicalResult placeBarriersAndArrivals(ModuleAllocation &allocation,
                                       BufferRegionAnalysis &regions,
                                       MembarFilterFn filter,
                                       int computeCapability,
                                       int syncRestrictPtxVersion = 0);

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_MBARRIERARRIVALS_H

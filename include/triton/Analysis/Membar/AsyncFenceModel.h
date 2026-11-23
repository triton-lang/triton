#ifndef TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H
#define TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H

#include "triton/Analysis/Membar/Dependencies.h"

namespace mlir::triton::membar {

struct AsyncFenceFacts {
  // Generic accesses, including writes observed to complete here, may
  // need publication to later users of the async proxy.
  SmallVector<SharedAccess, 0> generic;
  SmallVector<SharedAccess, 0> async;
  // Counters can make generic cp.async and st.async writes observable.
  const BufferRegionFootprint *completionBarrier = nullptr;
};

class AsyncFenceModel : public SharedAccessModel {
public:
  using Facts = AsyncFenceFacts;
  using SharedAccessModel::SharedAccessModel;

  bool describe(Node<AsyncFenceFacts> &node);
  void describeThreadPredicate(Node<AsyncFenceFacts> &node, Block &block);
  SmallVector<Demand> discoverDemands(MembarCFG<Facts> &cfg);
};

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H

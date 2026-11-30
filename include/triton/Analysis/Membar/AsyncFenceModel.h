#ifndef TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H
#define TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H

#include "triton/Analysis/Membar/Dependencies.h"

namespace mlir::triton::membar {

struct AsyncFenceFacts {
  // Track where generic-proxy writes become observable.
  enum class Event {
    None,          // No completion event.
    Copy,          // Issues a cp.async write.
    Store,         // Issues st.async with a named mbarrier.
    CommitGroup,   // Commits outstanding copies.
    WaitGroup,     // May leave copy groups pending (ttg.async_wait num > 0).
    WaitAllGroups, // Waits for all committed groups (ttg.async_wait num = 0).
    CopyArrival,   // cp.async.arrive may signal writes via this mbarrier.
    WaitBarrier,   // mbarrier.wait may observe writes via this mbarrier.
    RoleExit       // ttg.warp_yield or ttg.warp_return ends a role.
                   // A sibling may have observed the write before the join.
  };

  // Generic accesses, including writes observed to complete here, may
  // need publication to later users of the async proxy.
  SmallVector<SharedAccess, 0> generic;
  SmallVector<SharedAccess, 0> async;
  Event event = Event::None;
  // A null footprint on a counter event can alias any counter.
  const BufferRegionFootprint *completionBarrier = nullptr;

  bool operator==(const AsyncFenceFacts &) const = default;
};

class AsyncFenceModel : public SharedAccessModel {
public:
  using Facts = AsyncFenceFacts;
  using SharedAccessModel::SharedAccessModel;

  void describe(Node<AsyncFenceFacts> &node);
  void describeThreadPredicate(Node<AsyncFenceFacts> &node, Block &block);
  SmallVector<Demand> discoverDemands(MembarCFG<Facts> &cfg);
};

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H

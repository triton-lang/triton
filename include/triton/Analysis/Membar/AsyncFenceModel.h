#ifndef TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H
#define TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H

#include "triton/Analysis/Membar/Dependencies.h"
#include <map>

namespace mlir::triton::membar {

struct AsyncFenceFacts {
  struct Access {
    const BufferRegionFootprint *footprint;
    bool isWrite;
    bool crossCTA = false;

    bool conflicts(const Access &other) const {
      return (isWrite || other.isWrite) &&
             mayOverlap(footprint, other.footprint);
    }
    bool operator==(const Access &) const = default;
  };

  // Track where generic-proxy writes become observable.
  enum class Event {
    None,          // No completion event.
    Copy,          // Issues a cp.async write.
    Store,         // Issues st.async with a named mbarrier.
    CommitGroup,   // Commits outstanding copies.
    WaitGroup,     // May leave copy groups pending (ttg.async_wait num > 0).
    WaitAllGroups, // Waits for all committed groups (ttg.async_wait num = 0).
    CopyArrival,   // cp.async.arrive may signal writes via this mbarrier.
    WaitBarrier    // mbarrier.wait may observe writes via this mbarrier.
  };

  // Generic accesses, including writes observed to complete here, may
  // need publication to later users of the async proxy.
  SmallVector<Access, 0> generic;
  SmallVector<Access, 0> async;
  Event event = Event::None;
  // A null footprint on a counter event can alias any counter.
  const BufferRegionFootprint *completionBarrier = nullptr;

  bool operator==(const AsyncFenceFacts &) const = default;
};

class AsyncFenceModel {
public:
  using Facts = AsyncFenceFacts;
  explicit AsyncFenceModel(BufferRegionAnalysis &regions) : regions(regions) {}
  const BufferIndexAnalysis &getIndices(FunctionOpInterface function) {
    return indices.try_emplace(function, function).first->second;
  }

  void describe(Node<AsyncFenceFacts> &node);
  void describeThreadPredicate(Node<AsyncFenceFacts> &node, Block &block);
  static SmallVector<Demand> discoverDemands(MembarCFG<Facts> &cfg);

private:
  BufferRegionAnalysis &regions;
  std::map<Operation *, BufferIndexAnalysis> indices;
};

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_ASYNCFENCEMODEL_H

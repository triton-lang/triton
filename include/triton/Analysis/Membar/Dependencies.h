#ifndef TRITON_ANALYSIS_MEMBAR_DEPENDENCIES_H
#define TRITON_ANALYSIS_MEMBAR_DEPENDENCIES_H

#include "triton/Analysis/Membar/CFGBuilder.h"

namespace mlir::triton::membar {

enum class Path {
  Any,
  LoopCarried,
  WaitThenOrder,    // Complete a TMEM access before a region barrier.
  TMemRelease,      // Complete or acquire a transfer before releasing it.
  TMemPublishWarp,  // Release, then join each warp before its leader signals.
  TMemPublish,      // Release, then join the region before a scalar signal.
  TMemHandoff,      // Release, join the region and acquire before a TMEM use.
  ClusterThenProxy, // A cluster acquire lets the owner use a CTA proxy fence.
};

struct Demand {
  unsigned source, sink;
  SyncKind first;
  Path path = Path::Any;
};

struct MembarDemands {
  SmallVector<Demand> required;
  // An uncovered scalar publication requires a per-warp notification.
  SmallVector<Demand> optional;
};

// Start after the producer and visit each (point, state) once before internal
// sync. The visitor returns the next state or std::nullopt to stop the path.
// onEdge sees the fixed synchronization between visits.
template <typename State, typename Facts, typename Visit>
void walkEdges(const MembarCFG<Facts> &cfg, const Node<Facts> &producer,
               State state, Visit visit, unsigned stopMask = 0,
               llvm::function_ref<void(Edge, unsigned, State &)> onEdge = {}) {
  stopMask = cfg.requiredMask(stopMask);
  llvm::SmallSetVector<std::pair<unsigned, State>, 16> arrivals;
  auto enqueue = [&](ArrayRef<Edge> edges, State state, bool worker,
                     unsigned fixed) {
    for (Edge edge : edges) {
      bool nextWorker = worker;
      unsigned sync = fixed | cfg.nodes[edge.to].fixed.before;
      if ((sync & stopMask) || !edge.follow(nextWorker))
        continue;
      State next = state;
      if (onEdge)
        onEdge(edge, sync, next);
      arrivals.insert({2 * edge.to + nextWorker, next});
    }
  };
  enqueue(producer.next, state, producer.inWorker, producer.fixed.after);
  for (unsigned i = 0; i != arrivals.size(); ++i) {
    auto [arrival, incoming] = arrivals[i];
    unsigned point = arrival / 2;
    const auto &node = cfg.nodes[point];
    bool canExitWorker = arrival & 1;
    if (auto next = visit(point, incoming, canExitWorker))
      enqueue(node.next, *next, canExitWorker,
              node.fixed.inside | node.fixed.after);
  }
}

void coalesceDemands(SmallVectorImpl<Demand> &demands);

// Trace MMA and copy completions across the kernel's warp roles.
SmallVector<Demand> discoverTMemCompletions(const MembarCFG<OpModel> &cfg,
                                            BufferRegionAnalysis &regions);

MembarDemands discoverDemands(const MembarCFG<OpModel> &cfg,
                              Allocation &allocation,
                              const MembarFilterFn &sharedFilter);

SmallVector<Demand> discoverClusterDemands(MembarCFG<OpModel> &cfg);

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_DEPENDENCIES_H

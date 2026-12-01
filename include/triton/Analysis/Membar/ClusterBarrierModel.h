#ifndef TRITON_ANALYSIS_MEMBAR_CLUSTERBARRIERMODEL_H
#define TRITON_ANALYSIS_MEMBAR_CLUSTERBARRIERMODEL_H

#include "triton/Analysis/Membar/Dependencies.h"

namespace mlir::triton::membar {

struct ClusterBarrierFacts {
  // Match a group wait to the transfers it can complete.
  // None is the default for ops without a group wait.
  // Copy may observe cp.async writes. The cluster walk keeps them live.
  // TMAStore waits for bulk stores to finish reading shared memory.
  // WarpGroup waits for WGMMA operands to be consumed, including when
  // a synchronous dot waits for all earlier groups.
  // For TMAStore and WarpGroup, waitAll lets the issuer retire the transfers.
  enum class Wait { None, Copy, TMAStore, WarpGroup };

  SmallVector<SharedAccess, 1> accesses;
  // Producer effects and their lifetime flags, including accesses whose
  // completion can be observed here.
  SmallVector<std::pair<SharedAccess, unsigned>, 1> sources;
  Value payloadWrite;
  bool async = false;
  Wait wait = Wait::None;
  bool waitAll = false;
  // Re-executing this allocation starts a new storage lifetime.
  Operation *allocation = nullptr;
  std::optional<SyncKind> initDeadline;

  bool operator==(const ClusterBarrierFacts &) const = default;
};

/// Order peer accesses before shared storage is reused or a CTA exits.
/// Publish peer-visible mbarrier initializations before their first use.
class ClusterBarrierModel : public SharedAccessModel {
public:
  using Facts = ClusterBarrierFacts;
  using SharedAccessModel::SharedAccessModel;
  void describe(Node<Facts> &node);
  // Distributed scratch handoffs occur outside the guarded block.
  void describeThreadPredicate(Node<Facts> &node, Block &block) {}
  SmallVector<Demand> discoverDemands(MembarCFG<Facts> &cfg);
};

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_CLUSTERBARRIERMODEL_H

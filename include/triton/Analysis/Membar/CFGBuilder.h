#ifndef TRITON_ANALYSIS_MEMBAR_CFGBUILDER_H
#define TRITON_ANALYSIS_MEMBAR_CFGBUILDER_H

#include "mlir/Analysis/Presburger/Fraction.h"
#include "triton/Analysis/Membar/SmemModel.h"
#include "triton/Analysis/Membar/TmemModel.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include <map>
#include <optional>
#include <utility>

namespace mlir::triton::membar {

// A demand names the minimum synchronization it requires. An action can
// satisfy several kinds of demand at its insertion site.
enum class SyncKind {
  WaitLoad,
  WaitStore,
  RegionBarrier,
  WarpBarrier,
  CTAProxyFence,
  ClusterProxyFence,
  ClusterBarrier,
  ClusterFenceMbarInit,
  ClusterTMemBarrier, // Drain native TMEM transfers before joining the cluster.
};

constexpr unsigned bit(SyncKind kind) { return 1u << unsigned(kind); }

constexpr unsigned coverage(SyncKind action) {
  switch (action) {
  case SyncKind::RegionBarrier:
    return bit(action) | bit(SyncKind::WarpBarrier);
  case SyncKind::ClusterProxyFence:
    return bit(action) | bit(SyncKind::CTAProxyFence);
  case SyncKind::ClusterTMemBarrier:
    return bit(action) | coverage(SyncKind::ClusterBarrier);
  case SyncKind::ClusterBarrier:
    return bit(action) | bit(SyncKind::ClusterFenceMbarInit);
  default:
    return bit(action);
  }
}

constexpr unsigned warpBarrier = coverage(SyncKind::WarpBarrier);
constexpr unsigned fullBarrier = coverage(SyncKind::RegionBarrier);

enum class ArrivalMode { Scalar, PerWarp, Either };

// Observe the input before the operation and start new producers at its output.
// A scratch rendezvous lies between those two sets of effects.
struct OpModel {
  SMemData shared;
  TMemData tensor;
  ArrivalMode arrivalMode = ArrivalMode::Scalar;
  // Paired deallocation must synchronize after this access or completion wait.
  bool mayObserveTMem = false;

  bool operator==(const OpModel &) const = default;
};

struct Edge {
  unsigned to;
  bool invalidatesIteration = false;
  bool exitsWorker = false;

  // A worker exports its own effects. An effect inherited at launch follows
  // the default warps to the continuation, including on later loop iterations.
  bool follow(bool &mayExitWorker) const {
    return !exitsWorker || std::exchange(mayExitWorker, false);
  }
};

struct FixedSync {
  unsigned before = 0, inside = 0, after = 0;

  static FixedSync fromStages(BarrierStages stages, unsigned mask) {
    return {stages.beforeMemoryEffects ? mask : 0,
            stages.betweenMemoryEffects ? mask : 0,
            stages.afterMemoryEffects ? mask : 0};
  }
  bool operator==(const FixedSync &) const = default;
};

// Global accesses can observe explicit synchronization. Only synchronization
// can start a relay through software mbarrier arrivals.
enum class GlobalUse : uint8_t { None, Access, Synchronize };

// Graph point for regional barrier placement. The fixed masks below show
// shared-memory coverage. A fullBarrier covers every warp in the region.
//
// cfg.nodes[i]                      Node<OpModel>
// │   # Graph Solver Info
// ├── op                            Operation*  TTGIR op at the insertion site
// ├── insertionCost                 unsigned    0 forbids insertion here
// ├── loopDepth                     unsigned    Breaks placement ties
// ├── body                          unsigned    First point of this body
// ├── insertionPointId              unsigned    Insertion point before op
// ├── inWorker                      bool        In a worker partition
// ├── next                          SmallVector<Edge, 2>
// │   └── [j]                       Edge
// │       ├── to                    unsigned    Successor point
// │       ├── invalidatesIteration  bool        Can rebind SSA values
// │       └── exitsWorker           bool        Returns to the default warps
// │
// │   # Sync Info
// ├── fixed                         FixedSync   Synchronization provided by op
// │   ├── before                    unsigned    0 | fullBarrier
// │   ├── inside                    unsigned    0 | fullBarrier
// │   └── after                     unsigned    0 | warpBarrier | fullBarrier
// │
// │   # Dependencies Info
// └── effects                       OpModel     See SmemModel.h and TmemModel.h
//
// Arrival observes incoming effects. Departure starts outgoing dependencies.
// A fixed internal rendezvous orders paths passing through the operation.
template <typename Facts> struct Node {
  Operation *op = nullptr;
  // Zero wherever the execution group cannot rendezvous.
  unsigned insertionCost = 0;
  unsigned loopDepth = 0;
  // First point in this function or warp role. Zero identifies the root body.
  unsigned body = 0;
  FixedSync fixed;
  Facts effects;
  SmallVector<Edge, 2> next;
  // Index of the first CFG node for op, shared across warp roles.
  unsigned insertionPointId = 0;
  bool inWorker = false;
  GlobalUse globalUse = GlobalUse::None; // Ordering inference only.
};

template <typename Facts> struct MembarCFG {
  SmallVector<Node<Facts>, 0> nodes;
  // Use the warp count of the region being analyzed for every barrier site,
  // including sites in functions called from that region.
  // Assume multiple warps unless the count is known to be one.
  bool multiWarp = true;

  // In a one-warp region a warp barrier joins every lane, including the
  // issuer of a scalar notification. Completion waits are independent.
  unsigned requiredMask(unsigned mask) const {
    if (!multiWarp && (mask & bit(SyncKind::RegionBarrier)))
      return (mask & ~bit(SyncKind::RegionBarrier)) | warpBarrier;
    return mask;
  }

  unsigned requiredMask(SyncKind kind) const { return requiredMask(bit(kind)); }

  // A callee entry or loop backedge can rebind SSA values in its own body.
  bool invalidatesIteration(Edge edge, unsigned source) const {
    return edge.invalidatesIteration &&
           nodes[edge.to].body == nodes[source].body;
  }
};

class MembarModel {
public:
  using Facts = OpModel;
  MembarModel(ModuleAllocation &allocation, BufferRegionAnalysis &regions,
              SMemModel::Mode mode, TMemModel *tmem = nullptr);

  const BufferIndexAnalysis &getIndices(FunctionOpInterface function);

  /// Record the operation's effects and fixed synchronization on the node.
  void describe(Node<Facts> &node);

private:
  std::map<Operation *, SMemModel> models;
  BufferRegionAnalysis &regions;
  TMemModel *tmem;
  bool trackPairedTMem;
};

enum class CFGMode {
  // Compute costs at legal insertion sites.
  BarrierPlacement,
  // Keep explicit synchronization, its possible observers and group commits.
  OrderingInference,
};

template <typename Model> class MembarCFGBuilder {
  using Facts = typename Model::Facts;

public:
  MembarCFGBuilder(Model &model, ModuleOp module,
                   CFGMode mode = CFGMode::BarrierPlacement);

  /// Link reachable noinline callees and optionally expand warp-specialized
  /// roles.
  MembarCFG<Facts> build(Region &root, bool expandWarpRoles);

private:
  struct BlockWeight {
    presburger::Fraction cost;
    unsigned loopDepth;
  };
  BlockWeight getBlockWeight(Block *block);
  void normalizeCosts();
  void appendWithCallees(MembarCFG<Facts> &cfg, Region &root,
                         std::optional<Edge> roleExit = std::nullopt);
  void addRegion(MembarCFG<Facts> &cfg, Region &region);

  Model &model;
  CFGMode mode;
  llvm::SetVector<Operation *> callbacks;
  DenseMap<Operation *, SmallVector<Block *, 1>> callers;
  DenseMap<Block *, BlockWeight> blockWeights;
  // Legal blocks in the graph currently being built.
  DenseMap<Block *, unsigned> insertionCosts;
};

} // namespace mlir::triton::membar

#endif // TRITON_ANALYSIS_MEMBAR_CFGBUILDER_H

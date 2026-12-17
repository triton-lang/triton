#include "triton/Analysis/Membar/Dependencies.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "triton/Analysis/Membar/TmemModel.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include <tuple>

namespace mlir::triton::membar {
namespace {

constexpr unsigned carried = 1, reallocated = 2;

void addDemand(MembarDemands &demands, ArrivalMode mode, Demand demand) {
  if (mode == ArrivalMode::Either)
    demands.optional.push_back(demand);
  if (mode != ArrivalMode::Scalar) {
    if (demand.first == SyncKind::RegionBarrier)
      demand.first = SyncKind::WarpBarrier;
    if (demand.path == Path::TMemPublish)
      demand.path = Path::TMemPublishWarp;
  }
  demands.required.push_back(demand);
}

} // namespace

MembarDemands discoverDemands(const MembarCFG<OpModel> &cfg,
                              Allocation &allocation,
                              const MembarFilterFn &sharedFilter) {
  // A transfer from another role or CTA may have no producer in this CFG
  // path. Within one role and CTA the ordinary conflict walk sees both ends.
  bool peerTransfers = false;
  unsigned allJoins = 0;
  for (const auto &node : cfg.nodes) {
    allJoins |= node.effects.shared.threads.joins;
    const auto &tensor = node.effects.tensor;
    if (tensor.nonLocal && tensor.issue != TMemData::Issue::None)
      peerTransfers = true;
  }
  Operation *entry = cfg.nodes.front().op;
  peerTransfers = entry->getParentOfType<gpu::WarpSpecializeOp>() ||
                  (peerTransfers && gpu::lookupNumCTAs(entry) > 1);
  MembarDemands demands;
  for (unsigned source = 0; source < cfg.nodes.size(); ++source) {
    const auto &producer = cfg.nodes[source];
    const OpModel &out = producer.effects;
    const SMemData &shared = out.shared;
    // A backedge or call can change which view the source descriptor selects.
    // Its physical footprint still covers every possible origin.
    auto trackRebind = [&](Edge edge, unsigned, unsigned &rebound) {
      rebound |= cfg.invalidatesIteration(edge, source);
    };
    if (!shared.accesses.empty() || (shared.threads.pending & allJoins)) {
      walkEdges<unsigned>(
          cfg, producer, 0,
          [&](unsigned sink, unsigned rebound,
              bool) -> std::optional<unsigned> {
            const auto &in = cfg.nodes[sink].effects;
            if (shared.threads.pending & in.shared.threads.joins) {
              addDemand(demands, in.arrivalMode,
                        {source, sink, SyncKind::RegionBarrier});
              if (in.arrivalMode == ArrivalMode::Scalar)
                return std::nullopt;
            }
            // A warp rendezvous leaves the producer live for other warps.
            for (const auto &a : shared.accesses)
              for (const auto &b : in.shared.accesses) {
                if (!a.conflicts(b, sharedFilter, allocation, rebound))
                  continue;
                bool warp = a.sameWarp(b, rebound);
                demands.required.push_back(
                    {source, sink,
                     warp ? SyncKind::WarpBarrier : SyncKind::RegionBarrier,
                     rebound ? Path::LoopCarried : Path::Any});
                if (!warp)
                  return std::nullopt;
              }
            return rebound;
          },
          bit(SyncKind::RegionBarrier), trackRebind);
    }

    // The publisher may be in another warp role. Acquire between observing
    // its signal and the first access to potentially shared TMEM on each path.
    if (out.tensor.observesPeer &&
        (peerTransfers || isa<gpu::WarpSpecializeOp>(producer.op)))
      walkEdges(
          cfg, producer, 0u,
          [&](unsigned sink, unsigned, bool) -> std::optional<unsigned> {
            const auto &in = cfg.nodes[sink].effects.tensor;
            if (in.nonLocal) {
              demands.required.push_back({source, sink, SyncKind::TMemAcquire});
              return std::nullopt;
            }
            return 0;
          },
          bit(SyncKind::TMemAcquire));

    if (auto need = out.tensor.firstAction())
      walkEdges<unsigned>(
          cfg, producer, 0,
          [&](unsigned sink, unsigned rebound,
              bool) -> std::optional<unsigned> {
            const auto &in = cfg.nodes[sink].effects;
            auto dep = out.tensor.observe(in.tensor, rebound);
            if (dep == TMemData::Dependency::Covered)
              return std::nullopt;
            if (dep == TMemData::Dependency::None)
              return rebound;
            Demand demand{source, sink, *need};
            if (dep == TMemData::Dependency::Region) {
              // A notification publishes to its peer. A conflicting TMEM
              // operation must itself acquire after the rendezvous.
              demand.path = in.tensor.accesses.empty() ? Path::TMemPublish
                                                       : Path::TMemHandoff;
              // Every reader contributes a credit. The counter itself
              // joins them after their individual TMEM drains and releases.
              if (auto arrive = dyn_cast_or_null<nvidia_gpu::ArriveBarrierOp>(
                      cfg.nodes[sink].op);
                  arrive && arrive.getPerThread() &&
                  demand.path == Path::TMemPublish)
                demand.path = Path::TMemRelease;
            } else if (in.tensor.boundary == TMemData::Boundary::Publish &&
                       out.tensor.nonLocal) {
              demand.path = Path::TMemRelease;
            }
            addDemand(demands, in.arrivalMode, demand);
            return rebound;
          },
          // Neither a wait nor a release alone covers a cross-warp handoff.
          0, trackRebind);
  }
  coalesceDemands(demands.required);
  coalesceDemands(demands.optional);
  return demands;
}

namespace {

// Publish peer-visible counters independently of storage reuse. Solving
// both sets of demands together lets a strong barrier cover both.
void discoverInitDemands(const MembarCFG<OpModel> &cfg, unsigned source,
                         ArrayRef<const BufferRegionFootprint *> peers,
                         SmallVectorImpl<Demand> &demands) {
  const auto &init = cfg.nodes[source];
  const auto &out = init.effects.shared;
  auto *slot = out.accesses.front().footprint;
  if (llvm::none_of(peers, [&](const auto *peer) {
        return mayOverlap(slot, peer, BufferRegionView::sameAllocation);
      }))
    return;
  walkEdges(
      cfg, init, 0u,
      [&](unsigned sink, unsigned state, bool) -> std::optional<unsigned> {
        const auto &in = cfg.nodes[sink].effects.shared;
        unsigned join = out.threads.pending & in.threads.joins;
        bool shadow = (join & ThreadEffects::ShadowInit) &&
                      mayOverlap(slot, in.shadowCounter,
                                 BufferRegionView::sameAllocation);
        if (shadow || (join & ThreadEffects::PeerInit))
          demands.push_back({source, sink,
                             shadow || init.body
                                 ? SyncKind::ClusterBarrier
                                 : SyncKind::ClusterFenceMbarInit});
        return state;
      },
      bit(SyncKind::ClusterBarrier));
}

// Order conflicting peer accesses across allocation lifetimes and before
// CTA exit. A wait moves the start of the demand on its path.
void discoverReuseDemands(const MembarCFG<OpModel> &cfg, unsigned source,
                          const SMemAccess &access,
                          SmallVectorImpl<Demand> &demands) {
  // A strong cluster barrier orders synchronous accesses, including scratch.
  // An outstanding asynchronous access can complete at a later wait and
  // require another barrier before a peer reuses the storage.
  bool trackWait = access.completion != SMemAccess::Completion::Synchronous;
  // Track each allocation separately across backedges. A zero frame
  // denotes multiple possible views or unknown storage.
  llvm::SmallDenseMap<Operation *, unsigned> frames;
  if (access.footprint)
    for (const auto &view : access.footprint->regionInfo.views) {
      auto [it, inserted] =
          frames.try_emplace(view.allocation, view.allocationFrame);
      if (!inserted)
        it->second = 0;
    }
  if (frames.empty())
    frames[nullptr] = 0;

  using State = std::pair<unsigned, unsigned>; // Last access or wait, flags.
  const unsigned ordered = cfg.nodes.size();
  for (auto [allocation, frame] : frames)
    walkEdges<State>(
        cfg, cfg.nodes[source], {source, 0},
        [&](unsigned sink, State state,
            bool &canExitWorker) -> std::optional<State> {
          auto &[start, flags] = state;
          const auto &node = cfg.nodes[sink];
          auto order = [&] {
            if (start != ordered)
              demands.push_back(
                  {start, sink, SyncKind::ClusterBarrier,
                   flags & carried ? Path::LoopCarried : Path::Any});
            start = ordered;
            flags &= reallocated;
          };
          if (node.next.empty() && access.exitCrossCTA) {
            order();
            return std::nullopt;
          }
          auto reuse = [&](const auto &a, const auto &b) {
            return (flags & reallocated) ||
                   !BufferRegionView::sameAllocation(a, b);
          };
          for (const auto &other : node.effects.shared.accesses) {
            if (!(access.exitCrossCTA || other.entryCrossCTA) ||
                !access.hasStorageHazard(other, reuse, allocation))
              continue;
            order();
            if (!trackWait)
              return std::nullopt;
            // An ambiguous destination can leave this allocation live.
            if (other.footprint) {
              const auto &views = other.footprint->regionInfo.views;
              if (views.size() == 1 && views.begin()->allocationFrame == frame)
                return std::nullopt;
            }
          }
          // A wait can follow a rendezvous. Start ordering in the wait's
          // role and iteration while retaining the original allocation.
          if (trackWait && (node.effects.shared.threads.pending &
                            ThreadEffects::SharedCompletion)) {
            canExitWorker = node.inWorker;
            return State{sink, flags & reallocated};
          }
          return state;
        },
        trackWait ? 0 : bit(SyncKind::ClusterBarrier),
        [&](Edge edge, unsigned fixed, State &state) {
          auto &[start, flags] = state;
          if (fixed & bit(SyncKind::ClusterBarrier)) {
            start = ordered;
            flags &= reallocated;
          }
          if (start != ordered && cfg.invalidatesIteration(edge, start))
            flags |= carried;
          if (cfg.nodes[edge.to].op == allocation)
            flags |= reallocated;
        });
}

// Paired deallocation must follow a cluster phase after the last possible
// TMEM use on each path. Allocation itself runs before the first CFG point.
void discoverTMemExitDemands(MembarCFG<OpModel> &cfg,
                             FunctionOpInterface kernel,
                             SmallVectorImpl<Demand> &demands) {
  if (!isKernel(kernel) || !nvidia_gpu::getModuleTwoCTAs(kernel))
    return;
  unsigned entry = cfg.nodes.size();
  cfg.nodes.push_back(
      {.op = kernel.getOperation(), .next = {{0}}, .insertionPointId = entry});
  walkEdges(cfg, cfg.nodes[entry], entry,
            [&](unsigned id, unsigned last, bool &canExitWorker) {
              const auto &node = cfg.nodes[id];
              bool returns = node.op->hasTrait<OpTrait::ReturnLike>();
              if (returns && !node.body) {
                demands.push_back({last, id, SyncKind::ClusterTMemBarrier});
              } else if (returns || node.effects.mayObserveTMem) {
                // A helper or role can join fewer warps than deallocation
                // requires. Start again at its return.
                last = id;
                canExitWorker = node.inWorker;
              }
              return std::optional(last);
            });
}

} // namespace

SmallVector<Demand> discoverClusterDemands(MembarCFG<OpModel> &cfg) {
  SmallVector<const BufferRegionFootprint *> peerEntries;
  for (const auto &node : cfg.nodes)
    for (const auto &access : node.effects.shared.accesses)
      if (access.entryCrossCTA)
        peerEntries.push_back(access.footprint);

  SmallVector<Demand> demands;
  for (auto [source, producer] : llvm::enumerate(cfg.nodes)) {
    if (producer.effects.shared.threads.pending & ThreadEffects::PeerInit)
      discoverInitDemands(cfg, source, peerEntries, demands);
    for (const auto &access : producer.effects.shared.accesses) {
      if (access.exit == SMemAccess::None ||
          (!access.exitCrossCTA && peerEntries.empty()))
        continue;
      discoverReuseDemands(cfg, source, access, demands);
    }
  }

  // Open helper sites only for conflicts between private operations.
  // ConSan can then summarize CTA-local scratch helpers at their calls.
  auto function = [](const Node<OpModel> &node) {
    return node.op->getParentOfType<FunctionOpInterface>();
  };
  auto kernel = function(cfg.nodes.front());
  DenseSet<FunctionOpInterface> eligible{kernel};
  for (const auto &d : demands)
    if (function(cfg.nodes[d.source]) != kernel)
      eligible.insert(function(cfg.nodes[d.sink]));
  for (auto &node : cfg.nodes)
    if (!eligible.contains(function(node)))
      node.insertionCost = 0;
  discoverTMemExitDemands(cfg, kernel, demands);
  coalesceDemands(demands);
  return demands;
}

void coalesceDemands(SmallVectorImpl<Demand> &demands) {
  // Ordered handoffs subsume ordinary demands, which subsume loop-carried ones.
  auto key = [](const Demand &d) {
    return std::tuple(d.source, d.sink, d.first, d.path == Path::LoopCarried,
                      d.path == Path::Any);
  };
  llvm::sort(demands,
             [&](const Demand &a, const Demand &b) { return key(a) < key(b); });
  auto sameTerminals = [](const Demand &a, const Demand &b) {
    return a.source == b.source && a.sink == b.sink && a.first == b.first;
  };
  demands.erase(llvm::unique(demands, sameTerminals), demands.end());
}

} // namespace mlir::triton::membar

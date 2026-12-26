#include "triton/Analysis/Membar/Solver.h"
#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SparseSet.h"
#include <limits>
#include <tuple>

namespace mlir::triton::membar {
namespace {

using SiteList = SmallVector<unsigned>;
using Score = std::pair<uint64_t, uint64_t>;
constexpr unsigned unseen = std::numeric_limits<unsigned>::max();

auto origin(const Demand &d) { return std::tie(d.first, d.path, d.source); }

// Each mask is one step, in execution order. A single insertion point can
// supply several consecutive steps, including both sides of a rendezvous.
SmallVector<unsigned, 4> getSteps(Path path, unsigned first, unsigned region) {
  unsigned release = bit(SyncKind::TMemRelease);
  switch (path) {
  case Path::WaitThenOrder:
    return {first, region};
  case Path::TMemRelease:
    return {first, release};
  case Path::TMemPublishWarp:
    return {first, release, warpBarrier};
  case Path::TMemPublish:
    return {first, release, region};
  case Path::TMemHandoff:
    return {first, release, region, bit(SyncKind::TMemAcquire)};
  default:
    return {};
  }
}

template <typename Facts> struct CutSolver {
  const MembarCFG<Facts> &cfg;
  ArrayRef<SyncKind> actions;

  std::optional<CutSolution> choose(ArrayRef<Demand> required, bool reverseTies,
                                    SmallVectorImpl<SiteList> &rows) const;

  void refine(ArrayRef<Demand> required, CutSolution &best,
              SmallVectorImpl<SiteList> &rows, ArrayRef<Score> costs) const;

  void deferToConsumer(ArrayRef<Demand> required, CutSolution &best) const;

  std::optional<SiteList> search(const llvm::BitVector &selected,
                                 ArrayRef<Demand> &pending,
                                 SiteList *sinks = nullptr) const;

  // Both cluster actions synchronize multiple warps. Only region placement
  // can vary the cross-warp share of a fixed total cost.
  unsigned regionCost(const Node<Facts> &node, SyncKind action) const {
    return cfg.multiWarp && action == SyncKind::RegionBarrier
               ? node.insertionCost
               : 0;
  }

  auto score(const CutSolution &cut) const {
    uint64_t multiWarpCost = 0;
    for (unsigned site : cut.sites.set_bits())
      multiWarpCost += regionCost(cfg.nodes[site / actions.size()],
                                  actions[site % actions.size()]);
    return std::pair(cut.cost, multiWarpCost);
  }
};

// Collect reachable sinks when requested. Otherwise keep the first uncovered
// path with the fewest sites, skipping covered prefixes as the cut grows.
template <typename Facts>
std::optional<SiteList>
CutSolver<Facts>::search(const llvm::BitVector &selected,
                         ArrayRef<Demand> &pending, SiteList *sinks) const {
  ArrayRef<Demand> demands = pending;
  if (demands.empty())
    return std::nullopt;
  SmallVector<unsigned> credits(cfg.nodes.size(), 0), parent, queue;
  unsigned regionBarrier = cfg.requiredMask(SyncKind::RegionBarrier);
  for (unsigned id : selected.set_bits())
    credits[id / actions.size()] |= coverage(actions[id % actions.size()]);
  llvm::SparseSet<unsigned> labels;
  labels.setUniverse(sinks ? cfg.nodes.size() : selected.size());
  std::optional<SiteList> best;
  size_t next = 0;

  // The root is the departure after the producer. Returning to the producer
  // itself requires traversing a CFG edge.
  for (auto [i, d] : llvm::enumerate(demands)) {
    // A worker's own effect can leave once. Incoming parent effects follow
    // the default continuation, while remaining visible to worker consumers.
    const bool workerSource = cfg.nodes[d.source].inWorker;
    unsigned first = cfg.requiredMask(d.first);
    auto steps = getSteps(d.path, first, regionBarrier);
    // The low bits count completed steps, or hold a single flag for the
    // loop-carried and cluster-proxy paths.
    const unsigned states = steps.size() > 2 ? 4 : 2;
    const unsigned width = workerSource ? 2 * states : states;
    const unsigned root = width * cfg.nodes.size();
    if (i == 0 || origin(demands[i - 1]) != origin(d)) {
      parent.assign(root, unseen);
      queue.assign(1, root);
      next = 0;
    }
    // Only a cluster-scoped fence covers a peer access before its owner
    // acquires it. This includes fences inserted just before the acquire.
    auto needAtInsertionPoint = [&](bool advanced) {
      return d.path == Path::ClusterThenProxy && !advanced
                 ? bit(SyncKind::ClusterProxyFence)
                 : first;
    };
    auto covered = [&](unsigned mask, unsigned &advanced) {
      if (steps.empty())
        return bool(mask & needAtInsertionPoint(advanced));
      while (advanced < steps.size() && (mask & steps[advanced]))
        ++advanced;
      return advanced == steps.size();
    };

    unsigned acquire =
        d.path == Path::ClusterThenProxy ? bit(SyncKind::ClusterBarrier) : 0;

    // Resume this group's BFS until the sink is reached or the queue is empty.
    unsigned sink = unseen;
    for (;;) {
      for (unsigned flags = 0; flags < width; ++flags) {
        unsigned point = width * d.sink + flags;
        if (parent[point] != unseen &&
            (d.path != Path::LoopCarried || (flags & 1))) {
          sink = point;
          break;
        }
      }
      if (sink != unseen || next == queue.size())
        break;
      unsigned state = queue[next++];
      const Node<Facts> &from =
          cfg.nodes[state == root ? d.source : state / width];
      unsigned advanced = state & (states - 1);
      // The insertion point precedes even a leading acquire. The producer
      // starts at exit, after any internal scratch rendezvous.
      if (state != root) {
        advanced |= bool(from.fixed.before & acquire);
        if (covered(from.fixed.inside, advanced))
          continue;
        advanced |= bool(from.fixed.inside & acquire);
      }
      if (covered(from.fixed.after, advanced))
        continue;
      advanced |= bool(from.fixed.after & acquire);
      for (Edge edge : from.next) {
        bool mayExitWorker =
            workerSource && (state == root || (state & states));
        if (!edge.follow(mayExitWorker))
          continue;
        unsigned after = advanced;
        if (d.path == Path::LoopCarried &&
            cfg.invalidatesIteration(edge, d.source))
          after = 1;
        const auto &to = cfg.nodes[edge.to];
        if (covered(credits[to.insertionPointId], after) ||
            covered(to.fixed.before, after))
          continue;
        unsigned child = width * edge.to + states * mayExitWorker + after;
        if (parent[child] == unseen) {
          parent[child] = state;
          queue.push_back(child);
        }
      }
    }
    if (sink == unseen)
      continue;
    if (sinks) {
      if (labels.insert(d.sink).second)
        sinks->push_back(d.sink);
      continue;
    }
    if (!best)
      pending = demands.drop_front(i);

    // Match the longest already-placed suffix backwards. Every repair of
    // this path must supply the preceding step here or a later step closer
    // to the sink. Fixed synchronization executes after inserted actions.
    labels.clear();
    unsigned remaining = steps.size();
    auto retreat = [&](unsigned mask) {
      while (remaining && (mask & steps[remaining - 1]))
        --remaining;
    };
    for (unsigned state = sink; state != root; state = parent[state]) {
      const Node<Facts> &node = cfg.nodes[state / width];
      if (state != sink) {
        retreat(node.fixed.after);
        retreat(node.fixed.inside);
      }
      retreat(node.fixed.before);
      retreat(credits[node.insertionPointId]);
      if (!node.insertionCost)
        continue;
      assert((steps.empty() || remaining) && "path already covered");
      unsigned need = steps.empty() ? needAtInsertionPoint(state & 1)
                                    : steps[remaining - 1];
      for (unsigned i = actions.size(); i-- > 0;)
        if (coverage(actions[i]) & need)
          labels.insert(node.insertionPointId * actions.size() + i);
      if (best && labels.size() >= best->size())
        break;
    }
    if (labels.size() <= 1)
      return llvm::to_vector(labels);
    if (!best || labels.size() < best->size())
      best = llvm::to_vector(labels);
  }
  return best;
}

template <typename Facts>
std::optional<CutSolution>
CutSolver<Facts>::choose(ArrayRef<Demand> required, bool reverseTies,
                         SmallVectorImpl<SiteList> &rows) const {
  SmallVector<unsigned> slack, order;
  for (const Node<Facts> &node : cfg.nodes)
    slack.append(actions.size(), node.insertionCost);
  SmallVector<unsigned> loopSlack = slack;
  CutSolution result{llvm::BitVector(slack.size())};
  auto cost = [&](unsigned site) {
    return cfg.nodes[site / actions.size()].insertionCost;
  };
  auto pending = required;
  while (auto cut = search(result.sites, pending)) {
    if (cut->empty())
      return std::nullopt;
    // Charge this path before searching again with the selected site.
    auto less = [&](unsigned a, unsigned b) { return slack[a] < slack[b]; };
    unsigned site = reverseTies ? *llvm::min_element(llvm::reverse(*cut), less)
                                : *llvm::min_element(*cut, less);
    unsigned charge = slack[site];
    // Break ties in reverse insertion point order, keeping action preference.
    if (reverseTies)
      site = *llvm::find_if(*cut, [&](unsigned id) {
        return id / actions.size() == site / actions.size() &&
               slack[id] == charge;
      });
    // A cold exit can share a loop barrier, but saving its one-off cost
    // need not pull a rendezvous earlier on every iteration. At equal cost,
    // compare savings within the loop, then distance to the consumer
    // (the witness lists sites from the consumer back to the producer).
    unsigned siteCost = cost(site);
    if (loopSlack[site] > charge && llvm::all_of(*cut, [&](unsigned id) {
          return (coverage(actions[id % actions.size()]) &
                  cfg.requiredMask(SyncKind::RegionBarrier)) &&
                 cost(id) == siteCost;
        }))
      site = *llvm::min_element(*cut, [&](unsigned a, unsigned b) {
        return loopSlack[a] < loopSlack[b];
      });
    unsigned depth = cfg.nodes[site / actions.size()].loopDepth;
    for (unsigned id : *cut) {
      slack[id] -= charge;
      if (cost(id) <= siteCost ||
          cfg.nodes[id / actions.size()].loopDepth <= depth)
        loopSlack[id] -= charge;
    }
    result.sites.set(site);
    result.cost += cost(site);
    result.lowerBound += charge;
    if (cut->size() > 1)
      order.push_back(site);
    rows.push_back(std::move(*cut));
  }
  if (result.cost == result.lowerBound)
    return result;
  for (unsigned site : llvm::reverse(order)) {
    result.sites.reset(site);
    pending = required;
    if (!search(result.sites, pending))
      result.cost -= cost(site);
    else
      result.sites.set(site);
  }
  return result;
}

// Pack (total, multi-warp) into two 64-bit limbs. Each component of any
// placement fits in one limb (both site count and site cost are unsigned).
// Charging a row can borrow from the high limb when a more expensive action
// has lower multi-warp cost. The packed residual stays nonnegative.
void addScore(Score &a, Score b) {
  a.first += b.first + (UINT64_MAX - a.second < b.second);
  a.second += b.second;
}

void subtractScore(Score &a, Score b) {
  a.first -= b.first + (a.second < b.second);
  a.second -= b.second;
}

// Every completion must pay for at least one site in this row. Subtract the
// charge from all of them so later rows cannot spend the same credit twice.
Score chargeRow(ArrayRef<unsigned> row, MutableArrayRef<Score> slack) {
  Score charge = slack[row.front()];
  for (unsigned id : row.drop_front())
    charge = std::min(charge, slack[id]);
  for (unsigned id : row)
    subtractScore(slack[id], charge);
  return charge;
}

// Minimize the cost of covering these rows. The greedy cut restricted to
// their sites is a feasible upper bound and wins ties.
void solveGroup(ArrayRef<ArrayRef<unsigned>> rows, ArrayRef<Score> costs,
                const llvm::BitVector &greedy, llvm::BitVector &placement) {
  llvm::BitVector best(costs.size());
  for (auto row : rows)
    for (unsigned id : row)
      best.set(id);
  placement.reset(best);
  best &= greedy;
  Score upper{};
  for (unsigned id : best.set_bits())
    addScore(upper, costs[id]);
  SmallVector<Score> slack;
  llvm::BitVector selected(costs.size()), excluded(costs.size());
  llvm::BitVector uncoveredSites(costs.size());
  auto covered = [&](ArrayRef<unsigned> row) {
    return llvm::any_of(row, [&](unsigned id) { return selected.test(id); });
  };

  auto visit = [&](auto &&self, Score paid) -> void {
    if (paid >= upper)
      return;

    // Charge each uncovered row against the remaining site scores to bound
    // the cost of any completion.
    Score bound = paid;
    slack.assign(costs.begin(), costs.end());
    // A completion choosing id must pay its uncharged cost on top of the
    // current bound, even if it covers several of the charged rows.
    auto canImprove = [&](unsigned id) {
      Score lower = bound;
      addScore(lower, slack[id]);
      return lower < upper;
    };
    SiteList branch, available;
    auto bestRank = std::tuple(true, true, std::numeric_limits<size_t>::max());
    for (const auto &row : rows) {
      if (covered(row))
        continue;
      available.clear();
      for (unsigned id : row)
        if (!excluded.test(id))
          available.push_back(id);
      if (available.empty())
        return;
      Score charge = chargeRow(available, slack);
      addScore(bound, charge);
      if (bound >= upper)
        return;
      llvm::erase_if(available, [&](unsigned id) { return !canImprove(id); });
      if (available.empty())
        return;
      // A zero charge means an earlier row already paid for a site here.
      // Take forced sites first, then decide which sites to share.
      auto rank = std::tuple(available.size() != 1, charge != Score{},
                             available.size());
      if (rank < bestRank) {
        bestRank = rank;
        branch.swap(available);
      }
    }

    if (branch.empty()) {
      upper = paid;
      best = selected;
      return;
    }

    // Partition the remaining placements by their first selected site in
    // this row. Each child fixes that site to one and earlier sites to zero.
    for (auto [i, id] : llvm::enumerate(branch)) {
      if (excluded.test(id))
        continue;
      selected.set(id);
      Score child = paid;
      addScore(child, costs[id]);
      self(self, child);
      // Skip siblings we could replace with id without increasing the score
      // or uncovering a row in this group.
      if (i + 1 < branch.size()) {
        uncoveredSites.reset();
        for (const auto &row : rows)
          if (!covered(row))
            for (unsigned site : row)
              uncoveredSites.set(site);
        for (unsigned sibling : ArrayRef(branch).drop_front(i + 1))
          if (costs[sibling] >= costs[id] && !uncoveredSites.test(sibling))
            excluded.set(sibling);
      }
      selected.reset(id);
      excluded.set(id);
    }
    for (unsigned id : branch)
      excluded.reset(id);
  };
  visit(visit, {});
  placement |= best;
}

// One binary variable per site. Every uncovered path gives a valid covering
// inequality: at least one site on the witness must be selected. For an ordered
// handoff the witness splits the path at the last match of each required step.
// Keep these inequalities across branches and separate only when all are met.
template <typename Facts>
void CutSolver<Facts>::refine(ArrayRef<Demand> required, CutSolution &best,
                              SmallVectorImpl<SiteList> &rows,
                              ArrayRef<Score> costs) const {
  Score upper = score(best);
  if (upper == Score{best.lowerBound, 0})
    return;
  // Charge paths requiring a wait or a barrier before paths that accept
  // either. Otherwise a mixed row can consume credit from both for one charge.
  std::stable_partition(rows.begin(), rows.end(), [&](const SiteList &row) {
    unsigned common = ~0u;
    for (unsigned id : row)
      common &= coverage(actions[id % actions.size()]);
    return common != 0;
  });

  // Rows that share no sites can be solved independently. Their minima
  // sum to a lower bound until the combined cut covers every CFG path.
  llvm::IntEqClasses groups(costs.size());
  auto join = [&](ArrayRef<unsigned> row) {
    for (unsigned id : row.drop_front())
      groups.join(row.front(), id);
    return groups.findLeader(row.front());
  };
  for (const auto &row : rows)
    join(row);

  llvm::BitVector placement(costs.size());
  unsigned changed = unseen;
  for (;;) {
    DenseMap<unsigned, SmallVector<ArrayRef<unsigned>, 4>> paths;
    for (const auto &row : rows) {
      unsigned group = groups.findLeader(row.front());
      if (changed == unseen || group == changed)
        paths[group].push_back(row);
    }
    for (const auto &[group, pathsInGroup] : paths)
      solveGroup(pathsInGroup, costs, best.sites, placement);

    if (placement == best.sites)
      break;
    auto pending = required;
    auto cut = search(placement, pending);
    if (!cut) {
      best.sites = std::move(placement);
      best.cost = 0;
      for (unsigned id : best.sites.set_bits())
        best.cost += costs[id].first;
      break;
    }
    // A new path may join groups. Only their union needs to be solved again.
    changed = join(*cut);
    rows.push_back(std::move(*cut));
  }
  best.lowerBound = best.cost;
}

template <typename Facts>
void CutSolver<Facts>::deferToConsumer(ArrayRef<Demand> required,
                                       CutSolution &best) const {
  // A later-selected site may cover a demand that originally anchored an
  // earlier site, leaving that earlier site only covering a later consumer.
  // At equal (cost, multiWarpCost) and non-increasing loop depth, defer each
  // site to the consumer-nearest site (`cut` lists consumer-to-producer) that
  // still covers every demand.
  auto siteScore = [&](unsigned id) {
    const auto &node = cfg.nodes[id / actions.size()];
    return Score{node.insertionCost,
                 regionCost(node, actions[id % actions.size()])};
  };
  SmallVector<unsigned> sites(best.sites.set_bits());
  for (unsigned site : llvm::reverse(sites)) {
    if (!best.sites.test(site))
      continue;
    best.sites.reset(site);
    ArrayRef<Demand> pending = required;
    auto cut = search(best.sites, pending);
    if (!cut) {
      best.cost -= cfg.nodes[site / actions.size()].insertionCost;
      continue;
    }
    const auto &oldNode = cfg.nodes[site / actions.size()];
    Score oldScore = siteScore(site);
    unsigned chosen = site;
    for (unsigned cand : *cut) {
      if (cand == site)
        break;
      if (best.sites.test(cand))
        continue;
      const auto &candNode = cfg.nodes[cand / actions.size()];
      if (oldNode.op && candNode.op &&
          candNode.op->getBlock() != oldNode.op->getBlock())
        continue;
      if (candNode.loopDepth > oldNode.loopDepth || siteScore(cand) > oldScore)
        continue;
      best.sites.set(cand);
      ArrayRef<Demand> check = required;
      if (!search(best.sites, check)) {
        chosen = cand;
        best.cost = best.cost - oldNode.insertionCost + candNode.insertionCost;
        break;
      }
      best.sites.reset(cand);
    }
    if (chosen == site)
      best.sites.set(site);
  }
}

} // namespace

template <typename Facts>
std::optional<CutSolution> solveMembarCut(const MembarCFG<Facts> &cfg,
                                          ArrayRef<Demand> demands,
                                          ArrayRef<SyncKind> actions) {
  if (demands.empty())
    return CutSolution{llvm::BitVector(cfg.nodes.size() * actions.size())};
  SmallVector<Demand> required(demands);
  llvm::sort(required, [](const Demand &a, const Demand &b) {
    return std::tuple(origin(a), a.sink) < std::tuple(origin(b), b.sink);
  });
  CutSolver<Facts> solver{cfg, actions};
  SmallVector<SiteList> rows;
  auto best = solver.choose(required, false, rows);
  if (!best)
    return best;
  auto bestScore = solver.score(*best);
  if (bestScore != Score{best->lowerBound, 0}) {
    SmallVector<Score> costs;
    costs.reserve(best->sites.size());
    for (const Node<Facts> &node : cfg.nodes)
      for (SyncKind action : actions)
        costs.emplace_back(node.insertionCost, solver.regionCost(node, action));

    bool provedOptimal = false;
    if (best->cost == best->lowerBound) {
      // The first walk already proves the total. Charge its paths in both
      // dimensions to check whether it also proves the multi-warp tie-break.
      SmallVector<Score> slack = costs;
      Score bound{};
      for (const auto &row : rows)
        addScore(bound, chargeRow(row, slack));
      provedOptimal = (bound == bestScore);
    }

    if (!provedOptimal) {
      // The two greedy orders can expose different paths through the same
      // handoff. Keep both sets of constraints for refinement.
      auto other = solver.choose(required, true, rows);
      assert(other && "changing ties cannot change feasibility");
      if (solver.score(*other) < bestScore)
        best.swap(other);
      best->lowerBound = std::max(best->lowerBound, other->lowerBound);
      solver.refine(required, *best, rows, costs);
    }
  }
  solver.deferToConsumer(required, *best);
  return best;
}

SmallVector<unsigned> findUncoveredSinks(const MembarCFG<OpModel> &cfg,
                                         ArrayRef<Demand> demands,
                                         ArrayRef<SyncKind> actions,
                                         const llvm::BitVector &selected) {
  SiteList sinks;
  CutSolver<OpModel>{cfg, actions}.search(selected, demands, &sinks);
  return sinks;
}

template std::optional<CutSolution> solveMembarCut(const MembarCFG<OpModel> &,
                                                   ArrayRef<Demand>,
                                                   ArrayRef<SyncKind>);
template std::optional<CutSolution>
solveMembarCut(const MembarCFG<AsyncFenceFacts> &, ArrayRef<Demand>,
               ArrayRef<SyncKind>);

} // namespace mlir::triton::membar

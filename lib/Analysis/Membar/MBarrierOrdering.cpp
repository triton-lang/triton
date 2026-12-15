// Infer the ordering required on each side of a peer mbarrier handoff.
// Membar has already placed waits and chosen scalar or per-warp arrivals.
//
// Inferring ordering from possible global aliases would serialize unrelated
// copies and stores. As for ordinary global accesses, programmers must
// explicitly synchronize cross-CTA reuse of async sources and destinations.
// This assumption is local to mbarrier ordering.
//
// 1. Group notifications by allocation and link software arrivals to waits.
// 2. Trace async issues to the waits that can observe their completion.
// 3. Compare accesses across handoffs, including chains through warp roles.
// 4. Merge releases, acquires and tcgen05 fences before updating the IR.

#include "triton/Analysis/Membar/Dependencies.h"
#include "triton/Analysis/Membar/Pass.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/MBarrierUtilities.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"

#include "mlir/IR/Matchers.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <optional>
#include <utility>

namespace mlir::triton::membar {
namespace {
using namespace nvidia_gpu;
using Ordering = MBarrierOrdering;
using Graph = MembarCFG<OpModel>;

// The IR encoding differs from the order of strength below. Local is the
// default until we find a cluster ordering requirement.
Ordering strongest(Ordering a, Ordering b) {
  for (Ordering order :
       {Ordering::Full, Ordering::Shared, Ordering::Leader, Ordering::Relaxed})
    if (a == order || b == order)
      return order;
  return Ordering::Local;
}

void insertFenceAfter(Operation *op, bool beforeSync) {
  OpBuilder builder(op);
  builder.setInsertionPointAfter(op);
  TCGen5FenceOp::create(builder, op->getLoc(), beforeSync);
}

// The signaling lane may need to acquire the readers' work at a local
// rendezvous and release it to a peer. Reuse adjacent fences from the waits.
void insertPublicationFences(Operation *signal) {
  auto prev = dyn_cast_or_null<TCGen5FenceOp>(signal->getPrevNode());
  if (prev && prev.getBefore())
    return;
  OpBuilder builder(signal);
  if (!prev)
    TCGen5FenceOp::create(builder, signal->getLoc(), /*before=*/false);
  TCGen5FenceOp::create(builder, signal->getLoc(), /*before=*/true);
}

// A callee may occur in several warp roles and a descriptor may refer to
// several allocations. Merge all requirements before changing the IR.
struct OrderingPlan {
  DenseMap<Operation *, Ordering> orders;
  DenseSet<Operation *> localWaits, waitsWithPendingStores;
  llvm::SetVector<Operation *> tmemWaits, tensorPublishers, tensorAcquires;

  void require(Operation *op, Ordering order) {
    orders[op] = strongest(orders.lookup(op), order);
  }

  // Apply once after all roles have contributed their requirements.
  // - arrive_barrier and barrier_expect -> strongest requested release.
  // - wait_barrier -> strongest requested acquire, adjusted below.
  // - TMEM fence sites -> insert fences at waits first so a signal can
  //   reuse a fence immediately before it.
  void apply() {
    for (auto [op, order] : orders) {
      if (auto wait = dyn_cast<WaitBarrierOp>(op)) {
        // A wait shared with a local counter must keep its CTA acquire.
        if (localWaits.contains(op))
          order = Ordering::Full;
        // The leader still has to acquire shared memory.
        if (order == Ordering::Leader)
          order = Ordering::Shared;
        // A full acquire folds into the wait. A separate shared acquire
        // can stall on a pending bulk store.
        if (order == Ordering::Shared && waitsWithPendingStores.contains(op))
          order = Ordering::Full;
        wait.setCluster(order);
      } else if (auto arrive = dyn_cast<ArriveBarrierOp>(op))
        arrive.setCluster(order);
      else
        cast<BarrierExpectOp>(op).setCluster(order);
    }

    // Adjacent load and store waits drain different pipelines. A single
    // before_thread_sync after the last wait orders both sets of accesses.
    for (Operation *op : tmemWaits)
      if (!tmemWaits.contains(op->getNextNode()))
        insertFenceAfter(op, /*beforeSync=*/true);
    for (Operation *op : tensorAcquires)
      insertFenceAfter(op, /*beforeSync=*/false);
    for (Operation *op : tensorPublishers)
      insertPublicationFences(op);
  }
};

using Edges = SmallVector<SmallVector<unsigned, 2>>;

// Include the stopping rendezvous so we can place a tensor fence there.
llvm::BitVector reachable(const Edges &edges, ArrayRef<unsigned> starts,
                          const llvm::BitVector *stop = nullptr) {
  llvm::BitVector seen(edges.size());
  SmallVector<unsigned> worklist(starts);
  while (!worklist.empty()) {
    unsigned id = worklist.pop_back_val();
    if (seen.test(id))
      continue;
    seen.set(id);
    if (!stop || !stop->test(id))
      llvm::append_range(worklist, edges[id]);
  }
  return seen;
}

struct Counter {
  SmallVector<unsigned, 2> arrivals, waits;
  bool hasPeer = false;
};

// Keep the issuing warp role even when a wait relays the access. Implicit
// pipelining only applies to instructions issued by the same threads.
using TensorSet =
    llvm::SmallDenseSet<std::pair<const Node<OpModel> *, const TMemAccess *>,
                        4>;

void addTensor(TensorSet &tensor, const Node<OpModel> &issue) {
  for (const auto &access : issue.effects.tensor.accesses)
    tensor.insert({&issue, &access});
}

struct NodeEffects {
  AsyncPipeline pipeline;
  SmallVector<Operation *, 0> signals; // Hardware counter allocations.
  llvm::SmallPtrSet<const SMemAccess *, 4> completedShared;
  TensorSet completedTensor;
  bool strongClusterBarrier = false;
  bool peerPublisher = false;
  bool canSplitRelease = true;
  bool relaysSync;

  // Record only the payload at the observing wait. Counter updates count
  // at issue time. Early A release covers no TMEM.
  void complete(const Node<OpModel> &issue, bool earlyA = false) {
    for (const auto &access : issue.effects.shared.accesses)
      if (access.issuer && !access.isMBarrier &&
          (!earlyA || access.isMMAOperandA))
        completedShared.insert(&access);
    if (!earlyA)
      addTensor(completedTensor, issue);
  }
};

// Splitting the release requires a one-way handoff to a two-CTA leader.
// A distributed wait also publishes the follower's shard, even if a leader
// wait observed the same access.
struct AccessSummary {
  llvm::SmallDenseMap<const SMemAccess *, bool, 4> shared; // Observed per CTA.
  TensorSet tensor;
  bool canSplitRelease = true;
  bool relaysSync = false;
};

// Placement already orders initialization and implicit scratch.
bool tracked(const SMemAccess &access) {
  return access.issuer && !isa<InitBarrierOp>(access.issuer);
}

// A scale read pipelines with either copy. Two writes need a guaranteed
// read of the first copy's entire destination before the second write.
bool hasInterveningScaleRead(TMEMCopyOp first, Operation *second) {
  auto scales = first.getDst();
  auto *block = first->getBlock();
  // A later iteration or another block must pass the end of this block.
  auto *end = second->getBlock() == block && first->isBeforeInBlock(second)
                  ? second
                  : block->getTerminator();
  return llvm::any_of(scales.getUsers(), [&](Operation *user) {
    auto mma = dyn_cast<TCGen5MMAScaledOp>(user);
    if (!mma || user->getBlock() != block || !first->isBeforeInBlock(user) ||
        !user->isBeforeInBlock(end) || !matchPattern(mma.getPred(), m_One()))
      return false;
    // Gluon allows a scale descriptor larger than the MMA tile.
    auto shape = gpu::getShapePerCTA(scales.getType());
    auto mn = gpu::getShapePerCTA(mma.getD().getType());
    return shape.back() * mma.getScaleVecSize() == mma.getBlockK() &&
           ((scales == mma.getAScale() && shape.front() == mn[0]) ||
            (scales == mma.getBScale() && shape.front() == mn[1]));
  });
}

// A loader can return completed work to its own MMA warp. Matching
// pipelined operands need no handoff at the same address. Across loop
// iterations, overlapping views with different origins still conflict.
bool tensorConflict(const TensorSet &before, const TensorSet &after) {
  for (auto [from, a] : before)
    for (auto [to, b] : after) {
      bool pipelined = from->body == to->body && a->mmaOperandType &&
                       a->mmaOperandType == b->mmaOperandType;
      if (pipelined && isa<TMEMCopyOp>(from->op) && isa<TMEMCopyOp>(to->op))
        pipelined = hasInterveningScaleRead(cast<TMEMCopyOp>(from->op), to->op);
      if (a->hasStorageHazard(*b, [&](const auto &x, const auto &y) {
            return !pipelined || !x.hasSameOrigin(y);
          }))
        return true;
    }
  return false;
}

// A completed async access is published by the CTA observing its counter.
// A TMA subview can place the destination in a different CTA from the
// counter. A local shared release cannot forward that write.
bool needsClusterRelease(const SMemAccess &access) {
  if (access.isMBarrier || isa<InvalBarrierOp>(access.issuer))
    return true;
  if (!access.entryCrossCTA)
    return false;
  if (auto load = dyn_cast<AsyncLoadOpInterface>(access.issuer))
    return gpu::getSharedSubviewMasks(
               cast<gpu::MemDescType>(load.getResult().getType()))
        .block;
  return getAsyncPipeline(access.issuer) == AsyncPipeline::None;
}

// Relay explicit synchronization only if work after the wait can observe it.
// For shared hazards, release locally on the leader and publish the
// follower's shard only when a remote consumer needs it.
Ordering softwareRelease(const AccessSummary &before,
                         const AccessSummary &after, bool observesSync) {
  if (before.relaysSync && observesSync)
    return Ordering::Full;
  Ordering order = Ordering::Relaxed;
  for (auto [producer, perCTA] : before.shared)
    for (auto *consumer : llvm::make_first_range(after.shared)) {
      // Protocol updates commute. Invalidation is a generic write.
      if ((producer->isMBarrier && consumer->isMBarrier) ||
          !producer->hasStorageHazard(*consumer))
        continue;
      if (!before.canSplitRelease || !after.canSplitRelease ||
          needsClusterRelease(*producer))
        return Ordering::Full;
      order = strongest(order, perCTA && consumer->entryCrossCTA
                                   ? Ordering::Shared
                                   : Ordering::Leader);
    }
  return order;
}

enum class AccessSide { Producer, Consumer };

class HandoffAnalysis {
public:
  HandoffAnalysis(const Graph &cfg, OrderingPlan &plan)
      : cfg(cfg), plan(plan), successors(cfg.nodes.size()),
        predecessors(cfg.nodes.size()), kernelBarriers(cfg.nodes.size()),
        tensorHandoffs(cfg.nodes.size()), effects(cfg.nodes.size()) {
    SmallVector<unsigned> observers;
    for (auto [id, node] : llvm::enumerate(cfg.nodes)) {
      auto &info = effects[id];
      info.pipeline = getAsyncPipeline(node.op);
      info.relaysSync = node.globalUse == GlobalUse::Synchronize;
      if (auto cluster = dyn_cast<ClusterBarrierOp>(node.op)) {
        // Only a strong barrier in the root body joins every warp role.
        // A helper or partition can relay work to nonparticipating roles.
        info.strongClusterBarrier = !cluster.getRelaxed();
        info.canSplitRelease = !node.body;
        info.relaysSync = info.strongClusterBarrier && node.body;
        kernelBarriers[id] = info.strongClusterBarrier && !node.body;
      }
      if (node.globalUse != GlobalUse::None || info.relaysSync)
        observers.push_back(id);
      for (auto edge : node.next)
        connect(id, edge.to);
      recordBarrierUses(id);
    }

    // Only software arrivals forward prior work, even through a chain of
    // warp roles. An edge from an MMA commit would relay unrelated shared
    // accesses. Trace hardware completions on the original CFG instead.
    for (const Counter &counter : llvm::make_second_range(counters))
      for (unsigned wait : counter.waits)
        for (unsigned arrival : counter.arrivals)
          connect(arrival, wait);
    // A worker can forward acquired work through later arrivals, its
    // return or a rendezvous. Follow these paths across kernel barriers.
    reachesObserver = reachable(predecessors, observers);
    for (auto [id, info] : llvm::enumerate(effects))
      if (info.pipeline != AsyncPipeline::None)
        traceAccess(id);
  }

  // - Unambiguous peer counter with waits and PTX >= 8.6 -> infer each order.
  // - Other peer counters -> require Full at waits and peer arrivals.
  // - Local counters -> only check for tensor handoffs between warp roles.
  void infer(bool supportsRelaxed, bool needsTensorFences) {
    // A missing allocation could alias any peer counter in this kernel.
    bool unknownOrigin = counters.contains(nullptr);
    bool mayAliasPeer =
        unknownOrigin && llvm::any_of(counters, [](const auto &entry) {
          return entry.second.hasPeer;
        });
    for (const Counter &counter : llvm::make_second_range(counters)) {
      bool peer = counter.hasPeer || mayAliasPeer;
      bool inferOrder = peer && supportsRelaxed && !unknownOrigin;
      for (unsigned wait : counter.waits) {
        Operation *op = cfg.nodes[wait].op;
        if (!peer)
          plan.localWaits.insert(op);
        else
          plan.require(op,
                       inferOrder ? completionAcquire(wait) : Ordering::Full);
      }
      if (peer && (!inferOrder || counter.waits.empty()))
        for (unsigned arrival : counter.arrivals)
          if (effects[arrival].peerPublisher)
            plan.require(cfg.nodes[arrival].op, Ordering::Full);
      // Local arrivals can still relay tensor accesses across warp roles.
      if (needsTensorFences && unknownOrigin) {
        // An unresolved handoff could carry any earlier tensor access.
        for (unsigned arrival : counter.arrivals)
          publishTensor(cfg.nodes[arrival].op,
                        reachable(predecessors, {arrival}, &kernelBarriers));
      } else if (needsTensorFences ||
                 (inferOrder && !counter.arrivals.empty())) {
        // A hardware-only counter can still hand off an MMA or TMEM copy.
        discoverHandoffs(counter, inferOrder);
      }
    }
    if (needsTensorFences)
      fenceTensorAccesses(unknownOrigin);
  }

private:
  void connect(unsigned from, unsigned to) {
    successors[from].push_back(to);
    predecessors[to].push_back(from);
  }

  // A loop can rebind an index to a different slot. Include all slots and
  // phases of each possible allocation in the same Counter.
  // - arrive_barrier and barrier_expect -> append the node to arrivals.
  // - wait_barrier -> append the node to waits.
  // - Hardware notifications -> record the counters they signal.
  void recordBarrierUses(unsigned id) {
    auto &info = effects[id];
    // The cluster model resolves routing and allocation frames. Init and
    // invalidation are ordinary writes. Test-wait reports are CTA-only.
    for (const auto &access : cfg.nodes[id].effects.shared.accesses) {
      if (!access.isMBarrier)
        continue;
      bool software = isa<ArriveBarrierOp, BarrierExpectOp>(access.issuer);
      if (access.entryCrossCTA && software) {
        auto barrier = cast<gpu::MBarrierOpInterface>(access.issuer);
        info.peerPublisher = true;
        info.canSplitRelease = gpu::lookupNumCTAs(barrier) == 2 &&
                               hasCGABroadcast(barrier.getBarrier().getType());
      }

      auto origins = getAllocationFrames(access);
      for (Operation *origin : llvm::make_first_range(origins)) {
        Counter &counter = counters[origin];
        counter.hasPeer |= access.entryCrossCTA;
        if (software)
          counter.arrivals.push_back(id);
        else if (isa<WaitBarrierOp>(access.issuer))
          counter.waits.push_back(id);
        else
          info.signals.push_back(origin);
      }
    }
  }

  // Trace one issue on the original CFG.
  // Several mbarrier notifications can cover the same work. Only a draining
  // group wait by the issuer ends the trace.
  //
  // Each commit or wait can cover the following earlier accesses.
  // - tc_gen5_commit (standalone or attached) -> MMA and tmem_copy.
  //   An early A release covers only the MMA's shared reads of A.
  // - async_wait -> committed cp.async copies.
  // - async_copy_mbarrier_arrive -> cp.async copies, even before commit_group.
  // - async_tma_store_wait -> shared reads of TMA and bulk stores. Even a
  //   read-only wait drains these while the global writes remain in flight.
  // - warp_group_dot_wait or a synchronous warp_group_dot -> async WGMMA.
  void traceAccess(unsigned issueId) {
    const auto &issue = cfg.nodes[issueId];
    auto pipeline = effects[issueId].pipeline;
    auto notify = [&](unsigned id, bool earlyA = false) {
      for (Operation *origin : effects[id].signals)
        for (unsigned wait : counters.at(origin).waits)
          effects[wait].complete(issue, earlyA);
    };

    // TMA and bulk loads, st.async and CLC signal their named counters.
    // An attached MMA commit also includes the issuing MMA itself.
    notify(issueId);
    if (pipeline == AsyncPipeline::MBarrierTx)
      return;

    auto visit = [&](unsigned id, bool copyCommitted,
                     bool &canExitWorker) -> std::optional<unsigned> {
      const auto &node = cfg.nodes[id];
      if (node.inWorker != issue.inWorker) {
        if (issue.inWorker)
          return copyCommitted; // A loop may re-enter the issuing worker.
        return std::nullopt;
      }
      canExitWorker = issue.inWorker;

      // A partial wait can observe this access and still leave it pending.
      auto waitGroup = [&](unsigned groupsLeft) -> std::optional<unsigned> {
        effects[id].complete(issue);
        if (groupsLeft || (issue.inWorker && issue.body != node.body))
          return copyCommitted;
        return std::nullopt;
      };

      Operation *op = node.op;
      switch (pipeline) {
      case AsyncPipeline::TCGen5:
        if (auto commit = dyn_cast<TCGen5CommitOp>(op))
          notify(id, commit.getEarlyARelease());
        else if (isa<MMAv5OpInterface>(op))
          notify(id); // Only an attached commit has counters to signal.
        break;
      case AsyncPipeline::CpAsync:
        // Only group waits require commit_group. An mbarrier arrival also
        // covers copies in the open group.
        if (isa<AsyncCopyMbarrierArriveOp>(op))
          notify(id);
        if (isa<gpu::AsyncCommitGroupOp>(op))
          return true;
        if (auto wait = dyn_cast<gpu::AsyncWaitOp>(op); wait && copyCommitted)
          return waitGroup(wait.getNum());
        break;
      case AsyncPipeline::BulkStore:
        if (isa<WaitBarrierOp>(op))
          plan.waitsWithPendingStores.insert(op);
        if (auto wait = dyn_cast<TMAStoreWaitOp>(op))
          return waitGroup(wait.getPendings());
        break;
      case AsyncPipeline::WGMMA:
        if (auto wait = dyn_cast<WarpGroupDotWaitOp>(op))
          return waitGroup(wait.getPendings());
        if (auto dot = dyn_cast<WarpGroupDotOp>(op); dot && !dot.getIsAsync())
          return waitGroup(0);
        break;
      default:
        llvm_unreachable("expected a grouped asynchronous operation");
      }
      return copyCommitted;
    };
    walkEdges(cfg, issue, /*copyCommitted=*/0u, visit);
  }

  // Hardware supplies the release. Acquire shared writes even when they
  // are forwarded, and reads only if a later operation can overwrite them.
  // A kernel rendezvous can forward the completion, so look past it for
  // reuse. TMEM uses separate tcgen05 fences.
  Ordering completionAcquire(unsigned wait) const {
    const auto &shared = effects[wait].completedShared;
    if (shared.empty())
      return Ordering::Relaxed;
    for (auto *access : shared)
      if (access->entry == SMemAccess::Write)
        return Ordering::Shared;
    auto uses = reachable(successors, {wait});
    for (unsigned id : uses.set_bits())
      for (const auto &consumer : cfg.nodes[id].effects.shared.accesses)
        if (consumer.entry == SMemAccess::Write && tracked(consumer))
          for (auto *access : shared)
            if (access->hasStorageHazard(consumer))
              return Ordering::Shared;
    return Ordering::Relaxed;
  }

  // Walk forward from waits and backward from arrivals up to the kernel
  // rendezvous. Each arrival must satisfy all its waits. Each wait keeps
  // its own acquire, including the requirements of hardware completions.
  void discoverHandoffs(const Counter &counter, bool inferOrder) {
    auto consumers = llvm::map_to_vector(counter.waits, [&](unsigned wait) {
      auto uses = reachable(successors, {wait}, &kernelBarriers);
      auto after = collectAccesses(uses, AccessSide::Consumer);
      if (tensorConflict(effects[wait].completedTensor, after.tensor))
        tensorHandoffs.set(wait);
      return after;
    });
    for (unsigned arrival : counter.arrivals) {
      auto producers = reachable(predecessors, {arrival}, &kernelBarriers);
      auto before = collectAccesses(producers, AccessSide::Producer);
      Operation *signal = cfg.nodes[arrival].op;
      bool ordersTensor = false;
      for (auto [wait, after] : llvm::zip_equal(counter.waits, consumers)) {
        if (tensorConflict(before.tensor, after.tensor)) {
          tensorHandoffs.set(wait);
          ordersTensor = true;
        }
        if (inferOrder) {
          Ordering order =
              softwareRelease(before, after, reachesObserver.test(wait));
          plan.require(cfg.nodes[wait].op, order);
          if (effects[arrival].peerPublisher)
            plan.require(signal, order);
        }
      }
      if (ordersTensor)
        publishTensor(signal, producers);
    }
  }

  // A strong cluster barrier can both publish and acquire TMEM accesses,
  // even if it only joins a helper or partition.
  void fenceTensorAccesses(bool unknownOrigin) {
    SmallVector<unsigned> tensorOps;
    for (auto [id, node] : llvm::enumerate(cfg.nodes)) {
      // A native wait may also supply the before_thread_sync for a relay.
      if (!node.effects.tensor.accesses.empty() || isa<TMEMWaitOp>(node.op))
        tensorOps.push_back(id);
      // An unresolved counter can hide a completion from the wait that
      // observes it and from the cluster barrier that forwards it.
      if (unknownOrigin &&
          (isa<WaitBarrierOp>(node.op) || effects[id].strongClusterBarrier))
        tensorHandoffs.set(id);
      if (!effects[id].strongClusterBarrier)
        continue;
      auto consumers = reachable(successors, successors[id], &kernelBarriers);
      auto after = collectAccesses(consumers, AccessSide::Consumer);
      if (after.tensor.empty())
        continue;
      auto producers = reachable(predecessors, predecessors[id]);
      auto before = collectAccesses(producers, AccessSide::Producer);
      if (tensorConflict(before.tensor, after.tensor)) {
        publishTensor(node.op, producers);
        tensorHandoffs.set(id);
      }
    }

    // One after_thread_sync covers preceding waits in the issuing threads.
    // Walk past unrelated waits so they cannot hide a TMEM handoff.
    auto lastSync = reachable(predecessors, tensorOps, &tensorHandoffs);
    lastSync &= tensorHandoffs;
    for (unsigned id : lastSync.set_bits())
      plan.tensorAcquires.insert(cfg.nodes[id].op);
  }

  // Request before_thread_sync where the readers or writers finish their
  // TMEM transfers and where the signaling threads pass that work on.
  void publishTensor(Operation *signal,
                     const llvm::BitVector &producers) const {
    plan.tensorPublishers.insert(signal);
    for (unsigned id : producers.set_bits())
      if (isa<TMEMWaitOp>(cfg.nodes[id].op))
        plan.tmemWaits.insert(cfg.nodes[id].op);
  }

  // - Consumer -> include payload accesses at issue time, when they can
  //   first conflict with earlier work.
  // - Producer -> include synchronous shared and tensor accesses directly.
  //   Add async payloads only through observed completions. A pending copy
  //   cannot be published just because its issue precedes an arrival.
  // - Both -> include counter accesses at issue time.
  AccessSummary collectAccesses(const llvm::BitVector &points,
                                AccessSide side) const {
    AccessSummary result;
    for (unsigned id : points.set_bits()) {
      const auto &node = cfg.nodes[id];
      const auto &info = effects[id];
      result.canSplitRelease &= info.canSplitRelease;
      if (side == AccessSide::Producer) {
        result.relaysSync |= info.relaysSync;
        auto wait = dyn_cast<WaitBarrierOp>(node.op);
        bool perCTA = !wait || !hasCGABroadcast(wait.getAlloc().getType());
        for (auto *access : info.completedShared)
          result.shared[access] |= perCTA;
        result.tensor.insert(info.completedTensor.begin(),
                             info.completedTensor.end());
      }

      bool includePayload =
          side == AccessSide::Consumer || info.pipeline == AsyncPipeline::None;
      if (includePayload)
        addTensor(result.tensor, node);
      for (const auto &access : node.effects.shared.accesses)
        if (tracked(access) && (includePayload || access.isMBarrier))
          result.shared[&access] = true;
    }
    return result;
  }

  const Graph &cfg;
  OrderingPlan &plan;
  Edges successors, predecessors;
  llvm::BitVector kernelBarriers, tensorHandoffs, reachesObserver;
  SmallVector<NodeEffects, 0> effects;
  DenseMap<Operation *, Counter> counters;
};

bool hasPeerMBarrier(ModuleOp mod) {
  auto result = mod.walk([](gpu::MBarrierOpInterface op) {
    for (Value barrier : op.getBarriers())
      if (mayCrossCTABarrier(op, barrier))
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return result.wasInterrupted();
}
} // namespace

void inferMBarrierOrdering(ModuleAllocation &allocation,
                           BufferRegionAnalysis &regions, int ptxVersion) {
  ModuleOp mod = allocation.getModuleOp();
  if (gpu::TritonGPUDialect::getNumCTAs(mod) == 1)
    return;
  // Paired tensor users can synchronize through a cluster barrier alone.
  std::optional<TMemModel> tmem;
  if (usesTensorMemory(mod))
    tmem.emplace(mod, regions);
  else if (!hasPeerMBarrier(mod))
    return;
  MembarModel model(allocation, regions, SMemModel::Mode::Cluster,
                    tmem ? &*tmem : nullptr);
  MembarCFGBuilder builder(model, mod, CFGMode::OrderingInference);
  const bool supportsRelaxed = ptxVersion >= 86;
  OrderingPlan plan;
  for (auto function : allocation.getRoots()) {
    auto cfg =
        builder.build(function.getFunctionBody(), /*expandWarpRoles=*/true);
    HandoffAnalysis(cfg, plan).infer(supportsRelaxed, tmem.has_value());
  }
  plan.apply();
}
} // namespace mlir::triton::membar

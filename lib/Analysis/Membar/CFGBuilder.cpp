#include "triton/Analysis/Membar/CFGBuilder.h"
#include "triton/Analysis/Membar/AsyncFenceModel.h"
#include "triton/Analysis/Membar/TmemModel.h"

#include "mlir/Analysis/CFGLoopInfo.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <limits>
#include <utility>

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::membar;
using mlir::presburger::Fraction;
namespace ttg = mlir::triton::gpu;

template <typename Model>
MembarCFGBuilder<Model>::MembarCFGBuilder(Model &model, ModuleOp module,
                                          CFGMode mode)
    : model(model), mode(mode) {
  // Ordering runs after placement has checked the CFG. It needs neither
  // insertion constraints nor the frequencies of calls to each helper.
  if (mode == CFGMode::OrderingInference)
    return;
  callbacks = getTensorCallbackOps(module);
  SymbolTableCollection symbols;
  module.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa_and_nonnull<scf::SCFDialect>(op->getDialect()))
      llvm::report_fatal_error("unexpected " + op->getName().getStringRef() +
                               " in Membar graph placement. Run "
                               "--convert-scf-to-cf first.");
    if (auto call = dyn_cast<CallOpInterface>(op))
      callers[call.resolveCallableInTable(&symbols)].push_back(op->getBlock());
  });
}

template <typename Model>
auto MembarCFGBuilder<Model>::getBlockWeight(Block *block) -> BlockWeight {
  if (auto it = blockWeights.find(block); it != blockWeights.end())
    return it->second;

  // Every role executes once per launch. Sum the frequencies of all calls
  // to a helper and keep its deepest calling loop for the loop tie-break.
  Region *region = block->getParent();
  Operation *parent = region->getParentOp();
  BlockWeight entry{1, 0};
  if (auto it = callers.find(parent); it != callers.end()) {
    entry = {};
    for (Block *caller : it->second) {
      BlockWeight call = getBlockWeight(caller);
      entry.cost += call.cost;
      entry.loopDepth = std::max(entry.loopDepth, call.loopDepth);
    }
  } else if (!isa<FunctionOpInterface>(parent)) {
    entry = getBlockWeight(parent->getBlock());
  }

  auto fn = region->getParentOfType<FunctionOpInterface>();
  const auto *loops = model.getIndices(fn).getLoopInfo(region);
  DenseMap<Block *, Fraction> incoming;
  incoming[&region->front()] = entry.cost;
  // Split the incoming weight across mutually exclusive successors and add
  // their shares at joins. Price each block once, before backedges contribute.
  for (Block *b : llvm::ReversePostOrderTraversal<Region *>(region)) {
    auto *loop = loops ? loops->getLoopFor(b) : nullptr;
    unsigned successors = b->getNumSuccessors();
    bool exitsLoop = successors > 1 && loop && loop->isLoopExiting(b);
    Fraction share = incoming[b];
    Fraction cost = share;
    unsigned depth = entry.loopDepth;
    for (; loop; loop = loop->getParentLoop()) {
      // The header tests once more on exit unless it is also the latch.
      bool headerTest =
          exitsLoop && b == loop->getHeader() && !loop->isLoopLatch(b);
      cost *= 4 + headerTest;
      ++depth;
    }
    blockWeights[b] = {cost, depth};
    // The loop body and its continuation can both execute. The depth factor
    // already accounts for their relative frequency.
    if (successors > 1 && !exitsLoop)
      share /= successors;
    for (Block *succ : b->getSuccessors())
      incoming[succ] += share;
  }
  return blockWeights.try_emplace(block, entry).first->second;
}

template <typename Model> void MembarCFGBuilder<Model>::normalizeCosts() {
  // The GCD of reduced fractions is gcd(numerators) / lcm(denominators).
  Fraction unit, peak;
  for (Block *block : llvm::make_first_range(insertionCosts)) {
    const Fraction &cost = blockWeights.at(block).cost;
    unit = {gcd(unit.num, cost.num), lcm(unit.den, cost.den)};
    peak = std::max(peak, cost);
  }
  // If the smallest integer ratios overflow, discard low bits uniformly.
  // Rounding up keeps every legal site positive.
  while (unit * std::numeric_limits<unsigned>::max() < peak)
    unit *= 2;
  for (auto &[block, cost] : insertionCosts)
    cost = int64_t(ceil(blockWeights.at(block).cost / unit));
}

static Block *getThreadGuardThenBlock(Operation *op) {
  auto split = dyn_cast<cf::CondBranchOp>(op);
  if (split && split.getCondition().getDefiningOp<ttg::ThreadPredicateOp>())
    return split.getTrueDest();
  return nullptr;
}

// A guard represents its active arm, including atomics in a warp scope.
// Impure assembly and externs can hide synchronization.
static GlobalUse getGlobalUse(Operation *op) {
  auto summarize = [](auto &&ops) {
    auto use = GlobalUse::None;
    for (Operation &nested : ops)
      use = std::max(use, getGlobalUse(&nested));
    return use;
  };
  if (Block *arm = getThreadGuardThenBlock(op))
    return summarize(*arm);
  if (auto scope = dyn_cast<ttg::WarpScopeOp>(op))
    return summarize(scope.getBody().getOps());
  if (auto atomic = dyn_cast<AtomicOpInterface>(op))
    return atomic.getMemSemantic() == MemSemantic::RELAXED
               ? GlobalUse::Access
               : GlobalUse::Synchronize;
  if (isa<GridDependencyWaitOp>(op) || isOpaqueCall(op))
    return GlobalUse::Synchronize;
  // The graph follows calls, warp roles and their continuations. Local
  // barriers and TMEM waits have no independent memory effects.
  if (isa<CallOpInterface, ttg::WarpSpecializeOp, triton::ReturnOp,
          ttg::BarrierOp, nvidia_gpu::TMEMWaitOp>(op))
    return GlobalUse::None;
  return joinedCompletions(op) & ThreadEffects::GlobalCompletion
             ? GlobalUse::Access
             : GlobalUse::None;
}

// A guard arm can precede its branch in IR order. Check incoming edges and
// exclude the common join, where all threads can synchronize again.
static bool isThreadGuardArm(Block &block) {
  return llvm::any_of(block.getUsers(), [&](Operation *branch) {
    Block *arm = getThreadGuardThenBlock(branch);
    return arm && arm->getSuccessor(0) != &block;
  });
}

MembarModel::MembarModel(ModuleAllocation &allocation,
                         BufferRegionAnalysis &regions, SMemModel::Mode mode,
                         TMemModel *tmem)
    : regions(regions), tmem(tmem),
      trackPairedTMem(mode == SMemModel::Mode::Cluster &&
                      nvidia_gpu::getModuleTwoCTAs(allocation.getModuleOp())) {
  // Graph accesses borrow index expressions from the issuing function.
  for (auto function : allocation.getModuleOp().getOps<FunctionOpInterface>())
    models.try_emplace(function, *allocation.getFuncData(function), regions,
                       mode);
}

const BufferIndexAnalysis &
MembarModel::getIndices(FunctionOpInterface function) {
  return models.at(function).getBufferIndexAnalysis();
}

void MembarModel::describe(Node<Facts> &node) {
  Operation *op = node.op;
  auto &effects = node.effects;
  auto &fixed = node.fixed;
  if (Block *guard = getThreadGuardThenBlock(op)) {
    // OptimizeThreadRegions guards global accesses and warp-local handoffs.
    // Record their completion and publication requirements on the branch,
    // before warps split. Synchronization inside the guard orders only the
    // participating warps.
    guard->walk([&](Operation *nested) {
      Node<Facts> child{.op = nested};
      describe(child);
      effects.shared.threads.merge(child.effects.shared.threads);
      if (child.effects.tensor.boundary == TMemData::Boundary::WaitNonLocal)
        effects.tensor.boundary = TMemData::Boundary::WaitNonLocal;
    });
    return;
  }
  auto function = op->getParentOfType<FunctionOpInterface>();
  if (isa<triton::ReturnOp>(op)) {
    if (isKernel(function)) {
      effects.tensor.boundary = TMemData::Boundary::WaitAll;
      // A kernel return has no subsequent CTA-local consumer. Publish any
      // pending global completion before exit.
      effects.shared.threads.joins = ThreadEffects::GlobalCompletion;
    }
    return;
  }

  auto accesses = getMemoryAccesses(op);
  // MMA and TMEM copies complete through mbarriers. Assembly and externs
  // can hide both the access and the wait.
  if (trackPairedTMem) {
    bool accessesTMem = llvm::any_of(accesses, [](const MemoryAccess &access) {
      return !access.isShared();
    });
    effects.mayObserveTMem =
        accessesTMem || isa<nvidia_gpu::WaitBarrierOp>(op) || isOpaqueCall(op);
  }
  effects.shared = models.at(function).describe(op, fixed, accesses);
  // Both graphs compare accesses across calls, including callee scratch.
  // Express every possible allocation origin in kernel coordinates.
  for (auto &access : effects.shared.accesses)
    access.footprint = regions.getKernelFootprint(access.footprint);
  effects.shared.shadowCounter =
      regions.getKernelFootprint(effects.shared.shadowCounter);
  // Retain the notification mode even in synchronization-only placement.
  if (auto barrier = dyn_cast<ttg::MBarrierOpInterface>(op);
      barrier && barrier.isPerWarp())
    effects.arrivalMode = ArrivalMode::PerWarp;
  if (tmem)
    effects.tensor = tmem->describe(op, fixed, accesses);
}

template <typename Model>
void MembarCFGBuilder<Model>::addRegion(MembarCFG<Facts> &cfg, Region &region) {
  auto function = region.getParentOfType<FunctionOpInterface>();
  const auto &indices = model.getIndices(function);
  unsigned body = cfg.nodes.size();
  // A helper called per element cannot execute a collective.
  bool callback = callbacks.contains(function);
  DenseMap<Block *, unsigned> entries;
  SmallVector<unsigned> exits;
  // Keep nodes in IR order so placement can break ties between equal costs.
  for (Block &block : region) {
    // The branch summarizes its guarded arm. Other predecessors still
    // need the block, though only some threads may reach it.
    bool guarded = isThreadGuardArm(block);
    if (guarded && block.getSinglePredecessor())
      continue;
    unsigned depth = 0;
    if (mode == CFGMode::BarrierPlacement && !guarded && !callback) {
      depth = getBlockWeight(&block).loopDepth;
      insertionCosts.try_emplace(&block);
    }
    Operation *term = block.getTerminator();
    entries.try_emplace(&block, cfg.nodes.size());
    for (Operation &op : block) {
      // A disabled wait only keeps its dependent allocations live.
      if (auto wait = dyn_cast<nvidia_gpu::WaitBarrierOp>(&op);
          wait && wait.getPred() && matchPattern(wait.getPred(), m_Zero()))
        continue;
      Node<Facts> node{.op = &op, .loopDepth = depth, .body = body};
      if (!isa<CallOpInterface>(&op)) {
        // Calls link to the callee's effects, including its scratch.
        model.describe(node);
        if (mode == CFGMode::OrderingInference)
          node.globalUse = getGlobalUse(&op);
        // Keep control flow and modeled effects in both graphs. Ordering also
        // needs explicit synchronization, its observers and group commits.
        if (&op != term && !isa<ttg::WarpSpecializeOp>(&op) &&
            node.fixed == FixedSync{} && node.effects == Facts{} &&
            node.globalUse == GlobalUse::None &&
            (mode == CFGMode::BarrierPlacement ||
             !isa<ttg::AsyncCommitGroupOp>(&op)))
          continue;
      }
      unsigned id = cfg.nodes.size();
      cfg.nodes.push_back(std::move(node));
      if (&op == term)
        exits.push_back(id);
      else
        cfg.nodes.back().next.push_back({id + 1});
    }
  }

  // The inactive arm only supplies placeholder values. Follow the active
  // arm to the join, checking for a backedge from the retained branch.
  for (unsigned id : exits) {
    auto &node = cfg.nodes[id];
    Block *arm = getThreadGuardThenBlock(node.op);
    for (Block *succ : (arm ? arm : node.op->getBlock())->getSuccessors())
      node.next.push_back(
          {entries.at(succ), indices.isBackedgeSuccessor(node.op, succ)});
  }
}

template <typename Model>
void MembarCFGBuilder<Model>::appendWithCallees(MembarCFG<Facts> &cfg,
                                                Region &root,
                                                std::optional<Edge> roleExit) {
  struct Callee {
    unsigned entry;
    SmallVector<Edge, 2> continuations;
  };
  DenseMap<Region *, Callee> callees;
  unsigned entry = cfg.nodes.size();
  callees.try_emplace(&root, Callee{entry, {}});
  addRegion(cfg, root);

  // Append each callee once per role so its returns stay in the calling role.
  for (unsigned id = entry; id < cfg.nodes.size(); ++id) {
    auto call = dyn_cast<CallOpInterface>(cfg.nodes[id].op);
    if (!call)
      continue;
    Region &region =
        cast<FunctionOpInterface>(call.resolveCallable()).getFunctionBody();
    auto [it, inserted] = callees.try_emplace(&region);
    auto &callee = it->second;
    if (inserted) {
      callee.entry = cfg.nodes.size();
      addRegion(cfg, region);
    }
    Edge &next = cfg.nodes[id].next.front();
    callee.continuations.push_back(next);
    next = {callee.entry, true};
  }
  for (auto &node : MutableArrayRef(cfg.nodes).drop_front(entry)) {
    node.inWorker = roleExit && roleExit->exitsWorker;
    if (isa<triton::ReturnOp>(node.op))
      node.next = callees.at(node.op->getParentRegion()).continuations;
    else if (roleExit && isa<ttg::WarpYieldOp, ttg::WarpReturnOp>(node.op))
      node.next.push_back(*roleExit);
  }
}

template <typename Model>
auto MembarCFGBuilder<Model>::build(Region &root, bool expandWarpRoles)
    -> MembarCFG<Facts> {
  MembarCFG<Facts> cfg;
  insertionCosts.clear();
  appendWithCallees(cfg, root);
  if (!cfg.nodes.empty())
    cfg.multiWarp = ttg::maybeLookupNumWarps(cfg.nodes.front().op) != 1;
  if (expandWarpRoles) {
    for (unsigned id = 0, end = cfg.nodes.size(); id < end; ++id) {
      auto ws = dyn_cast<ttg::WarpSpecializeOp>(cfg.nodes[id].op);
      if (!ws)
        continue;
      SmallVector<Region *> roles{&ws.getDefaultRegion()};
      llvm::append_range(roles, ws.getPartitionRegions());
      // The launch is a non-terminator with one fallthrough edge.
      Edge continuation = cfg.nodes[id].next.pop_back_val();
      for (Region *region : roles) {
        unsigned entry = cfg.nodes.size();
        cfg.nodes[id].next.push_back({entry});
        continuation.exitsWorker = region != roles.front();
        appendWithCallees(cfg, *region, continuation);
      }
    }
  }

  if (mode == CFGMode::OrderingInference)
    return cfg;
  normalizeCosts();
  DenseMap<Operation *, unsigned> insertionPointIds;
  for (auto [id, node] : llvm::enumerate(cfg.nodes)) {
    node.insertionCost = insertionCosts.lookup(node.op->getBlock());
    node.insertionPointId =
        insertionPointIds.try_emplace(node.op, id).first->second;
  }
  return cfg;
}

template class mlir::triton::membar::MembarCFGBuilder<MembarModel>;
template class mlir::triton::membar::MembarCFGBuilder<AsyncFenceModel>;

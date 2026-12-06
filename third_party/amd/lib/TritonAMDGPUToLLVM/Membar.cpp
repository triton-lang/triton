#include "TritonAMDGPUToLLVM/Passes.h"

#include "AsyncUtility.h"
#include "ScheduleMembar.h"
#include "TargetInfo.h"
#include "TritonAMDGPUToLLVM/MembarUtility.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "third_party/amd/include/Analysis/AMDGPUAllocation.h"
#include "third_party/amd/include/Analysis/Membar.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Membar/Pass.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONAMDGPUMEMBAR
#include "TritonAMDGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

namespace mlir::triton {
namespace {

// A layout that replicates an element across warps lowers a global load to a
// load in every replica warp, but a global store or atomic to an access by one
// owner warp. Nothing orders the replicas' loads with the owner's write, so in
// an in-place update (load then store of one address, triton-lang/triton
// #12616) a replica can load the value the owner already stored, though the
// source program has no cross-element dependence. Order them: before a global
// write that follows a warp-replicated global load with no global-read barrier
// between on some path, insert a barrier that completes the loads. Layouts
// without warp replication add nothing.
bool isReplicatedLoad(Operation *op) {
  Type type = llvm::TypeSwitch<Operation *, Type>(op)
                  .Case<LoadOp, amdgpu::BufferLoadOp>(
                      [](auto op) { return op.getResult().getType(); })
                  .Default([](Operation *) { return Type(); });
  return type && getFreeVariableMasks(type).lookup(
                     StringAttr::get(type.getContext(), "warp")) != 0;
}

// A load whose value only leaves its block, as a pipelined loop's prefetch for
// the next iteration does, precedes in the source only what runs after the
// block: count it as pending from the block's end.
// A hand-written prefetch that loads what the same iteration then stores is
// missed.
bool isDeferred(Operation *load) {
  Operation *terminator = load->getBlock()->getTerminator();
  return !load->use_empty() &&
         llvm::all_of(load->getUsers(),
                      [&](Operation *user) { return user == terminator; });
}

template <typename Effect> bool mayAccessGlobal(Operation *op) {
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface)
    return isa<CallOpInterface>(op);
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  return llvm::any_of(effects, [](const MemoryEffects::EffectInstance &e) {
    return isa<GlobalMemory>(e.getResource()) && isa<Effect>(e.getEffect());
  });
}

// With pointer arguments whose storage the launcher found disjoint, a load
// and a write can only touch one address if their pointers come from the same
// argument. Roots are argument numbers; -1 is a pointer not traced to one.
using Roots = SmallVector<int, 2>;

void pointerRoots(Value v, Roots &roots, DenseSet<Value> &seen) {
  if (!v || !seen.insert(v).second)
    return;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    Block *block = arg.getOwner();
    if (block->isEntryBlock() &&
        isa<FunctionOpInterface>(block->getParentOp())) {
      roots.push_back(arg.getArgNumber());
      return;
    }
    for (Block *pred : block->getPredecessors()) {
      auto br = dyn_cast<BranchOpInterface>(pred->getTerminator());
      if (!br) {
        roots.push_back(-1);
        continue;
      }
      for (unsigned i = 0, e = br->getNumSuccessors(); i < e; ++i)
        if (br->getSuccessor(i) == block) {
          Value in = br.getSuccessorOperands(i)[arg.getArgNumber()];
          if (!in)
            roots.push_back(-1);
          pointerRoots(in, roots, seen);
        }
    }
    return;
  }
  Operation *def = v.getDefiningOp();
  if (isa<AddPtrOp, SplatOp, BroadcastOp, ExpandDimsOp, gpu::ConvertLayoutOp,
          ReshapeOp, TransOp, BitcastOp>(def))
    return pointerRoots(def->getOperand(0), roots, seen);
  if (isa<arith::SelectOp>(def)) {
    pointerRoots(def->getOperand(1), roots, seen);
    pointerRoots(def->getOperand(2), roots, seen);
    return;
  }
  roots.push_back(-1);
}

Roots pointerRoots(Operation *op) {
  Value ptr =
      llvm::TypeSwitch<Operation *, Value>(op)
          .Case<LoadOp, StoreOp, AtomicRMWOp, AtomicCASOp, amdgpu::BufferLoadOp,
                amdgpu::BufferStoreOp, amdgpu::BufferAtomicRMWOp,
                amdgpu::BufferAtomicCASOp>([](auto op) { return op.getPtr(); })
          .Default([](Operation *) { return Value(); });
  Roots roots;
  DenseSet<Value> seen;
  pointerRoots(ptr, roots, seen);
  if (roots.empty())
    roots.push_back(-1);
  return roots;
}

bool mayAlias(Operation *load, Operation *write) {
  Roots a = pointerRoots(load), b = pointerRoots(write);
  return llvm::is_contained(a, -1) || llvm::is_contained(b, -1) ||
         llvm::any_of(a, [&](int r) { return llvm::is_contained(b, r); });
}

using Loads = llvm::SmallSetVector<Operation *, 4>;

// Run one block from `pending` (replicated loads that may be in flight) and
// return them at its end. With `insert`, add the barriers. A barrier waits for
// every load its warp issued, so put it before the first load issued after the
// pending ones (a pipelined prefetch, say), else before the write.
Loads transferBlock(Block &block, Loads pending, bool disjointArgs,
                    bool insert) {
  Operation *nextLoad = nullptr; // first global read since a pending load
  Loads deferred;
  for (Operation &op : llvm::make_early_inc_range(block)) {
    if (auto barrier = dyn_cast<gpu::BarrierOp>(op);
        barrier && !barrier.isWarp() && barrier.hasGlobalRead()) {
      pending.clear();
      continue;
    }
    if (!pending.empty() && mayAccessGlobal<MemoryEffects::Write>(&op) &&
        (!disjointArgs || llvm::any_of(pending, [&](Operation *load) {
          return mayAlias(load, &op);
        }))) {
      if (insert) {
        OpBuilder builder(nextLoad ? nextLoad : &op);
        gpu::BarrierOp::create(builder, op.getLoc(),
                               gpu::AddrSpace::GlobalRead);
      }
      pending.clear();
    }
    if (isReplicatedLoad(&op) && !isDeferred(&op)) {
      if (pending.empty())
        nextLoad = nullptr;
      pending.insert(&op);
      continue;
    }
    if (isReplicatedLoad(&op))
      deferred.insert(&op);
    if (!pending.empty() && !nextLoad &&
        mayAccessGlobal<MemoryEffects::Read>(&op))
      nextLoad = &op;
  }
  pending.insert(deferred.begin(), deferred.end());
  return pending;
}

void orderReplicatedGlobalAccesses(FunctionOpInterface func,
                                   bool disjointArgs) {
  if (func.isExternal() || gpu::maybeLookupNumWarps(func).value_or(1) <= 1)
    return;
  // Runs on the CFG (make_llir converts scf to cf first). An op with nested
  // regions is transferred as one op, so an access inside one is unseen.
  Region &body = func.getFunctionBody();
  DenseMap<Block *, Loads> in{{&body.front(), Loads()}};
  SmallVector<Block *> work{&body.front()};
  while (!work.empty()) {
    Block *block = work.pop_back_val();
    Loads out = transferBlock(*block, in[block], disjointArgs, false);
    for (Block *succ : block->getSuccessors()) {
      auto [it, inserted] = in.try_emplace(succ, out);
      size_t before = it->second.size();
      it->second.insert(out.begin(), out.end());
      if (inserted || it->second.size() != before)
        work.push_back(succ);
    }
  }
  for (auto &[block, pending] : in)
    transferBlock(*block, pending, disjointArgs, /*insert=*/true);
}

struct TritonAMDGPUMembar
    : public impl::TritonAMDGPUMembarBase<TritonAMDGPUMembar> {
  using TritonAMDGPUMembarBase::TritonAMDGPUMembarBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    AMD::TargetInfo targetInfo(gfxArch);
    if (targetInfo.getISAFamily() == amdgpu::ISAFamily::Unknown) {
      mod.emitError("unsupported target: '") << gfxArch << "'";
      signalPassFailure();
      return;
    }

    auto allocationFn = [&targetInfo](Operation *op) {
      return AMD::AMDAllocationAnalysisScratchSizeFn(op, targetInfo);
    };
    ModuleAllocation allocation(mod, allocationFn,
                                targetInfo.getSharedMemoryPartitionSize());

    if (targetInfo.requiresAliasInfoForAsyncOps())
      AMD::annotateLocalLoadsSyncedViaAsyncWait(mod);

    auto solver = createDataFlowSolver();
    auto *regions = solver->load<BufferRegionAnalysis>(
        BufferRegionAnalysis::Mode::AllMemory, &allocation);
    if (failed(solver->initializeAndRun(mod)))
      llvm::report_fatal_error("failed to analyze allocated buffer regions");

    // Phase-shifted waves rendezvous at different static pipeline stages.
    if (mod.walk([](amdgpu::CondBarrierOp) { return WalkResult::interrupt(); })
            .wasInterrupted()) {
      AMD::ModuleMembarAnalysis(allocation, AMD::membarFilter).run(*regions);
    } else if (failed(membar::placeBarriers(allocation, *regions,
                                            AMD::membarFilter,
                                            membar::PlacementMode::Shared))) {
      return signalPassFailure();
    }
    // Reschedule local rendezvous while waits and memory effects are explicit,
    // before ConSan and LLVM lowering.
    AMD::scheduleMembarBarriers(mod);

    mod.walk([&](FunctionOpInterface func) {
      orderReplicatedGlobalAccesses(func, ptrArgsDisjoint);
    });
  }
};

} // namespace
} // namespace mlir::triton

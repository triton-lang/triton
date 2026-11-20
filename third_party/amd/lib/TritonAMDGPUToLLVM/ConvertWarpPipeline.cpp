/*
 * Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */
#include "Analysis/AMDGPUAllocation.h"
#include "TargetInfo.h"
#include "TritonAMDGPUToLLVM/MembarUtility.h"
#include "TritonAMDGPUToLLVM/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/BufferIndexAnalysis.h"
#include "triton/Analysis/Membar/SmemModel.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#define DEBUG_TYPE "convert-warp-pipeline"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;

namespace mlir::triton {
#define GEN_PASS_DEF_CONVERTWARPPIPELINE
#include "TritonAMDGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

namespace {

// Warp pipelines use allocator intervals before buffer-region analysis.
struct StageAccess {
  triton::membar::SMemAccess access;
  Interval<size_t> interval;
};
using StageAccesses = SmallVector<StageAccess, 0>;

static StageAccesses getStageAccesses(Block *block, Allocation &allocation,
                                      BufferIndexAnalysis &indices) {
  using triton::membar::SMemAccess;
  StageAccesses accesses;
  // Walk recursively to include LDS effects inside nested regions.
  // Pipeline stages cannot contain loops, so each access belongs to the
  // same dynamic iteration.
  block->walk([&](Operation *op) {
    for (const auto &effect : triton::getMemoryAccesses(op)) {
      if (!effect.isShared())
        continue;
      // A stage yield can forward the slot. Subslice coordinates still
      // describe the original view.
      auto access = SMemAccess::fromDescriptor(
          op, effect, indices.getRelativeAddress(effect.value));
      for (auto id : allocation.getAllBufferIdsWithAliases(effect.value))
        if (id != Allocation::InvalidBufferId)
          accesses.push_back({access, allocation.getAllocatedInterval(id)});
    }
  });
  return accesses;
}

static bool hasConflict(ArrayRef<StageAccess> before,
                        ArrayRef<StageAccess> after, Allocation &allocation,
                        bool crossesBackedge = false) {
  // A descriptor can change between iterations. Use relative disjointness
  // only for pairs that stay in the same iteration.
  for (const auto &a : before)
    for (const auto &b : after)
      if (a.interval.intersects(b.interval) &&
          a.access.conflicts(b.access, triton::AMD::membarFilter, allocation,
                             crossesBackedge))
        return true;
  return false;
}

// Pre-existing barrier/wait ops that may legally appear at cluster
// boundaries (between stages or before/after a pipeline).  Mirrors
// isPipelineIgnorable in WarpPipeliner.cpp plus the ROCDL-lowered forms that
// can appear after intermediate passes.
static bool isWarpPipelineIgnorableBarrier(Operation *op) {
  return isa<ROCDL::BarrierOp, gpu::BarrierOp, triton::gpu::BarrierOp,
             triton::gpu::AsyncWaitOp, triton::amdgpu::AsyncWaitOp,
             triton::amdgpu::AsyncTDMWait,
             triton::amdgpu::AsyncTDMIntrinsicWait>(op);
}

// True if `op` reads or writes memory (a load / store / async-copy).
static bool readsOrWritesMemory(Operation *op) {
  auto mei = dyn_cast<MemoryEffectOpInterface>(op);
  return mei && (mei.hasEffect<MemoryEffects::Read>() ||
                 mei.hasEffect<MemoryEffects::Write>());
}

// True if `exec` is a stage created by the warp-pipeline frontend.
static bool isPipelineStage(scf::ExecuteRegionOp exec) {
  return exec && exec->hasAttr("triton.warp_pipeline.stage");
}

// dyn_cast<scf::ExecuteRegionOp> + warp_pipeline.stage marker check.
// Returns null when `op` is not a pipeline stage.
static scf::ExecuteRegionOp getPipelineStage(Operation *op) {
  auto exec = dyn_cast_or_null<scf::ExecuteRegionOp>(op);
  return isPipelineStage(exec) ? exec : nullptr;
}

// Validate the body of a `pipelined_for` loop.  After WarpPipeliner the body
// must consist of: a sequence of pipeline-stage execute_regions, optional
// pre-existing barrier/wait ops between (or before/after) those stages, and
// a terminator scf.yield -- nothing else.  Emits an error and returns
// failure on any deviation.  Side-effect free: leaves the IR untouched so
// callers can fail fast before mutating anything.
static LogicalResult validatePipelinedForBody(scf::ForOp forOp) {
  std::map<int, Operation *> existingBarrierMap;
  int numClusters = 0;
  for (auto &op : *forOp.getBody()) {
    if (auto exeOp = dyn_cast<scf::ExecuteRegionOp>(op)) {
      if (!isPipelineStage(exeOp))
        return op.emitError(
            "non-warp-pipeline scf.execute_region inside pipelined_for body");
      ++numClusters;
    } else if (isWarpPipelineIgnorableBarrier(&op)) {
      if (existingBarrierMap.contains(numClusters))
        return op.emitError("multiple pre-existing barriers between pipeline "
                            "stages; insert a dummy stage instead");
      existingBarrierMap[numClusters] = &op;
    } else if (isa<scf::YieldOp>(op)) {
      continue;
    } else {
      return op.emitError("unexpected op inside pipelined_for body; only "
                          "warp-pipeline stages and barrier/wait ops are "
                          "allowed");
    }
  }
  if (numClusters < 2)
    return forOp.emitError(
        "pipelined_for body must contain at least two pipeline stages");
  if (existingBarrierMap.contains(0) &&
      existingBarrierMap.contains(numClusters))
    return forOp.emitError("pipelined_for body has both top-of-loop and "
                           "bottom-of-loop pre-existing barriers");
  return success();
}

// Pairwise LDS-dependency analysis between pipeline clusters.
//
// `circular` selects the index topology used by the analysis:
//   * true  — the schedule wraps modulo N.  Used by loop pipelines (scf.for)
//             where the wrap-around represents iter-i feeding iter-(i+1).
//   * false — the schedule is straight-line, indices stay in [0, N).  Used
//             by flat (unrolled) pipelines.
// The rest of this comment uses "circular" / "linear" exclusively, since
// the analysis only cares about topology and not about the source IR kind.
//
// LAYOUT
// ------
//   cluster:   c0    c1    c2    ...    c_{N-1}
//   bars:    b0    b1    b2    b3   ...        b_{N-1}        (b_i sits
//                                                              before c_i)
//
//   * circular: b0 is the wrap-around barrier inside the loop body —
//     sitting between c_{N-1} of one iteration and c0 of the next.
//   * linear:   b0 has no physical slot (no barrier exists before the first
//     cluster), and the schedule never wraps around.
//
// GOAL
// ----
//   For every ordered pair (src, dst) whose LDS effects intersect, guarantee
//   that the schedule has at least one LOCAL (ds_wait + s_barrier) barrier
//   somewhere on the path src → dst.  If no existing slot on the path is
//   LOCAL, mark one as LOCAL.
//
// PLACEMENT CHOICE
// ----------------
//   When forced to place a LOCAL barrier we pick:
//     dist == 1 → bars[dst]      (the only slot between src and dst)
//     dist >  1 → bars[dst - 1]  (the second-rightmost slot on the path)
//   The `dst - 1` choice is somewhat arbitrary — any slot in (src, dst] is
//   correct for memory ordering — and is preserved here to match upstream
//   behavior and existing tests.
//
// COVERAGE CHECK
// --------------
//   A pair is "covered" if any slot in (src, barrierLoc] is already LOCAL.
//   Note that bars[dst] is intentionally NOT consulted when dist > 1; this
//   mirrors the placement choice (we never look at, nor place into, the
//   slot owned by the adjacent (dst-1, dst) pair).
//
// ITERATION ORDER
// ---------------
//   We sweep `dist` from 1 up to `maxDist`:
//     * circular: maxDist = N.  dist == N is the self-loop (src == dst),
//       which captures iter-i write vs iter-(i+1) read across the
//       wrap-around when only one cluster touches the buffer.
//     * linear:   maxDist = N - 1.  No wrap.
//   Walking by increasing distance ensures the shorter-range LOCAL
//   barriers we just placed are visible when checking longer-range pairs,
//   skipping many redundant placements.
static void analyzePipelineDependencies(ArrayRef<StageAccesses> clusterInfo,
                                        SmallVectorImpl<bool> &bars,
                                        Allocation *allocation, bool circular) {
  const int N = clusterInfo.size();
  const int maxDist = circular ? N : N - 1;

  // Modular wrap; a no-op in linear mode where indices stay in range.
  auto wrap = [&](int i) -> int { return circular ? (i % N + N) % N : i; };

  // Returns true if any barrier slot in (src, stop] is already LOCAL.
  // The walk starts at `src + 1` and advances one slot at a time, wrapping
  // modulo N in circular mode; it terminates as soon as it finds a LOCAL
  // slot or reaches `stop`.
  auto isCovered = [&](int src, int stop) -> bool {
    for (int i = src + 1;; i++) {
      const int idx = wrap(i);
      if (bars[idx])
        return true;
      if (idx == stop)
        return false;
    }
  };

  for (int dist = 1; dist <= maxDist; dist++) {
    // In linear mode, src + dist must stay in range.  In circular mode all
    // src values are valid and dst wraps modulo N.
    const int srcEnd = circular ? N : N - dist;
    for (int src = 0; src < srcEnd; src++) {
      const int dst = wrap(src + dist);
      const int barrierLoc = (dist == 1) ? dst : wrap(dst - 1);
      if (isCovered(src, barrierLoc))
        continue;
      if (!hasConflict(clusterInfo[src], clusterInfo[dst], *allocation,
                       /*crossesBackedge=*/src + dist >= N))
        continue;
      bars[barrierLoc] = true;
      LDBG("cluster " << src << " need fence to " << dst
                      << " placing barrier at " << barrierLoc);
    }
  }
}

// warp_pipeline_stage(delay=N): N idle cycles at the head of the stage, as
// s_nops between the cluster barrier and the sched_barrier that closes it, so
// the machine scheduler cannot pull any of the stage's instructions above
// them. s_nop N idles N + 1 cycles; the two-wave pipelines this is tuned on
// use runs of s_nop 7.
static int64_t getStageDelay(Operation *clusterOp) {
  if (!clusterOp)
    return 0;
  if (auto attr =
          clusterOp->getAttrOfType<IntegerAttr>("triton.warp_pipeline.delay"))
    return attr.getInt();
  return 0;
}

static void emitStageDelay(OpBuilder &b, Location loc, int64_t delay) {
  for (int64_t left = delay; left > 0;) {
    int64_t n = std::min<int64_t>(left, 8);
    ROCDL::SNopOp::create(b, loc, b.getI16IntegerAttr(n - 1));
    left -= n;
  }
}

static void emitClusterBarrier(OpBuilder &r, Location loc, bool needLocal,
                               int64_t delay = 0) {
  ROCDL::SchedBarrier::create(r, loc, ROCDL::SchedGroupMask::none);
  if (needLocal)
    mlir::triton::gpu::BarrierOp::create(r, loc, triton::gpu::AddrSpace::Local);
  else
    ROCDL::SBarrierOp::create(r, loc);
  emitStageDelay(r, loc, delay);
  ROCDL::SchedBarrier::create(r, loc, ROCDL::SchedGroupMask::none);
}

static void emitClusterPriority(OpBuilder &r, Location loc,
                                Operation *clusterOp, bool anyHasPriority) {
  if (auto intAttr = clusterOp->getAttrOfType<IntegerAttr>(
          "triton.warp_pipeline.priority")) {
    ROCDL::SetPrioOp::create(r, loc, intAttr.getInt());
  } else if (anyHasPriority) {
    // Reset to default when other stages use priority.
    ROCDL::SetPrioOp::create(r, loc, 0);
  }
}

// Fence a pre-existing cluster-boundary barrier or wait and emit the cluster's
// priority before it. Group waits also need an explicit local rendezvous.
static void wrapExistingBarrier(OpBuilder &b, Location loc,
                                Operation *clusterOp,
                                Operation *existingBarrier, bool anyHasPriority,
                                bool emitPriority = true) {
  b.setInsertionPoint(existingBarrier);
  if (emitPriority)
    emitClusterPriority(b, loc, clusterOp, anyHasPriority);
  ROCDL::SchedBarrier::create(b, loc, ROCDL::SchedGroupMask::none);
  b.setInsertionPointAfter(existingBarrier);
  // Group waits lower to per-thread completion waits. Place the rendezvous
  // here so Membar cannot defer it into the next stage. The trailing scheduling
  // fence also prevents ScheduleMembar from moving it to a global-load use.
  if (isa<triton::gpu::AsyncWaitOp, triton::amdgpu::AsyncWaitOp>(
          existingBarrier))
    triton::gpu::BarrierOp::create(b, loc, triton::gpu::AddrSpace::Local);
  emitStageDelay(b, loc, getStageDelay(clusterOp));
  ROCDL::SchedBarrier::create(b, loc, ROCDL::SchedGroupMask::none);
}

static bool hasDotOp(Block *block) {
  bool foundDot = false;
  block->walk([&](triton::DotOp) {
    foundDot = true;
    return WalkResult::interrupt();
  });
  return foundDot;
}

// On CDNA4 four-stage pingpong attention kernels benefit from placing the
// cluster-0 wraparound barrier at the loop head, while keeping the `setprio` at
// section ends.  We limit this to matching on CDNA4 without explicit barrier
// placement in the source, and with the four-stage pingpong design.
static bool shouldPlaceBackedgeBarrierAtHead(
    triton::amdgpu::ISAFamily isaFamily, ArrayRef<Operation *> clusterOps,
    ArrayRef<Block *> clusterBlocks, ArrayRef<bool> bars, bool hasTopBarrier,
    bool hasBottomBarrier) {
  if (isaFamily != triton::amdgpu::ISAFamily::CDNA4 || hasTopBarrier ||
      hasBottomBarrier || clusterOps.size() != 4 || bars.empty() || !bars[0])
    return false;

  for (auto [i, clusterOp] : llvm::enumerate(clusterOps)) {
    auto priority =
        clusterOp->getAttrOfType<IntegerAttr>("triton.warp_pipeline.priority");
    int expectedPriority = (i % 2 == 0) ? 0 : 1;
    if (!priority || priority.getInt() != expectedPriority)
      return false;
    if (expectedPriority == 0 && !hasDotOp(clusterBlocks[i]))
      return false;
  }
  return true;
}

// Emit pre-barrier, thread-ID partitioning, and phase-shift cond_barrier.
// Returns warpLow (for reconverge) and warpHigh (consumed by phase shift).
static std::pair<Value, Value>
emitPipelinePrelude(OpBuilder &b, Location loc, int threadsPerPipelineGroup) {
  // Flush any pending shared-memory (LDS) dependencies before entering the
  // warp-pipelined region.  Without this barrier ModuleMembarAnalysis may
  // later insert a barrier inside the first pipeline stage, which would
  // break the carefully tuned pipeline timing.
  mlir::triton::gpu::BarrierOp::create(b, loc, triton::gpu::AddrSpace::Local);

  auto i32ty = b.getIntegerType(32);
  auto workIDX = ROCDL::ThreadIdXOp::create(b, loc, i32ty);
  auto constZero = arith::ConstantIntOp::create(b, loc, 0, 32);
  auto constWarpSize =
      arith::ConstantIntOp::create(b, loc, threadsPerPipelineGroup, 32);
  auto warpIDX = arith::DivSIOp::create(b, loc, workIDX, constWarpSize);
  auto warpLow = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                       warpIDX, constZero);
  auto warpHigh = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                        warpIDX, constZero);
  mlir::triton::amdgpu::CondBarrierOp::create(b, loc, warpHigh);

  return {warpLow, warpHigh};
}

// Emit priority reset and reconverge cond_barrier after a pipeline.
static void emitPipelinePostlude(OpBuilder &b, Location loc,
                                 bool anyHasPriority, Value warpLow,
                                 bool emitPostludeBarrier = false,
                                 bool needLocal = false) {
  if (emitPostludeBarrier)
    emitClusterBarrier(b, loc, needLocal);
  if (anyHasPriority)
    ROCDL::SetPrioOp::create(b, loc, 0);
  mlir::triton::amdgpu::CondBarrierOp::create(b, loc, warpLow);
}

class ConvertPipelinedForPattern : public OpRewritePattern<scf::ForOp> {
public:
  ConvertPipelinedForPattern(MLIRContext *ctx, ModuleAllocation &moduleAlloc,
                             int threadsPerPipelineGroup,
                             triton::amdgpu::ISAFamily isaFamily)
      : OpRewritePattern<scf::ForOp>(ctx, /*benefit=*/2),
        moduleAllocation(moduleAlloc),
        threadsPerPipelineGroup(threadsPerPipelineGroup), isaFamily(isaFamily) {
  }

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    // Only handle loops that the frontend marked with pipelined_for.
    if (!forOp->getAttr("triton.warp_pipeline.pipelined_for"))
      return rewriter.notifyMatchFailure(forOp, "no pipelined_for");

    // Look up allocation info as in original pass.  Bail out *before* we
    // mutate the IR so a soft match-failure cannot leave a half-converted
    // loop behind (no marker, no barriers).
    auto func = forOp->getParentOfType<mlir::triton::FuncOp>();
    Allocation *allocation = moduleAllocation.getFuncData(func);
    if (!allocation)
      return rewriter.notifyMatchFailure(forOp, "no Allocation for function");

    forOp->removeAttr("triton.warp_pipeline.pipelined_for");
    emitPipelinedFor(rewriter, forOp.getLoc(), forOp, allocation,
                     threadsPerPipelineGroup);
    return success();
  }

private:
  void emitPipelinedFor(PatternRewriter &b, Location loc, scf::ForOp forOp,
                        Allocation *allocation,
                        int threadsPerPipelineGroup) const {
    // 1. Pre-barrier, thread partitioning, and phase shift.
    b.setInsertionPoint(forOp);
    auto [warpLow, warpHigh] =
        emitPipelinePrelude(b, loc, threadsPerPipelineGroup);

    // 2. Walk the (already-validated) body once to collect clusters and any
    // pre-existing inter-cluster barriers (e.g. from prefetch patterns).
    SmallVector<Block *> clusterBlocks;
    SmallVector<Operation *> clusterOps;
    SmallVector<bool> bars;
    std::map<int, Operation *> existingBarrierMap;
    Operation *terminatorOp = nullptr;

    for (auto &op : *forOp.getBody()) {
      if (auto exeOp = dyn_cast<scf::ExecuteRegionOp>(op)) {
        exeOp.setNoInline(false);
        clusterOps.push_back(&op);
        clusterBlocks.push_back(&exeOp->getRegion(0).front());
        bars.push_back(false);
      } else if (isWarpPipelineIgnorableBarrier(&op)) {
        existingBarrierMap[clusterBlocks.size()] = &op;
      } else if (isa<scf::YieldOp>(op)) {
        terminatorOp = &op;
      }
    }

    BufferIndexAnalysis bufferIndex(forOp->getParentOfType<triton::FuncOp>());
    SmallVector<StageAccesses> clusterInfo;
    for (auto cb : clusterBlocks)
      clusterInfo.push_back(getStageAccesses(cb, *allocation, bufferIndex));
    int numClusters = clusterInfo.size();

    // Check if any cluster has explicit priority.
    bool anyHasPriority = llvm::any_of(clusterOps, [](Operation *op) {
      return op->hasAttr("triton.warp_pipeline.priority");
    });
    LDBG("total clusters : " << numClusters);

    // Normally, we don't expect a pipelined loop begins with a barrier
    // but sometimes required by memory prefetching pattern.
    auto bottomBar = existingBarrierMap.find(numClusters);
    bool hasTopBarrier = existingBarrierMap.contains(0);
    bool hasBottomBarrier = bottomBar != existingBarrierMap.end();
    if (bottomBar != existingBarrierMap.end()) {
      // validatePipelinedForBody guarantees we cannot have both top and
      // bottom barriers, so rotating bottom -> 0 is unambiguous.
      assert(!hasTopBarrier &&
             "validatePipelinedForBody should have rejected this");
      existingBarrierMap[0] = bottomBar->second;
      existingBarrierMap.erase(bottomBar);
    }

    // 3. Circular dependency analysis (wrap-around for loop pipelines).
    analyzePipelineDependencies(clusterInfo, bars, allocation,
                                /*circular=*/true);
    if (shouldPlaceBackedgeBarrierAtHead(isaFamily, clusterOps, clusterBlocks,
                                         bars, hasTopBarrier, hasBottomBarrier))
      hasTopBarrier = true;

    // 4. Materializing final cluster-scope barriers.  For each cluster index:
    //  • If there is a pre-existing barrier at that location, we wrap it with
    //    sched_barriers so that backend scheduling cannot move operations
    //    across it.
    //  • If no barrier exists but `bars[i]` is true, we insert a new cluster
    //    barrier (SchedBarrier + Local/SBarrier + SchedBarrier).
    //    The “local” variant is chosen when cluster-to-cluster memory
    //    dependence requires local-scope synchronization.
    //  • Cluster 0 is a special case: if no top-of-loop barrier existed,
    //    the first cluster barrier must be inserted just before the loop’s
    //    terminator, forming the wrap-around dependency.
    for (int i = 0; i < numClusters; i++) {
      if (i == 0) {
        // Prime the first iteration's priority.  Subsequent iterations switch
        // to cluster 0 at the loop tail.
        b.setInsertionPoint(forOp);
        emitClusterPriority(b, loc, clusterOps[i], anyHasPriority);
      }

      bool emitPriorityAtBoundary = true;
      if (i == 0) {
        if (hasTopBarrier) {
          // The top barrier represents the loop backedge, so keep cluster-0
          // priority at the loop tail for the next iteration.
          b.setInsertionPoint(terminatorOp);
          emitClusterPriority(b, loc, clusterOps[i], anyHasPriority);
          b.setInsertionPoint(clusterOps[i]);
          emitPriorityAtBoundary = false;
        } else {
          // Insert just before yield (= end of the loop).
          b.setInsertionPoint(terminatorOp);
        }
      } else {
        b.setInsertionPoint(clusterOps[i]);
      }

      if (auto exBar = existingBarrierMap.find(i);
          exBar != existingBarrierMap.end()) {
        // FIXME: Non-LOCAL barriers other than group waits do not acquire
        // a local fence in wrapExistingBarrier. They must occur only where
        // bars[i] is false.
        wrapExistingBarrier(b, loc, clusterOps[i], exBar->second,
                            anyHasPriority, emitPriorityAtBoundary);
      } else {
        if (emitPriorityAtBoundary)
          emitClusterPriority(b, loc, clusterOps[i], anyHasPriority);
        emitClusterBarrier(b, loc, /*needLocal=*/bars[i],
                           getStageDelay(clusterOps[i]));
      }
    }

    // 5. Post-loop priority reset and reconverge.
    b.setInsertionPointAfter(forOp);
    bool emitPostludeBarrier = hasTopBarrier;
    emitPipelinePostlude(b, loc, anyHasPriority, warpLow, emitPostludeBarrier,
                         /*needLocal=*/bars[0]);
  }

  ModuleAllocation &moduleAllocation;
  int threadsPerPipelineGroup;
  triton::amdgpu::ISAFamily isaFamily;
};

// ---------------------------------------------------------------------------
// warp_pipeline_stage(schedule_hint="mfma-valu"): the stage check and the
// marker for the MFMA <-> VALU co-execution pass (MFMAVALUSchedule.cpp).
// ---------------------------------------------------------------------------

// What an op of a hinted stage lowers to, as far as the co-execution
// declaration is concerned.
enum class StageOpKind {
  Dot,     // an MFMA sequence
  Free,    // no instruction: constants, shape ops, register-only converts
  Compute, // VALU / transcendental work
};

static StageOpKind classifyStageOp(Operation *op) {
  if (isa<triton::DotOp, triton::DotScaledOp>(op))
    return StageOpKind::Dot;
  if (isa<arith::ConstantOp, triton::SplatOp, triton::ExpandDimsOp,
          triton::BroadcastOp, triton::ReshapeOp, triton::JoinOp,
          triton::SplitOp, triton::TransOp>(op))
    return StageOpKind::Free;
  if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(op))
    if (cvtReordersRegisters(cvt.getSrc().getType(), cvt.getType()))
      return StageOpKind::Free;
  // Scalar work (SALU) neither takes a VALU slot nor can depend on a dot.
  if (llvm::none_of(op->getResultTypes(),
                    [](Type t) { return isa<RankedTensorType>(t); }))
    return StageOpKind::Free;
  return StageOpKind::Compute;
}

// Whether `block`, the body of a stage, qualifies for the mfma-valu
// declaration: register-only, straight-line, with at least one dot and some
// VALU work, and no VALU work on either side of a dependency with the
// stage's own dots. The pass behind the hint prices every instruction of the
// stage and asks the machine scheduler to interleave them with the MFMAs; an
// instruction that waits for an MFMA of the same stage, or that an MFMA waits
// for, cannot take the slot it is given. On failure a warning names the
// stage and the offending op, and the caller drops the hint.
static LogicalResult checkMFMAVALUStage(Block *block, Allocation *allocation,
                                        Location loc, StringRef stageName) {
  auto fail = [&](Operation *op, const Twine &why) {
    emitWarning(op ? op->getLoc() : loc)
        << "warp_pipeline_stage '" << stageName
        << "': schedule_hint=\"mfma-valu\" dropped: " << why;
    return failure();
  };
  bool hasDot = false, hasCompute = false;
  for (Operation &op : block->without_terminator()) {
    if (readsOrWritesMemory(&op))
      return fail(&op, "the stage accesses memory");
    if (op.getNumRegions() && !isa<triton::ReduceOp, triton::ScanOp>(op))
      return fail(&op, "the stage contains control flow");
    if (allocation &&
        allocation->getBufferId(&op) != Allocation::InvalidBufferId)
      return fail(&op, "this op needs shared-memory scratch");
    StageOpKind kind = classifyStageOp(&op);
    hasDot |= kind == StageOpKind::Dot;
    hasCompute |= kind == StageOpKind::Compute;
  }
  if (!hasDot)
    return fail(nullptr, "the stage has no tt.dot");
  if (!hasCompute)
    return fail(nullptr, "the stage has no VALU work to interleave");

  // Forward: values derived from a dot of this stage through free ops.
  DenseSet<Value> fromDot;
  for (Operation &op : block->without_terminator()) {
    StageOpKind kind = classifyStageOp(&op);
    bool usesDot = llvm::any_of(op.getOperands(),
                                [&](Value v) { return fromDot.contains(v); });
    if (kind == StageOpKind::Dot || (kind == StageOpKind::Free && usesDot))
      fromDot.insert(op.result_begin(), op.result_end());
    else if (kind == StageOpKind::Compute && usesDot)
      return fail(&op, "this op consumes the stage's tt.dot result; move it "
                       "to a later stage");
  }
  // Backward: ops whose result reaches a dot of this stage.
  DenseSet<Operation *> reachesDot;
  for (Operation &op : llvm::reverse(block->without_terminator())) {
    StageOpKind kind = classifyStageOp(&op);
    bool feedsDot = llvm::any_of(op.getUsers(), [&](Operation *user) {
      return reachesDot.contains(user);
    });
    if (kind == StageOpKind::Dot || feedsDot)
      reachesDot.insert(&op);
    if (kind == StageOpKind::Compute && feedsDot)
      return fail(&op, "the stage's tt.dot consumes this op; compute it in "
                       "an earlier stage");
  }
  return success();
}

class InlineWarpPipelineExecuteRegionPattern
    : public OpRewritePattern<scf::ExecuteRegionOp> {
public:
  InlineWarpPipelineExecuteRegionPattern(MLIRContext *ctx,
                                         ModuleAllocation &moduleAlloc,
                                         StringRef gfxArch,
                                         bool supportsMFMAVALU)
      : OpRewritePattern<scf::ExecuteRegionOp>(ctx, /*benefit=*/1),
        moduleAllocation(moduleAlloc), gfxArch(gfxArch),
        supportsMFMAVALU(supportsMFMAVALU) {}

  LogicalResult matchAndRewrite(scf::ExecuteRegionOp exec,
                                PatternRewriter &rewriter) const override {
    if (exec->getAttr("no_inline"))
      return rewriter.notifyMatchFailure(exec, "explicit no_inline");

    // Only inline the stages created by the warp-pipeline frontend.
    if (!isPipelineStage(exec))
      return rewriter.notifyMatchFailure(exec, "not a warp-pipeline stage");

    // Make sure this pattern is applied after transforming pipelined forOp
    if (auto forOp = dyn_cast<scf::ForOp>(exec->getParentOp()))
      if (forOp->getAttr("triton.warp_pipeline.pipelined_for"))
        return rewriter.notifyMatchFailure(exec,
                                           "parent forOp not converted yet");

    // Expect a single-block region.
    Region &reg = exec.getRegion();
    if (!llvm::hasSingleElement(reg))
      return rewriter.notifyMatchFailure(exec, "expected single-block region");

    // Inline region.
    Block *block = &reg.front();
    Location loc = exec.getLoc();

    // schedule_hint="mfma-valu": check the stage and mark it for the
    // MFMA <-> VALU co-execution pass with an llvm.amdgcn.sched.group.barrier
    // of mask 0 and size 0 at its head; the pass takes the stage up to the
    // next llvm.amdgcn.sched.barrier (the cluster barrier) and erases the
    // marker.
    if (auto hint = exec->getAttrOfType<StringAttr>(
            "triton.warp_pipeline.schedule_hint")) {
      StringAttr stageName =
          exec->getAttrOfType<StringAttr>("triton.warp_pipeline.stage");
      StringRef name = stageName ? stageName.getValue() : "";
      if (hint.getValue() != "mfma-valu") {
        emitWarning(loc) << "warp_pipeline_stage '" << name
                         << "': unknown schedule_hint \"" << hint.getValue()
                         << "\" ignored";
      } else if (!supportsMFMAVALU) {
        emitWarning(loc) << "warp_pipeline_stage '" << name
                         << "': schedule_hint=\"mfma-valu\" is not supported "
                            "on "
                         << gfxArch << " and is ignored";
      } else {
        auto func = exec->getParentOfType<mlir::triton::FuncOp>();
        Allocation *allocation =
            func ? moduleAllocation.getFuncData(func) : nullptr;
        if (succeeded(checkMFMAVALUStage(block, allocation, loc, name))) {
          rewriter.setInsertionPointToStart(block);
          ROCDL::SchedGroupBarrier::create(
              rewriter, loc, ROCDL::SchedGroupMask::none, 0, nextSyncId++);
        }
      }
    }

    // Emit a scheduling barrier after every memory op in the stage so the
    // backend scheduler keeps them in program order.
    for (Operation &op : llvm::make_early_inc_range(*block))
      if (readsOrWritesMemory(&op)) {
        rewriter.setInsertionPointAfter(&op);
        ROCDL::SchedBarrier::create(
            rewriter, op.getLoc(),
            ROCDL::SchedGroupMask::non_mem_non_sideeffect);
      }

    Operation *terminator = block->getTerminator();
    ValueRange results = terminator->getOperands();
    rewriter.inlineBlockBefore(block, exec, {});
    rewriter.replaceOp(exec, results);
    rewriter.eraseOp(terminator);

    return success();
  }

private:
  ModuleAllocation &moduleAllocation;
  StringRef gfxArch;
  bool supportsMFMAVALU;
  // IGroupLP sync id of the next marked stage; unique per module.
  mutable int nextSyncId = 1;
};

// Process a flat (non-loop) sequence of warp-pipeline execute_regions.
// Unlike the loop case there is no wrap-around: dependencies are strictly
// linear from the first stage to the last.
//
// Emitted IR:
//   ttg.barrier local               (pre-barrier)
//   <thread ID arith>
//   cond_barrier(warpHigh)           (phase shift)
//   [s_setprio P0]
//   execute_region { stage 0 }
//   [s_setprio P1]  sched+barrier    (cluster barrier)
//   execute_region { stage 1 }
//   ...
//   [s_setprio 0]
//   cond_barrier(warpLow)            (reconverge)
//
static void emitPipelinedFlat(SmallVector<scf::ExecuteRegionOp> &clusterOps,
                              Allocation *allocation,
                              int threadsPerPipelineGroup) {
  Location loc = clusterOps.front().getLoc();
  OpBuilder b(clusterOps.front().getContext());
  int numClusters = clusterOps.size();

  // 1. Pre-barrier and phase shift before the first execute_region.
  b.setInsertionPoint(clusterOps.front());
  auto [warpLow, warpHigh] =
      emitPipelinePrelude(b, loc, threadsPerPipelineGroup);

  // 2. Collect cluster info.
  SmallVector<Block *> clusterBlocks;
  SmallVector<bool> bars(numClusters, false);

  for (auto exec : clusterOps) {
    exec.setNoInline(false);
    clusterBlocks.push_back(&exec->getRegion(0).front());
  }

  BufferIndexAnalysis bufferIndex(
      clusterOps.front()->getParentOfType<triton::FuncOp>());
  SmallVector<StageAccesses> clusterInfo;
  for (auto *cb : clusterBlocks)
    clusterInfo.push_back(getStageAccesses(cb, *allocation, bufferIndex));

  bool anyHasPriority = llvm::any_of(clusterOps, [](scf::ExecuteRegionOp op) {
    return op->hasAttr("triton.warp_pipeline.priority");
  });

  // 3. Linear dependency analysis (no wrap-around for flat pipelines).
  analyzePipelineDependencies(clusterInfo, bars, allocation,
                              /*circular=*/false);

  // 4. Materialize cluster barriers.
  //    Cluster 0 gets only its priority (inserted after cond_barrier above).
  //    Clusters 1..N get priority + cluster barrier, unless a pre-existing
  //    barrier op (e.g., async_wait) already exists between the clusters —
  //    in that case, wrap it with sched_barriers instead of adding a new one.
  emitClusterPriority(b, loc, clusterOps[0], anyHasPriority);
  emitStageDelay(b, loc, getStageDelay(clusterOps[0]));

  for (int i = 1; i < numClusters; i++) {
    Operation *existingBarrier = nullptr;
    for (Operation *op = clusterOps[i - 1]->getNextNode();
         op && op != clusterOps[i].getOperation(); op = op->getNextNode()) {
      if (isWarpPipelineIgnorableBarrier(op)) {
        existingBarrier = op;
        break;
      }
    }

    if (existingBarrier) {
      // FIXME: Non-LOCAL barriers other than group waits do not acquire
      // a local fence in wrapExistingBarrier. They must occur only where
      // bars[i] is false.
      wrapExistingBarrier(b, loc, clusterOps[i], existingBarrier,
                          anyHasPriority);
    } else {
      b.setInsertionPoint(clusterOps[i]);
      emitClusterPriority(b, loc, clusterOps[i], anyHasPriority);
      emitClusterBarrier(b, loc, /*needLocal=*/bars[i],
                         getStageDelay(clusterOps[i]));
    }
  }

  // 5. Post-sequence reconverge.
  b.setInsertionPointAfter(clusterOps.back());
  emitPipelinePostlude(b, loc, anyHasPriority, warpLow);
}

// Walk the module for flat warp-pipeline execute_region sequences
// (produced by WarpPipeliner::createFlatPipeline) and emit phase-shift
// barriers around them.
static void processUnrolledPipelineRegions(ModuleOp m,
                                           ModuleAllocation &moduleAllocation,
                                           int threadsPerPipelineGroup) {
  m.walk([&](triton::FuncOp funcOp) {
    Allocation *allocation = moduleAllocation.getFuncData(funcOp);
    if (!allocation)
      return;

    // NOTE: We only iterate the function's top-level blocks; flat-pipeline
    // execute_regions inside nested non-loop regions (e.g. scf.if bodies)
    // are not collected.  WarpPipeliner's flat-pipeline frontend has the
    // same scope, so the two stay in sync.
    for (Block &block : funcOp.getBody()) {
      // Collect contiguous sequences of flat warp-pipeline execute_regions,
      // splitting at any non-ignorable, non-pipeline op.
      SmallVector<SmallVector<scf::ExecuteRegionOp>> sequences;
      SmallVector<scf::ExecuteRegionOp> current;

      for (auto &op : block) {
        if (auto exec = getPipelineStage(&op)) {
          current.push_back(exec);
          continue;
        }
        if (isWarpPipelineIgnorableBarrier(&op))
          continue;
        if (!current.empty()) {
          sequences.push_back(std::move(current));
          current.clear();
        }
      }
      if (!current.empty())
        sequences.push_back(std::move(current));

      for (auto &seq : sequences) {
        if (seq.size() < 2)
          continue;
        LDBG("processing flat pipeline with " << seq.size() << " stages");
        emitPipelinedFlat(seq, allocation, threadsPerPipelineGroup);
      }
    }
  });
}

// Return true if `op` is intra-pipeline glue between two clusters — the
// sequence emitted by emitClusterBarrier/emitClusterPriority and any
// pre-existing barrier op that emitPipelinedFlat wraps with sched_barriers.
// Defined in terms of isWarpPipelineIgnorableBarrier so the two sets stay in
// sync; the extra cases below are the ones we emit ourselves.
static bool isIntraPipelineGlue(Operation *op) {
  return isWarpPipelineIgnorableBarrier(op) ||
         isa<ROCDL::SchedBarrier, ROCDL::SetPrioOp, ROCDL::SBarrierOp,
             triton::gpu::BarrierOp>(op);
}

// Walk backward from `exec` past `sched_barrier` / `s_setprio` and check
// whether the first non-glue op is a LOCAL `triton::gpu::BarrierOp`.
// Any other barrier kind (s_barrier, async_wait, …) is treated as
// non-LOCAL for the purposes of LDS-dependency coverage.
static bool hasLocalBarrierBefore(Operation *exec) {
  for (Operation *scan = exec->getPrevNode(); scan;
       scan = scan->getPrevNode()) {
    if (isa<ROCDL::SchedBarrier, ROCDL::SetPrioOp>(scan))
      continue;
    if (auto barrier = dyn_cast<triton::gpu::BarrierOp>(scan))
      return barrier.hasLocal();
    return false;
  }
  return false;
}

// Collect execute_region clusters and their materialized barrier flags from
// a converted pipelined for-loop body.  After ConvertPipelinedForPattern the
// loop body contains: [priority] [barrier] execute_region ... [barrier] yield.
// bars[0] corresponds to the wrap-around barrier (before yield); bars[i] for
// i > 0 is the barrier immediately preceding cluster i.
// Returns false if the loop body doesn't match the expected pattern.
static bool collectLoopClusters(scf::ForOp forOp,
                                SmallVectorImpl<Block *> &blocks,
                                SmallVectorImpl<bool> &bars) {
  Operation *yieldOp = forOp.getBody()->getTerminator();
  if (!yieldOp)
    return false;
  for (auto &op : *forOp.getBody()) {
    if (auto exec = getPipelineStage(&op)) {
      blocks.push_back(&exec->getRegion(0).front());
      bars.push_back(false);
    }
  }
  if (blocks.empty())
    return false;

  int K = blocks.size();
  // bars[0]: wrap-around barrier immediately before the yield.
  // Pattern: [s_setprio] sched_barrier (ttg.barrier_local|s_barrier)
  //          sched_barrier yield
  Operation *op = yieldOp->getPrevNode();
  if (op && isa<ROCDL::SchedBarrier>(op)) {
    op = op->getPrevNode();
    if (auto barrier = dyn_cast_or_null<triton::gpu::BarrierOp>(op))
      bars[0] = barrier.hasLocal();
  }

  // bars[1..K-1]: barrier immediately preceding each cluster's execute_region.
  for (int i = 1; i < K; i++)
    bars[i] = hasLocalBarrierBefore(blocks[i]->getParentOp());
  return true;
}

// Collect execute_region clusters and their preceding barrier flags from a
// flat (unrolled) pipeline starting at `firstExec`.  After emitPipelinedFlat
// the sequence looks like:
//   exec { b_0 } [s_setprio] sched_barrier (barrier) sched_barrier exec { b_1 }
//   ...
// bars[0] is always false (no barrier before the first cluster); bars[i] for
// i > 0 is the barrier between b_{i-1} and b_i.
static bool collectFlatClusters(scf::ExecuteRegionOp firstExec,
                                SmallVectorImpl<Block *> &blocks,
                                SmallVectorImpl<bool> &bars) {
  if (!isPipelineStage(firstExec))
    return false;
  blocks.push_back(&firstExec->getRegion(0).front());
  bars.push_back(false);

  for (Operation *op = firstExec->getNextNode(); op; op = op->getNextNode()) {
    if (auto exec = getPipelineStage(op)) {
      blocks.push_back(&exec->getRegion(0).front());
      bars.push_back(hasLocalBarrierBefore(op));
      continue;
    }
    // Walk past cluster barriers / priority / pre-existing barriers that
    // emitPipelinedFlat may have wrapped with sched_barriers.  Anything
    // else (e.g. cond_barrier postlude, unrelated ops) terminates the
    // flat sequence.
    if (isIntraPipelineGlue(op))
      continue;
    break;
  }
  return true;
}

// Dispatch to collectLoopClusters / collectFlatClusters based on the kind of
// the next pipeline.  The resulting bars follow the same convention as
// collectLoopClusters: bars[0] is either a wrap-around (loop) or false (flat);
// bars[i>0] is the barrier preceding cluster i.
static bool collectNextPipelineClusters(Operation *startOp,
                                        SmallVectorImpl<Block *> &blocks,
                                        SmallVectorImpl<bool> &bars) {
  if (auto forOp = dyn_cast<scf::ForOp>(startOp))
    return collectLoopClusters(forOp, blocks, bars);
  if (auto exec = dyn_cast<scf::ExecuteRegionOp>(startOp))
    return collectFlatClusters(exec, blocks, bars);
  return false;
}

// Check whether merging two pipelines is safe to do without inserting a
// barrier at the boundary.  Enumerates *only* cross-pipeline pairs
// (a_i, b_j) and verifies each intersected pair already has a LOCAL barrier
// on its path in the merged schedule.
//
// Why not reuse analyzePipelineDependencies on the merged sequence?
//   The merged linear analysis would also visit intra-A and intra-B pairs,
//   and may try to flip an internal slot (e.g. between a_0 and a_1) when
//   A's IR has only a non-LOCAL pre-existing barrier (such as
//   amdg.async_tdm_wait).  Such slots are A's own responsibility — A
//   already accepted that wait as sufficient for intra-warp ordering — and
//   re-flipping them is a false positive that prevents elimination on
//   otherwise safe kernels.  Restricting the sweep to cross-pipeline pairs
//   sidesteps the ambiguity entirely.
//
// Cross-warp concurrency vs intra-warp ordering:
//   With a one-stage phase offset the only truly concurrent cross-warp
//   pair at the boundary is (a_{K-1}, b_0).  All other (a_i, b_j) pairs
//   execute sequentially within a single warp.  Both kinds, however,
//   require a LOCAL barrier on AMD: the concurrent pair needs cross-warp
//   sync, and the sequential pair needs ds_wait to order async ds_read /
//   ds_write within a warp (pre-existing async_tdm_wait does *not*
//   guarantee ds completion ordering in general).  So the coverage check
//   uses LOCAL-only mergedBars uniformly across all pairs.
//
// Layout of mergedBars (linear, LOCAL-only):
//   i < K      A's internal LOCAL barriers (loopBars[i]).
//   i == K     boundary seed; set to loopBars[0] because A's wrap-around
//              physically sits at the bottom of A's loop body and, when
//              LOCAL, is the most recent LDS sync the merged schedule
//              inherits as it crosses into B.
//   i > K      B's internal LOCAL barriers (nextBars[i - K]).  nextBars[0]
//              is skipped (flat B has no slot before b_0; loop B's
//              wrap-around lives inside B's body, irrelevant here).
static bool isCrossPipelineSafe(ArrayRef<Block *> loopBlocks,
                                ArrayRef<bool> loopBars,
                                ArrayRef<Block *> nextBlocks,
                                ArrayRef<bool> nextBars,
                                Allocation *allocation) {
  int K = loopBlocks.size();
  int M = nextBlocks.size();
  assert(!loopBars.empty() &&
         "expected at least one cluster in the prior loop");

  // These pipelines are siblings. Any indexed source or index base common
  // to both is defined outside the first loop and keeps its binding.
  BufferIndexAnalysis bufferIndex(
      cast<FunctionOpInterface>(allocation->getOperation()));
  SmallVector<StageAccesses> mergedInfo;
  for (auto *b : loopBlocks)
    mergedInfo.push_back(getStageAccesses(b, *allocation, bufferIndex));
  for (auto *b : nextBlocks)
    mergedInfo.push_back(getStageAccesses(b, *allocation, bufferIndex));

  SmallVector<bool> mergedBars;
  mergedBars.reserve(K + M);
  for (bool b : loopBars)
    mergedBars.push_back(b);
  mergedBars.push_back(loopBars[0]); // boundary, seeded by A's wrap-around
  for (int i = 1; i < M; i++)
    mergedBars.push_back(nextBars[i]);

  // True if any slot in (src, stop] is LOCAL.  Linear topology, no wrap.
  auto isCovered = [&](int src, int stop) {
    for (int i = src + 1; i <= stop; i++)
      if (mergedBars[i])
        return true;
    return false;
  };

  // Sweep cross-pipeline pairs only.  Placement choice mirrors
  // analyzePipelineDependencies (dist == 1 → dst, dist > 1 → dst - 1).
  for (int i = 0; i < K; i++) {
    for (int j = 0; j < M; j++) {
      int src = i, dst = K + j;
      int dist = dst - src;
      int barrierLoc = (dist == 1) ? dst : dst - 1;
      if (isCovered(src, barrierLoc))
        continue;
      if (!hasConflict(mergedInfo[src], mergedInfo[dst], *allocation))
        continue;
      LDBG("cross-pipeline LDS dep (a_"
           << i << ", b_" << j << ") uncovered at slot " << barrierLoc);
      return false;
    }
  }
  return true;
}

// Eliminate redundant conditional barriers between consecutive warp-pipelined
// regions.  When two pipelines are back-to-back with no intervening
// operations, the post-loop reconverge (cond_barrier warpLow) and the
// pre-pipeline phase shift (cond_barrier warpHigh) cancel out — the phase
// from the first pipeline naturally carries over.
//
// The prelude's ttg.barrier local (see emitPipelinePrelude) exists to flush
// pending LDS state so ModuleMembarAnalysis won't insert barriers inside
// pipeline stages.  When the post-loop cond_barrier is immediately followed
// by this barrier and cross-pipeline dependency analysis confirms no LDS
// hazard at the boundary, the barrier is also redundant.
//
// When the two pipelines merge, the phase offset causes stages from different
// pipelines to execute concurrently (e.g., warp0 runs b0 while warp1 runs
// a_{K-1}).  The cross-pipeline analysis checks all pairs (a_i, b_j) for LDS
// conflicts, accounting for barriers already placed by each pipeline's own
// dependency analysis.
//
// The "next pipeline" can be either another scf.for or a flat (unrolled)
// pipeline represented as a sequence of scf.execute_region ops.
// TODO: This could be generalized to flat-to-loop / flat-to-flat boundaries,
// but those cases cannot reuse a prior loop's wrap-around barrier as the
// boundary seed and are not expected to matter for common codegen.
//
// Before:                              After:
//   scf.for { loop 1 }                  scf.for { loop 1 }
//   [s_setprio 0]                       [s_setprio 0]
//   cond_barrier(warpLow)   ← erase    <thread ID arith> (dead, cleaned later)
//   ttg.barrier local       ← erase    [s_setprio P]
//   <thread ID arith>                   scf.for / execute_region { pipeline 2 }
//   cond_barrier(warpHigh)  ← erase
//   [s_setprio P]
//   scf.for / execute_region { pipeline 2 }
//
static void eliminateRedundantCondBarriers(ModuleOp m,
                                           ModuleAllocation &moduleAllocation) {
  SmallVector<Operation *> toErase;

  m.walk([&](triton::FuncOp funcOp) {
    Allocation *allocation = moduleAllocation.getFuncData(funcOp);
    if (!allocation)
      return;

    for (Block &block : funcOp.getBody()) {
      SmallVector<triton::amdgpu::CondBarrierOp> condBarriers;
      for (auto &op : block)
        if (auto cb = dyn_cast<triton::amdgpu::CondBarrierOp>(&op))
          condBarriers.push_back(cb);

      for (size_t i = 0; i + 1 < condBarriers.size(); i++) {
        auto postLoopCB = condBarriers[i];
        auto preLoopCB = condBarriers[i + 1];

        // The post-loop cond_barrier must be preceded by a scf.for
        // (possibly with an intervening s_setprio reset).
        Operation *prev = postLoopCB->getPrevNode();
        if (prev && isa<ROCDL::SetPrioOp>(prev))
          prev = prev->getPrevNode();
        if (!isa_and_nonnull<scf::ForOp>(prev)) {
          LDBG("post-loop cond_barrier not preceded by scf.for; skipping");
          continue;
        }
        auto prevFor = cast<scf::ForOp>(prev);

        // The pre-loop cond_barrier must be followed by a warp-pipelined
        // scf.for or a flat pipeline execute_region (possibly with an
        // intervening s_setprio).
        Operation *next = preLoopCB->getNextNode();
        if (next && isa<ROCDL::SetPrioOp>(next))
          next = next->getNextNode();
        bool nextIsPipeline =
            isa_and_nonnull<scf::ForOp>(next) || getPipelineStage(next);
        if (!nextIsPipeline) {
          LDBG("pre-loop cond_barrier not followed by a warp-pipeline; "
               "skipping");
          continue;
        }

        // The post-loop cond_barrier must be immediately followed by the
        // prelude's ttg.barrier local — this proves no operations were
        // inserted between the two pipelines.
        auto preBarrier =
            dyn_cast_or_null<triton::gpu::BarrierOp>(postLoopCB->getNextNode());
        if (!preBarrier || !preBarrier.hasLocal()) {
          LDBG("post-loop cond_barrier not immediately followed by prelude "
               "ttg.barrier local; skipping");
          continue;
        }

        // Cross-pipeline LDS dependency analysis.  When the phase carries
        // over, stages from different pipelines execute concurrently at the
        // boundary.  We must verify that no uncovered LDS conflict exists.
        SmallVector<Block *> loopBlocks, nextBlocks;
        SmallVector<bool> loopBars, nextBars;
        if (!collectLoopClusters(prevFor, loopBlocks, loopBars)) {
          LDBG("could not collect prior loop's clusters; skipping");
          continue;
        }
        if (!collectNextPipelineClusters(next, nextBlocks, nextBars)) {
          LDBG("could not collect next pipeline's clusters; skipping");
          continue;
        }
        if (!isCrossPipelineSafe(loopBlocks, loopBars, nextBlocks, nextBars,
                                 allocation)) {
          LDBG("cross-pipeline LDS dependency at boundary — keeping barriers");
          continue;
        }

        LDBG("eliminating redundant barriers between back-to-back pipelines");
        toErase.push_back(postLoopCB);
        toErase.push_back(preBarrier);
        toErase.push_back(preLoopCB);
        i++;
      }
    }
  });

  for (auto *op : llvm::reverse(toErase))
    op->erase();
}

struct ConvertWarpPipeline
    : public mlir::triton::impl::ConvertWarpPipelineBase<ConvertWarpPipeline> {

public:
  ConvertWarpPipeline(StringRef gfxArch)
      : ConvertWarpPipelineBase<ConvertWarpPipeline>() {
    this->gfxArch = gfxArch.str();
  }

  void runOnOperation() override {
    ModuleOp m = getOperation();

    mlir::triton::AMD::TargetInfo targetInfo(gfxArch.getValue());
    size_t partitionSize = targetInfo.getSharedMemoryPartitionSize();
    auto allocationFn = [&targetInfo](Operation *op) -> unsigned {
      return mlir::triton::AMD::AMDAllocationAnalysisScratchSizeFn(op,
                                                                   targetInfo);
    };
    ModuleAllocation moduleAllocation(m, allocationFn, partitionSize);

    auto isaFamily = targetInfo.getISAFamily();
    if (isaFamily == triton::amdgpu::ISAFamily::Unknown) {
      m.emitError("unsupported target: '") << gfxArch.getValue() << "'";
      return signalPassFailure();
    }
    // Thread count of one warp-pipeline group.
    // A block runs on 4 SIMDs with 2 warps per SIMD. Warp-pipelining splits
    // these warps into two groups (one warp per SIMD) that execute different
    // stages at different times.
    int threadsPerPipelineGroup = targetInfo.getWarpSize() * 4;

    // Up-front structural validation: catch malformed pipelined_for bodies
    // before any rewrite mutates the IR.  Errors are emitted at the
    // offending op; we bail out hard rather than producing half-converted
    // IR.
    bool malformed = false;
    m.walk([&](scf::ForOp forOp) {
      if (!forOp->getAttr("triton.warp_pipeline.pipelined_for"))
        return;
      if (failed(validatePipelinedForBody(forOp)))
        malformed = true;
    });
    if (malformed)
      return signalPassFailure();

    RewritePatternSet patternFor(&getContext());
    RewritePatternSet patternInline(&getContext());
    patternFor.add<ConvertPipelinedForPattern>(
        &getContext(), moduleAllocation, threadsPerPipelineGroup, isaFamily);
    // The mfma-valu co-execution model is validated on gfx950 only.
    patternInline.add<InlineWarpPipelineExecuteRegionPattern>(
        &getContext(), moduleAllocation, gfxArch.getValue(),
        /*supportsMFMAVALU=*/isaFamily == triton::amdgpu::ISAFamily::CDNA4);

    if (failed(applyPatternsGreedily(m, std::move(patternFor))))
      return signalPassFailure();

    // Flat (unrolled) pipeline regions are still wrapped in execute_regions
    // with no_inline=true from WarpPipeliner.  Process them before inlining.
    processUnrolledPipelineRegions(m, moduleAllocation,
                                   threadsPerPipelineGroup);

    // Must run after patternFor and flat processing (all regions converted,
    // barriers inserted) but before patternInline (inlining execute_regions
    // would flatten the IR and obscure the cond_barrier adjacency we rely on).
    eliminateRedundantCondBarriers(m, moduleAllocation);

    if (failed(applyPatternsGreedily(m, std::move(patternInline))))
      return signalPassFailure();
  }
};

} // namespace

namespace mlir::triton::AMD {
std::unique_ptr<OperationPass<ModuleOp>>
createConvertWarpPipelinePass(StringRef gfxArch) {
  return std::make_unique<ConvertWarpPipeline>(gfxArch);
}

bool hasWarpPipeline(ModuleOp module) {
  // Every warp pipeline that this pass converts, inside a loop or not,
  // consists of stage regions that the warp pipeliner created.
  return module
      .walk([](scf::ExecuteRegionOp exec) {
        return isPipelineStage(exec) ? WalkResult::interrupt()
                                     : WalkResult::advance();
      })
      .wasInterrupted();
}
} // namespace mlir::triton::AMD

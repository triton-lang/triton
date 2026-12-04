#include "triton/Analysis/BufferIndexAnalysis.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "mlir/Analysis/CFGLoopInfo.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir {

struct Subslice {
  Value source;
  // Bounds borrowed from the immutable offset attribute and result type.
  ArrayRef<int32_t> offsets;
  ArrayRef<int64_t> shape;
};

static int64_t normalizeModuloOffset(int64_t offset, int64_t modulus) {
  return ((offset % modulus) + modulus) % modulus;
}

/// A buffer index decomposed as `baseValue + constantOffset`, optionally
/// under a known modulus (recorded when the index is wrapped by remsi or
/// the pipeliner's select/cmpi idiom).
struct BufferIndexExpr {
  Value baseValue;
  int64_t constantOffset = 0;
  std::optional<int64_t> modulus;
  Value indexedSource;
  // In the block owning baseValue, the slot is congruent to
  // loopPhase + iteration * loopStep modulo N when loopPhase is known.
  std::optional<int64_t> loopPhase;
  int64_t loopStep = 0;

  bool operator==(const BufferIndexExpr &) const = default;

  // Compare indices into the same descriptor, including arguments
  // without allocator IDs.
  bool isProvablyDifferentFrom(const BufferIndexExpr &other) const {
    if (indexedSource != other.indexedSource || modulus != other.modulus)
      return false;
    if (baseValue == other.baseValue)
      return constantOffset != other.constantOffset;
    return loopPhase && other.loopPhase && loopPhase != other.loopPhase &&
           loopStep == other.loopStep &&
           cast<BlockArgument>(baseValue).getOwner() ==
               cast<BlockArgument>(other.baseValue).getOwner();
  }
};

namespace {

bool allIncomingValues(BlockArgument blockArg,
                       llvm::function_ref<bool(Block *, Value)> check) {
  Block *header = blockArg.getOwner();
  unsigned argIdx = blockArg.getArgNumber();
  if (header->pred_begin() == header->pred_end())
    return false;

  for (auto predIt = header->pred_begin(), e = header->pred_end(); predIt != e;
       ++predIt) {
    Block *pred = *predIt;
    auto branch = dyn_cast<BranchOpInterface>(pred->getTerminator());
    if (!branch)
      return false;

    auto operands = branch.getSuccessorOperands(predIt.getSuccessorIndex());
    Value incoming = operands[argIdx];
    if (!incoming || !check(pred, incoming))
      return false;
  }

  return true;
}

// Try the RHS first, then the LHS since addi is commutative.
std::optional<std::pair<Value, int64_t>> matchConstantAdd(Value value) {
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    if (auto c = getConstantIntValue(add.getRhs()))
      return std::pair(add.getLhs(), *c);
    if (auto c = getConstantIntValue(add.getLhs()))
      return std::pair(add.getRhs(), *c);
  }
  return std::nullopt;
}

/// Match the one-step modular wrap the pipeliner emits on its iter_arg.
///   select(cmpi sge (addi(base, 1), N), zero, addi(base, 1))
///   select(cmpi slt (addi(base, 1), N), addi(base, 1), zero)
///
/// Both forms compute (base + 1) % N for -1 <= base < N and constant N > 0.
/// The wrap arm always returns zero. For example, if base = N = 4, the
/// select returns zero but the remainder is one.
std::optional<BufferIndexExpr> matchModuloPattern(arith::SelectOp select) {
  auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return std::nullopt;
  Value wrap = select.getTrueValue(), next = select.getFalseValue();
  if (cmp.getPredicate() == arith::CmpIPredicate::slt)
    std::swap(wrap, next);
  else if (cmp.getPredicate() != arith::CmpIPredicate::sge)
    return std::nullopt;
  if (!matchPattern(wrap, m_Zero()) || cmp.getLhs() != next)
    return std::nullopt;

  auto add = matchConstantAdd(next);
  auto mod = getConstantIntValue(cmp.getRhs());
  if (!add || add->second != 1 || !mod || *mod <= 0)
    return std::nullopt;
  Value base = add->first;
  // Prove the bound inductively for loop-carried counters. Each incoming
  // value must be an in-range seed or the result of this select. Given
  // -1 <= base < N, the increment lies in [0, N] and only N wraps to zero.
  // The result is therefore in range for the next iteration. A larger
  // increment could skip past N and lose the remainder on the wrap arm.
  auto inRange = [&](int64_t seed) { return -1 <= seed && seed < *mod; };
  if (auto seed = getConstantIntValue(base); seed && inRange(*seed))
    return BufferIndexExpr{nullptr, *seed + 1, *mod};
  auto arg = dyn_cast<BlockArgument>(base);
  if (!arg || !allIncomingValues(arg, [&](Block *, Value incoming) {
        auto seed = getConstantIntValue(incoming);
        return incoming == select.getResult() || (seed && inRange(*seed));
      }))
    return std::nullopt;
  return BufferIndexExpr{base, 1, *mod};
}

// Assume signed i32 additions in slot indices and cursor updates fit in range.
// Overflow can change the residue modulo N when N doesn't divide 2^32.
BufferIndexExpr analyzeBufferIndex(Value indexValue) {
  if (auto c = getConstantIntValue(indexValue))
    return BufferIndexExpr{nullptr, *c};

  if (auto add = matchConstantAdd(indexValue)) {
    auto base = analyzeBufferIndex(add->first);
    // (x % N) + C can differ from (x + C) % N. Keep the full addi as
    // the expression root when its operand already has a modulus.
    if (!base.modulus)
      return {base.baseValue, base.constantOffset + add->second};
    return BufferIndexExpr{indexValue, 0};
  }

  if (auto selectOp = indexValue.getDefiningOp<arith::SelectOp>())
    if (auto result = matchModuloPattern(selectOp))
      return *result;

  // For power-of-two N the low bits give the residue for either signedness.
  Operation *rem = indexValue.getDefiningOp();
  if (isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(rem)) {
    if (auto mod = getConstantIntValue(rem->getOperand(1));
        mod && *mod > 0 &&
        (isa<arith::RemSIOp>(rem) || llvm::isPowerOf2_64(*mod))) {
      auto result = analyzeBufferIndex(rem->getOperand(0));
      // Nested modulus: keep the full remainder as the expression root.
      if (result.modulus)
        return BufferIndexExpr{indexValue, 0};
      result.modulus = *mod;
      return result;
    }
  }

  return BufferIndexExpr{indexValue, 0};
}

// Each entry must establish the same seed and each backedge add the same step.
void analyzeLoopPhase(BufferIndexExpr &expr, DominanceInfo &dominance) {
  auto arg = dyn_cast_or_null<BlockArgument>(expr.baseValue);
  if (!arg || !expr.modulus)
    return;
  std::optional<int64_t> seed, step;
  auto check = [&](Block *pred, Value incoming) {
    auto input = analyzeBufferIndex(incoming);
    bool backedge = dominance.dominates(arg.getOwner(), pred);
    if (input.baseValue != (backedge ? expr.baseValue : Value{}) ||
        (input.modulus && input.modulus != expr.modulus))
      return false;
    int64_t residue =
        normalizeModuloOffset(input.constantOffset, *expr.modulus);
    auto &expected = backedge ? step : seed;
    if (expected && *expected != residue)
      return false;
    expected = residue;
    return true;
  };
  if (allIncomingValues(arg, check) && seed) {
    expr.loopPhase =
        normalizeModuloOffset(*seed + expr.constantOffset, *expr.modulus);
    expr.loopStep = step.value_or(0);
  }
}

triton::gpu::MemDescIndexOp extractBufferIndex(Value value) {
  // MemDescIndexOp selects a whole slot of a multi-buffered allocation; its
  // index operand identifies the slot. MemDescViewTrait producers (trans,
  // reshape, reinterpret, subslice) are slot-preserving, so we can walk
  // through them to find the underlying MemDescIndexOp.
  // Stop at block arguments, which may carry a different slot on each edge.
  while (auto *def = value.getDefiningOp()) {
    if (auto index = dyn_cast<triton::gpu::MemDescIndexOp>(def))
      return index;
    if (def->hasTrait<OpTrait::MemDescViewTrait>()) {
      value = def->getOperand(0);
      continue;
    }
    // AMD's ConvertWarpPipeline checks for conflicts before SCF-to-CF.
    // Follow the yield of a single-block scf.execute_region to recover
    // the slot of a descriptor passed from one stage to another.
    auto stage = dyn_cast<scf::ExecuteRegionOp>(def);
    if (!stage || !stage.getRegion().hasOneBlock())
      break;
    auto yield =
        dyn_cast<scf::YieldOp>(stage.getRegion().front().getTerminator());
    if (!yield)
      break;
    value = yield.getOperand(cast<OpResult>(value).getResultNumber());
  }
  return {};
}

} // namespace

BufferIndexAnalysis::BufferIndexAnalysis(FunctionOpInterface funcOp)
    : dominanceInfo(funcOp), hasReducibleCFG(true) {
  Region &body = funcOp.getFunctionBody();
  if (const auto *info = getLoopInfo(&body)) {
    // A CFG is reducible iff every retreating edge in a depth-first traversal
    // is a backedge, i.e. its target dominates its source. Only blocks
    // reachable from the function entry matter to membar's forward dataflow
    // analysis.
    llvm::ReversePostOrderTraversal<Block *> blocks(&body.front());
    hasReducibleCFG = !llvm::containsIrreducibleCFG<Block *>(blocks, *info);
  }
}

BufferIndexAnalysis::~BufferIndexAnalysis() = default;

RelativeAddress BufferIndexAnalysis::getRelativeAddress(Value value) {
  auto *index = getIndexExpr(value);
  auto view = value.getDefiningOp<triton::gpu::MemDescSubsliceOp>();
  if (!view)
    return {index};
  auto &coords = subslices[value];
  if (!coords)
    coords = std::make_unique<Subslice>(
        Subslice{view.getSrc(), view.getOffsets(), view.getType().getShape()});
  return {index, coords.get()};
}

bool RelativeAddress::disjoint(RelativeAddress other) const {
  if (index && other.index && index->isProvablyDifferentFrom(*other.index))
    return true;

  auto *a = subslice;
  auto *b = other.subslice;
  // The common source supplies coordinates even if a preceding subslice
  // has not folded or the descriptor is carried through a branch or loop.
  if (!a || !b || a->source != b->source)
    return false;
  // Disjoint half-open [offset, offset + size) intervals in any one
  // dimension prove that the subslices cannot intersect.
  for (auto [startA, sizeA, startB, sizeB] :
       llvm::zip_equal(a->offsets, a->shape, b->offsets, b->shape))
    if (startA + sizeA <= startB || startB + sizeB <= startA)
      return true;
  return false;
}

const CFGLoopInfo *BufferIndexAnalysis::getLoopInfo(Region *region) const {
  if (region->hasOneBlock())
    return nullptr;
  auto &info = loops[region];
  if (!info)
    info = std::make_unique<CFGLoopInfo>(dominanceInfo.getDomTree(region));
  return info.get();
}

const BufferIndexExpr *BufferIndexAnalysis::getIndexExpr(Value value) {
  // In irreducible CFGs, a cycle can rebind an index without a dominance
  // backedge that invalidates the proof.
  if (!hasReducibleCFG)
    return nullptr;
  auto index = extractBufferIndex(value);
  if (!index)
    return nullptr;
  auto expr = analyzeBufferIndex(index.getIndex());
  analyzeLoopPhase(expr, dominanceInfo);
  expr.indexedSource = index.getSrc();
  // Euclidean normalization: make 0 <= constantOffset < m so negative constants
  // compare correctly against positive ones. Equivalent expressions (e.g.
  // offset 0 and offset m) share a single interned entry.
  if (expr.modulus)
    expr.constantOffset =
        normalizeModuloOffset(expr.constantOffset, *expr.modulus);
  for (const auto &existing : expressions)
    if (*existing == expr)
      return existing.get();
  expressions.push_back(std::make_unique<BufferIndexExpr>(expr));
  return expressions.back().get();
}

bool BufferIndexAnalysis::isBackedgeSuccessor(Operation *terminator,
                                              Block *successor) const {
  if (isa<BranchOpInterface>(terminator))
    return !hasReducibleCFG ||
           !isa<FunctionOpInterface>(terminator->getParentOp()) ||
           dominanceInfo.dominates(successor, terminator->getBlock());
  // Region-to-region edges can start another dynamic iteration (scf.for and
  // scf.while). Conservatively invalidate on all such edges; exits to the
  // parent operation's continuation do not revisit the region's definitions.
  return isa<RegionBranchTerminatorOpInterface>(terminator) &&
         successor->getParentOp() == terminator->getParentOp();
}

bool BufferIndexAnalysis::entersLoop(Operation *terminator) const {
  if (!isa<BranchOpInterface>(terminator) ||
      !isa<FunctionOpInterface>(terminator->getParentOp()))
    return false;
  const auto *info = getLoopInfo(terminator->getParentRegion());
  return info &&
         llvm::any_of(terminator->getSuccessors(), [&](Block *successor) {
           return info->isLoopHeader(successor) &&
                  !isBackedgeSuccessor(terminator, successor);
         });
}

} // namespace mlir

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

namespace mlir {
namespace triton {
namespace gpu {

#define GEN_PASS_DEF_TRITONGPUOPTIMIZEACCUMULATORINIT
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

namespace {
static bool isConstBool(Value v, bool expected) {
  if (auto cst = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<BoolAttr>(cst.getValueAttr()))
      return attr.getValue() == expected;
  }
  return false;
}

class TMEMAllocWithUnusedInit
    : public OpRewritePattern<triton::nvidia_gpu::TMEMAllocOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::nvidia_gpu::TMEMAllocOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getSrc() == nullptr)
      return failure();
    SmallVector<Operation *> users(op.getResult().getUsers().begin(),
                                   op.getResult().getUsers().end());
    if (users.size() > 2)
      return failure();
    triton::nvidia_gpu::MMAv5OpInterface mmaOp = nullptr;
    triton::nvidia_gpu::TMEMLoadOp tmemLoad = nullptr;
    for (auto user : users) {
      if (auto load = dyn_cast<triton::nvidia_gpu::TMEMLoadOp>(user)) {
        tmemLoad = load;
      } else if (auto mma =
                     dyn_cast<triton::nvidia_gpu::MMAv5OpInterface>(user)) {
        mmaOp = mma;
      }
    }
    if (!mmaOp || mmaOp.getAccumulator() != op.getResult())
      return failure();
    if (tmemLoad && !mmaOp->isBeforeInBlock(tmemLoad))
      return failure();
    Value useAccFlag = mmaOp.useAccumulator();
    if (!useAccFlag)
      return failure();
    auto flagConstOp = useAccFlag.getDefiningOp<arith::ConstantOp>();
    if (!flagConstOp)
      return failure();
    if (cast<IntegerAttr>(flagConstOp.getValue()).getInt() != 0)
      return failure();
    if (!isConstBool(mmaOp.getPredicate(), true))
      return failure();
    op.getSrcMutable().clear();
    return success();
  }
};

bool dotSupportsAccInitFlag(Operation *op) {
  assert(isa<DotOpInterface>(op) &&
         "Expected an op which implements a DotOpInterface");

  if (auto wgDotOp = dyn_cast<triton::nvidia_gpu::WarpGroupDotOp>(op)) {
    // Partial accumulation would require a select op to handle the
    // initialization that would degrade the performance.
    return !wgDotOp.needsPartialAccumulator();
  }
  if (isa<triton::nvidia_gpu::MMAv5OpInterface>(op)) {
    return true;
  }
  return false;
}

// Return true if the allocation's initial contents reach the MMA unchanged.
// Any intervening write invalidates useD=false.
bool accumulatorInitReachesMMA(triton::nvidia_gpu::MMAv5OpInterface mma) {
  auto alloc =
      mma.getAccumulator().getDefiningOp<triton::nvidia_gpu::TMEMAllocOp>();
  if (!alloc)
    return false;
  Value token = mma.getAccDep();
  Value allocToken = alloc.getToken();
  if (!token || !allocToken)
    return false;

  while (token != allocToken) {
    // TMEM loads advance the token without modifying the accumulator.
    auto load = token.getDefiningOp<triton::nvidia_gpu::TMEMLoadOp>();
    if (!load || token != load.getToken() ||
        load.getSrc() != alloc.getResult() || !load.getDep())
      return false;
    token = load.getDep();
  }
  return true;
}

std::pair<Value, Operation *> getAccumulatorUseAndDef(Operation *op) {
  assert(isa<DotOpInterface>(op) &&
         "Expected an op which implements a DotOpInterface");

  if (auto wgDotOp = dyn_cast<triton::nvidia_gpu::WarpGroupDotOp>(op)) {
    return std::make_pair(wgDotOp.getC(), wgDotOp);
  }
  if (auto tc05MmaOp = dyn_cast<triton::nvidia_gpu::MMAv5OpInterface>(op)) {
    auto accVal = tc05MmaOp.getAccumulator();
    auto tmemAlloc = accVal.getDefiningOp<triton::nvidia_gpu::TMEMAllocOp>();
    if (!tmemAlloc ||
        tmemAlloc->getParentRegion() != tc05MmaOp->getParentRegion())
      return std::make_pair(nullptr, nullptr);
    triton::nvidia_gpu::TMEMLoadOp tmemLoad = nullptr;
    for (auto user : tmemAlloc.getResult().getUsers()) {
      if (auto load = dyn_cast<triton::nvidia_gpu::TMEMLoadOp>(user)) {
        tmemLoad = load;
        break;
      }
    }
    if (!tmemLoad ||
        tmemLoad->getParentRegion() != tc05MmaOp->getParentRegion())
      return std::make_pair(nullptr, nullptr);
    return std::make_pair(tmemAlloc.getSrc(), tmemLoad);
  }
  assert(false && "Unexpected op which implements a DotOpInterface");
  return std::make_pair(nullptr, nullptr);
}

void setUseAccFlag(Operation *op, Value useAcc) {
  assert(isa<DotOpInterface>(op) &&
         "Expected an op which implements a DotOpInterface");

  if (auto wgDotOp = dyn_cast<triton::nvidia_gpu::WarpGroupDotOp>(op)) {
    wgDotOp.getUseCMutable().assign(useAcc);
  } else if (auto tc05MmaOp =
                 dyn_cast<triton::nvidia_gpu::MMAv5OpInterface>(op)) {
    tc05MmaOp.setUseAccumulator(useAcc);
  } else {
    assert(false && "Unexpected op which implements a DotOpInterface");
  }
}

Value getUseAccFlag(Operation *op) {
  assert(isa<DotOpInterface>(op) && "Expected a dot-like operation");
  if (auto wgDotOp = dyn_cast<triton::nvidia_gpu::WarpGroupDotOp>(op)) {
    return wgDotOp.getUseC();
  } else if (auto tc05MmaOp =
                 dyn_cast<triton::nvidia_gpu::MMAv5OpInterface>(op)) {
    return tc05MmaOp.useAccumulator();
  } else {
    assert(false && "Unexpected dot-like operation");
  }
  return nullptr;
}

bool isConstantZeroTensor(Value v) {
  return (matchPattern(v, m_Zero()) || matchPattern(v, m_AnyZeroFloat()));
}

std::optional<std::pair<Operation *, int>>
findZeroInitOp(Value accUse, scf::ForOp forOp, bool &loopArgIsZero) {
  Value v = accUse;
  // Only the MMA sees its use-accumulator flag. To fold a loop-carried reset
  // into that flag, we require this use pattern:
  //
  //   ret = for (arg = init) {          // ret is unused after the loop
  //     acc = mma(a, b, arg)            // arg only feeds the MMA accumulator
  //     v = select(reset, zero, acc)
  //     yield v                         // the yield is the only use of v
  //   }
  //
  // A reset before the MMA has this shape:
  //
  //   ret = for (arg = init) {
  //     v = select(reset, zero, arg)
  //     acc = mma(a, b, v)              // the MMA is the only use of v
  //     yield acc
  //   }
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    assert(arg.getOwner() == forOp.getBody());
    unsigned index = arg.getArgNumber() - 1;
    if (isConstantZeroTensor(forOp.getInitArgs()[index])) {
      loopArgIsZero = true;
    }
    if (!arg.hasOneUse() || !forOp.getResult(index).use_empty())
      return std::nullopt;
    v = forOp.getBody()->getTerminator()->getOperand(index);
  }

  if (!v.hasOneUse())
    return std::nullopt;

  auto defOp = v.getDefiningOp();
  if (!defOp || defOp->getBlock() != forOp.getBody()) {
    return std::nullopt;
  }
  if (auto selOp = dyn_cast<arith::SelectOp>(defOp)) {
    if (!selOp.getCondition().getType().isInteger(1))
      return std::nullopt;
    if (isConstantZeroTensor(selOp.getTrueValue()) ||
        isConstantZeroTensor(selOp.getFalseValue())) {
      return std::make_pair(selOp, 0);
    }
  }
  if (auto ifOp = dyn_cast<scf::IfOp>(defOp)) {
    unsigned resultIndex = cast<OpResult>(v).getResultNumber();
    Value thenVal = ifOp.thenYield()->getOperand(resultIndex);
    Value elseVal = ifOp.elseYield()->getOperand(resultIndex);
    if (isConstantZeroTensor(thenVal) || isConstantZeroTensor(elseVal)) {
      // Make sure that the other value is not defined in the if itself, but
      // passed from outside
      if (thenVal.getParentBlock()->getParentOp() == ifOp ||
          elseVal.getParentBlock()->getParentOp() == ifOp) {
        return std::nullopt;
      }
      return std::make_pair(ifOp, resultIndex);
    }
  }
  return std::nullopt;
}

} // namespace

class OptimizeAccumulatorInitPass
    : public impl::TritonGPUOptimizeAccumulatorInitBase<
          OptimizeAccumulatorInitPass> {
public:
  void runOnOperation() override {
    ModuleOp m = getOperation();
    SmallVector<Operation *> mmaOps;
    m.walk([&](Operation *op) {
      if (isa<DotOpInterface>(op) && dotSupportsAccInitFlag(op))
        mmaOps.push_back(op);
    });

    // for each mma op, find where the accumulator is initialized with zero
    // It can be:
    // 1. A constant zero
    // 2. Initialized with zero as the loop argument
    // 3. Initialized with zero in the if op or with a select op in current
    //   or any of the previous loop iterations
    for (Operation *mmaOp : mmaOps) {
      Location loc = mmaOp->getLoc();

      scf::ForOp forOp = dyn_cast<scf::ForOp>(mmaOp->getParentOp());
      if (!forOp) {
        continue;
      }

      IRRewriter rewriter(forOp);
      rewriter.setInsertionPoint(forOp);

      Value vTrue =
          arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(true));
      Value vFalse =
          arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(false));

      // Find the accumulator
      auto [accUse, accDef] = getAccumulatorUseAndDef(mmaOp);
      if (!accUse || !accDef) {
        continue;
      }
      if (auto tc05MmaOp =
              dyn_cast<triton::nvidia_gpu::MMAv5OpInterface>(mmaOp);
          tc05MmaOp && (!accumulatorInitReachesMMA(tc05MmaOp) ||
                        !isConstBool(tc05MmaOp.getPredicate(), true))) {
        continue;
      }
      if (isConstantZeroTensor(accUse)) {
        setUseAccFlag(mmaOp, vFalse);
        continue;
      }

      bool loopArgIsZero = false;
      std::optional<std::pair<Operation *, int>> zeroInitOp =
          findZeroInitOp(accUse, forOp, loopArgIsZero);

      if (!zeroInitOp && !loopArgIsZero) {
        continue;
      }

      if (auto useAccValue = getUseAccFlag(mmaOp)) {
        auto useAcc = getBoolFromConstant(useAccValue);
        if (!useAcc || *useAcc == false) {
          // Do not run this optimization if there is already a non-constant
          // flag (this pass has already run), or if this MMA does not use the
          // accumulator (e.g. the peeled MMA in the prologue, the first dot
          // in attention)
          continue;
        }
      }

      Value loopArgFlagValue = loopArgIsZero ? vFalse : vTrue;
      forOp = addIterArgsToLoop(rewriter, forOp, {loopArgFlagValue});
      loopArgFlagValue =
          forOp.getRegionIterArg(forOp.getNumRegionIterArgs() - 1);

      if (zeroInitOp) {
        Value condition = nullptr;
        Value oldValue = nullptr;
        Value zeroValue = nullptr;
        bool thenInitsToZero = false;
        if (auto selOp = dyn_cast<arith::SelectOp>(zeroInitOp->first)) {
          condition = selOp.getCondition();
          oldValue = isConstantZeroTensor(selOp.getTrueValue())
                         ? selOp.getFalseValue()
                         : selOp.getTrueValue();
          zeroValue = isConstantZeroTensor(selOp.getTrueValue())
                          ? selOp.getTrueValue()
                          : selOp.getFalseValue();
          thenInitsToZero = isConstantZeroTensor(selOp.getTrueValue());
        } else {
          assert(isa<scf::IfOp>(*zeroInitOp->first) && "Expected an if op");
          auto ifOp = cast<scf::IfOp>(zeroInitOp->first);
          unsigned resultIndex = zeroInitOp->second;
          condition = ifOp.getCondition();
          Value thenVal = ifOp.thenYield()->getOperand(resultIndex);
          Value elseVal = ifOp.elseYield()->getOperand(resultIndex);
          oldValue = isConstantZeroTensor(thenVal) ? elseVal : thenVal;
          zeroValue = isConstantZeroTensor(thenVal) ? thenVal : elseVal;
          thenInitsToZero = isConstantZeroTensor(thenVal);
        }

        // Create a select op that updates the flag
        rewriter.setInsertionPoint(zeroInitOp->first);
        bool zeroingBeforeMMA = zeroInitOp->first->isBeforeInBlock(mmaOp);
        Value prevFlagValue = zeroingBeforeMMA ? loopArgFlagValue : vTrue;
        auto selectFlagOp = arith::SelectOp::create(
            rewriter, loc, condition, thenInitsToZero ? vFalse : prevFlagValue,
            thenInitsToZero ? prevFlagValue : vFalse);
        setUseAccFlag(mmaOp,
                      zeroingBeforeMMA ? selectFlagOp : loopArgFlagValue);
        auto forYield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        forYield->insertOperands(forYield->getNumOperands(),
                                 {zeroingBeforeMMA ? vTrue : selectFlagOp});

        // Stop clearing out the accumulator with zero
        if (auto selOp = dyn_cast<arith::SelectOp>(zeroInitOp->first)) {
          rewriter.setInsertionPoint(selOp);
          rewriter.replaceOp(selOp, oldValue);
        } else {
          auto ifOp = cast<scf::IfOp>(zeroInitOp->first);
          int resultIndex = zeroInitOp->second;
          auto zeroingYield =
              thenInitsToZero ? ifOp.thenYield() : ifOp.elseYield();
          zeroingYield.setOperand(resultIndex, oldValue);
        }
      } else if (loopArgIsZero) {
        setUseAccFlag(mmaOp, loopArgFlagValue);
        auto forYield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        forYield->insertOperands(forYield->getNumOperands(), vTrue);
      }
    }

    // Cleanup unused init values in tmem allocs
    mlir::RewritePatternSet patterns(m.getContext());
    patterns.add<TMEMAllocWithUnusedInit>(m.getContext());
    if (applyPatternsGreedily(m, std::move(patterns)).failed())
      signalPassFailure();
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir

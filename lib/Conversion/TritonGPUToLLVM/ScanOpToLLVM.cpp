#include "ReduceScanCommon.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Tools/GenericSwizzling.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/SmallSet.h"

using namespace mlir;
using namespace mlir::triton;

namespace {
constexpr unsigned kMaxZeroOrOneDepth = 6;

bool matchConstantIntAttr(arith::ConstantOp constOp,
                          function_ref<bool(const APInt &)> pred) {
  Attribute attr = constOp.getValueAttr();
  if (auto intAttr = dyn_cast<IntegerAttr>(attr))
    return pred(intAttr.getValue());
  if (auto denseAttr = dyn_cast<DenseIntElementsAttr>(attr)) {
    if (denseAttr.isSplat())
      return pred(denseAttr.getSplatValue<APInt>());
    return llvm::all_of(denseAttr.getValues<APInt>(), pred);
  }
  return false;
}

bool matchConstantInt(Value v, function_ref<bool(const APInt &)> pred,
                      unsigned depth = 0) {
  if (depth > kMaxZeroOrOneDepth)
    return false;
  Operation *defOp = v.getDefiningOp();
  if (!defOp)
    return false;
  if (auto constOp = dyn_cast<arith::ConstantOp>(defOp))
    return matchConstantIntAttr(constOp, pred);
  if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(defOp))
    return matchConstantInt(cvt.getSrc(), pred, depth + 1);
  if (auto splat = dyn_cast<triton::SplatOp>(defOp))
    return matchConstantInt(splat.getSrc(), pred, depth + 1);
  if (auto broadcast = dyn_cast<triton::BroadcastOp>(defOp))
    return matchConstantInt(broadcast.getSrc(), pred, depth + 1);
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(defOp))
    return matchConstantInt(expand.getSrc(), pred, depth + 1);
  if (auto reshape = dyn_cast<triton::ReshapeOp>(defOp))
    return matchConstantInt(reshape.getSrc(), pred, depth + 1);
  if (auto trans = dyn_cast<triton::TransOp>(defOp))
    return matchConstantInt(trans.getSrc(), pred, depth + 1);
  return false;
}

bool isZeroOrOneValue(Value v, unsigned depth = 0) {
  auto intTy = dyn_cast<IntegerType>(getElementTypeOrSelf(v.getType()));
  if (!intTy)
    return false;
  if (intTy.getWidth() == 1)
    return true;
  if (depth > kMaxZeroOrOneDepth)
    return false;
  Operation *defOp = v.getDefiningOp();
  if (!defOp)
    return false;
  if (auto constOp = dyn_cast<arith::ConstantOp>(defOp))
    return matchConstantIntAttr(constOp,
                                [](const APInt &val) { return val.ule(1); });
  if (auto extUI = dyn_cast<arith::ExtUIOp>(defOp))
    return isZeroOrOneValue(extUI.getIn(), depth + 1);
  if (auto extSI = dyn_cast<arith::ExtSIOp>(defOp)) {
    auto srcIntTy =
        dyn_cast<IntegerType>(getElementTypeOrSelf(extSI.getIn().getType()));
    return srcIntTy && srcIntTy.getWidth() > 1 &&
           isZeroOrOneValue(extSI.getIn(), depth + 1);
  }
  if (auto truncI = dyn_cast<arith::TruncIOp>(defOp))
    return isZeroOrOneValue(truncI.getIn(), depth + 1);
  if (auto andI = dyn_cast<arith::AndIOp>(defOp))
    return isZeroOrOneValue(andI.getLhs(), depth + 1) ||
           isZeroOrOneValue(andI.getRhs(), depth + 1);
  if (auto orI = dyn_cast<arith::OrIOp>(defOp))
    return isZeroOrOneValue(orI.getLhs(), depth + 1) &&
           isZeroOrOneValue(orI.getRhs(), depth + 1);
  if (auto xorI = dyn_cast<arith::XOrIOp>(defOp))
    return isZeroOrOneValue(xorI.getLhs(), depth + 1) &&
           isZeroOrOneValue(xorI.getRhs(), depth + 1);
  if (auto mulI = dyn_cast<arith::MulIOp>(defOp))
    return isZeroOrOneValue(mulI.getLhs(), depth + 1) &&
           isZeroOrOneValue(mulI.getRhs(), depth + 1);
  if (auto subI = dyn_cast<arith::SubIOp>(defOp))
    return matchConstantInt(
               subI.getLhs(), [](const APInt &val) { return val.isOne(); },
               depth + 1) &&
           isZeroOrOneValue(subI.getRhs(), depth + 1);
  if (auto remUI = dyn_cast<arith::RemUIOp>(defOp))
    return matchConstantInt(
        remUI.getRhs(), [](const APInt &val) { return val == 2; }, depth + 1);
  if (auto shrUI = dyn_cast<arith::ShRUIOp>(defOp)) {
    unsigned bitWidth = intTy.getWidth();
    return matchConstantInt(
        shrUI.getRhs(),
        [bitWidth](const APInt &val) { return val == bitWidth - 1; },
        depth + 1);
  }
  if (auto selectOp = dyn_cast<arith::SelectOp>(defOp))
    return isZeroOrOneValue(selectOp.getTrueValue(), depth + 1) &&
           isZeroOrOneValue(selectOp.getFalseValue(), depth + 1);
  if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(defOp))
    return isZeroOrOneValue(cvt.getSrc(), depth + 1);
  if (auto splat = dyn_cast<triton::SplatOp>(defOp))
    return isZeroOrOneValue(splat.getSrc(), depth + 1);
  if (auto broadcast = dyn_cast<triton::BroadcastOp>(defOp))
    return isZeroOrOneValue(broadcast.getSrc(), depth + 1);
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(defOp))
    return isZeroOrOneValue(expand.getSrc(), depth + 1);
  if (auto reshape = dyn_cast<triton::ReshapeOp>(defOp))
    return isZeroOrOneValue(reshape.getSrc(), depth + 1);
  if (auto trans = dyn_cast<triton::TransOp>(defOp))
    return isZeroOrOneValue(trans.getSrc(), depth + 1);
  if (auto split = dyn_cast<triton::SplitOp>(defOp))
    return isZeroOrOneValue(split.getSrc(), depth + 1);
  if (auto join = dyn_cast<triton::JoinOp>(defOp))
    return isZeroOrOneValue(join.getLhs(), depth + 1) &&
           isZeroOrOneValue(join.getRhs(), depth + 1);
  if (auto castOp = dyn_cast<UnrealizedConversionCastOp>(defOp))
    return castOp->getNumOperands() == 1 &&
           getElementTypeOrSelf(castOp->getOperand(0).getType()) == intTy &&
           isZeroOrOneValue(castOp->getOperand(0), depth + 1);
  return false;
}

bool isIntegerAddScan(triton::ScanOp op) {
  if (op.getNumOperands() != 1 || op.getNumResults() != 1)
    return false;
  auto intTy = dyn_cast<IntegerType>(op.getElementTypes().front());
  if (!intTy || intTy.getWidth() > 64)
    return false;
  Block &block = op.getCombineOp().front();
  if (!llvm::hasSingleElement(block.without_terminator()))
    return false;
  auto addOp = dyn_cast<arith::AddIOp>(&block.front());
  if (!addOp)
    return false;
  auto returnOp = dyn_cast<triton::ScanReturnOp>(block.getTerminator());
  if (!returnOp || returnOp->getNumOperands() != 1 ||
      returnOp->getOperand(0) != addOp.getResult())
    return false;
  Value arg0 = block.getArgument(0);
  Value arg1 = block.getArgument(1);
  Value lhs = addOp.getLhs();
  Value rhs = addOp.getRhs();
  return (lhs == arg0 && rhs == arg1) || (lhs == arg1 && rhs == arg0);
}

// If every segment bit < numSegments along `axis` is owned exclusively by
// distinct pure lane basis vectors in strictly increasing lane-bit order,
// return the bitmask of those lane bit indices.
std::optional<unsigned> getMonotonicAxisLaneBits(const LinearLayout &layout,
                                                 unsigned axis,
                                                 unsigned numSegments) {
  auto *ctx = layout.getInDimNames().begin()->getContext();
  auto kReg = StringAttr::get(ctx, "register");
  auto kLane = StringAttr::get(ctx, "lane");
  auto kWarp = StringAttr::get(ctx, "warp");
  auto kBlock = StringAttr::get(ctx, "block");
  auto dims = llvm::to_vector(layout.getOutDimNames());
  unsigned segMask = numSegments - 1;
  if (getOutputBasisMask(layout, {kReg, kWarp, kBlock}, dims[axis]) & segMask)
    return std::nullopt;

  unsigned expected = 1;
  unsigned axisLaneBits = 0;
  for (auto [bit, basis] : llvm::enumerate(layout.getBases().lookup(kLane))) {
    if ((static_cast<unsigned>(basis[axis]) & segMask) == 0)
      continue;
    if (static_cast<unsigned>(basis[axis]) != expected)
      return std::nullopt;
    for (unsigned d = 0; d < basis.size(); ++d)
      if (d != axis && basis[d] != 0)
        return std::nullopt;
    axisLaneBits |= 1u << bit;
    expected <<= 1;
  }
  if (expected != numSegments)
    return std::nullopt;
  return axisLaneBits;
}

struct ScanOpConversion : public ConvertOpToLLVMPattern<triton::ScanOp> {
  // Values are indexed by register, then by combiner operand.
  using ScanValues = SmallVector<SmallVector<Value>>;

  struct ScanCarry {
    SmallVector<Value> values;
    Value pred;
  };

  ScanOpConversion(LLVMTypeConverter &typeConverter,
                   const TargetInfoBase &targetInfo, PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::ScanOp>(typeConverter, benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ScanLoweringHelper helper(op);

    auto loc = op.getLoc();
    ScanValues values;
    for (Value operand : adaptor.getOperands()) {
      auto unpacked = unpackUniqueTensorElements(loc, operand, rewriter);
      values.resize(unpacked.size());
      for (unsigned r = 0; r < unpacked.size(); ++r)
        values[r].push_back(unpacked[r]);
    }

    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value threadId = getThreadId(rewriter, loc);
    unsigned warpSize = triton::gpu::TritonGPUDialect::getThreadsPerWarp(
        op->getParentOfType<ModuleOp>());
    Value laneId = b.urem(threadId, b.i32_val(warpSize));
    Value warpId = b.udiv(threadId, b.i32_val(warpSize));

    bool isBooleanAdd =
        isIntegerAddScan(op) && isZeroOrOneValue(op.getOperand(0));
    emitScan(op, helper, values, laneId, warpId, rewriter, isBooleanAdd);

    SmallVector<Value> results;
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      SmallVector<Value> unpacked;
      for (const auto &row : values)
        unpacked.push_back(row[i]);
      results.push_back(packUniqueTensorElements(loc, getTypeConverter(),
                                                 unpacked, rewriter,
                                                 op.getResult()[i].getType()));
    }
    rewriter.replaceOp(op, results);
    return success();
  }

private:
  void emitScan(triton::ScanOp op, const ScanLoweringHelper &helper,
                ScanValues &values, Value laneId, Value warpId,
                ConversionPatternRewriter &rewriter,
                bool isBooleanInput) const {
    permuteRegisters(values, helper.getRegisterOrder());
    scanWithinThreads(op, values, helper.getThreadSegmentSize(), rewriter);
    ScanValues intraWarpTotals;
    SmallVector<ScanCarry> interWarpCarries;
    if (helper.getIntraWarpTotalsLayout())
      intraWarpTotals =
          scanWithinWarps(op, helper, values, laneId, rewriter,
                          isBooleanInput && helper.getThreadSegmentSize() == 1);
    if (helper.getInterWarpTotalsLayout())
      interWarpCarries = scanAcrossWarps(
          op, helper, intraWarpTotals.empty() ? values : intraWarpTotals,
          laneId, warpId, rewriter);
    applyScanCarries(op, helper, values, intraWarpTotals, interWarpCarries,
                     laneId, warpId, rewriter);
    permuteRegisters(values, helper.getRegisterOrder().inverse());
  }

  static ScanValues transposeValues(const ScanValues &values) {
    ScanValues result(values.front().size());
    for (const auto &row : values)
      for (auto [i, value] : llvm::enumerate(row))
        result[i].push_back(value);
    return result;
  }

  static ScanValues extractSegmentTotals(const ScanValues &values,
                                         unsigned numRegs, bool reverse) {
    ScanValues totals;
    for (unsigned base = 0; base < values.size(); base += numRegs)
      totals.push_back(values[base + (reverse ? 0 : numRegs - 1)]);
    return totals;
  }

  std::pair<SmallVector<Value>, Value>
  shuffleValues(Location loc, SmallVector<Value> values, Value lane,
                ConversionPatternRewriter &rewriter,
                std::optional<int> shuffleDistance) const {
    Value sourceInBounds;
    for (auto [index, value] : llvm::enumerate(values)) {
      if (shuffleDistance) {
        auto [shuffled, inBounds] =
            *shuffleDistance > 0
                ? targetInfo.shuffleUp(rewriter, loc, value, *shuffleDistance)
                : targetInfo.shuffleDown(rewriter, loc, value,
                                         -*shuffleDistance);
        value = shuffled;
        // All tuple members read the same source lane.
        if (index == 0)
          sourceInBounds = inBounds;
      } else {
        value = targetInfo.shuffleIdx(rewriter, loc, value, lane);
      }
    }
    return {std::move(values), sourceInBounds};
  }

  static Value shiftWithinSegment(TritonLLVMOpBuilder &b, Value index,
                                  int distance, unsigned segmentsPerScan,
                                  unsigned numSegments) {
    unsigned mask = segmentsPerScan - 1;
    Value shifted = b.and_(b.sub(index, b.i32_val(distance)), b.i32_val(mask));
    if (segmentsPerScan == numSegments)
      return shifted;
    return b.or_(b.and_(index, b.i32_val(~mask)), shifted);
  }

  // Reindex SSA values without emitting data movement.
  void permuteRegisters(ScanValues &values, const ColumnAction &order) const {
    if (order.isIdentity())
      return;
    auto operands = transposeValues(values);
    for (auto &operand : operands)
      operand = order.apply(operand);
    values = transposeValues(operands);
  }

  void convertScanValues(triton::ScanOp op, ScanValues &values,
                         const LinearLayout &src, const LinearLayout &dst,
                         ConversionPatternRewriter &rewriter,
                         bool forceWarpShuffle = true, Value storePred = {},
                         unsigned fixedLaneMask = 0) const {
    if (src == dst)
      return;
    auto operands = convertLayoutValues(
        op.getLoc(), rewriter, op, src, dst, transposeValues(values),
        getTypeConverter(), targetInfo, forceWarpShuffle, storePred,
        fixedLaneMask);
    values = transposeValues(operands);
  }

  void scanWithinThreads(triton::ScanOp op, ScanValues &values,
                         unsigned numRegs,
                         ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    bool reverse = op.getReverse();
    for (unsigned base = 0; base < values.size(); base += numRegs)
      for (unsigned i = 1; i < numRegs; ++i) {
        unsigned r = base + (reverse ? numRegs - 1 - i : i);
        unsigned prev = reverse ? r + 1 : r - 1;
        values[r] = applyCombineOp(loc, rewriter, op.getCombineOp(),
                                   values[prev], values[r]);
      }
  }

  bool tryScanBooleanLaneTotals(triton::ScanOp op, ScanValues &values,
                                const LinearLayout &layout, unsigned numRegs,
                                unsigned numSegments, Value laneId,
                                ConversionPatternRewriter &rewriter) const {
    if (numRegs != 1 || values.empty())
      return false;
    auto kLane = StringAttr::get(op.getContext(), "lane");
    unsigned warpSize = layout.getInDimSize(kLane);
    if (warpSize != 32 && warpSize != 64)
      return false;
    assert(values.front().size() == 1);
    auto valIntTy = dyn_cast<IntegerType>(values.front().front().getType());
    if (!valIntTy)
      return false;
    unsigned bitWidth = valIntTy.getWidth();
    unsigned numLanes = numSegments;
    // A single 32-bit shuffle round is already shorter than constructing a
    // sub-warp group mask and running ballot + popcount. For 64-bit values
    // (two shuffles per round) or >= 4 lanes (2+ rounds), ballot + popcount
    // uses strictly fewer instructions and lower latency.
    if (numLanes < 4 && bitWidth <= 32)
      return false;

    auto axisLaneBits =
        getMonotonicAxisLaneBits(layout, op.getAxis(), numSegments);
    if (!axisLaneBits)
      return false;

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    bool reverse = op.getReverse();
    Type ballotTy = int_ty(warpSize);
    Value laneIdW = warpSize > 32 ? Value(b.zext(ballotTy, laneId)) : laneId;
    Value allOnes = b.int_val(warpSize, -1);
    // Keep shift amounts strictly in [0, warpSize - 1] to avoid poison.
    Value prefixMask =
        reverse
            ? Value(b.shl(allOnes, laneIdW))
            : Value(b.lshr(allOnes,
                           b.xor_(laneIdW, b.int_val(warpSize, warpSize - 1))));

    Value mask = prefixMask;
    unsigned groupBits = (warpSize - 1) & ~*axisLaneBits;
    if (groupBits != 0) {
      Value groupLeader = b.and_(laneIdW, b.int_val(warpSize, groupBits));
      uint64_t zeroMask = getGroupZeroMask(*axisLaneBits);
      Value groupMask = b.shl(
          b.int_val(warpSize, static_cast<int64_t>(zeroMask)), groupLeader);
      mask = b.and_(prefixMask, groupMask);
    }

    Value zero = bitWidth == 1 ? Value() : b.int_val(bitWidth, 0);
    for (unsigned base = 0; base < values.size(); ++base) {
      Value val = values[base][0];
      Value pred = bitWidth == 1 ? val : Value(b.icmp_ne(val, zero));
      Value ballot = targetInfo.ballot(rewriter, loc, ballotTy, pred);
      Value masked = b.and_(ballot, mask);
      Value count = LLVM::CtPopOp::create(rewriter, loc, ballotTy, masked);
      if (bitWidth < warpSize)
        count = b.trunc(valIntTy, count);
      else if (bitWidth > warpSize)
        count = b.zext(valIntTy, count);
      values[base][0] = count;
    }
    return true;
  }

  void scanLaneTotals(triton::ScanOp op, ScanValues &values,
                      const LinearLayout &layout, unsigned numRegs,
                      unsigned numSegments, Value laneId,
                      ConversionPatternRewriter &rewriter,
                      bool isBooleanInput) const {
    unsigned numLanes = numSegments / numRegs;
    if (numLanes == 1)
      return;
    if (isBooleanInput &&
        tryScanBooleanLaneTotals(op, values, layout, numRegs, numSegments,
                                 laneId, rewriter))
      return;
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto kLane = StringAttr::get(op.getContext(), "lane");
    auto kReg = StringAttr::get(op.getContext(), "register");
    unsigned axis = op.getAxis();
    bool reverse = op.getReverse();
    auto dims = llvm::to_vector(layout.getOutDimNames());
    auto laneLayout = layout.sublayout({kLane}, dims);
    auto inverseLayout = layout.pseudoinvert().sublayout(dims, {kReg, kLane});
    auto coords =
        applyLinearLayout(loc, rewriter, laneLayout, {{kLane, laneId}});
    Value index = coords[axis].second;
    unsigned axisSize = layout.getOutDimSize(dims[axis]);
    Value segmentIndex = index;
    if (numSegments != axisSize)
      segmentIndex = b.and_(index, b.i32_val(numSegments - 1));

    unsigned warpSize = layout.getInDimSize(kLane);
    auto shuffleBoundsMatch = [&](unsigned distance, unsigned laneDistance) {
      // getShuffleDistance checks that this round's segment bits are
      // consecutive and ordered. Matching scan and shuffle bounds also requires
      // them to reach the highest lane bit. Example, first round (high to low;
      // i = independent scan, s = segment): sissi fails the distance check,
      // isssi fails only the bounds check, and sssii passes both.
      return numSegments / distance == warpSize / laneDistance;
    };
    // Depending on the interval, we may be able to use shuffleUp, shuffleDown,
    // or shuffleIdx. The former two are more efficient, but only work when the
    // distance is a power of 2. The latter is more general, but requires a lane
    // index to be computed and passed in.
    SmallVector<std::tuple<Value, Value, std::optional<int>>> rounds;
    for (unsigned offset = 1; offset < numLanes; offset *= 2) {
      int distance = offset * numRegs;
      auto shuffleDistance =
          getShuffleDistance(layout, inverseLayout, axis, numSegments,
                             reverse ? -distance : distance);
      Value lane;
      if (!shuffleDistance) {
        auto source = coords;
        source[axis].second = shiftWithinSegment(
            b, index, reverse ? -distance : distance, numSegments, axisSize);
        lane = applyLinearLayout(loc, rewriter, inverseLayout, source)
                   .back()
                   .second;
      }
      Value logicalBounds;
      if (!shuffleDistance ||
          !shuffleBoundsMatch(distance, std::abs(*shuffleDistance)))
        logicalBounds = reverse ? b.icmp_ult(segmentIndex,
                                             b.i32_val(numSegments - distance))
                                : b.icmp_uge(segmentIndex, b.i32_val(distance));
      rounds.emplace_back(lane, logicalBounds, shuffleDistance);
    }
    for (unsigned base = 0; base < values.size(); base += numRegs) {
      unsigned last = base + (reverse ? 0 : numRegs - 1);
      for (auto [lane, logicalBounds, shuffleDistance] : rounds) {
        auto [incoming, sourceInBounds] =
            shuffleValues(loc, values[last], lane, rewriter, shuffleDistance);
        Value pred = logicalBounds ? logicalBounds : sourceInBounds;
        for (unsigned r = base; r < base + numRegs; ++r)
          values[r] =
              combineWithPrefix(op, incoming, values[r], rewriter, pred);
      }
    }
  }

  ScanValues scanWithinWarps(triton::ScanOp op,
                             const ScanLoweringHelper &helper,
                             const ScanValues &values, Value laneId,
                             ConversionPatternRewriter &rewriter,
                             bool isBooleanInput) const {
    const auto &intraWarpTotalsLayout = *helper.getIntraWarpTotalsLayout();
    const auto &scanLayout = *helper.getIntraWarpScanLayout();
    unsigned segmentRegs = helper.getThreadSegmentSize();
    unsigned numSegments = helper.getWarpSegmentSize() / segmentRegs;
    bool reverse = op.getReverse();

    auto totals = extractSegmentTotals(values, segmentRegs, reverse);
    convertScanValues(op, totals, intraWarpTotalsLayout, scanLayout, rewriter);

    auto kReg = StringAttr::get(op.getContext(), "register");
    auto axis =
        StringAttr::get(op.getContext(), "dim" + std::to_string(op.getAxis()));
    unsigned numRegs =
        scanLayout.sublayout({kReg}, {axis}).getNumConsecutiveInOut();
    scanWithinThreads(op, totals, numRegs, rewriter);
    scanLaneTotals(op, totals, scanLayout, numRegs, numSegments, laneId,
                   rewriter, isBooleanInput && numRegs == 1);
    return totals;
  }

  SmallVector<ScanCarry>
  scanAcrossWarps(triton::ScanOp op, const ScanLoweringHelper &helper,
                  ScanValues &values, Value laneId, Value warpId,
                  ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *ctx = op.getContext();
    auto kLane = StringAttr::get(ctx, "lane");
    const auto &sourceLayout = helper.getIntraWarpScanLayout()
                                   ? *helper.getIntraWarpScanLayout()
                                   : helper.getPermutedLayout();
    unsigned valuesPerSegment = helper.getWarpSegmentSize();
    // Count source values per warp-local segment: thread-local totals when
    // available, otherwise original elements.
    if (helper.getIntraWarpScanLayout())
      valuesPerSegment /= helper.getThreadSegmentSize();
    const auto &interWarpTotalsLayout = *helper.getInterWarpTotalsLayout();
    const auto &totalsLayout = *helper.getInterWarpScanLayout();
    bool reverse = op.getReverse();
    auto kReg = StringAttr::get(ctx, "register");
    unsigned segmentRegs = sourceLayout.getInDimSize(kReg) /
                           interWarpTotalsLayout.getInDimSize(kReg);
    auto axis = StringAttr::get(ctx, "dim" + std::to_string(op.getAxis()));
    unsigned segmentLaneMask = getInputBasisMask(
        sourceLayout.resizeOutDim(axis, valuesPerSegment), kLane, {axis});

    // Select the lanes holding complete totals for the shared-memory stores.
    // Zero lane bases still describe the common address of each segment.
    auto totals = extractSegmentTotals(values, segmentRegs, reverse);
    Value storePred;
    if (segmentLaneMask)
      storePred = b.icmp_eq(b.and_(laneId, b.i32_val(segmentLaneMask)),
                            b.i32_val(reverse ? 0 : segmentLaneMask));
    // 1. Register efficient path: Load totals incrementally and accumulate
    // within each thread with a short register lifetime
    if (helper.getInterWarpScanType() ==
        ScanLoweringHelper::InterWarpScanType::Grouped) {
      scanInterWarpGroups(op, helper, totals, values, laneId, warpId, rewriter);
      return {};
    }
    // 2. General path: Load totals in each warp at once and perform intra-warp
    // scan, then compute carries of each warp through shuffles. It enjoys fewer
    // arith instructions and more parallelism.
    convertScanValues(op, totals, interWarpTotalsLayout, totalsLayout, rewriter,
                      /*forceWarpShuffle=*/false, storePred, segmentLaneMask);

    ScanLoweringHelper totalsHelper(totalsLayout, op.getAxis());
    emitScan(op, totalsHelper, totals, laneId, warpId, rewriter,
             /*isBooleanInput=*/false);
    return getSegmentCarries(op, totals, interWarpTotalsLayout, totalsLayout,
                             interWarpTotalsLayout.getOutDimSize(axis), laneId,
                             warpId, rewriter);
  }

  // An unfused scan saves the running prefix acc for each segment s, then
  // looks it up per local slot. prev(s) is the preceding segment in scan order.
  //
  //   for s in scan order:
  //     acc = total[s] if s is first else combine(acc, total[s])
  //     prefix[s] = acc
  //   for each local segment slot r:
  //     s = source(r, lane, warp)[axis]
  //     if segmentRegs == 1: values[r] = prefix[s]
  //     else if s is not first: apply prefix[prev(s)] to each local value in r
  //
  // We fuse the lookup into the scan to avoid keeping every prefix live.
  // Every thread uses the source layout to select a prefix for carries[r].
  // For example, with one value per segment and segment index s = 4*r + warp,
  // the segment offset is warp. For slot 1, all lanes in warp 0 take prefix[4]
  // of their own column and all lanes in warp 1 take prefix[5].
  void scanInterWarpGroups(triton::ScanOp op, const ScanLoweringHelper &helper,
                           const ScanValues &totals, ScanValues &values,
                           Value laneId, Value warpId,
                           ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *ctx = op.getContext();
    auto kReg = StringAttr::get(ctx, "register");
    auto kLane = StringAttr::get(ctx, "lane");
    auto kWarp = StringAttr::get(ctx, "warp");
    auto kBlock = StringAttr::get(ctx, "block");
    auto axis = StringAttr::get(ctx, "dim" + std::to_string(op.getAxis()));
    const auto &source = *helper.getInterWarpTotalsLayout();
    auto scan = *helper.getInterWarpScanLayout();
    unsigned numTotals = scan.getOutDimSize(axis);
    bool reverse = op.getReverse();

    // Order the load registers by scan, then by segment within that scan.
    auto scanAxis = LinearLayout::identity1D(numTotals, kReg, axis);
    scan = regPermForDivide(scan, scanAxis, /*left=*/true)->apply(scan);
    unsigned numScans = scan.getInDimSize(kReg) / numTotals;
    auto dims = llvm::to_vector(scan.getOutDimNames());
    llvm::erase(dims, axis);
    dims.push_back(axis);
    auto scratch = helper.getGroupedInterWarpScratchConfig();
    Value smem = LLVM::getSharedMemoryBase(loc, rewriter, targetInfo, op);
    auto types = llvm::map_to_vector(op.getElementTypes(), [&](Type ty) {
      return getTypeConverter()->convertType(ty);
    });
    // Load one total at a time, so the full vector width is available to
    // its fields regardless of how many independent scans a thread owns.
    auto packs = getSharedMemoryPacks(b, smem, types, scratch.offsets);
    auto src = source.transposeOuts(dims);
    auto dst = scan.transposeOuts(dims);

    // One instruction transfers one pack per lane. Fix the register, warp
    // and CTA, but keep the full output shape so all totals fit in scratch.
    auto lanes = [&](const LinearLayout &layout) {
      return layout.resizeInDim(kReg, 1).resizeInDim(kWarp, 1).resizeInDim(
          kBlock, 1);
    };
    auto storeLanes = lanes(src);
    auto loadLanes = lanes(dst);
    auto kOffset = StringAttr::get(ctx, "offset");
    int size = src.getTotalOutDimSize();
    SmallVector<LinearLayout> layouts;
    SmallVector<unsigned> packLayouts;
    for (const auto &pack : packs) {
      int bits =
          pack.type.getNumElements() * pack.type.getElementTypeBitWidth();
      int numBanks = targetInfo.getSharedMemoryBanks(bits);
      auto [loadTile, storeTile] = targetInfo.getSharedLdStTiles(bits);
      auto layout = gpu::optimalSwizzlingLdSt(storeLanes, loadLanes, bits,
                                              numBanks, storeTile, loadTile)
                        .reshapeIns({{kOffset, size}});
      auto it = llvm::find(layouts, layout);
      packLayouts.push_back(it - layouts.begin());
      if (it == layouts.end())
        layouts.push_back(std::move(layout));
    }
    auto getOffsets = [&](const LinearLayout &layout) {
      auto regs =
          llvm::to_vector(llvm::seq<uint32_t>(layout.getInDimSize(kReg)));
      return llvm::map_to_vector(layouts, [&](const LinearLayout &shared) {
        auto offsets =
            applyLinearLayoutVec(loc, rewriter, layout.invertAndCompose(shared),
                                 {{kReg, b.i32_val(0)},
                                  {kLane, laneId},
                                  {kWarp, warpId},
                                  {kBlock, b.i32_val(0)}},
                                 regs);
        return llvm::map_to_vector(
            offsets, [](const auto &v) { return v.front().second; });
      });
    };
    auto free = source.getFreeVariableMasks();
    free.erase(kBlock);
    Value storePred =
        gpu::emitRedundantThreadPredicate(free, rewriter, loc, targetInfo);
    if (!storePred)
      storePred = b.true_val();
    auto storeOffsets = getOffsets(src);
    for (auto [r, total] : llvm::enumerate(totals)) {
      for (auto [pack, layout] : llvm::zip_equal(packs, packLayouts)) {
        Value offset = storeOffsets[layout][r];
        SmallVector<Value> words;
        for (const auto &field : pack.fields)
          llvm::append_range(
              words, pack.encode(loc, rewriter, field, total[field.index]));
        Value packed = packLLVector(loc, words, rewriter);
        Value ptr = b.gep(smem.getType(), pack.type, pack.base, offset);
        targetInfo.storeDShared(rewriter, loc, ptr, Value(), packed, storePred);
      }
    }
    targetInfo.barrier(loc, rewriter, triton::gpu::AddrSpace::Local);

    // location in scan -> location of the same segment in source.
    auto route = scan.invertAndCompose(source);
    // scan register -> consumer's register slot in source.
    auto dstReg = route.sublayout({kReg}, {kReg});
    // (lane, warp) in source -> segment offset in source.
    auto laneWarpToSegmentOffset = source.sublayout({kLane, kWarp}, {axis});
    // scan register -> consumer's segment offset in source.
    auto scanRegToOffset = route.sublayout({kReg}, {kLane, kWarp})
                               .compose(laneWarpToSegmentOffset);
    auto getConsumerOffset = [&](unsigned scanReg) {
      return scanRegToOffset.apply({{kReg, scanReg}}).front().second;
    };
    Value segmentOffset =
        applyLinearLayout(loc, rewriter, laneWarpToSegmentOffset,
                          {{kLane, laneId}, {kWarp, warpId}})
            .front()
            .second;
    unsigned segmentRegs = values.size() / totals.size();
    bool inclusive = segmentRegs == 1;
    unsigned boundary = reverse ? numTotals - 1 : 0;
    unsigned lastConsumerOffset =
        getConsumerOffset(reverse ? 0 : numTotals - 1);
    // Only the boundary register needs this check.
    //   Boundary offset -> skip the combine (no preceding segment).
    //   Other offset    -> apply the carry.
    Value isNonBoundaryOffset =
        b.icmp_ne(segmentOffset, b.i32_val(getConsumerOffset(boundary)));
    ScanValues carries(totals.size());

    auto loadOffsets = getOffsets(dst);
    for (unsigned n = 0; n < numScans; ++n) {
      unsigned scanIndex = reverse ? numScans - 1 - n : n;
      unsigned boundaryReg =
          dstReg.apply({{kReg, scanIndex * numTotals + boundary}})
              .front()
              .second;
      SmallVector<Value> acc;
      for (unsigned i = 0; i < numTotals; ++i) {
        unsigned segment = reverse ? numTotals - 1 - i : i;
        SmallVector<Value> current(types.size());
        for (auto [pack, layout] : llvm::zip_equal(packs, packLayouts)) {
          Value index = loadOffsets[layout][scanIndex * numTotals + segment];
          Value ptr = b.gep(smem.getType(), pack.type, pack.base, index);
          Value packed = targetInfo.loadDShared(rewriter, loc, ptr, Value(),
                                                pack.type, b.true_val());
          auto words = unpackLLVector(loc, packed, rewriter);
          for (const auto &field : pack.fields)
            current[field.index] = pack.decode(loc, rewriter, field, words);
        }
        acc = applyCombineOp(loc, rewriter, op.getCombineOp(), acc, current);
        // A one-value segment takes its own prefix. Otherwise, pass the
        // prefix to the next segment in scan order.
        if (!inclusive && i == numTotals - 1)
          continue;
        unsigned consumer =
            inclusive ? segment : (reverse ? segment - 1 : segment + 1);
        unsigned scanReg = scanIndex * numTotals + consumer;
        unsigned r = dstReg.apply({{kReg, scanReg}}).front().second;
        auto &carry = carries[r];
        unsigned consumerOffset = getConsumerOffset(scanReg);
        carry = selectPrefix(b, carry, acc, segmentOffset, consumerOffset);

        // After the last consumer offset, the carry is ready for this slot.
        if (consumerOffset != lastConsumerOffset)
          continue;
        if (inclusive) {
          values[r] = carry;
        } else {
          Value pred = r == boundaryReg ? isNonBoundaryOffset : b.true_val();
          for (unsigned j = 0; j < segmentRegs; ++j) {
            auto &value = values[r * segmentRegs + j];
            value = combineWithPrefix(op, carry, value, rewriter, pred);
          }
        }
      }
    }
  }

  void applyScanCarries(triton::ScanOp op, const ScanLoweringHelper &helper,
                        ScanValues &values, ScanValues &intraWarpTotals,
                        ArrayRef<ScanCarry> interWarpCarries, Value laneId,
                        Value warpId,
                        ConversionPatternRewriter &rewriter) const {
    auto b = TritonLLVMOpBuilder(op.getLoc(), rewriter);
    if (!helper.getIntraWarpTotalsLayout()) {
      // Case 1: No intra-warp shuffle, only apply inter-warp carries
      if (!interWarpCarries.empty())
        applySegmentCarries(op, values, interWarpCarries, rewriter);
      return;
    }

    const auto &intraWarpTotalsLayout = *helper.getIntraWarpTotalsLayout();
    unsigned segmentRegs = helper.getThreadSegmentSize();
    unsigned numSegments = helper.getWarpSegmentSize() / segmentRegs;
    const auto &scanLayout = *helper.getIntraWarpScanLayout();
    if (!interWarpCarries.empty())
      applySegmentCarries(op, intraWarpTotals, interWarpCarries, rewriter);
    convertScanValues(op, intraWarpTotals, scanLayout, intraWarpTotalsLayout,
                      rewriter);

    for (unsigned r = 0; r < intraWarpTotals.size(); ++r)
      values[r * segmentRegs + (op.getReverse() ? 0 : segmentRegs - 1)] =
          intraWarpTotals[r];
    if (segmentRegs == 1)
      // Case 2: Even if we have intra-warp shuffles, each thread segment has a
      // single value, so the intra-warp totals are already the final output.
      return;

    // Case 3: Otherwise, we have to also apply intra warp shuffle results to
    // the individual thread segments
    auto carries = getSegmentCarries(op, intraWarpTotals, intraWarpTotalsLayout,
                                     intraWarpTotalsLayout, numSegments, laneId,
                                     warpId, rewriter);
    if (!interWarpCarries.empty()) {
      unsigned segmentsPerWarp = carries.size() / interWarpCarries.size();
      for (auto [r, carry] : llvm::enumerate(carries)) {
        const auto &interWarpCarry = interWarpCarries[r / segmentsPerWarp];
        for (auto [value, interWarpValue] :
             llvm::zip(carry.values, interWarpCarry.values))
          value = b.select(carry.pred, value, interWarpValue);
        carry.pred = b.or_(carry.pred, interWarpCarry.pred);
      }
    }
    applySegmentCarries(op, values, carries, rewriter,
                        /*skipTerminal=*/true);
  }

  static std::optional<int>
  getShuffleDistance(const LinearLayout &layout,
                     const LinearLayout &inverseLayout, unsigned axis,
                     unsigned segmentsPerScan, int distance) {
    unsigned magnitude = std::abs(distance);
    if (magnitude == 0 || magnitude >= segmentsPerScan)
      return std::nullopt;
    auto *ctx = layout.getInDimNames().begin()->getContext();
    auto kLane = StringAttr::get(ctx, "lane");
    // layout and inverseLayout.inverse() may be different
    if (!layout.compose(inverseLayout).isIdentityOnOutDim(kLane))
      return std::nullopt;

    auto axisDim = StringAttr::get(ctx, "dim" + std::to_string(axis));
    const auto &bases = inverseLayout.getBases().lookup(axisDim);
    unsigned laneDim = inverseLayout.getOutDimIndex(kLane);
    unsigned first = llvm::Log2_32(magnitude);
    unsigned stride = bases[first][laneDim];
    if (!llvm::isPowerOf2_32(stride))
      return std::nullopt;
    // After the first stride, each subsequent stride must be a power-of-2
    // multiple of the first.
    for (unsigned bit = first + 1; bit < llvm::Log2_32(segmentsPerScan); ++bit)
      if (bases[bit][laneDim] != (stride << (bit - first)))
        return std::nullopt;
    return distance > 0 ? int(stride) : -int(stride);
  }

  static SmallVector<Value> selectPrefix(TritonLLVMOpBuilder &b,
                                         ArrayRef<Value> carry,
                                         ArrayRef<Value> prefix, Value index,
                                         unsigned candidate) {
    // The first prefix is the default, so a single candidate needs no select.
    if (carry.empty())
      return llvm::to_vector(prefix);
    Value selected = b.icmp_eq(index, b.i32_val(candidate));
    SmallVector<Value> result;
    for (auto [value, incoming] : llvm::zip(carry, prefix))
      result.push_back(b.select(selected, incoming, value));
    return result;
  }

  SmallVector<ScanCarry>
  getSegmentCarries(triton::ScanOp op, const ScanValues &totals,
                    const LinearLayout &segmentLayout,
                    const LinearLayout &totalsLayout, unsigned segmentsPerScan,
                    Value laneId, Value warpId,
                    ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto *ctx = op.getContext();
    auto kReg = StringAttr::get(ctx, "register");
    auto kLane = StringAttr::get(ctx, "lane");
    auto kWarp = StringAttr::get(ctx, "warp");
    auto kBlock = StringAttr::get(ctx, "block");
    auto axis = StringAttr::get(ctx, "dim" + std::to_string(op.getAxis()));
    bool reverse = op.getReverse();
    auto dims = llvm::to_vector(totalsLayout.getOutDimNames());
    auto inverse = totalsLayout.pseudoinvert().sublayout(dims, {kReg, kLane});
    bool laneLocal = inverse.sublayoutIsZero({axis}, {kLane});
    unsigned numSegments = segmentLayout.getOutDimSize(axis);
    unsigned mask = segmentsPerScan - 1;
    unsigned boundary = reverse ? mask : 0;
    int distance = reverse ? -1 : 1;
    auto shuffleDistance = getShuffleDistance(
        segmentLayout, inverse, op.getAxis(), segmentsPerScan, distance);

    // For a fixed register, only the remaining low segment bits vary.
    // Both layouts preserve thread ownership outside the current scan.
    auto regLayout = segmentLayout.sublayout({kReg}, dims);
    unsigned regBits = getOutputBasisMask(regLayout, {kReg}, axis);
    SmallVector<unsigned> offsets;
    for (unsigned s = 0; s < segmentsPerScan; ++s)
      if (!(s & regBits))
        offsets.push_back(s);

    Value blockId = targetInfo.getClusterCTAId(rewriter, loc);
    SmallVector<ScanCarry> carries;
    for (unsigned r = 0; r < segmentLayout.getInDimSize(kReg); ++r) {
      auto coords = applyLinearLayout(loc, rewriter, segmentLayout,
                                      {{kReg, b.i32_val(r)},
                                       {kLane, laneId},
                                       {kWarp, warpId},
                                       {kBlock, blockId}});
      Value segment = coords[op.getAxis()].second;
      Value segmentInScan = segment;
      if (segmentsPerScan != numSegments)
        segmentInScan = b.and_(segment, b.i32_val(mask));
      Value pred = b.icmp_ne(segmentInScan, b.i32_val(boundary));
      coords[op.getAxis()].second = shiftWithinSegment(
          b, segment, distance, segmentsPerScan, numSegments);
      auto src = applyLinearLayout(loc, rewriter, inverse, coords);
      Value srcReg = src[0].second;
      Value srcLane = src[1].second;

      auto prefixCoords = regLayout.apply({{kReg, r}});
      unsigned base = prefixCoords[op.getAxis()].second;
      llvm::SmallSet<unsigned, 8> visited;
      SmallVector<Value> carry;
      for (unsigned offset : offsets) {
        unsigned s = base | offset;
        if ((s & mask) == boundary)
          continue;
        prefixCoords[op.getAxis()].second = s - distance;
        unsigned reg = inverse.apply(prefixCoords).front().second;
        if (!visited.insert(reg).second)
          continue;
        auto prefix = laneLocal ? totals[reg]
                                : shuffleValues(loc, totals[reg], srcLane,
                                                rewriter, shuffleDistance)
                                      .first;
        carry = selectPrefix(b, carry, prefix, srcReg, reg);
      }
      // Segment bit 0 belongs to a lane, warp or CTA, so every register
      // has at least one non-boundary consumer.
      assert(!carry.empty());
      carries.push_back({std::move(carry), pred});
    }
    return carries;
  }

  void applySegmentCarries(triton::ScanOp op, ScanValues &values,
                           ArrayRef<ScanCarry> carries,
                           ConversionPatternRewriter &rewriter,
                           bool skipTerminal = false) const {
    assert(!carries.empty() && values.size() % carries.size() == 0);
    unsigned segmentRegs = values.size() / carries.size();
    unsigned begin = skipTerminal && op.getReverse() ? 1 : 0;
    unsigned end = segmentRegs - (skipTerminal && !op.getReverse());
    for (auto [r, carry] : llvm::enumerate(carries))
      for (unsigned j = begin; j < end; ++j) {
        unsigned reg = r * segmentRegs + j;
        values[reg] = combineWithPrefix(op, carry.values, values[reg], rewriter,
                                        carry.pred);
      }
  }

  SmallVector<Value> combineWithPrefix(triton::ScanOp op, ValueRange prefix,
                                       ValueRange values,
                                       ConversionPatternRewriter &rewriter,
                                       Value pred) const {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto combined =
        applyCombineOp(loc, rewriter, op.getCombineOp(), prefix, values, pred);
    for (unsigned i = 0; i < combined.size(); ++i)
      combined[i] = b.select(pred, combined[i], values[i]);
    return combined;
  }

  const TargetInfoBase &targetInfo;
};
} // namespace

void mlir::triton::populateScanOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfoBase &targetInfo, PatternBenefit benefit) {
  patterns.add<ScanOpConversion>(typeConverter, targetInfo, benefit);
}

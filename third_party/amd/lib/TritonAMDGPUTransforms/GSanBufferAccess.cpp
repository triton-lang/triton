#include "GSanBufferAccess.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "third_party/amd/include/Utils/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"

#include <numeric>

namespace mlir::triton::amdgpu {

namespace tt = mlir::triton;

FailureOr<GSanBufferBase> findGSanBufferBase(Value base) {
  if (isa<tt::PointerType>(base.getType()))
    return GSanBufferBase{base, Value()};
  if (auto makeDesc = base.getDefiningOp<MakeBufferDescOp>())
    return GSanBufferBase{makeDesc.getBase(), makeDesc.getNumRecords()};
  return failure();
}

int64_t getGSanBufferElemBytes(Type elemTy) {
  return std::max(8, getIntOrFloatOrPtrBitWidth(elemTy)) / 8;
}

static Value i64Splat(OpBuilder &b, Location loc, RankedTensorType i64Ty,
                      int64_t value) {
  return arith::ConstantOp::create(
      b, loc, DenseElementsAttr::get(i64Ty, b.getI64IntegerAttr(value)));
}

GSanBufferOffsets buildGSanBufferOffsets(OpBuilder &b, Location loc,
                                         Value offsets, Value soffset,
                                         int64_t elemBytes) {
  auto offsetsTy = cast<RankedTensorType>(offsets.getType());
  auto i64Ty = offsetsTy.clone(b.getI64Type());
  Value elemBytesTensor = arith::ConstantOp::create(
      b, loc,
      DenseElementsAttr::get(offsetsTy, b.getI32IntegerAttr(elemBytes)));
  GSanBufferOffsets result;
  result.voff = arith::MulIOp::create(b, loc, offsets, elemBytesTensor);
  result.bytes = arith::ExtUIOp::create(b, loc, i64Ty, result.voff);
  if (!soffset)
    return result;
  if (isa<RankedTensorType>(soffset.getType())) {
    Value soff = arith::MulIOp::create(b, loc, soffset, elemBytesTensor);
    result.soffBytes = arith::ExtUIOp::create(b, loc, i64Ty, soff);
  } else {
    Value soff = arith::MulIOp::create(
        b, loc, soffset,
        arith::ConstantIntOp::create(b, loc, elemBytes, /*width=*/32));
    Value soff64 = arith::ExtUIOp::create(b, loc, b.getI64Type(), soff);
    result.soffBytes = tt::SplatOp::create(b, loc, i64Ty, soff64);
  }
  result.bytes = arith::AddIOp::create(b, loc, result.soffBytes, result.bytes);
  return result;
}

Value buildGSanBufferBound(OpBuilder &b, Location loc, RankedTensorType i64Ty,
                           Value numRecords) {
  if (!numRecords)
    return i64Splat(b, loc, i64Ty, ::mlir::LLVM::AMD::kDefaultBufferNumRecords);
  Value numRecords64 =
      arith::ExtUIOp::create(b, loc, b.getI64Type(), numRecords);
  return tt::SplatOp::create(b, loc, i64Ty, numRecords64);
}

Value buildGSanBufferPointers(OpBuilder &b, Location loc, Value basePtr,
                              Value bytes, Type elemTy) {
  auto bytesTy = cast<RankedTensorType>(bytes.getType());
  auto basePtrTy = cast<tt::PointerType>(basePtr.getType());
  auto bytePtrTy =
      tt::PointerType::get(b.getI8Type(), basePtrTy.getAddressSpace());
  auto elemPtrTy = tt::PointerType::get(elemTy, basePtrTy.getAddressSpace());
  Value bytePtr = tt::BitcastOp::create(b, loc, bytePtrTy, basePtr);
  Value bytePtrs =
      tt::SplatOp::create(b, loc, bytesTy.clone(bytePtrTy), bytePtr);
  bytePtrs = tt::AddPtrOp::create(b, loc, bytePtrs.getType(), bytePtrs, bytes);
  return tt::BitcastOp::create(b, loc, bytesTy.clone(elemPtrTy), bytePtrs);
}

GSanBufferMergeHints
computeGSanBufferMergeHints(ModuleAxisInfoAnalysis &axisInfo,
                            GSanBufferBase base, Value offsets, Value soffset,
                            Value mask, int64_t elemBytes) {
  int rank = cast<RankedTensorType>(offsets.getType()).getRank();
  GSanBufferMergeHints hints;
  hints.contiguity.assign(rank, 1);
  hints.divisibility.assign(rank, 1);
  hints.constancy.assign(rank, 1);
  hints.maskConstancy.assign(rank, 1);

  const AxisInfo *baseInfo = axisInfo.getAxisInfo(base.ptr);
  const AxisInfo *offInfo = axisInfo.getAxisInfo(offsets);
  const AxisInfo *soffInfo = soffset ? axisInfo.getAxisInfo(soffset) : nullptr;
  const AxisInfo *maskInfo = mask ? axisInfo.getAxisInfo(mask) : nullptr;
  const AxisInfo *numRecordsInfo =
      base.numRecords ? axisInfo.getAxisInfo(base.numRecords) : nullptr;
  // Byte offsets are multiples of elemBytes, so a bound that is one too never
  // cuts an element.
  hints.splitDwords =
      elemBytes > 4 && base.numRecords &&
      (!numRecordsInfo || numRecordsInfo->getDivisibility(0) % elemBytes != 0);
  if (!baseInfo || !offInfo || (soffset && !soffInfo) || (mask && !maskInfo) ||
      (base.numRecords && !numRecordsInfo))
    return hints;

  constexpr int64_t kMaxDivisibility = int64_t(1) << 30;
  // An i32 offset that is a multiple of d gives a byte offset
  // (elemBytes * offset mod 2^32) that is a multiple of elemBytes * d, since
  // both are powers of two and the product here divides 2^32.
  auto byteDivisibility = [&](int64_t div) {
    return elemBytes * std::min<int64_t>(div, kMaxDivisibility / elemBytes);
  };
  bool tensorSoffset = soffset && isa<RankedTensorType>(soffset.getType());
  for (int d = 0; d < rank; ++d) {
    int64_t contig = offInfo->getContiguity(d);
    int64_t constancy = offInfo->getConstancy(d);
    // Divisibility in bytes of the voffset field at the start of each run,
    // and of the whole byte offset (both fields).
    int64_t voffDiv = byteDivisibility(offInfo->getDivisibility(d));
    int64_t startDiv = voffDiv;
    // Divisibility of the fields that vary along a run, so may wrap in it.
    int64_t wrapDiv = voffDiv;
    if (soffset) {
      startDiv = std::gcd(startDiv, byteDivisibility(soffInfo->getDivisibility(
                                        tensorSoffset ? d : 0)));
    }
    if (tensorSoffset) {
      // The same rules as AxisInfo uses for an addition.
      contig = std::max(std::gcd(contig, soffInfo->getConstancy(d)),
                        std::gcd(constancy, soffInfo->getContiguity(d)));
      constancy = std::gcd(constancy, soffInfo->getConstancy(d));
      wrapDiv = startDiv;
    }
    // A run whose varying field starts at a multiple of the run's byte length
    // ends at most at 2^32, so that field does not wrap inside the run.
    contig = std::max<int64_t>(1, std::min(contig, wrapDiv / elemBytes));

    // The longest runs over which the in-bounds mask is provably constant.
    int64_t uncut = contig;
    if (base.numRecords) {
      int64_t numRecordsDiv = std::min<int64_t>(
          numRecordsInfo->getDivisibility(0), kMaxDivisibility);
      uncut =
          std::min({uncut, startDiv / elemBytes, numRecordsDiv / elemBytes});
    }
    // Elements with equal offsets have an equal mask, too.
    int64_t maskConstancy = std::max<int64_t>({uncut, constancy, 1});
    if (maskInfo)
      maskConstancy = std::min(maskConstancy, maskInfo->getConstancy(d));

    hints.contiguity[d] = contig;
    hints.divisibility[d] = std::gcd(
        std::min(baseInfo->getDivisibility(0), kMaxDivisibility), startDiv);
    hints.constancy[d] = constancy;
    hints.maskConstancy[d] = maskConstancy;
  }
  return hints;
}

static DenseIntElementsAttr getHintAttr(MLIRContext *ctx,
                                        ArrayRef<int32_t> values) {
  auto ty = RankedTensorType::get({static_cast<int64_t>(values.size())},
                                  IntegerType::get(ctx, 32));
  return DenseIntElementsAttr::get(ty, values);
}

static void setHints(GSanBufferCheck check, const GSanBufferMergeHints &hints) {
  MLIRContext *ctx = check.ptr.getContext();
  Operation *ptrOp = check.ptr.getDefiningOp();
  ptrOp->setDiscardableAttr("tt.contiguity",
                            getHintAttr(ctx, hints.contiguity));
  ptrOp->setDiscardableAttr("tt.divisibility",
                            getHintAttr(ctx, hints.divisibility));
  ptrOp->setDiscardableAttr("tt.constancy", getHintAttr(ctx, hints.constancy));
  check.mask.getDefiningOp()->setDiscardableAttr(
      "tt.constancy", getHintAttr(ctx, hints.maskConstancy));
}

SmallVector<GSanBufferCheck>
buildGSanBufferChecks(OpBuilder &b, Location loc, GSanBufferBase base,
                      Value offsets, Value soffset, Value userMask, Type elemTy,
                      const GSanBufferMergeHints &hints, Value dwordPosition) {
  int64_t elemBytes = getGSanBufferElemBytes(elemTy);
  GSanBufferOffsets offs =
      buildGSanBufferOffsets(b, loc, offsets, soffset, elemBytes);
  auto i64Ty = cast<RankedTensorType>(offs.bytes.getType());
  if (elemBytes <= 4 || !hints.splitDwords) {
    Value end;
    if (dwordPosition) {
      // Subtract the element's position before the unsigned extension, so a
      // dword whose voffset field crosses 2^32 still uses its first element's
      // field.
      Value dwordOffset =
          arith::SubIOp::create(b, loc, offs.voff, dwordPosition);
      Value dwordStart = arith::ExtUIOp::create(b, loc, i64Ty, dwordOffset);
      if (offs.soffBytes)
        dwordStart = arith::AddIOp::create(b, loc, dwordStart, offs.soffBytes);
      end =
          arith::AddIOp::create(b, loc, dwordStart, i64Splat(b, loc, i64Ty, 4));
    } else {
      // The bound never cuts a wide element (see splitDwords), so its first
      // dword decides whether it is accessed.
      end = arith::AddIOp::create(
          b, loc, offs.bytes,
          i64Splat(b, loc, i64Ty, std::min<int64_t>(elemBytes, 4)));
    }
    Value bound = buildGSanBufferBound(b, loc, i64Ty, base.numRecords);
    Value mask =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ule, end, bound);
    if (userMask)
      mask = arith::AndIOp::create(b, loc, userMask, mask);
    GSanBufferCheck check{
        buildGSanBufferPointers(b, loc, base.ptr, offs.bytes, elemTy), mask};
    setHints(check, hints);
    return {check};
  }

  // Dword pieces of consecutive elements are not contiguous, so they are
  // never merged.
  int rank = i64Ty.getRank();
  GSanBufferMergeHints pieceHints;
  pieceHints.contiguity.assign(rank, 1);
  pieceHints.divisibility.assign(rank, 1);
  pieceHints.constancy.assign(rank, 1);
  pieceHints.maskConstancy.assign(rank, 1);
  Value four = i64Splat(b, loc, i64Ty, 4);
  Value bound;
  SmallVector<GSanBufferCheck> checks;
  for (int64_t piece = 0; piece < elemBytes; piece += 4) {
    Value start = offs.bytes;
    if (piece)
      start = arith::AddIOp::create(
          b, loc, start, piece == 4 ? four : i64Splat(b, loc, i64Ty, piece));
    Value end = arith::AddIOp::create(b, loc, start, four);
    if (!bound)
      bound = buildGSanBufferBound(b, loc, i64Ty, base.numRecords);
    Value mask =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ule, end, bound);
    if (userMask)
      mask = arith::AndIOp::create(b, loc, userMask, mask);
    GSanBufferCheck check{
        buildGSanBufferPointers(b, loc, base.ptr, start, b.getI32Type()), mask};
    setHints(check, pieceHints);
    checks.push_back(check);
  }
  return checks;
}

} // namespace mlir::triton::amdgpu

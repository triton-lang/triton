#include "TritonAMDGPUTransforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "third_party/amd/include/Dialect/TritonAMDGPU/IR/Dialect.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/Transforms/GSanInstrumentHooks.h"
#include "llvm/ADT/TypeSwitch.h"

#include <numeric>

namespace mlir {

#define GEN_PASS_DEF_TRITONAMDGPUGSANINSTRUMENT
#include "TritonAMDGPUTransforms/Passes.h.inc"

namespace tt = mlir::triton;
namespace tti = mlir::triton::instrument;
namespace ttg = mlir::triton::gpu;
namespace amdgpu = mlir::triton::amdgpu;

namespace {

//===----------------------------------------------------------------------===//
// Rejection of operations GSan cannot check
//===----------------------------------------------------------------------===//

// Global-memory operations that GSan instruments (here, or in the shared
// GSan pass), plus operations whose global-memory effects are not user data
// accesses (debug output, GSan's own runtime calls). amdg.make_buffer_desc is
// pure, so it is never rejected.
bool isHandledByGSan(Operation *op) {
  if (isa<tt::LoadOp, tt::StoreOp, tt::AtomicRMWOp, tt::AtomicCASOp,
          tt::AtomicLoadOp, tt::AtomicStoreOp, tt::AtomicPollOp, tt::PrintOp,
          tt::AssertOp, ttg::AsyncCopyGlobalToLocalOp,
          amdgpu::AsyncCopyLocalToGlobalOp>(op))
    return true;
  if (isa<amdgpu::BufferLoadOp, amdgpu::BufferStoreOp,
          amdgpu::BufferAtomicRMWOp, amdgpu::BufferAtomicCASOp,
          amdgpu::BufferAtomicLoadOp, amdgpu::BufferAtomicStoreOp>(op))
    return true;
  if (isa<amdgpu::AsyncTDMCopyGlobalToLocalOp,
          amdgpu::AsyncTDMCopyLocalToGlobalOp,
          amdgpu::AsyncTDMFusedCopyGlobalToLocalOp, amdgpu::AsyncTDMGatherOp,
          amdgpu::AsyncTDMScatterOp>(op))
    return true;
  return isa<tt::instrument::TritonInstrumentDialect>(op->getDialect());
}

// Returns the kinds of memory an op reads or writes: global memory (data GSan
// must check) and/or an unspecified resource (e.g. non-pure inline assembly).
struct MemoryAccess {
  bool global = false;
  bool unknown = false;
};

MemoryAccess getMemoryAccess(Operation *op) {
  MemoryAccess access;
  // These access global memory but declare no memory effects.
  if (isa<amdgpu::MaskedLoadOp, amdgpu::MaskedStoreOp>(op)) {
    access.global = true;
    return access;
  }
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface)
    return access;
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  for (const MemoryEffects::EffectInstance &e : effects) {
    if (!isa<MemoryEffects::Read, MemoryEffects::Write>(e.getEffect()))
      continue;
    if (e.getResource() == tt::GlobalMemory::get())
      access.global = true;
    else if (e.getResource() == SideEffects::DefaultResource::get())
      access.unknown = true;
  }
  return access;
}

// Reports an error for each operation GSan cannot check, and a warning for
// each operation whose memory accesses GSan cannot see.
LogicalResult rejectUnsupported(ModuleOp mod) {
  bool failed = false;
  mod.walk([&](Operation *op) {
    if (isa<ttg::WarpSpecializeOp>(op)) {
      op->emitError("GSan on AMD does not support warp specialization");
      failed = true;
      return;
    }
    if (isHandledByGSan(op))
      return;
    MemoryAccess access = getMemoryAccess(op);
    if (access.global) {
      op->emitError("GSan on AMD cannot check global-memory operation '")
          << op->getName()
          << "'; it would escape race detection (GSan instruments only "
             "supported loads, stores, atomics, direct async copies, "
             "and TDM copies on AMD)";
      failed = true;
    } else if (access.unknown) {
      op->emitWarning("GSan cannot see memory accesses of '")
          << op->getName() << "'; any global-memory access it makes is "
          << "not race-checked";
    }
  });
  return failure(failed);
}

//===----------------------------------------------------------------------===//
// Buffer op footprint
//===----------------------------------------------------------------------===//

// Element i of a buffer op accesses the bytes at
//   base + elemBytes * (zext(offsets[i]) + zext(soffset))
// The hardware treats both offset fields as unsigned, so a negative offset
// does not cancel a positive soffset. No dword past the bound is accessed.
// When the bound cuts a multi-dword access, hardware may also drop some of its
// in-bounds dwords (gfx1250 drops at least the last one); GSan checks every
// in-bounds dword, so it may over-report there but does not miss accessed
// bytes.
//
// The lowering multiplies each field by elemBytes in i32, so a byte offset of
// 2^32 or more wraps and may land in bounds. GSan treats such elements as out
// of bounds; only kernels that already access unintended memory reach this.
//
// A masked-off element gets an out-of-bounds offset in the lowering, so it
// accesses no memory either. The stride, cache policy, and (non-atomic) scope
// of a buffer op affect neither which bytes are accessed nor synchronization.

// The global base pointer, bound, and element type of a buffer op. A null
// `numRecords` is the bound of a pointer base, kDefaultBufferSizeBytes.
struct BufferBase {
  Value ptr;
  Value numRecords;
  Type elemTy;
};

// The base and bound of the buffer op `op` with pointer or descriptor operand
// `base`, or an error. A descriptor is traced only to an amdg.make_buffer_desc
// that defines it directly: block arguments (function arguments, loop-carried
// values) and values chosen at run time have no single known base and bound.
FailureOr<BufferBase> getBufferBase(Operation *op, Value base) {
  BufferBase result;
  result.elemTy = amdgpu::getBufferElementType(base.getType());
  if (isa<tt::PointerType>(base.getType())) {
    result.ptr = base;
  } else if (auto makeDesc = base.getDefiningOp<amdgpu::MakeBufferDescOp>()) {
    result.ptr = makeDesc.getBase();
    result.numRecords = makeDesc.getNumRecords();
  } else {
    return op->emitError(
        "GSan cannot find the amdg.make_buffer_desc of the buffer descriptor; "
        "it must be built in the same function (not passed as an argument, "
        "loop-carried, or selected), so that GSan knows its base and bound");
  }
  if (!result.elemTy.isIntOrFloat() &&
      !isa<tt::PackedFloat4E2M1Type>(result.elemTy))
    return op->emitError("GSan cannot check a buffer op on elements of type ")
           << result.elemTy;
  return result;
}

// The byte offsets of a buffer op's elements relative to its base, as an i64
// tensor: elemBytes * (zext(offsets) + zext(soffset)).
Value buildBufferByteOffsets(OpBuilder &b, Location loc, Value offsets,
                             Value soffset, int64_t elemBytes) {
  auto i64Ty = cast<RankedTensorType>(offsets.getType()).clone(b.getI64Type());
  Value elems = arith::ExtUIOp::create(b, loc, i64Ty, offsets);
  if (soffset) {
    Value soff;
    if (isa<RankedTensorType>(soffset.getType())) {
      soff = arith::ExtUIOp::create(b, loc, i64Ty, soffset);
    } else {
      soff = tt::SplatOp::create(
          b, loc, i64Ty,
          arith::ExtUIOp::create(b, loc, b.getI64Type(), soffset));
    }
    elems = arith::AddIOp::create(b, loc, soff, elems);
  }
  Value elemBytesTensor = arith::ConstantOp::create(
      b, loc, DenseElementsAttr::get(i64Ty, b.getI64IntegerAttr(elemBytes)));
  return arith::MulIOp::create(b, loc, elems, elemBytesTensor);
}

// The bound of `base` as an i64 tensor of type `i64Ty`.
Value buildBufferBound(OpBuilder &b, Location loc, RankedTensorType i64Ty,
                       const BufferBase &base) {
  if (!base.numRecords)
    return arith::ConstantOp::create(
        b, loc,
        DenseElementsAttr::get(
            i64Ty, b.getI64IntegerAttr(amdgpu::kDefaultBufferSizeBytes)));
  Value numRecords64 =
      arith::ExtUIOp::create(b, loc, b.getI64Type(), base.numRecords);
  return tt::SplatOp::create(b, loc, i64Ty, numRecords64);
}

// The mask of the accesses at the i64 tensor of byte offsets `start`, whose
// byte lengths are the i64 tensor `accessBytes`, that end within `bound`
// (from buildBufferBound) and have `userMask` set (if it is non-null).
Value buildInBoundsMask(OpBuilder &b, Location loc, Value start,
                        Value accessBytes, Value bound, Value userMask) {
  Value end = arith::AddIOp::create(b, loc, start, accessBytes);
  Value mask =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ule, end, bound);
  if (userMask)
    mask = arith::AndIOp::create(b, loc, userMask, mask);
  return mask;
}

// Pointers to `elemTy` at `basePtr` plus the i64 tensor `bytes`.
Value buildBufferPointers(OpBuilder &b, Location loc, Value basePtr,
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

// The checked addresses of a buffer access, and the mask of the elements it
// actually accesses.
struct BufferCheck {
  Value ptr;
  Value mask;
};

// The check of whole elements of `base` at the i64 tensor of byte offsets
// `bytes`, accessed if their first `accessBytes` bytes are within the bound
// and `userMask` (if it is non-null) is set.
BufferCheck buildElementCheck(OpBuilder &b, Location loc,
                              const BufferBase &base, Value bytes,
                              int64_t accessBytes, Value userMask) {
  auto i64Ty = cast<RankedTensorType>(bytes.getType());
  Value accessBytesTensor = arith::ConstantOp::create(
      b, loc, DenseElementsAttr::get(i64Ty, b.getI64IntegerAttr(accessBytes)));
  Value mask =
      buildInBoundsMask(b, loc, bytes, accessBytesTensor,
                        buildBufferBound(b, loc, i64Ty, base), userMask);
  return {buildBufferPointers(b, loc, base.ptr, bytes, base.elemTy), mask};
}

//===----------------------------------------------------------------------===//
// Buffer loads, stores, and direct async copies
//===----------------------------------------------------------------------===//

// AxisInfo hints for the addresses and mask of a buffer access check.
//
// GSan merges a run of elements into one access (required for 16-byte shadow
// pools) only if axis analysis proves the addresses contiguous and aligned and
// the mask constant over the run. The analysis cannot see through the
// byte-offset reconstruction, so the facts are derived from the original
// operands and always attached as hints.
//
// Zero extension breaks contiguity where an offset field steps from -1 to 0,
// so addresses are contiguous over a run if each varying field starts it at a
// multiple of the run's length. The in-bounds mask is constant over a run
// if its start and num_records are both multiples of the run's byte length.
// GSan assumes the default bound of a pointer base (2^31 - 2) never cuts a
// run, since pointer-based buffer ops do not reach it.
struct MergeHints {
  SmallVector<int32_t> contiguity, divisibility, constancy, maskConstancy;
  // Whether the bound may cut an element wider than a dword, which must then
  // be checked per dword.
  bool splitDwords = false;

  // Hints of 1, which allow no merging.
  explicit MergeHints(int rank)
      : contiguity(rank, 1), divisibility(rank, 1), constancy(rank, 1),
        maskConstancy(rank, 1) {}
};

// The hints for an access of `base` at `offsets` and `soffset` under `mask`.
// Without analysis facts, every hint is 1.
MergeHints computeMergeHints(tt::ModuleAxisInfoAnalysis &axisInfo,
                             const BufferBase &base, Value offsets,
                             Value soffset, Value mask) {
  int64_t elemBytes = amdgpu::getBufferOpElemBytes(base.elemTy);
  int rank = cast<RankedTensorType>(offsets.getType()).getRank();
  MergeHints hints(rank);

  const tt::AxisInfo *baseInfo = axisInfo.getAxisInfo(base.ptr);
  const tt::AxisInfo *offInfo = axisInfo.getAxisInfo(offsets);
  const tt::AxisInfo *soffInfo =
      soffset ? axisInfo.getAxisInfo(soffset) : nullptr;
  const tt::AxisInfo *maskInfo = mask ? axisInfo.getAxisInfo(mask) : nullptr;
  const tt::AxisInfo *numRecordsInfo =
      base.numRecords ? axisInfo.getAxisInfo(base.numRecords) : nullptr;
  // Byte offsets are multiples of elemBytes, so a bound that is also a
  // multiple of elemBytes never cuts an element.
  hints.splitDwords =
      elemBytes > 4 && base.numRecords &&
      (!numRecordsInfo || numRecordsInfo->getDivisibility(0) % elemBytes != 0);
  if (!baseInfo || !offInfo || (soffset && !soffInfo) || (mask && !maskInfo) ||
      (base.numRecords && !numRecordsInfo))
    return hints;

  constexpr int64_t kMaxDivisibility = int64_t(1) << 30;
  // The byte divisibility of an offset field whose divisibility is `div`,
  // capped so that hints fit in i32.
  auto byteDivisibility = [&](int64_t div) {
    return elemBytes * std::min<int64_t>(div, kMaxDivisibility / elemBytes);
  };
  bool tensorSoffset = soffset && isa<RankedTensorType>(soffset.getType());
  for (int d = 0; d < rank; ++d) {
    int64_t contig = offInfo->getContiguity(d);
    int64_t constancy = offInfo->getConstancy(d);
    // Divisibility in bytes of the offsets field at the start of each run,
    // and of the whole byte offset (both fields).
    int64_t offDiv = byteDivisibility(offInfo->getDivisibility(d));
    int64_t startDiv = offDiv;
    // Divisibility of the fields that vary along a run.
    int64_t varyingDiv = offDiv;
    if (soffset) {
      startDiv = std::gcd(startDiv, byteDivisibility(soffInfo->getDivisibility(
                                        tensorSoffset ? d : 0)));
    }
    if (tensorSoffset) {
      // The same rules as AxisInfo uses for an addition.
      contig = std::max(std::gcd(contig, soffInfo->getConstancy(d)),
                        std::gcd(constancy, soffInfo->getContiguity(d)));
      constancy = std::gcd(constancy, soffInfo->getConstancy(d));
      varyingDiv = startDiv;
    }
    // A run whose varying fields start at a multiple of its length does not
    // step from -1 to 0 inside it.
    contig = std::max<int64_t>(1, std::min(contig, varyingDiv / elemBytes));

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

DenseIntElementsAttr getHintAttr(MLIRContext *ctx, ArrayRef<int32_t> values) {
  auto ty = RankedTensorType::get({static_cast<int64_t>(values.size())},
                                  IntegerType::get(ctx, 32));
  return DenseIntElementsAttr::get(ty, values);
}

// Attaches `hints` to the ops defining the checked pointers `ptr` and `mask`.
void setHints(Value ptr, Value mask, const MergeHints &hints) {
  MLIRContext *ctx = ptr.getContext();
  Operation *ptrOp = ptr.getDefiningOp();
  ptrOp->setDiscardableAttr("tt.contiguity",
                            getHintAttr(ctx, hints.contiguity));
  ptrOp->setDiscardableAttr("tt.divisibility",
                            getHintAttr(ctx, hints.divisibility));
  ptrOp->setDiscardableAttr("tt.constancy", getHintAttr(ctx, hints.constancy));
  mask.getDefiningOp()->setDiscardableAttr(
      "tt.constancy", getHintAttr(ctx, hints.maskConstancy));
}

// Checks the global accesses of a buffer load or store before it. Elements
// wider than a dword are checked per dword if the bound may cut them (see
// MergeHints::splitDwords); otherwise each is checked whole.
LogicalResult instrumentBufferAccess(Operation *op, Value base, Value offsets,
                                     Value soffset, Value userMask,
                                     bool isStore,
                                     tt::ModuleAxisInfoAnalysis &axisInfo) {
  auto bufferBase = getBufferBase(op, base);
  if (failed(bufferBase))
    return failure();
  int64_t elemBytes = amdgpu::getBufferOpElemBytes(bufferBase->elemTy);
  MergeHints hints =
      computeMergeHints(axisInfo, *bufferBase, offsets, soffset, userMask);

  OpBuilder b(op);
  Location loc = op->getLoc();
  Value bytes = buildBufferByteOffsets(b, loc, offsets, soffset, elemBytes);
  if (elemBytes <= 4 || !hints.splitDwords) {
    // The bound never cuts a wide element (see splitDwords), so its first
    // dword decides whether it is accessed.
    BufferCheck check = buildElementCheck(
        b, loc, *bufferBase, bytes, std::min<int64_t>(elemBytes, 4), userMask);
    setHints(check.ptr, check.mask, hints);
    tti::ExperimentalGSanTensorAccessOp::create(b, loc, check.ptr, check.mask,
                                                isStore);
    return success();
  }

  // Dword pieces of consecutive elements are not contiguous, so they are
  // never merged.
  auto i64Ty = cast<RankedTensorType>(bytes.getType());
  auto i64Splat = [&](int64_t value) -> Value {
    return arith::ConstantOp::create(
        b, loc, DenseElementsAttr::get(i64Ty, b.getI64IntegerAttr(value)));
  };
  Value bound = buildBufferBound(b, loc, i64Ty, *bufferBase);
  MergeHints pieceHints(i64Ty.getRank());
  Value four = i64Splat(4);
  for (int64_t piece = 0; piece < elemBytes; piece += 4) {
    Value start = bytes;
    if (piece)
      start = arith::AddIOp::create(b, loc, start,
                                    piece == 4 ? four : i64Splat(piece));
    Value mask = buildInBoundsMask(b, loc, start, four, bound, userMask);
    Value ptr =
        buildBufferPointers(b, loc, bufferBase->ptr, start, b.getI32Type());
    setHints(ptr, mask, pieceHints);
    tti::ExperimentalGSanTensorAccessOp::create(b, loc, ptr, mask, isStore);
  }
  return success();
}

//===----------------------------------------------------------------------===//
// TDM copies
//===----------------------------------------------------------------------===//

// Checks the logical footprint of a TDM copy before it.
void instrumentTDM(Operation *op) {
  OpBuilder builder(op);
  Value zero = arith::ConstantIntOp::create(builder, op->getLoc(), 0, 32);
  auto rectangular = [&](Value desc, bool isStore) {
    auto descTy = cast<tt::TensorDescType>(desc.getType());
    SmallVector<Value> coords(descTy.getShape().size(), zero);
    // Positioned descriptors retain dynamic address, bounds and predicate.
    tti::ExperimentalGSanTensorDescAccessOp::create(
        builder, op->getLoc(), desc, coords, /*offsets=*/ValueRange{},
        /*result=*/Value{}, /*pred=*/Value{}, isStore);
  };
  auto indexed = [&](Value desc, Value indices, bool isStore) {
    auto ty = cast<RankedTensorType>(indices.getType());
    if (ty.getElementType().isInteger(16))
      indices = arith::ExtUIOp::create(builder, op->getLoc(),
                                       ty.clone(builder.getI32Type()), indices);
    tti::ExperimentalGSanIndexedTensorDescAccessOp::create(
        builder, op->getLoc(), desc, indices, zero, Value{}, isStore);
  };
  if (auto fused = dyn_cast<amdgpu::AsyncTDMFusedCopyGlobalToLocalOp>(op)) {
    // Each member is a full logical transfer, regardless of its issue warps.
    for (Value desc : fused.getDescs())
      rectangular(desc, false);
  } else if (auto gather = dyn_cast<amdgpu::AsyncTDMGatherOp>(op)) {
    indexed(gather.getDesc(), gather.getSrcRowIndices(), false);
  } else if (auto scatter = dyn_cast<amdgpu::AsyncTDMScatterOp>(op)) {
    indexed(scatter.getDesc(), scatter.getDstRowIndices(), true);
  } else {
    rectangular(op->getOperand(0),
                isa<amdgpu::AsyncTDMCopyLocalToGlobalOp>(op));
  }
}

//===----------------------------------------------------------------------===//
// Buffer atomics
//===----------------------------------------------------------------------===//

// Builds the access of the buffer atomic `op`, or fails with an error.
// Atomic replacements must access the entire element or none of it. gfx1250
// drops the whole element, so use its full bound.
FailureOr<BufferCheck> buildAtomicAccess(OpBuilder &b, Operation *op,
                                         Value base, Value offsets,
                                         Value soffset, Value userMask) {
  auto bufferBase = getBufferBase(op, base);
  if (failed(bufferBase))
    return failure();
  Location loc = op->getLoc();
  int64_t elemBytes = amdgpu::getBufferOpElemBytes(bufferBase->elemTy);
  Value bytes = buildBufferByteOffsets(b, loc, offsets, soffset, elemBytes);
  return buildElementCheck(b, loc, *bufferBase, bytes, elemBytes, userMask);
}

// Replaces the buffer atomic `op` with a GSan atomic, which performs the user
// atomic itself (as a global atomic).
LogicalResult instrumentAtomic(Operation *op) {
  OpBuilder b(op);
  Location loc = op->getLoc();
  // Inherent attributes such as the operand segment sizes belong to the buffer
  // op and are not copied. A dropped (masked-off or out-of-bounds) element of
  // a buffer atomic reads zero on the hardware, while a GSan atomic leaves it
  // undefined, so results are selected to keep that behavior.
  auto replaceWithResult = [&](Operation *newOp, Value mask) {
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    if (op->getNumResults() == 0) {
      op->erase();
      return;
    }
    Value result = newOp->getResult(0);
    Value zero = arith::ConstantOp::create(
        b, loc, cast<TypedAttr>(b.getZeroAttr(result.getType())));
    result = arith::SelectOp::create(b, loc, mask, result, zero);
    op->getResult(0).replaceAllUsesWith(result);
    op->erase();
  };
  if (auto rmw = dyn_cast<amdgpu::BufferAtomicRMWOp>(op)) {
    auto access = buildAtomicAccess(b, op, rmw.getPtr(), rmw.getOffsets(),
                                    rmw.getSoffset(), rmw.getMask());
    if (failed(access))
      return failure();
    replaceWithResult(tti::ExperimentalGSanAtomicRMWOp::create(
                          b, loc, rmw.getType(), rmw.getAtomicRmwOp(),
                          access->ptr, rmw.getValue(), access->mask,
                          rmw.getSem(), rmw.getScope()),
                      access->mask);
    return success();
  }
  if (auto cas = dyn_cast<amdgpu::BufferAtomicCASOp>(op)) {
    // Buffer CAS has no user mask, but its out-of-bounds lanes still must
    // not access memory.
    auto access = buildAtomicAccess(b, op, cas.getPtr(), cas.getOffsets(),
                                    cas.getSoffset(), /*userMask=*/Value());
    if (failed(access))
      return failure();
    replaceWithResult(tti::ExperimentalGSanAtomicCASOp::create(
                          b, loc, cas.getType(), access->ptr, cas.getCmp(),
                          cas.getVal(), access->mask, cas.getSem(),
                          cas.getScope()),
                      access->mask);
    return success();
  }
  if (auto atomicLoad = dyn_cast<amdgpu::BufferAtomicLoadOp>(op)) {
    auto access =
        buildAtomicAccess(b, op, atomicLoad.getPtr(), atomicLoad.getOffsets(),
                          atomicLoad.getSoffset(), atomicLoad.getMask());
    if (failed(access))
      return failure();
    // Buffer atomic loads read zero in dropped lanes.
    replaceWithResult(tti::ExperimentalGSanAtomicLoadOp::create(
                          b, loc, atomicLoad.getType(), access->ptr,
                          access->mask, atomicLoad.getSem(),
                          atomicLoad.getScope()),
                      access->mask);
    return success();
  }
  auto atomicStore = cast<amdgpu::BufferAtomicStoreOp>(op);
  auto access =
      buildAtomicAccess(b, op, atomicStore.getPtr(), atomicStore.getOffsets(),
                        atomicStore.getSoffset(), atomicStore.getMask());
  if (failed(access))
    return failure();
  replaceWithResult(tti::ExperimentalGSanAtomicStoreOp::create(
                        b, loc, access->ptr, atomicStore.getValue(),
                        access->mask, atomicStore.getSem(),
                        atomicStore.getScope()),
                    access->mask);
  return success();
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct TritonAMDGPUGSanInstrumentPass
    : impl::TritonAMDGPUGSanInstrumentBase<TritonAMDGPUGSanInstrumentPass> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    // Instrumentation would only add errors about operations that are
    // rejected anyway.
    if (failed(rejectUnsupported(mod)))
      return signalPassFailure();

    SmallVector<Operation *> accesses, atomics;
    mod.walk([&](Operation *op) {
      if (isa<amdgpu::BufferLoadOp, amdgpu::BufferStoreOp,
              amdgpu::AsyncCopyLocalToGlobalOp,
              amdgpu::AsyncTDMCopyGlobalToLocalOp,
              amdgpu::AsyncTDMCopyLocalToGlobalOp,
              amdgpu::AsyncTDMFusedCopyGlobalToLocalOp,
              amdgpu::AsyncTDMGatherOp, amdgpu::AsyncTDMScatterOp>(op))
        accesses.push_back(op);
      else if (isa<amdgpu::BufferAtomicRMWOp, amdgpu::BufferAtomicCASOp,
                   amdgpu::BufferAtomicLoadOp, amdgpu::BufferAtomicStoreOp>(op))
        atomics.push_back(op);
    });
    if (accesses.empty() && atomics.empty())
      return;

    // Loads, stores, and copies keep their operands, so the analysis of the
    // unmodified module serves all of them. Atomics, which are replaced, are
    // instrumented last and need no analysis.
    tt::ModuleAxisInfoAnalysis axisInfo(mod);
    bool failed = false;
    for (Operation *op : accesses) {
      LogicalResult result =
          TypeSwitch<Operation *, LogicalResult>(op)
              .Case([&](amdgpu::BufferLoadOp load) {
                return instrumentBufferAccess(op, load.getPtr(),
                                              load.getOffsets(),
                                              load.getSoffset(), load.getMask(),
                                              /*isStore=*/false, axisInfo);
              })
              .Case([&](amdgpu::BufferStoreOp store) {
                return instrumentBufferAccess(
                    op, store.getPtr(), store.getOffsets(), store.getSoffset(),
                    store.getMask(), /*isStore=*/true, axisInfo);
              })
              .Case([&](amdgpu::AsyncCopyLocalToGlobalOp copy) {
                OpBuilder b(copy);
                tti::ExperimentalGSanTensorAccessOp::create(
                    b, copy.getLoc(), copy.getDst(), copy.getMask(),
                    /*isStore=*/true);
                return success();
              })
              .Default([&](Operation *op) {
                instrumentTDM(op);
                return success();
              });
      if (::mlir::failed(result))
        failed = true;
    }
    for (Operation *op : atomics) {
      if (::mlir::failed(instrumentAtomic(op)))
        failed = true;
    }
    if (failed)
      signalPassFailure();
  }
};

//===----------------------------------------------------------------------===//
// Hooks for the shared GSan instrumentation pass
//===----------------------------------------------------------------------===//

class AMDGSanInstrumentHooks : public tti::GSanInstrumentHooks {
public:
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<amdgpu::TritonAMDGPUDialect>();
  }

  bool clusterBarriersAcquire() const override { return false; }

  // Cluster barriers only synchronize execution, so `relaxed` changes
  // nothing. As in the cluster barriers of the LLVM lowering, a workgroup
  // barrier first keeps a fast warp from passing two cluster signals while
  // other warps have not reached the first one.
  void createClusterBarrier(OpBuilder &builder, Location loc,
                            bool /*relaxed*/) const override {
    ttg::BarrierOp::create(builder, loc, ttg::AddrSpace::None);
    amdgpu::ClusterBarrierArriveOp::create(builder, loc);
    amdgpu::ClusterBarrierWaitOp::create(builder, loc);
  }
};

} // namespace

void registerGSanAMDHooks() {
  tti::registerGSanInstrumentHooks(
      "amd", [] { return std::make_unique<AMDGSanInstrumentHooks>(); });
}

} // namespace mlir

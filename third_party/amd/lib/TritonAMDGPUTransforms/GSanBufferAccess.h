#ifndef TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTRANSFORMS_GSANBUFFERACCESS_H_
#define TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTRANSFORMS_GSANBUFFERACCESS_H_

// The global memory footprint of AMD buffer ops, for GSan instrumentation.
//
// Element i of a buffer op accesses the bytes at
//   base + zext(voff[i]) + zext(soff)
// where voff = elemBytes * offsets and soff = elemBytes * soffset each wrap
// in i32 (BufferEmitter multiplies them independently) and the hardware adds
// the two unsigned fields without wrapping their sum. No dword past the bound,
// zext(voff) + zext(soff) + 4 > zext(num_records), is accessed. When the bound
// cuts a multi-dword access, hardware may also drop some of its in-bounds
// dwords (gfx1250 drops at least the last one); GSan checks every in-bounds
// dword, so it may over-report there but does not miss accessed bytes.

#include "mlir/IR/Builders.h"
#include "triton/Analysis/AxisInfo.h"

namespace mlir::triton::amdgpu {

// The global base pointer and bound of a buffer op. A null `numRecords` is
// the bound of a pointer base, kDefaultBufferSizeBytes.
struct GSanBufferBase {
  Value ptr;
  Value numRecords;
};

// The base and bound of a buffer op's pointer or descriptor operand. A
// descriptor is traced only to an amdg.make_buffer_desc that defines it
// directly: block arguments (function arguments, loop-carried values) and
// values chosen at run time have no single known base and bound.
FailureOr<GSanBufferBase> findGSanBufferBase(Value base);

// The bytes per buffer op element (one for packed FP4).
int64_t getGSanBufferElemBytes(Type elemTy);

// Byte offsets of a buffer op's elements relative to its base.
struct GSanBufferOffsets {
  // elemBytes * offsets, wrapped in i32.
  Value voff;
  // zext(elemBytes * soffset) as an i64 tensor, or null without soffset.
  Value soffBytes;
  // zext(voff) + soffBytes, as an i64 tensor.
  Value bytes;
};
GSanBufferOffsets buildGSanBufferOffsets(OpBuilder &b, Location loc,
                                         Value offsets, Value soffset,
                                         int64_t elemBytes);

Value buildGSanBufferBound(OpBuilder &b, Location loc, RankedTensorType i64Ty,
                           Value numRecords);

Value buildGSanI64Splat(OpBuilder &b, Location loc, RankedTensorType i64Ty,
                        int64_t value);

// The mask of the accesses at the i64 tensor of byte offsets `start`, whose
// byte lengths are the i64 tensor `accessBytes`, that end within `bound`
// (from buildGSanBufferBound) and have `userMask` set (if it is non-null).
Value buildInBoundsMask(OpBuilder &b, Location loc, Value start,
                        Value accessBytes, Value bound, Value userMask);

// Pointers to `elemTy` at `basePtr` plus the i64 tensor `bytes`.
Value buildGSanBufferPointers(OpBuilder &b, Location loc, Value basePtr,
                              Value bytes, Type elemTy);

// AxisInfo hints for the addresses and mask of a buffer access check.
//
// GSan merges a run of elements into one access (required for 16-byte shadow
// pools) only if axis analysis proves the addresses contiguous and aligned and
// the mask constant over the run. The analysis cannot see through the wrapping
// byte-offset reconstruction, so the facts are derived from the original
// operands and always attached as hints.
//
// Addresses are contiguous over a run if each offset field starts it at a
// multiple of the run's byte length, so neither field wraps inside it. The
// in-bounds mask is constant over a run if its start and num_records are both
// multiples of the run's byte length. GSan assumes the default bound of a
// pointer base (2^31 - 2) never cuts a run, since pointer-based buffer ops do
// not reach it.
struct GSanBufferMergeHints {
  SmallVector<int32_t> contiguity, divisibility, constancy, maskConstancy;
  // Whether the bound may cut an element wider than a dword, which must then
  // be checked per dword.
  bool splitDwords = false;
};

// The hints for an access whose elements are `elemBytes` wide. Without
// analysis facts, every hint is 1.
GSanBufferMergeHints
computeGSanBufferMergeHints(ModuleAxisInfoAnalysis &axisInfo,
                            GSanBufferBase base, Value offsets, Value soffset,
                            Value mask, int64_t elemBytes);

// A GSan check: pointers to the checked elements, and the mask of the elements
// actually accessed.
struct GSanBufferCheck {
  Value ptr;
  Value mask;
};

// The checks for a buffer load or store, with `hints` attached. Elements wider
// than a dword are checked per dword if `hints.splitDwords`; otherwise the
// bound never cuts them, and each is checked whole.
SmallVector<GSanBufferCheck>
buildGSanBufferChecks(OpBuilder &b, Location loc, GSanBufferBase base,
                      Value offsets, Value soffset, Value userMask, Type elemTy,
                      const GSanBufferMergeHints &hints);

} // namespace mlir::triton::amdgpu

#endif // TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTRANSFORMS_GSANBUFFERACCESS_H_

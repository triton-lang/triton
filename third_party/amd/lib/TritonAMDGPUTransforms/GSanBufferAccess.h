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
// the bound of a pointer base, kDefaultBufferNumRecords.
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

// zext(num_records) splat to `i64Ty`.
Value buildGSanBufferBound(OpBuilder &b, Location loc, RankedTensorType i64Ty,
                           Value numRecords);

// Pointers to `elemTy` at `basePtr` plus the i64 tensor `bytes`.
Value buildGSanBufferPointers(OpBuilder &b, Location loc, Value basePtr,
                              Value bytes, Type elemTy);

// AxisInfo hints for the addresses and mask of a buffer access check.
//
// GSan merges a run of checked elements into one access only if the axis
// analysis proves the addresses contiguous and aligned and the mask constant
// over the run; it must merge to check 16-byte shadow pools, which require
// whole 16-byte accesses. The analysis cannot see through the wrapping
// byte-offset reconstruction, so these facts are derived from the buffer
// op's operands, before any rewriting, and attached as hints. They are
// always attached, so that the analysis never derives facts on its own that
// ignore the i32 wrap.
struct GSanBufferMergeHints {
  SmallVector<int32_t> contiguity, divisibility, constancy, maskConstancy;
  // Whether the bound may cut an element wider than a dword, which must then
  // be checked per dword.
  bool splitDwords = false;
};

// The hints for an access whose elements are `elemBytes` wide. Without
// analysis facts, every hint is 1.
//
// The addresses of a run are contiguous only if no offset field wraps inside
// it, which holds when each field starts the run at a multiple of the run's
// byte length. The in-bounds mask is constant over a run if both the run's
// start and num_records are multiples of the run's byte length: then the
// bound never cuts the run. The default bound of a pointer base is treated as
// never cutting a run: that would need a run straddling byte offset 2^31 - 2,
// which pointer-based buffer ops (converted from loads and stores whose
// offsets fit the buffer) do not reach. GSan accepts this approximation.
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

// The checks for a buffer load, store, or copy from global memory, with
// `hints` attached. Elements wider than a dword are checked per dword if
// `hints.splitDwords`; otherwise the bound never cuts them, and each is
// checked whole. A sub-dword element issued as part of a whole dword, whose
// bound the hardware checks for the dword, is given its byte position in the
// dword by the i32 tensor `dwordPosition`.
SmallVector<GSanBufferCheck>
buildGSanBufferChecks(OpBuilder &b, Location loc, GSanBufferBase base,
                      Value offsets, Value soffset, Value userMask, Type elemTy,
                      const GSanBufferMergeHints &hints,
                      Value dwordPosition = {});

} // namespace mlir::triton::amdgpu

#endif // TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTRANSFORMS_GSANBUFFERACCESS_H_

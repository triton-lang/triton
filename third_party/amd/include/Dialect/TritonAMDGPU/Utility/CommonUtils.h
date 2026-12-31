#ifndef TRITON_THIRD_PARTY_AMD_INCLUDE_DIALECT_TRITONAMDGPU_UTILITY_COMMONUTILS_H_
#define TRITON_THIRD_PARTY_AMD_INCLUDE_DIALECT_TRITONAMDGPU_UTILITY_COMMONUTILS_H_

#include "Dialect/TritonAMDGPU/IR/TargetFeatures.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "triton/Tools/LinearLayout.h"

namespace mlir::triton::AMD {
using ElemLocationKey = SmallVector<std::pair<StringAttr, int32_t>>;

// Build element coordinates for a given register ID.
// All other hardware dimensions (lane, warp, block) are set to 0.
ElemLocationKey getElemCoordinatesFromRegisters(LinearLayout ll, unsigned regId,
                                                MLIRContext *ctx);

// Extract register ID from element coordinates.
// Returns std::nullopt if non-register dimensions are non-zero.
std::optional<int> getRegFromCoordinates(LinearLayout ll,
                                         ElemLocationKey coordinates,
                                         MLIRContext *ctx);

// Checks for lowering a local_load to a transposing LDS load (ds_read_tr /
// ds_load_tr). They are shared by the lowering and by passes that pick
// layouts for it, so that both agree on when the instruction can be used.

// Whether the shared memory buffer `srcTy`, holding `bitWidth`-bit elements,
// can be read with the transposing load described by `params`.
bool canUseDsReadTrOnSource(
    gpu::MemDescType srcTy,
    const amdgpu::TargetFeatures::LDSTransLoadParams &params,
    unsigned bitWidth);

// Divides the instruction tile (`params.tileSize` lanes reading contiguous
// offsets) off the left of `cvt`, a layout from (register, lane, warp) to
// shared memory offset. `maskSpanAffineOffset` is the subview offset mask in
// elements of the instruction's bit width. Returns the remaining layout, or
// nullopt if the transposing load can't produce `cvt`.
std::optional<LinearLayout>
divideByDsReadTrTile(const LinearLayout &cvt,
                     const amdgpu::TargetFeatures::LDSTransLoadParams &params,
                     uint64_t maskSpanAffineOffset);

} // namespace mlir::triton::AMD

#endif // TRITON_THIRD_PARTY_AMD_INCLUDE_DIALECT_TRITONAMDGPU_UTILITY_COMMONUTILS_H_

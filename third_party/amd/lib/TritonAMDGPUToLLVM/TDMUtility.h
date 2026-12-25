#ifndef TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_TDMUTILITY_H_
#define TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_TDMUTILITY_H_

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/IR/Operation.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include <optional>

namespace mlir::LLVM::AMD {

// TDM descriptor groups (lowering-pass-only; the MLIR-visible struct stays
// flat {i32 x N} to match the host-side TDMDescriptor in driver.c):
//   groups[0]/[1]: <4 x i32> / <8 x i32> (always)
//   groups[2]/[3]: <4 x i32> each (3D-5D only)
// Size is 2 (1D-2D) or 4 (3D-5D); see unpackTDMDescriptor.

// Unpack the flat {i32 x 12/20} descriptor struct (from convertTensorDescType
// / host-side TDMDescriptor in driver.c) into 2 or 4 vector groups for
// emitTDMLoadStore / emitTDMGatherScatter / emitTDMPrefetch.
SmallVector<Value> unpackTDMDescriptor(RewriterBase &rewriter, Location loc,
                                       Value descStruct);

// Inverse of unpackTDMDescriptor: 2/4 vector groups back to 12/20 scalars.
SmallVector<Value> scalarizeTDMDescriptor(RewriterBase &rewriter, Location loc,
                                          ArrayRef<Value> vectors);

std::tuple<Value, SmallVector<Value>, SmallVector<Value>>
decodeTDMDescriptorFull(RewriterBase &rewriter, Location loc,
                        ArrayRef<Value> groups, size_t numDims);

// Updates TDM descriptor fields in place.
// Mirrors the parameter semantics of `amdg.update_tensor_descriptor`.
//
// - addOffsets (incremental): bumps global_addr by
//   sum(addOffsets[i]*stride[i]) scaled by element size.  Empty = skip.
// - setBounds  (rewrite):     overwrites tensor_dim absolutely.  Empty = skip.
// - pred       (rewrite):     overwrites pred.  Null = skip.
// - clampBounds: when true, also shrink tensor_dim by addOffsets
//                (tensor_dim[d] = max(0, tensor_dim[d] - addOffsets[d]); a
//                negative offset yields a zero extent) to derive the OOB extent
//                of the advanced tile.  Requires addOffsets; mutually exclusive
//                with setBounds.
//
// The LDS address and the TDM barrier are intentionally NOT descriptor fields:
// they are op-level operands on the async_tdm_copy ops (the LDS address is
// re-stamped per warp from the copy's destination; the barrier is paired with
// mbarrier_wait via SSA).
//
// `groups` is 2 (1D-2D) or 4 (3D-5D) vector entries, updated in place.
// addOffsets/setBounds are in Triton dim order (index 0 = outermost).
void updateTensorDescriptor(RewriterBase &rewriter, Location loc,
                            Type elementType, ArrayRef<int64_t> blockShape,
                            MutableArrayRef<Value> groups,
                            ArrayRef<Value> addOffsets,
                            ArrayRef<Value> setBounds, Value pred,
                            bool clampBounds = false);

// Create the base TDM descriptor from tensor metadata: global base pointer,
// tensor shape, strides, and padding.  Fields that depend on a particular TDM
// operation (pred, LDS address, barrier, tile_dim*) are filled later by the
// per-op descriptor fillers.  Returns 2 vector groups for 1D-2D, 4 for 3D-5D.
SmallVector<Value> createTDMDescriptor(RewriterBase &rewriter, Location loc,
                                       const LLVMTypeConverter *typeConverter,
                                       Type elementType, size_t numDims,
                                       unsigned padInterval, unsigned padAmount,
                                       SmallVector<Value> tensorShape,
                                       SmallVector<Value> tensorStride,
                                       Value srcPtr);

// Fill the dst/pred fields of a TDM descriptor for regular load/store (1D-5D).
// `groups` is 2 (1D-2D) or 4 (3D-5D) vector entries, updated in place.
// Partitioned dst: `dstPtrs` holds per-partition bases, picked by partitionDim.
// `warpUsedHint`: see TritonAMDGPUOps.td for the axis-aligned hint rule.
// `isPureForm`: inherit `pred` from the descriptor (group0[0]) instead of the
// `pred` arg, and leave the barrier-enable bit untouched.
// Warps the layout leaves idle get a NULL descriptor (pred = 0). When
// `barrierPtr` is set they get a NOP instead (tile_dim0 = 0, workgroup mask
// cleared, pred kept), so every warp sends exactly one barrier arrive.
// `sharedLayout`: layout of the whole allocation, with one dimension per
// descriptor dimension. Each warp starts at its tile origin in it; the
// verifiers require each transfer region to be contiguous before padding.
// `blockShape`: block copied by one instruction. `instrsPerCTA`: how many
// instructions tile the CTA block along each dimension. `instrIdx`: index of
// the instruction being filled.
void fillTDMDescriptor(RewriterBase &rewriter, Location loc,
                       const LLVMTypeConverter *typeConverter, Type elementType,
                       SmallVector<int64_t> blockShape, int numWarps,
                       unsigned padInterval, unsigned padAmount,
                       SmallVectorImpl<Value> &groups,
                       SmallVector<Value> offset, ArrayRef<Value> dstPtrs,
                       Value pred, Value multicastMask, Value barrierPtr,
                       const triton::LinearLayout &sharedLayout, Value ctaId,
                       bool isStore, ArrayRef<unsigned> warpsPerCTA,
                       ArrayRef<unsigned> instrsPerCTA, unsigned instrIdx,
                       std::optional<uint32_t> warpUsedHint = std::nullopt,
                       bool isPureForm = false);

// Emit a TDM load/store for regular contiguous transfers (1D-5D).
// PartitionedSharedEncoding aligns warps to LDS partitions; without a hint
// the op auto-splits into multiple instructions when warps don't cover all
// pieces, while a hint guarantees single-instruction emission (verifier).
// Only the last instruction carries `barrierPtr`, so each warp arrives once.
// `warpUsedHint`: see TritonAMDGPUOps.td.
void emitTDMLoadStore(RewriterBase &rewriter, Location loc,
                      const LLVMTypeConverter *typeConverter,
                      ArrayRef<Value> desc, ArrayRef<int64_t> blockShape,
                      int numWarps, unsigned padInterval, unsigned padAmount,
                      ArrayRef<Value> offset, ArrayRef<Value> dstPtrs,
                      Value pred, Value multicastMask, Type elementType,
                      Value barrierPtr, bool isLoad,
                      const triton::LinearLayout &sharedLayout,
                      Attribute encoding, Value ctaId, int32_t auxBits,
                      std::optional<uint32_t> warpUsedHint = std::nullopt,
                      bool isPureForm = false);

// A struct representing information needed for one member of a fused TDM load.
struct TDMFusedLoadMemberInfo {
  unsigned padInterval = 0;
  unsigned padAmount = 0;
  Type elementType;
  triton::LinearLayout sharedLayout;
  Attribute sharedEncoding;
  SmallVector<int64_t> shapePerCTA;
  Value multicastMask;
  SmallVector<Value> desc;        // unpacked descriptor groups
  SmallVector<Value> copyOffsets; // per-member copy offsets
  SmallVector<Value> dstPtrs;     // shared-memory base pointers
  Value pred;                     // optional per-copy predicate
};

// Emit one fused TDM load intrinsic, `select`ing each wave's descriptor on an
// SGPR-uniform per-wave selector. `memberHints` must be verifier-legal and
// pairwise disjoint; no mbarrier is encoded for fused loads.
void emitTDMLoadFused(RewriterBase &rewriter, Location loc,
                      const LLVMTypeConverter *typeConverter,
                      ArrayRef<TDMFusedLoadMemberInfo> members, int numWarps,
                      Value ctaId, int32_t auxBits,
                      ArrayRef<uint32_t> memberHints);

// Effective warp count that drives hinted TDM descriptor layout.  A
// `warp_used_hint` maps the active tile distribution to K = popcount(hint)
// warps.
int getTDMEffectiveWarps(int numWarps, std::optional<uint32_t> warpUsedHint);

// Returns (warpsPerCTA, numTDMInstructions) for a given shared encoding.
// For PartitionedSharedEncodingAttr, computes a partition-aligned warp
// distribution.  For all other encodings, falls back to the default TDM warp
// distribution with numTDMInstructions = 1.
std::pair<SmallVector<unsigned>, unsigned>
distributeTDMWarpsAlignToPartition(ArrayRef<int64_t> blockShape, int numWarps,
                                   Attribute encoding);

// Calculate the number of TDM gather/scatter instructions needed using the
// same LinearLayout analysis as emitTDMGatherScatter: broadcasts are removed
// and contiguity is considered when batching indices per instruction.
size_t getTDMGatherScatterIntrinsicCount(RankedTensorType indicesType,
                                         triton::gpu::MemDescType smemTy);

// Emit a TDM gather or scatter operation for non-contiguous row access.
// Gather: reads from non-contiguous global rows into LDS
// Scatter: writes from LDS to non-contiguous global rows
// - ldsPtrs: shared memory bases (destination for gather, source for
//   scatter); one per partition for a PartitionedSharedEncoding
// - sharedLayout: layout of the shared memory tile, ignoring padding
// - rowIndices: which global rows to read from (gather) or write to (scatter)
// - colOffset: starting column offset in global memory
// - isGather: true for gather (global->LDS), false for scatter (LDS->global)
// - numWarps: number of warps in the CTA (used for warp predication)
// - indicesType: the RankedTensorType of the index tensor. Used to derive
//   whether indices are 32-bit or 16-bit, detect redundant warps (via
//   getFreeVariableMasks), and compute per-warp LDS offsets.
// Multiple TDM instructions are issued automatically if more rows are needed.
// Only the last one carries `barrierPtr`; with a barrier, redundant warps get
// a NOP on it rather than a NULL descriptor, so each warp arrives once.
LogicalResult emitTDMGatherScatter(
    RewriterBase &rewriter, Location loc,
    const LLVMTypeConverter *typeConverter, ArrayRef<Value> desc,
    ArrayRef<int64_t> blockShape, unsigned padInterval, unsigned padAmount,
    ArrayRef<Value> ldsPtrs, Value multicastMask, Type elementType,
    Value barrierPtr, const triton::LinearLayout &sharedLayout,
    const triton::LinearLayout &cgaLayout, Value ctaId,
    ArrayRef<Value> rowIndices, bool isGather, int numWarps,
    RankedTensorType indicesType, int32_t auxBits);

// Emit prefetches for a TDM tile to make it available for an actual load in
// the future. Data is prefetched cooperatively across all CTAs, warps, and
// lanes to cover the entire TDM tile.
// `prefetchShape` is the tile in 256-byte chunks (amdgpu::getTDMPrefetchShape).
// `issueEncoding` comes from amdgpu::getTDMPrefetchIssueEncoding and maps each
// thread to the 256-byte chunks it prefetches.
// Returns the prefetched memory offsets. This should only be used for testing
// purposes.
SmallVector<Value>
emitTDMPrefetch(RewriterBase &rewriter, Location loc, ArrayRef<Value> desc,
                ArrayRef<int64_t> prefetchShape, Attribute issueEncoding,
                ArrayRef<Value> offset, Value pred, Type elementType,
                Value laneId, Value warpId, Value ctaId, bool isSpeculative);

} // namespace mlir::LLVM::AMD

#endif // TRITON_THIRD_PARTY_AMD_LIB_TRITONAMDGPUTOLLVM_TDMUTILITY_H_

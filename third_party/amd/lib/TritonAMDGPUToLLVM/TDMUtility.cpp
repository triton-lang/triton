#include "TDMUtility.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include <numeric>
#include <optional>

// Include shared C-compatible TDM utilities
#include "../../backend/include/TDMCommon.h"

using mlir::triton::gpu::PartitionedSharedEncodingAttr;

namespace mlir::LLVM::AMD {

namespace {

Value vecGet(TritonLLVMOpBuilder &b, Value vec, int idx) {
  return b.extract_element(vec, b.i32_val(idx));
}

Value vecSet(TritonLLVMOpBuilder &b, Value vec, int idx, Value val) {
  return b.insert_element(vec, val, b.i32_val(idx));
}

// Keep the carried group0 descriptor in one SGPR tuple across consecutive TDM
// instructions. LLVM's AMDGPU DAG combiner otherwise expands each
// insertelement from a shared BUILD_VECTOR into an independent REG_SEQUENCE,
// so every chunk gets a separate tuple and copies the invariant descriptor
// lanes. The empty side-effecting asm sequences each update after the previous
// TDM intrinsic; tying its output to its input makes it instruction-free while
// preventing that BUILD_VECTOR expansion.
Value sequenceGroup0(RewriterBase &rewriter, Location loc, Value group0) {
  auto *ctx = rewriter.getContext();
  return LLVM::InlineAsmOp::create(
             rewriter, loc, group0.getType(), ValueRange{group0},
             /*asm_string=*/"", /*constraints=*/"=s,0",
             /*has_side_effects=*/true, /*is_align_stack=*/false,
             LLVM::TailCallKind::None, /*convergent=*/false,
             LLVM::AsmDialectAttr::get(ctx, LLVM::AsmDialect::AD_ATT),
             /*operand_attrs=*/ArrayAttr::get(ctx, {}))
      .getRes();
}

// Add `byteOffset` to the 64-bit global address held in group0 dwords [2:3], in
// place.  Viewing group0 as <2 x i64> and adding to lane 1 is a single i64 add
// (the i32<->i64 bitcasts are free), saving the scalar-ALU a per-dword
// decode/repack would cost in the loop.  Adding over the whole word (valid bit
// included) is safe: the address always stays within the HW-addressable range,
// so the add never disturbs the valid bit.
void advanceGlobalAddr(RewriterBase &rewriter, TritonLLVMOpBuilder &b,
                       Value &group0, Value byteOffset) {
  auto v2i64 = VectorType::get({2}, i64_ty);
  auto v4i32 = VectorType::get({4}, i32_ty);
  Value g0AsI64 = b.bitcast(group0, v2i64);
  Value addr = b.extract_element(g0AsI64, b.i32_val(1));
  addr = b.add(addr, byteOffset);
  g0AsI64 = b.insert_element(g0AsI64, addr, b.i32_val(1));
  group0 = b.bitcast(g0AsI64, v4i32);
}

// Enable the atomic barrier in group1: set atomic_barrier_enable (dword 0, bit
// 18) and the barrier's 8-byte-aligned LDS address >> 3 (dword 1, [15:0]).
void setTDMBarrier(TritonLLVMOpBuilder &b, Value &group1, Value barrierPtr) {
  Value g1_0 = b.or_(vecGet(b, group1, 0), b.i32_val(1 << 18));
  Value g1_1 =
      b.or_(vecGet(b, group1, 1),
            b.and_(b.lshr(b.ptrtoint(b.builder->getI32Type(), barrierPtr),
                          b.i32_val(3)),
                   b.i32_val(0x00FFFF)));
  group1 = vecSet(b, group1, 0, g1_0);
  group1 = vecSet(b, group1, 1, g1_1);
}

// For warps where `isWarpActive` is false, turn the descriptor into a NOP by
// zeroing tile_dim0 (group1 dword 3, [31:16]) and the workgroup mask (group1
// dword 0, [15:0]). Unlike a NULL descriptor (pred = 0), a NOP still sends its
// atomic barrier arrive, in order behind the warp's earlier tensor ops.
void predicateTDMViaTileDim0(TritonLLVMOpBuilder &b, Value &group1,
                             Value isWarpActive) {
  Value g1_0 = vecGet(b, group1, 0);
  g1_0 = b.select(isWarpActive, g1_0, b.and_(g1_0, b.i32_val(0xFFFF0000)));
  Value g1_3 = vecGet(b, group1, 3);
  g1_3 = b.select(isWarpActive, g1_3, b.and_(g1_3, b.i32_val(0xFFFF)));
  group1 = vecSet(b, group1, 0, g1_0);
  group1 = vecSet(b, group1, 3, g1_3);
}

// Helper to decode a value spanning two 32-bit words
Value decode48BitValue(RewriterBase &rewriter, TritonLLVMOpBuilder &b,
                       Value group, int startIdx) {
  Value low = b.lshr(vecGet(b, group, startIdx), b.i32_val(16));
  Value high = b.shl(vecGet(b, group, startIdx + 1), b.i32_val(16));
  return b.or_(low, high);
}

// C++ wrapper for the shared tdmGetWarpDistribution function.
SmallVector<unsigned> distributeTDMWarps(ArrayRef<int64_t> blockShape,
                                         int numWarps) {
  int numDims = blockShape.size();
  SmallVector<int> warps(numDims);
  tdmGetWarpDistribution(blockShape.data(), numDims, numWarps, warps.data());
  return SmallVector<unsigned>(warps.begin(), warps.end());
}

// Compute a warp distribution that respects LDS partition boundaries.
//
// The default distributeTDMWarps may assign a warp a chunk that spans
// multiple partitions along partitionDim. This function ensures each warp's
// chunk stays within a single partition piece.
//
// Algorithm:
//   1. Start with numLogicalPieces warps along partitionDim (one per piece).
//      If numWarps < numLogicalPieces, use all warps and emit multiple TDM
//      instructions.
//   2. Subdivide partition pieces along partitionDim (adding more warps), but
//      ONLY when partitionDim is not the innermost dimension.
//   3. Distribute remaining warps to non-partition, non-inner dimensions.
//
// The innermost dimension (numDims-1) is never subdivided beyond the initial
// partition assignment.  TDM writes data as a linear element stream with LDS
// padding applied every padInterval elements.  If the per-warp innermost
// extent differs from the inner layout's row width, padding boundaries in
// the linear stream won't align with the shared memory row structure.
//
// Returns: (warpsPerCTA, numTDMInstructions)
std::pair<SmallVector<unsigned>, unsigned> distributeTDMWarpsAlignToPartition(
    ArrayRef<int64_t> blockShape, int numWarps,
    PartitionedSharedEncodingAttr partitionedEnc) {
  unsigned numDims = blockShape.size();
  unsigned partitionDim = partitionedEnc.getPartitionDim();
  unsigned numLogicalPieces = partitionedEnc.getNumLogicalPieces();
  int64_t pieceSize =
      blockShape[partitionDim] / static_cast<int64_t>(numLogicalPieces);
  unsigned innerDim = numDims - 1;

  assert(partitionDim < numDims && "partitionDim out of range");
  assert(blockShape[partitionDim] % numLogicalPieces == 0 &&
         "block shape must be divisible by numLogicalPieces");

  unsigned warpsAlongPartition =
      std::gcd(static_cast<unsigned>(numWarps), numLogicalPieces);
  unsigned numTDMInstructions =
      llvm::divideCeil(numLogicalPieces, warpsAlongPartition);

  // Subdivide partition pieces to absorb more warps, but only when
  // partitionDim != innerDim.  Subdividing the innermost dimension would
  // make the per-warp row width narrower than the inner layout row,
  // misaligning TDM's linear padding with the shared memory row structure.
  int remainingWarps = numWarps / warpsAlongPartition;
  if (partitionDim != innerDim) {
    while (remainingWarps >= 2 &&
           pieceSize % ((warpsAlongPartition / numLogicalPieces) * 2) == 0 &&
           static_cast<int64_t>(warpsAlongPartition * 2) <=
               blockShape[partitionDim]) {
      warpsAlongPartition *= 2;
      remainingWarps /= 2;
    }
  }

  SmallVector<unsigned> warps(numDims, 1);
  warps[partitionDim] = warpsAlongPartition;

  // Distribute remaining warps to non-partition, non-inner dimensions.
  for (unsigned i = 0; i < numDims && remainingWarps > 1; ++i) {
    if (i == partitionDim || i == innerDim)
      continue;
    while (remainingWarps > 1 &&
           static_cast<int64_t>(warps[i] * 2) <= blockShape[i]) {
      warps[i] *= 2;
      remainingWarps /= 2;
    }
  }

  return {warps, numTDMInstructions};
}

// Shared layout analysis for TDM gather/scatter, used by both
// getTDMGatherScatterIntrinsicCount (wait-count pass) and
// emitTDMGatherScatter (lowering) so the instruction-count logic
// cannot get out of sync.
//
// Uses the LinearLayout of the index tensor to determine:
// 1. Which registers are broadcasted — remove duplicates
// 2. Which warps are redundant (freeVarMasks)
// 3. The effective number of indices per warp and max indices per instruction
// This analysis is direction-agnostic: the index layout determines which warp
// owns which rows in LDS, regardless of whether data flows to LDS (gather) or
// from LDS (scatter).
struct GatherScatterLayoutAnalysis {
  triton::LinearLayout indexLL; // post-broadcast-removal
  ColumnAction removeBcastAction;
  size_t maxIndicesPerInstr;
  size_t effectiveRegCount;
  size_t numInstructions;
  llvm::MapVector<StringAttr, int32_t> freeVarMasks; // from original layout
};

GatherScatterLayoutAnalysis
analyzeGatherScatterLayout(RankedTensorType indicesType,
                           const triton::LinearLayout &sharedLayout) {
  assert(indicesType.getEncoding());

  bool use32BitIndices =
      indicesType.getElementType().getIntOrFloatBitWidth() == 32;
  size_t maxIndicesPerInstr = use32BitIndices ? 8 : 16;

  auto indexLL = triton::gpu::toLinearLayout(indicesType);
  assert(indexLL.getNumOutDims() == 1 &&
         "Gather/scatter index layout must have exactly one output dimension");
  auto freeVarMasks = indexLL.getFreeVariableMasks();

  // Remove broadcasted (duplicated) register entries so indexLL has a compact
  // register dimension containing only unique index values.
  auto removeBcastAction = actionRemoveBroadcastedRegs(indexLL);
  if (!removeBcastAction.isIdentity())
    indexLL = removeBcastAction.apply(indexLL);

  size_t contigIndiceCount = indexLL.getNumConsecutiveInOut();
  maxIndicesPerInstr = std::min(maxIndicesPerInstr, contigIndiceCount);

  // An instruction writes one contiguous LDS span, so it must stay inside one
  // piece of a row-partitioned layout: the first partition basis is the
  // piece height.
  auto *ctx = indicesType.getContext();
  auto kPartition = StringAttr::get(ctx, "partition");
  if (sharedLayout.hasInDim(kPartition)) {
    auto kDim0 = StringAttr::get(ctx, "dim0");
    size_t pieceRows = sharedLayout.getBasis(kPartition, 0, kDim0);
    assert(pieceRows > 0 && "gather/scatter only supports row partitioning");
    maxIndicesPerInstr = std::min(maxIndicesPerInstr, pieceRows);
  }

  auto kRegister = StringAttr::get(ctx, "register");
  size_t effectiveRegCount = indexLL.getInDimSize(kRegister);
  size_t numInstructions =
      effectiveRegCount == 0
          ? 0
          : llvm::divideCeil(effectiveRegCount, maxIndicesPerInstr);

  return {std::move(indexLL), std::move(removeBcastAction),
          maxIndicesPerInstr, effectiveRegCount,
          numInstructions,    std::move(freeVarMasks)};
}

} // namespace

int getTDMEffectiveWarps(int numWarps, std::optional<uint32_t> warpUsedHint) {
  return warpUsedHint ? static_cast<int>(llvm::popcount(*warpUsedHint))
                      : numWarps;
}

std::pair<SmallVector<unsigned>, unsigned>
distributeTDMWarpsAlignToPartition(ArrayRef<int64_t> blockShape, int numWarps,
                                   Attribute encoding) {
  if (auto partitionedEnc = dyn_cast<PartitionedSharedEncodingAttr>(encoding))
    return distributeTDMWarpsAlignToPartition(blockShape, numWarps,
                                              partitionedEnc);
  return {distributeTDMWarps(blockShape, numWarps), 1};
}

SmallVector<Value> unpackTDMDescriptor(RewriterBase &rewriter, Location loc,
                                       Value descStruct) {
  auto scalars = unpackLLElements(loc, descStruct, rewriter);
  assert((scalars.size() == 12 || scalars.size() == 20) &&
         "TDM descriptor must be 12 (2D) or 20 (3D-5D) i32 scalars");
  SmallVector<Value> groups;
  groups.push_back(packLLVector(
      loc, SmallVector<Value>(scalars.begin(), scalars.begin() + 4), rewriter));
  groups.push_back(packLLVector(
      loc, SmallVector<Value>(scalars.begin() + 4, scalars.begin() + 12),
      rewriter));
  if (scalars.size() == 20) {
    groups.push_back(packLLVector(
        loc, SmallVector<Value>(scalars.begin() + 12, scalars.begin() + 16),
        rewriter));
    groups.push_back(packLLVector(
        loc, SmallVector<Value>(scalars.begin() + 16, scalars.begin() + 20),
        rewriter));
  }
  return groups;
}

SmallVector<Value> scalarizeTDMDescriptor(RewriterBase &rewriter, Location loc,
                                          ArrayRef<Value> vectors) {
  assert((vectors.size() == 2 || vectors.size() == 4) &&
         "TDM descriptor must be 2 (2D) or 4 (3D-5D) vector groups");
  SmallVector<Value> scalars;
  for (Value vec : vectors) {
    auto unpacked = unpackLLVector(loc, vec, rewriter);
    scalars.append(unpacked.begin(), unpacked.end());
  }
  return scalars;
}

// Shrink a tensor_dim by a signed offset, clamping a backward/over-advance to
// 0:  result = (off < 0) ? 0 : max(0, cur - off).  A negative offset yields a
// zero extent.  Shared by fillTDMDescriptor /
// prepareGatherScatterDescriptorBase (implicit per-tile bounds) and
// updateTensorDescriptor's clamp_bounds so all paths derive the OOB extent
// identically.
//
// Written in this specific shape (smax + sign select) to avoid suboptimal
// codegen: LLVM InstCombine can otherwise fold the clamp into VALU-only
// patterns, forcing extra v_readfirstlane_b32 copies back to SGPR.
static Value clampTensorDimByOffset(TritonLLVMOpBuilder &b, Value cur,
                                    Value off) {
  Value zero = b.i32_val(0);
  Value clamped = b.smax(b.sub(cur, off), zero);
  return b.select(b.icmp_slt(off, zero), zero, clamped);
}

// Decode just the per-dim strides (i64; innermost == 1) from a TDM descriptor.
// Split out of decodeTDMDescriptorFull so the add_offsets path can advance
// global_addr without also decoding the base pointer and tensor shapes it would
// discard.  `groups` is 2 (1D-2D) or 4 (3D-5D) entries.
static SmallVector<Value> decodeTDMStrides(RewriterBase &rewriter, Location loc,
                                           ArrayRef<Value> groups,
                                           size_t numDims) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  SmallVector<Value> tensorStride(numDims);
  // Combine a 32-bit low part and a 16-bit high part into a 48-bit i64.
  auto combine48 = [&](Value lo32, Value hi16InDword) -> Value {
    Value hi16 = b.and_(hi16InDword, b.i32_val(0xFFFF));
    return b.or_(b.zext(i64_ty, lo32),
                 b.shl(b.zext(i64_ty, hi16), b.i64_val(32)));
  };
  if (numDims >= 2) {
    // tensor_dim0_stride: group1[5][0:32] | group1[6][0:16]
    tensorStride[numDims - 2] =
        combine48(vecGet(b, groups[1], 5), vecGet(b, groups[1], 6));
  }
  if (numDims >= 3) {
    // tensor_dim1_stride: group1[6][16:32] | group1[7][0:32]
    Value stride1Low = b.and_(b.lshr(vecGet(b, groups[1], 6), b.i32_val(16)),
                              b.i32_val(0xFFFF));
    Value stride1High = vecGet(b, groups[1], 7);
    tensorStride[numDims - 3] =
        b.or_(b.zext(i64_ty, stride1Low),
              b.shl(b.zext(i64_ty, stride1High), b.i64_val(16)));
  }
  if (numDims >= 4) {
    // tensor_dim2_stride: group2[2][0:32] | group2[3][0:16]
    tensorStride[numDims - 4] =
        combine48(vecGet(b, groups[2], 2), vecGet(b, groups[2], 3));
  }
  if (numDims == 5) {
    // tensor_dim3_stride: group3[0][0:32] | group3[1][0:16]
    tensorStride[numDims - 5] =
        combine48(vecGet(b, groups[3], 0), vecGet(b, groups[3], 1));
  }
  // The innermost dimension always has stride 1.
  tensorStride[numDims - 1] = b.i64_val(1);
  return tensorStride;
}

void updateTensorDescriptor(RewriterBase &rewriter, Location loc,
                            Type elementType, ArrayRef<int64_t> blockShape,
                            MutableArrayRef<Value> groups,
                            ArrayRef<Value> addOffsets,
                            ArrayRef<Value> setBounds, Value pred,
                            bool clampBounds) {
  size_t numDims = blockShape.size();
  assert(numDims >= 1 && numDims <= 5 && "TDM supports 1D to 5D tensors.");
  assert((numDims <= 2 ? groups.size() == 2 : groups.size() == 4) &&
         "groups must hold 2 (1D-2D) or 4 (3D-5D) vector entries");

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value v16 = b.i32_val(16);
  Value &group0 = groups[0];
  Value &group1 = groups[1];

  // Write a 32-bit value split across two adjacent dwords of `group`:
  //   value<15:0>  -> group[loDword]<31:16>
  //   value<31:16> -> group[hiDword]<15:0>   (other halves preserved)
  auto stampSplit = [&](Value &group, int loDword, int hiDword, Value value) {
    Value loHi = b.shl(b.and_(value, b.i32_val(0xFFFF)), v16);
    Value gLo =
        b.or_(b.and_(vecGet(b, group, loDword), b.i32_val(0x0000FFFF)), loHi);
    group = vecSet(b, group, loDword, gLo);
    Value hiLo = b.and_(b.lshr(value, v16), b.i32_val(0xFFFF));
    Value gHi =
        b.or_(b.and_(vecGet(b, group, hiDword), b.i32_val(0xFFFF0000)), hiLo);
    group = vecSet(b, group, hiDword, gHi);
  };
  auto decodeSplit = [&](Value &group, int loDword, int hiDword) -> Value {
    Value lo =
        b.and_(b.lshr(vecGet(b, group, loDword), v16), b.i32_val(0xFFFF));
    Value hi = b.shl(b.and_(vecGet(b, group, hiDword), b.i32_val(0xFFFF)), v16);
    return b.or_(lo, hi);
  };

  // tensor_dim for *descriptor* dim j (0 = innermost .. 4 = outermost):
  //   j=0: group1[1]<31:16> | group1[2]<15:0>
  //   j=1: group1[2]<31:16> | group1[3]<15:0>
  //   j=2: group2[0] (full 32 bits)
  //   j=3: group2[1] (full 32 bits)
  //   j=4: group3[1]<31:16> | group3[2]<15:0>
  auto stampTensorDim = [&](unsigned j, Value value) {
    switch (j) {
    case 0:
      stampSplit(group1, 1, 2, value);
      break;
    case 1:
      stampSplit(group1, 2, 3, value);
      break;
    case 2:
      groups[2] = vecSet(b, groups[2], 0, value);
      break;
    case 3:
      groups[2] = vecSet(b, groups[2], 1, value);
      break;
    case 4:
      stampSplit(groups[3], 1, 2, value);
      break;
    default:
      llvm_unreachable("TDM tensor_dim has at most 5 dimensions");
    }
  };
  auto decodeTensorDim = [&](unsigned j) -> Value {
    switch (j) {
    case 0:
      return decodeSplit(group1, 1, 2);
    case 1:
      return decodeSplit(group1, 2, 3);
    case 2:
      return vecGet(b, groups[2], 0);
    case 3:
      return vecGet(b, groups[2], 1);
    case 4:
      return decodeSplit(groups[3], 1, 2);
    default:
      llvm_unreachable("TDM tensor_dim has at most 5 dimensions");
    }
  };

  // ---- add_offsets: bump global_addr by sum(offset[i]*stride[i])*elem ----
  if (!addOffsets.empty()) {
    auto elementBitWidth = elementType.getIntOrFloatBitWidth();
    Value elemSize = b.i64_val(elementBitWidth / 8);

    // Per-dim strides (i64; innermost == 1) come from the descriptor.  Offsets
    // are sign-extended; accumulate in i64 so offset*stride doesn't overflow
    // i32 for large tensors.
    SmallVector<Value> tensorStride =
        decodeTDMStrides(rewriter, loc, groups, numDims);
    Value deltaElem = b.i64_val(0);
    for (size_t i = 0; i < numDims; ++i)
      deltaElem = b.add(deltaElem,
                        b.mul(b.sext(i64_ty, addOffsets[i]), tensorStride[i]));
    Value byteDelta = b.mul(deltaElem, elemSize);
    advanceGlobalAddr(rewriter, b, group0, byteDelta);
  }

  // Map a Triton dim index i (0 = outermost) to the descriptor dim index
  // (0 = innermost): descriptorDim = numDims - 1 - i.
  auto descDim = [&](size_t i) { return numDims - 1 - i; };

  // ---- set_bounds: absolute rewrite of tensor_dim, per dim ----
  if (!setBounds.empty()) {
    for (size_t i = 0; i < numDims; ++i)
      stampTensorDim(descDim(i), setBounds[i]);
  }

  // ---- clamp_bounds: tensor_dim[i] = max(0, tensor_dim[i] - add_offsets[i])
  // -- Used by the descriptor_load path: after add_offsets advances global_addr
  // to the tile, the remaining valid extent along each dim is tensor_dim -
  // offset.  Uses the same signed clamp as fillTDMDescriptor (a negative offset
  // -> zero extent).  Mutually exclusive with set_bounds (verifier-enforced).
  if (clampBounds) {
    assert(!addOffsets.empty() && "clamp_bounds requires add_offsets");
    for (size_t i = 0; i < numDims; ++i) {
      Value cur = decodeTensorDim(descDim(i));
      stampTensorDim(descDim(i), clampTensorDimByOffset(b, cur, addOffsets[i]));
    }
  }

  // ---- pred: rewrite group0[0] ----
  if (pred) {
    // Note: this clobbers any mode bits stored in group0[0] (gather/scatter
    // mode bit in bit 31, index-size bit in bit 30).  TODO: Gather/scatter
    // mutation is not yet supported here; a future revision should preserve
    // them.
    group0 = vecSet(b, group0, 0, pred);
  }
  // NOTE: the TDM barrier (mbarrier) is an op-level operand on the
  // async_tdm_copy ops, not a descriptor field — it is paired with the
  // mbarrier_wait via SSA and (for multi-instruction transfers) only the last
  // slice signals.  It is therefore intentionally NOT settable here.
}

// Decode a full TDM descriptor for 1D-5D tensors.  Returns (base,
// tensorShape[], tensorStride[]).  `groups` is 2 (1D-2D) or 4 (3D-5D) entries.
// Block shape is intentionally NOT decoded: every TDM lowering path rewrites
// tile_dim* against its own warp distribution, so reading them back here
// would only generate dead IR.
std::tuple<Value, SmallVector<Value>, SmallVector<Value>>
decodeTDMDescriptorFull(RewriterBase &rewriter, Location loc,
                        ArrayRef<Value> groups, size_t numDims) {
  auto ctx = rewriter.getContext();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type globalPtrTy = ptr_ty(ctx, 1);

  // Decode base address from group0
  Value globalAddrLow = vecGet(b, groups[0], 2);
  Value globalAddrHigh = b.and_(vecGet(b, groups[0], 3), b.i32_val(0x7FFFFFFF));
  globalAddrLow = b.zext(i64_ty, globalAddrLow);
  globalAddrHigh = b.shl(b.zext(i64_ty, globalAddrHigh), b.i64_val(32));
  Value globalAddr = b.or_(globalAddrLow, globalAddrHigh);
  Value srcPtr = b.inttoptr(globalPtrTy, globalAddr);

  SmallVector<Value> tensorShape(numDims);
  SmallVector<Value> tensorStride =
      decodeTDMStrides(rewriter, loc, groups, numDims);

  // Decode tensor_dim (shape) from the end (inner dimensions first).
  tensorShape[numDims - 1] = decode48BitValue(rewriter, b, groups[1], 1);
  if (numDims >= 2)
    tensorShape[numDims - 2] = decode48BitValue(rewriter, b, groups[1], 2);

  // 3rd dimension from group2 if present
  if (numDims >= 3) {
    tensorShape[numDims - 3] = vecGet(b, groups[2], 0);
  }

  // 4th dimension from group2/group3 if present
  if (numDims >= 4) {
    tensorShape[numDims - 4] = vecGet(b, groups[2], 1);
  }

  // 5th dimension from group3 if present
  if (numDims == 5) {
    // tensor_dim4 is encoded across group3[1] and group3[2]
    Value tensorDim4Low = b.and_(b.lshr(vecGet(b, groups[3], 1), b.i32_val(16)),
                                 b.i32_val(0xFFFF));
    Value tensorDim4High = b.and_(vecGet(b, groups[3], 2), b.i32_val(0xFFFF));
    tensorShape[0] = b.or_(tensorDim4Low, b.shl(tensorDim4High, b.i32_val(16)));
  }

  return {srcPtr, tensorShape, tensorStride};
}

SmallVector<Value> createTDMDescriptor(RewriterBase &rewriter, Location loc,
                                       const LLVMTypeConverter *typeConverter,
                                       Type elementType, size_t numDims,
                                       unsigned padInterval, unsigned padAmount,
                                       SmallVector<Value> tensorShape,
                                       SmallVector<Value> tensorStride,
                                       Value srcPtr) {
  assert(numDims >= 1 && numDims <= 5 && tensorShape.size() == numDims &&
         tensorStride.size() == numDims &&
         "TDM only supported for 1D-5D tensors.");
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  // Define common values for better readability
  Value v16 = b.i32_val(16);
  Value v32 = b.i64_val(32);

  auto elementBitWidth = elementType.getIntOrFloatBitWidth();
  auto elementSizeInBytes = elementBitWidth / 8;

  // Strides come in as i64; the descriptor's stride slots are 48 bits wide.
  // Separate the low-32 and high-16 bits of the stride.
  SmallVector<Value> tensorStrideLo32(numDims);
  SmallVector<Value> tensorStrideHi16(numDims);
  for (size_t i = 0; i < numDims; ++i) {
    Value s = tensorStride[i];
    assert(s.getType() == i64_ty && "Expected TDM stride to be i64.");
    tensorStrideLo32[i] = b.trunc(i32_ty, s);
    tensorStrideHi16[i] =
        b.and_(b.trunc(i32_ty, b.lshr(s, b.i64_val(32))), b.i32_val(0xFFFF));
  }

  // This base descriptor records only tensor metadata.  Per-op hardware fields
  // (pred, LDS address, barrier, tile_dim*) are materialized by
  // fillTDMDescriptor / prepareGatherScatterDescriptorBase, where the
  // destination, predicate, and warp distribution are known.

  // group0 (128 bits / 4 dwords) effective bit encoding:
  // [1:0]:     pred (to be filled later)
  // [30]:      Scatter/gather index size (0=16-bit, 1=32-bit)
  // [31]:      Scatter/gather enable (0=disabled, 1=enabled)
  // [63:32]:   lds address (to be filled later)
  // [120:64]:  global address
  // [127:126]: type - currently always set to 0x2
  // NOTE: Currently only scatter is implemented; gather (load) is TODO.
  auto v4i32Ty = VectorType::get(4, i32_ty);
  auto v8i32Ty = VectorType::get(8, i32_ty);
  Value group0 = LLVM::ZeroOp::create(rewriter, loc, v4i32Ty);
  // Default pred = 1 so a descriptor that is never given an explicit pred still
  // loads/stores instead of silently no-op'ing (copies inherit group0[0]).
  group0 = vecSet(b, group0, 0, b.i32_val(1));
  Value globalAddr = b.ptrtoint(i64_ty, srcPtr);
  group0 = vecSet(b, group0, 2, b.trunc(i32_ty, globalAddr));
  Value g0_3 = b.trunc(i32_ty, b.lshr(globalAddr, v32));
  g0_3 = b.or_(g0_3, b.i32_val(1 << 31));
  group0 = vecSet(b, group0, 3, g0_3);

  /* group1 bit-field definition:

    NOTE that in this chart
    - {tensor|tile}-dim0 for means innermost dimension.
    - stride-dim0 refers to the stride of the 2nd innermost dimension.
      FIXME: Is the stride for innermost dimension always 1, and hence no
      need to set in the descriptor

    ================================================================
     dword | dword     | bit-size | field
           | -bit-ofst |
     ------------------------------------------------
      0      0          16         multicast mask
             16         2          data size - log2(element size in bytes)
             18         1          atomic barrier enable
             19         1          iterate enable
             20         1          pad enable
             22         3          pad interval
                                   (log2(pad interval in dwords) - 1)
             25         7          pad amount - pad amount in dwords - 1
                                   (pad amount in dwords - 1)
     ---------------------------------------------------------
     1       0          16         atomic barrier address
             16         16         tensor_dim0 (low-16-bit)
     --------------------------------------------------------
     2       0           16        tensor_dim0 (high-16-bit)
             16          16        tensor_dim1 (low-16-bit)
     ----------------------------------------------------------
     3       0           16        tensor_dim1 (high-16-bit)
             16          16        tile_dim0
     -------------------------------------------------------
     4       0           16        tile_dim1
             16          16        tile_dim2
     -------------------------------------------------------
     5       0           32        tensor_dim0_stride(low-32-bit)
     -------------------------------------------------------
     6       0           16        tensor_dim0_stride(high-16-bit)
            16           16        tensor_dim1_stride(low-16-bit)
     -------------------------------------------------------------
     7       0           32        tensor_dim1_stride(high-16-bit)
     ================================================================
  */
  Value group1 = LLVM::ZeroOp::create(rewriter, loc, v8i32Ty);
  int32_t dataSize = log2(elementSizeInBytes);
  unsigned dwordSize = 32;
  auto padIntervalBits = padInterval * elementBitWidth;
  assert(padIntervalBits % dwordSize == 0 &&
         "padInterval must be a multiple of dwordSize(32bit)");
  auto padIntervalInDwords = padIntervalBits / dwordSize;
  auto padAmountInDwords = padAmount * elementBitWidth / dwordSize;
  Value g1_0 = b.i32_val(dataSize << 16);
  if (!tdmNeedsIteration(padInterval, elementBitWidth) &&
      padIntervalInDwords > 0 && padAmountInDwords > 0) {
    assert(llvm::isPowerOf2_32(padIntervalInDwords));
    int32_t log2PadIntervalDwords = log2(padIntervalInDwords);
    assert(log2PadIntervalDwords <= 8 && "padInterval too large");
    g1_0 = b.or_(g1_0, b.i32_val(1 << 20));
    g1_0 = b.or_(g1_0, b.i32_val((log2PadIntervalDwords - 1) << 22));
    g1_0 = b.or_(g1_0, b.i32_val((padAmountInDwords - 1) << 25));
  }
  group1 = vecSet(b, group1, 0, g1_0);
  // Encode 32-bit tensor shapes
  group1 = vecSet(b, group1, 1, b.shl(tensorShape[numDims - 1], v16));
  Value g1_2 = b.lshr(tensorShape[numDims - 1], v16);

  Value g1_3 = b.i32_val(0);
  if (numDims >= 2) {
    g1_2 = b.or_(g1_2, b.shl(tensorShape[numDims - 2], v16));
    g1_3 = b.lshr(tensorShape[numDims - 2], v16);
  }
  group1 = vecSet(b, group1, 2, g1_2);

  // tile_dim0/1/2 (group1[3]<31:16>, group1[4]) are intentionally left as
  // zero here and filled in by fillTDMDescriptor / fillTDMDescriptorForGather
  // Scatter, which know the per-op warp distribution.
  group1 = vecSet(b, group1, 3, g1_3);

  // Handle strides (each slot is 48 bits: low-32 + high-16).
  if (numDims >= 2) {
    group1 = vecSet(b, group1, 5, tensorStrideLo32[numDims - 2]);
    Value g1_6 = tensorStrideHi16[numDims - 2];
    if (numDims >= 3) {
      g1_6 = b.or_(
          g1_6,
          b.shl(b.and_(tensorStrideLo32[numDims - 3], b.i32_val(0xFFFF)), v16));
      Value stride1Hi32 =
          b.or_(b.lshr(tensorStrideLo32[numDims - 3], v16),
                b.shl(tensorStrideHi16[numDims - 3], b.i32_val(16)));
      group1 = vecSet(b, group1, 7, stride1Hi32);
    }
    group1 = vecSet(b, group1, 6, g1_6);
  }

  if (numDims <= 2) {
    return {group0, group1};
  }

  /* For 3D-5D tensors, fill group2 and group3
     group2 bit-field definition
    ================================================================
     dword | dword     | bit-size | field
           | -bit-ofst |
     ---------------------------------------------------------------
          0           0         32 tensor_dim2 (3rd inner dimension)
          1           0         32 tensor_dim3 (4th inner dimension)
                                   (or lds_addr_increment if iterate_enable)
          2           0         32 tensor_dim2_stride low-32-bit
                                   (or global_addr_increment low-32-bit
                                   if iterate_enable)
          3           0         16 tensor_dim2_stride high-16-bit
                                   (or global_addr_increment high-16-bit
                                   if iterate_enable)
                     16         16 tile_dim3 (or iterate_count
                                   if iterate_enable)
    ================================================================

     group2 bit-field definition (Gather/Scatter mode, 16-bit indices)
    ================================================================
     dword | dword     | bit-size | field
           | -bit-ofst |
     ---------------------------------------------------------------
          0    0         16        row_index_0
              16         16        row_index_1
          1    0         16        row_index_2
              16         16        row_index_3
          2    0         16        row_index_4
              16         16        row_index_5
          3    0         16        row_index_6
              16         16        row_index_7
    ================================================================

     group2 bit-field definition (Gather/Scatter mode, 32-bit indices)
    ================================================================
     dword | dword     | bit-size | field
           | -bit-ofst |
     ---------------------------------------------------------------
          0    0         32        row_index_0
          1    0         32        row_index_1
          2    0         32        row_index_2
          3    0         32        row_index_3
    ================================================================
  */
  Value group2 = LLVM::ZeroOp::create(rewriter, loc, v4i32Ty);
  if (numDims >= 3) {
    // tensor_dim2 (3rd dimension from the end)
    group2 = vecSet(b, group2, 0, tensorShape[numDims - 3]);

    // tensor_dim3 (4th dimension from the end)
    if (numDims >= 4) {
      group2 = vecSet(b, group2, 1, tensorShape[numDims - 4]);
      // tensor_dim2_stride: group2[2][0:32] | group2[3][0:16] (48 bits)
      group2 = vecSet(b, group2, 2, tensorStrideLo32[numDims - 4]);
      group2 = vecSet(b, group2, 3, tensorStrideHi16[numDims - 4]);
    }

    // tile_dim3 (upper 16 bits of group2[3]) is filled in later by the
    // per-op descriptor filler.
  }

  /* group3 bit-field definition
    ================================================================
     dword | dword     | bit-size | field
           | -bit-ofst |
     ---------------------------------------------------------------
         0           0          32 tensor_dim3_stride LSB-32
         1           0          16 tensor_dim3_stride MSB-16
                    16          16 tensor_dim4 LSB-16
         2          00          16 tensor_dim4 MSB-16
                    16          16 tile_dim4
         3           0          32 reserved
    ================================================================

     group3 bit-field definition (Gather/Scatter mode, 16-bit indices)
    ================================================================
     dword | dword     | bit-size | field
           | -bit-ofst |
     ---------------------------------------------------------------
          0    0         16        row_index_8
              16         16        row_index_9
          1    0         16        row_index_10
              16         16        row_index_11
          2    0         16        row_index_12
              16         16        row_index_13
          3    0         16        row_index_14
              16         16        row_index_15
    ================================================================

     group3 bit-field definition (Gather/Scatter mode, 32-bit indices)
    ================================================================
     dword | dword     | bit-size | field
           | -bit-ofst |
     ---------------------------------------------------------------
          0    0         32        row_index_4
          1    0         32        row_index_5
          2    0         32        row_index_6
          3    0         32        row_index_7
    ================================================================
  */
  Value group3 = LLVM::ZeroOp::create(rewriter, loc, v4i32Ty);
  if (numDims == 5) {
    // tensor_dim3_stride (4th dimension from the end) — 48 bits split across
    // group3[0] (low 32) and the lower 16 bits of group3[1] (high 16).
    group3 = vecSet(b, group3, 0, tensorStrideLo32[numDims - 5]);
    // group3[1] = stride_hi16 | (tensor_dim4_lo16 << 16)
    Value g3_1 = b.or_(tensorStrideHi16[numDims - 5],
                       b.shl(tensorShape[numDims - 5], v16));
    group3 = vecSet(b, group3, 1, g3_1);
    // Lower 16 of group3[2] is the high half of tensor_dim4; upper 16
    // (tile_dim4) is filled later by the per-op descriptor filler.
    group3 = vecSet(b, group3, 2, b.lshr(tensorShape[numDims - 5], v16));
  }

  return {group0, group1, group2, group3};
}

// Fill a TDM descriptor for regular load/store (1D-5D).  With `warpUsedHint`
// (axis-aligned, see TritonAMDGPUOps.td), tile_dim* are re-encoded against
// K-based `warpsPerCTA` and `warpId` is XOR-anchored by `lsb(hint)`; without
// a hint, basis defaults to {0..log2K-1}.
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
                       std::optional<uint32_t> warpUsedHint, bool isPureForm) {
  size_t numDims = offset.size();
  assert(numDims >= 1 && numDims <= 5 && "TDM supports 1D to 5D tensors.");
  assert(!dstPtrs.empty() && "dstPtrs cannot be empty");
  assert(warpsPerCTA.size() == numDims &&
         "warpsPerCTA must have one entry per tensor dim");
  assert((numDims <= 2 ? groups.size() == 2 : groups.size() == 4) &&
         "groups must hold 2 (1D-2D) or 4 (3D-5D) vector entries");

  auto ctx = rewriter.getContext();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  Type sharedPtrTy = ptr_ty(ctx, 3);

  // Tile dimensions are owned by this filler (computed below from
  // blockShape / warpsPerCTA), so the decoder skips them.
  auto [_, tensorShape, tensorStride] =
      decodeTDMDescriptorFull(rewriter, loc, groups, numDims);

  // Per-warp tile shape; smaller-K hints scale this up so CTA coverage holds.
  SmallVector<int64_t> tileShape(numDims);
  for (size_t i = 0; i < numDims; ++i)
    tileShape[i] = blockShape[i] / static_cast<int64_t>(warpsPerCTA[i]);

  auto kMessage = str_attr("message");
  auto kWarp = str_attr("warp");
  auto kInstr = str_attr("instr");
  auto kBlock = str_attr("block");
  auto kOffset = str_attr("offset");
  auto kPartition = str_attr("partition");

  auto cgaLayout = triton::gpu::SharedLinearEncodingAttr::get(
                       ctx, sharedLayout, /*layoutAlignment=*/16)
                       .getCGALayout()
                       .getLinearLayout();

  auto tdmLayout = triton::gpu::getTDMLinearLayout(
      blockShape, warpsPerCTA, instrsPerCTA, cgaLayout, numWarps, warpUsedHint);

  auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);

  // XOR warpId by i0 = lsb(hint) so the smallest active warp gets tile
  // offset 0; the rest follow via the warp sublayout.
  Value warpIdShifted = warpId;
  if (warpUsedHint) {
    uint32_t i0 = llvm::countr_zero(*warpUsedHint);
    if (i0 != 0)
      warpIdShifted = b.xor_(warpId, b.i32_val(i0));
  }

  SmallVector<std::pair<StringAttr, Value>> tdmCoords = {
      {kMessage, b.i32_val(0)},
      {kWarp, warpIdShifted},
      {kInstr, b.i32_val(instrIdx)},
      {kBlock, ctaId}};
  auto warpOffset = applyLinearLayout(loc, rewriter, tdmLayout, tdmCoords);

  // Extract per-dimension offsets and update input offsets
  SmallVector<Value> globalOffset(numDims);
  for (size_t i = 0; i < numDims; ++i) {
    globalOffset[i] = warpOffset[i].second;
    offset[i] = b.add(offset[i], globalOffset[i]);
  }

  Value baseOffset = b.i64_val(0);
  for (size_t i = 0; i < numDims; ++i) {
    Value dimOffset = b.mul(b.zext(i64_ty, offset[i]), tensorStride[i]);
    baseOffset = b.add(baseOffset, dimOffset);
  }

  auto tdmToShared = tdmLayout.invertAndCompose(sharedLayout);
  auto sharedOffsets = applyLinearLayout(loc, rewriter, tdmToShared, tdmCoords);

  // Extract the offset and partition index from the result
  Value dstOffset = b.i32_val(0);
  Value partitionIdx = b.i32_val(0);
  bool isPartitioned = tdmToShared.hasOutDim(kPartition);
  for (auto &[name, val] : sharedOffsets) {
    if (name == kOffset) {
      dstOffset = val;
    } else if (name == kPartition) {
      partitionIdx = val;
    }
  }

  // Select the correct base pointer for partitioned tensors
  Value dstPtr = dstPtrs[0];
  if (isPartitioned) {
    assert(dstPtrs.size() > 1 &&
           "Partitioned tensors must have multiple bases");
    // Create a vector of base pointers for dynamic indexing
    auto ptrTy = dstPtrs[0].getType();
    auto vecTy = VectorType::get({static_cast<int64_t>(dstPtrs.size())}, ptrTy);
    Value basesVec = b.undef(vecTy);
    for (size_t i = 0; i < dstPtrs.size(); ++i) {
      basesVec = b.insert_element(basesVec, dstPtrs[i], b.i32_val(i));
    }
    // Use vector extract to select the correct base pointer
    dstPtr = b.extract_element(basesVec, partitionIdx);
  }

  // Apply padding if needed
  if (padInterval > 0 && padAmount > 0) {
    Value iVal = b.i32_val(log2(padInterval));
    Value pVal = b.i32_val(log2(padAmount));
    Value padOffset = b.shl(i32_ty, b.ashr(dstOffset, iVal), pVal);
    dstOffset = b.add(dstOffset, padOffset);
  }
  dstPtr = b.gep(sharedPtrTy, elementType, dstPtr, dstOffset);

  // Update tensor shapes based on offset (shared signed clamp; see
  // clampTensorDimByOffset).
  for (size_t i = 0; i < numDims; ++i)
    tensorShape[i] = clampTensorDimByOffset(b, tensorShape[i], offset[i]);

  // TDM store does not support padding in general. However, if the padding
  // interval equals the innermost dimension, we can support it by:
  // 1. Adjusting fastest tile_dim0 to include padding (tile_dim0 + padding).
  // Note that in triton numDims-1 is the fastest dim whereas dim0 is the
  // fastest in the TDM descriptor.
  // 2. Setting tensor_dim0 (fastest) to min(tensor_dim0, original_tile_dim0).
  // We have to do this after adjusting the tensor shape based on the offset and
  // cga offset.
  // This leverages HW OOB checking to skip padding elements while
  // preserving the original tensor shape if smaller. Note that the pre
  // conditions are checked in the verifier already
  int64_t encodedTileDim0 = tileShape[numDims - 1];
  if (isStore && padInterval > 0 && padAmount > 0) {
    int64_t originalTileDim0 = tileShape[numDims - 1];
    encodedTileDim0 = originalTileDim0 + padAmount;

    // Adjust tensor dimension to be min(tensor_dim0, original_tile_dim0)
    Value origTileVal = b.i32_val(originalTileDim0);
    Value cmp = b.icmp_ult(tensorShape[numDims - 1], origTileVal);
    tensorShape[numDims - 1] =
        b.select(cmp, tensorShape[numDims - 1], origTileVal);
  }

  // Update group0 with addresses
  Value ldsAddr = b.ptrtoint(i32_ty, dstPtr);
  if (!pred)
    pred = vecGet(b, groups[0], 0);

  // Pure form inherits pred from the descriptor (group0[0]); the per-warp
  // active mask below still applies.
  bool predIsInherited = false;
  if (isPureForm) {
    pred = vecGet(b, groups[0], 0);
    predIsInherited = true; // equals group0[0] unless the mask below changes it
  }

  // Redundant warps are those with `((warpId ^ i0) & warpFreeMask) != 0`.
  // `warpFreeMask` covers positions NOT in basisBits (or, without a hint,
  // bits above log2(K)). Without a barrier they get a NULL descriptor
  // (pred = 0). With a mbarrier they keep the user's pred and set
  // tile_dim0=0 to still signal the mbarrier without loading data.
  Value isActive;
  {
    auto freeMasks = tdmLayout.getFreeVariableMasks();
    int32_t warpFreeMask = freeMasks.lookup(kWarp);
    if (warpFreeMask != 0) {
      isActive = b.icmp_eq(b.and_(warpIdShifted, b.i32_val(warpFreeMask)),
                           b.i32_val(0));
      if (!barrierPtr) {
        Value layoutPred = b.select(isActive, b.i32_val(1), b.i32_val(0));
        pred = b.and_(pred, layoutPred);
        predIsInherited = false; // pred now differs from group0[0]
      }
    }
  }
  Value &group0 = groups[0];
  Value &group1 = groups[1];
  // Skip re-writing pred when it is exactly the descriptor's existing
  // group0[0].
  if (!predIsInherited)
    group0 = vecSet(b, group0, 0, pred);
  group0 = vecSet(b, group0, 1, ldsAddr);
  // Advance global_addr by the per-warp byte offset.
  Value byteOffset =
      b.mul(baseOffset, b.i64_val(elementType.getIntOrFloatBitWidth() / 8));
  advanceGlobalAddr(rewriter, b, group0, byteOffset);

  // Update group1 with tensor shapes
  Value g1_0 = vecGet(b, group1, 0);
  if (multicastMask)
    g1_0 = b.or_(g1_0, multicastMask);
  group1 = vecSet(b, group1, 1, b.shl(tensorShape[numDims - 1], b.i32_val(16)));
  Value g1_2 = b.lshr(tensorShape[numDims - 1], b.i32_val(16));
  Value g1_3 = vecGet(b, group1, 3);

  if (numDims >= 2) {
    g1_2 = b.or_(g1_2, b.shl(tensorShape[numDims - 2], b.i32_val(16)));
    g1_3 = b.and_(g1_3, b.i32_val(0xFFFF << 16));
    g1_3 = b.or_(g1_3, b.lshr(tensorShape[numDims - 2], b.i32_val(16)));
  }
  group1 = vecSet(b, group1, 2, g1_2);

  // Configure barrier
  if (!barrierPtr && !isPureForm) {
    // Clear the barrier-enable bit when no barrier is supplied; pure form
    // inherits the descriptor's barrier state.
    g1_0 = b.and_(g1_0, b.i32_val(0xFFFBFFFF));
  }
  group1 = vecSet(b, group1, 0, g1_0);
  if (barrierPtr)
    setTDMBarrier(b, group1, barrierPtr);

  // Re-encode tile_dim0..4 against the caller's `warpsPerCTA`
  // (createTDMDescriptor assumed all numWarps).  Bit positions match the
  // chart in createTDMDescriptor:
  //   tile_dim0 -> group1[3]<31:16>, tile_dim1/2 -> group1[4]<15:0>/<31:16>,
  //   tile_dim3 -> group2[3]<31:16>, tile_dim4 -> group3[2]<31:16>
  g1_3 = b.and_(g1_3, b.i32_val(0xFFFF));
  g1_3 = b.or_(g1_3, b.i32_val(encodedTileDim0 << 16));
  group1 = vecSet(b, group1, 3, g1_3);
  if (barrierPtr && isActive)
    predicateTDMViaTileDim0(b, group1, isActive);
  if (numDims >= 2) {
    Value g1_4 = b.i32_val(tileShape[numDims - 2] & 0xFFFF);
    if (numDims >= 3)
      g1_4 = b.or_(g1_4, b.i32_val(tileShape[numDims - 3] << 16));
    group1 = vecSet(b, group1, 4, g1_4);
  }
  if (numDims >= 4) {
    Value g2_3 = b.and_(vecGet(b, groups[2], 3), b.i32_val(0xFFFF));
    g2_3 = b.or_(g2_3, b.i32_val(tileShape[numDims - 4] << 16));
    groups[2] = vecSet(b, groups[2], 3, g2_3);
  }
  if (numDims == 5) {
    Value g3_2 = b.and_(vecGet(b, groups[3], 2), b.i32_val(0xFFFF));
    g3_2 = b.or_(g3_2, b.i32_val(tileShape[numDims - 5] << 16));
    groups[3] = vecSet(b, groups[3], 2, g3_2);
  }

  // The 2D descriptor ABI carries only groups 0 and 1. Materialize the
  // iteration fields here, after computing the wave's global and padded LDS
  // origins from the full tile. Both increments are in elements.
  if (!isStore &&
      tdmNeedsIteration(padInterval, elementType.getIntOrFloatBitWidth())) {
    assert(numDims == 2 && "expected a verified 2D iterated load");
    int64_t rows = padInterval / tileShape[1];
    int64_t repeats = tileShape[0] / rows;
    if (repeats > 1) {
      group1 =
          vecSet(b, group1, 0, b.or_(vecGet(b, group1, 0), b.i32_val(1 << 19)));
      group1 = vecSet(b, group1, 4, b.i32_val(rows));
      Value increment = b.mul(tensorStride[0], b.i64_val(rows));
      Value high = b.and_(b.trunc(i32_ty, b.lshr(increment, b.i64_val(32))),
                          b.i32_val(0xffff));
      Value group2 = LLVM::ZeroOp::create(rewriter, loc, group0.getType());
      group2 = vecSet(b, group2, 1, b.i32_val(padInterval + padAmount));
      group2 = vecSet(b, group2, 2, b.trunc(i32_ty, increment));
      group2 =
          vecSet(b, group2, 3, b.or_(high, b.i32_val((repeats - 1) << 16)));
      groups.push_back(group2);
    }
  }

  // Update group2/group3 for higher dimensions
  if (numDims >= 3)
    groups[2] = vecSet(b, groups[2], 0, tensorShape[numDims - 3]);
  if (numDims >= 4)
    groups[2] = vecSet(b, groups[2], 1, tensorShape[numDims - 4]);
  if (numDims == 5) {
    Value g3_1 = b.and_(vecGet(b, groups[3], 1), b.i32_val(0xFFFF));
    g3_1 = b.or_(g3_1, b.shl(tensorShape[0], b.i32_val(16)));
    groups[3] = vecSet(b, groups[3], 1, g3_1);
    Value g3_2 = b.and_(vecGet(b, groups[3], 2), b.i32_val(0xFFFF << 16));
    g3_2 = b.or_(g3_2, b.lshr(tensorShape[0], b.i32_val(16)));
    groups[3] = vecSet(b, groups[3], 2, g3_2);
  }
}

// group0 dword 0 mode bits for gather/scatter: bit 31 = enable, bit 30 =
// 32-bit indices.
static int32_t getGatherScatterModeBits(bool use32BitIndices) {
  return (1 << 31) | (use32BitIndices ? (1 << 30) : 0);
}

// Build the chunk-invariant part of a gather/scatter descriptor once, so the
// per-chunk loop only re-stamps lds_addr instead of rebuilding group0. The
// barrier is left disabled; emitTDMGatherScatter enables it on the last chunk.
static void prepareGatherScatterDescriptorBase(
    RewriterBase &rewriter, Location loc, Type elementType,
    SmallVector<int64_t> blockShape, unsigned padInterval, unsigned padAmount,
    Value &group0, Value &group1, Value pred, Value multicastMask,
    const triton::LinearLayout &cgaLayout, Value ctaId, bool use32BitIndices,
    bool isGather) {
  auto ctx = rewriter.getContext();
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  Type globalPtrTy = ptr_ty(ctx, 1);

  // Decode descriptor to get tensor info (only group0/1 used for 2D).
  Value descGroups[2] = {group0, group1};
  auto [globalPtr, tensorShape, tensorStride] =
      decodeTDMDescriptorFull(rewriter, loc, descGroups, /*numDims=*/2);

  // Apply CTA column offset to the base pointer.
  // Row positions are specified by rowIndices, so only column offset applies.
  auto kBlock = str_attr("block");
  auto cgaOffsets =
      applyLinearLayout(loc, rewriter, cgaLayout, {{kBlock, ctaId}});
  // tensorStride is i64 (48-bit slots); zext the i32 offsets before
  // multiplying so we don't truncate to 32 bits.
  Value cgaColOffsetElem = cgaOffsets[1].second;
  Value cgaColOffset = b.mul(b.zext(i64_ty, cgaColOffsetElem), tensorStride[1]);
  globalPtr = b.gep(globalPtrTy, elementType, globalPtr, cgaColOffset);

  // The descriptor has the OOB extent relative to its base. We need to clamp
  // based on the CTA's column offset.
  tensorShape[1] = clampTensorDimByOffset(b, tensorShape[1], cgaColOffsetElem);

  // For scatter with padding (store-from-LDS): clamp tensor_dim0 to the
  // original column width so OOB checking drops padding elements before they
  // reach global memory.  We do this before encoding group1 so the clamped
  // value flows through naturally (matching the fillTDMDescriptor pattern).
  // tile_dim0 widening is handled later in the tile_dim0 fixup block.
  if (!isGather && padInterval > 0 && padAmount > 0) {
    Value originalColWidth = b.i32_val(blockShape.back());
    Value cmp = b.icmp_ult(tensorShape[1], originalColWidth);
    tensorShape[1] = b.select(cmp, tensorShape[1], originalColWidth);
  }

  // Update group0 with addresses and enable gather/scatter mode
  Value globalAddr = b.ptrtoint(i64_ty, globalPtr);

  Value predWithGatherScatter =
      b.or_(pred, b.i32_val(getGatherScatterModeBits(use32BitIndices)));
  group0 = vecSet(b, group0, 0, predWithGatherScatter);
  group0 = vecSet(b, group0, 2, b.trunc(i32_ty, globalAddr));

  // group0[3]: preserve type bits, set global_addr upper 25 bits
  Value globalAddrHigh = b.trunc(i32_ty, b.lshr(globalAddr, b.i64_val(32)));
  globalAddrHigh = b.and_(globalAddrHigh, b.i32_val(0x01FFFFFF));
  Value typeBits = b.and_(vecGet(b, group0, 3), b.i32_val(0xC0000000));
  group0 = vecSet(b, group0, 3, b.or_(typeBits, globalAddrHigh));

  // Update group1 with adjusted tensor shapes for proper OOB handling
  group1 = vecSet(b, group1, 1, b.shl(tensorShape[1], b.i32_val(16)));
  Value g1_2 = b.lshr(tensorShape[1], b.i32_val(16));
  g1_2 = b.or_(g1_2, b.shl(tensorShape[0], b.i32_val(16)));
  group1 = vecSet(b, group1, 2, g1_2);
  Value g1_3 = b.and_(vecGet(b, group1, 3), b.i32_val(0xFFFF << 16));
  g1_3 = b.or_(g1_3, b.lshr(tensorShape[0], b.i32_val(16)));
  group1 = vecSet(b, group1, 3, g1_3);

  // Configure multicast mask; clear the barrier-enable bit.
  Value g1_0 = vecGet(b, group1, 0);
  if (multicastMask)
    g1_0 = b.or_(g1_0, multicastMask);
  g1_0 = b.and_(g1_0, b.i32_val(0xFFFBFFFF));
  group1 = vecSet(b, group1, 0, g1_0);

  // Encode tile_dim0 for gather/scatter as the full undivided column width:
  // gather/scatter is row-indexed across all warps, so each TDM instruction
  // covers the full row.  createTDMDescriptor leaves the upper 16 bits of
  // group1[3] zero, so a plain OR is sufficient.
  if (blockShape.size() >= 2) {
    int64_t tileDim0 = blockShape.back();

    // For scatter with padding: widen tile_dim0 to include padding so the
    // hardware's LDS read stride matches the padded row width.
    if (!isGather && padInterval > 0 && padAmount > 0)
      tileDim0 += padAmount;

    Value g1_3_gs = b.and_(vecGet(b, group1, 3), b.i32_val(0xFFFF));
    g1_3_gs = b.or_(g1_3_gs, b.i32_val(tileDim0 << 16));
    group1 = vecSet(b, group1, 3, g1_3_gs);
  }
}

// Fill the per-chunk parts of a gather/scatter descriptor on top of the base.
static void fillGatherScatterChunk(RewriterBase &rewriter, Location loc,
                                   Value &group0, Value &group1, Value &group2,
                                   Value &group3, Value ldsAddr,
                                   ArrayRef<Value> rowIndices,
                                   bool use32BitIndices) {
  assert(!rowIndices.empty() && "Gather/scatter requires row indices.");
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  // group0[1]: lds_addr
  group0 = vecSet(b, group0, 1, ldsAddr);

  // tile_dim1 (group1[4] lower 16 bits): number of valid indices
  size_t numIndices = rowIndices.size();
  Value g1_4 = b.and_(vecGet(b, group1, 4), b.i32_val(0xFFFF0000));
  g1_4 = b.or_(g1_4, b.i32_val(numIndices & 0xFFFF));
  group1 = vecSet(b, group1, 4, g1_4);

  // Fill group2 and group3 with row indices
  if (use32BitIndices) {
    // 32-bit indices: 4 in group2, 4 in group3
    for (size_t i = 0; i < 4 && i < numIndices; ++i) {
      group2 = vecSet(b, group2, i, rowIndices[i]);
    }
    for (size_t i = 4; i < 8 && i < numIndices; ++i) {
      group3 = vecSet(b, group3, i - 4, rowIndices[i]);
    }
  } else {
    // 16-bit indices: pack 2 per dword
    // Indices are i16, so zero-extend to i32 before packing
    auto packIndices = [&](Value &group, size_t baseIdx) {
      for (size_t i = 0; i < 4; ++i) {
        Value dword = b.i32_val(0);
        size_t idx0 = baseIdx + i * 2;
        size_t idx1 = baseIdx + i * 2 + 1;
        if (idx0 < numIndices) {
          // Zero-extend i16 to i32, then mask (mask is technically redundant
          // but makes intent clear)
          Value idx0_i32 = b.zext(i32_ty, rowIndices[idx0]);
          dword = b.and_(idx0_i32, b.i32_val(0xFFFF));
        }
        if (idx1 < numIndices) {
          Value idx1_i32 = b.zext(i32_ty, rowIndices[idx1]);
          dword = b.or_(
              dword, b.shl(b.and_(idx1_i32, b.i32_val(0xFFFF)), b.i32_val(16)));
        }
        group = vecSet(b, group, i, dword);
      }
    };
    packIndices(group2, 0);
    packIndices(group3, 8);
  }
}

namespace {

// Emit the raw TDM intrinsic call from already-filled descriptor groups.
// Pads the group operands to the fixed 4 x <4xi32> + 1 x <8xi32> ABI, appends
// the aux-bits operand, and selects the load/store intrinsic name.  Both the
// standalone and fused emitters go through here so the intrinsic operand ABI
// is defined in one place.
void emitTDMRawIntrinsic(RewriterBase &rewriter, Location loc,
                         ArrayRef<Value> inputGroups, bool isLoad,
                         int32_t auxBits) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto v4i32Ty = VectorType::get(4, rewriter.getI32Type());
  auto v8i32Ty = VectorType::get(8, rewriter.getI32Type());
  SmallVector<Value, 6> groups(inputGroups.begin(), inputGroups.end());
  // Pad to 4 vector groups (intrinsic always takes 4 group operands).
  while (groups.size() < 4)
    groups.push_back(LLVM::ZeroOp::create(rewriter, loc, v4i32Ty));
  groups.push_back(LLVM::ZeroOp::create(rewriter, loc, v8i32Ty)); // group4
  groups.push_back(b.i32_val(auxBits));
  const char *intrinsicName = isLoad ? "llvm.amdgcn.tensor.load.to.lds"
                                     : "llvm.amdgcn.tensor.store.from.lds";
  LLVM::createLLVMIntrinsicCallOp(rewriter, loc, intrinsicName, {}, groups);
}

// Iteration advances both addresses but reuses the first interval's bounds.
// Only a wave straddling the row boundary needs multiple issues. Do this
// after fused member selection so all fields belong to the issuing wave.
void emitBoundedTDM(RewriterBase &rewriter, Location loc,
                    ArrayRef<Value> groups, bool isLoad, int32_t auxBits) {
  // Only iterated 2D loads append group 2 without group 3.
  if (groups.size() != 3)
    return emitTDMRawIntrinsic(rewriter, loc, groups, isLoad, auxBits);

  assert(isLoad && "only loads support iterated padding");
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value zero = b.i32_val(0), one = b.i32_val(1);
  Value g1 = groups[1], g2 = groups[2];
  Value valid = decode48BitValue(rewriter, b, g1, 2);
  Value rows = vecGet(b, g1, 4);
  Value packed = vecGet(b, g2, 3);
  Value count = b.lshr(packed, b.i32_val(16));
  Value total = b.add(count, one);
  // Native members of a mixed fused load have a zero group 2. A fully
  // out-of-bounds wave can repeat the all-zero mask for every interval.
  Value split = b.and_(
      b.icmp_ne(count, zero),
      b.and_(b.icmp_ne(valid, zero), b.icmp_ult(valid, b.mul(rows, total))));
  Block *entry = rewriter.getInsertionBlock();
  Block *done = entry->splitBlock(rewriter.getInsertionPoint());
  Block *fast = rewriter.createBlock(done);
  Block *tail = rewriter.createBlock(done);
  Value index = tail->addArgument(i32_ty, loc);
  rewriter.setInsertionPointToEnd(entry);
  LLVM::CondBrOp::create(rewriter, loc, split, tail, ValueRange{zero}, fast,
                         ValueRange{});
  rewriter.setInsertionPointToEnd(fast);
  emitTDMRawIntrinsic(rewriter, loc, groups, isLoad, auxBits);
  LLVM::BrOp::create(rewriter, loc, done);

  rewriter.setInsertionPointToEnd(tail);
  // Issue up to three runs: complete intervals, one partial interval,
  // and all remaining intervals with tensor_dim1 = 0. Merely shortening
  // the walk would leave stale data in the unused part of LDS.
  Value remaining = b.smax(b.sub(valid, b.mul(index, rows)), zero);
  Value empty = b.icmp_eq(remaining, zero);
  Value full = b.udiv(valid, rows);
  Value end = b.select(empty, total, b.umax(full, b.add(index, one)));
  Value last = b.icmp_eq(end, total);
  Value runCount = b.sub(b.sub(end, index), one);
  Value high = b.and_(packed, b.i32_val(0xffff));
  Value runG2 = vecSet(b, g2, 3, b.or_(high, b.shl(runCount, b.i32_val(16))));

  Value flags = vecGet(b, g1, 0);
  Value logBytes = b.and_(b.lshr(flags, b.i32_val(16)), b.i32_val(3));
  Value ldsDelta = b.shl(b.mul(index, vecGet(b, g2, 1)), logBytes);
  Value runG0 =
      vecSet(b, groups[0], 1, b.add(vecGet(b, groups[0], 1), ldsDelta));
  Value step = b.or_(b.zext(i64_ty, vecGet(b, g2, 2)),
                     b.shl(b.zext(i64_ty, high), b.i64_val(32)));
  Value delta = b.mul(b.zext(i64_ty, b.select(empty, zero, index)), step);
  advanceGlobalAddr(rewriter, b, runG0, b.shl(delta, b.zext(i64_ty, logBytes)));

  // Preserve tensor_dim0 and tile_dim0. A split wave has fewer valid
  // rows than its original 16-bit tile_dim1, so the high half stays zero.
  Value dim0Hi = b.and_(vecGet(b, g1, 2), b.i32_val(0xffff));
  Value runG1 =
      vecSet(b, g1, 2, b.or_(dim0Hi, b.shl(remaining, b.i32_val(16))));
  // As for partitioned loads, only the final issue signals the barrier.
  // Counting one issue for waits is conservative when a wave issues more.
  Value noBarrier = b.and_(flags, b.i32_val(~(1 << 18)));
  runG1 = vecSet(b, runG1, 0, b.select(last, flags, noBarrier));
  emitTDMRawIntrinsic(rewriter, loc, {runG0, runG1, runG2}, isLoad, auxBits);
  LLVM::CondBrOp::create(rewriter, loc, last, done, ValueRange{}, tail,
                         ValueRange{end});
  rewriter.setInsertionPointToStart(done);
}

// Emit a TDM intrinsic (load or store) for the given block shape.
// This handles both the 2D (d2 intrinsic) and >2D (full intrinsic) cases.
void emitTDMIntrinsic(RewriterBase &rewriter, Location loc,
                      const LLVMTypeConverter *typeConverter,
                      ArrayRef<Value> desc, size_t numDims, Type elementType,
                      SmallVector<int64_t> effectiveBlockShape, int numWarps,
                      unsigned padInterval, unsigned padAmount,
                      SmallVector<Value> globalOffset, ArrayRef<Value> dstPtrs,
                      Value pred, Value multicastMask, Value barrier,
                      const triton::LinearLayout &sharedLayout, Value ctaId,
                      bool isLoad, ArrayRef<unsigned> warpsPerCTA,
                      ArrayRef<unsigned> instrsPerCTA, unsigned instrIdx,
                      int32_t auxBits,
                      std::optional<uint32_t> warpUsedHint = std::nullopt,
                      bool isPureForm = false) {
  SmallVector<Value, 4> groups(desc.begin(),
                               desc.begin() + (numDims > 2 ? 4 : 2));
  fillTDMDescriptor(rewriter, loc, typeConverter, elementType,
                    effectiveBlockShape, numWarps, padInterval, padAmount,
                    groups, globalOffset, dstPtrs, pred, multicastMask, barrier,
                    sharedLayout, ctaId, !isLoad, warpsPerCTA, instrsPerCTA,
                    instrIdx, warpUsedHint, isPureForm);

  emitBoundedTDM(rewriter, loc, groups, isLoad, auxBits);
}

} // namespace

// Emit TDM load/store, potentially split into multiple instructions for
// partitioned shared memory.
//
// For a partitioned encoding, the warp distribution is adjusted so each wave's
// tile fits within a single LDS partition.  If there aren't enough warps to
// cover all logical pieces in one instruction, the operation is split into
// multiple sequential TDM instructions, each handling a contiguous slice of
// the tensor along partitionDim.
void emitTDMLoadStore(RewriterBase &rewriter, Location loc,
                      const LLVMTypeConverter *typeConverter,
                      ArrayRef<Value> desc, ArrayRef<int64_t> blockShape,
                      int numWarps, unsigned padInterval, unsigned padAmount,
                      ArrayRef<Value> offset, ArrayRef<Value> dstPtrs,
                      Value pred, Value multicastMask, Type elementType,
                      Value barrierPtr, bool isLoad,
                      const triton::LinearLayout &sharedLayout,
                      Attribute encoding, Value ctaId, int32_t auxBits,
                      std::optional<uint32_t> warpUsedHint, bool isPureForm) {
  size_t numDims = blockShape.size();
  assert(numDims <= 5);

  // With a hint, derive the descriptor distribution from K = popcount(hint)
  // instead of numWarps; verifier guarantees single-instruction emission
  // (incl. partitioned encodings).
  int effectiveWarps = getTDMEffectiveWarps(numWarps, warpUsedHint);

  auto [warpsPerCTA, numTDMInstructions] =
      distributeTDMWarpsAlignToPartition(blockShape, effectiveWarps, encoding);
  assert((!warpUsedHint || numTDMInstructions == 1) &&
         "verifier should guarantee single-instruction emission for the "
         "hinted path");

  // The instructions tile the block along partitionDim.
  SmallVector<unsigned> instrsPerCTA(numDims, 1);
  if (numTDMInstructions > 1) {
    unsigned partitionDim =
        cast<PartitionedSharedEncodingAttr>(encoding).getPartitionDim();
    instrsPerCTA[partitionDim] = numTDMInstructions;
  }
  SmallVector<int64_t> instrBlockShape(numDims);
  for (size_t i = 0; i < numDims; ++i)
    instrBlockShape[i] = blockShape[i] / instrsPerCTA[i];

  for (unsigned instrIdx = 0; instrIdx < numTDMInstructions; ++instrIdx) {
    // Only the last instruction signals the barrier.
    Value barrier = instrIdx + 1 == numTDMInstructions ? barrierPtr : Value();
    emitTDMIntrinsic(rewriter, loc, typeConverter, desc, numDims, elementType,
                     instrBlockShape, numWarps, padInterval, padAmount,
                     to_vector(offset), dstPtrs, pred, multicastMask, barrier,
                     sharedLayout, ctaId, isLoad, warpsPerCTA, instrsPerCTA,
                     instrIdx, auxBits, warpUsedHint, isPureForm);
  }
}

size_t getTDMGatherScatterIntrinsicCount(RankedTensorType indicesType,
                                         triton::gpu::MemDescType smemTy) {
  return analyzeGatherScatterLayout(
             indicesType, triton::gpu::toLinearLayoutIgnoringPadding(smemTy))
      .numInstructions;
}

LogicalResult emitTDMGatherScatter(
    RewriterBase &rewriter, Location loc,
    const LLVMTypeConverter *typeConverter, ArrayRef<Value> desc,
    ArrayRef<int64_t> blockShape, unsigned padInterval, unsigned padAmount,
    ArrayRef<Value> ldsPtrs, Value multicastMask, Type elementType,
    Value barrierPtr, const triton::LinearLayout &sharedLayout,
    const triton::LinearLayout &cgaLayout, Value ctaId,
    ArrayRef<Value> rowIndices, bool isGather, int numWarps,
    RankedTensorType indicesType, int32_t auxBits) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);

  assert(!rowIndices.empty() && "Gather/scatter requires row indices");

  Value userPred = vecGet(b, desc[0], 0);
  Value pred = userPred;

  bool use32BitIndices =
      indicesType.getElementType().getIntOrFloatBitWidth() == 32;

  auto analysis = analyzeGatherScatterLayout(indicesType, sharedLayout);
  auto &indexLL = analysis.indexLL;
  size_t maxIndicesPerInstr = analysis.maxIndicesPerInstr;

  auto kRegister = rewriter.getStringAttr("register");
  auto kLane = rewriter.getStringAttr("lane");
  auto kWarp = rewriter.getStringAttr("warp");

  // Apply broadcast removal to the actual row indices.
  SmallVector<Value> effectiveRowIndices(rowIndices.begin(), rowIndices.end());
  if (!analysis.removeBcastAction.isIdentity()) {
    effectiveRowIndices = analysis.removeBcastAction.apply(
        SmallVector<Value>(rowIndices.begin(), rowIndices.end()));
  }

  Value warpId = getLaneAndWarpId(rewriter, loc).second;

  // If any warp bits are free, those warps hold redundant copies.
  // Zero the pred so the instruction becomes a no-op. With a barrier, the
  // last chunk instead keeps the user's pred and set tile_dim0=0 to signal the
  // mbarrier without loading data.
  Value isActive;
  int32_t warpFreeMask = analysis.freeVarMasks.lookup(kWarp);
  if (warpFreeMask != 0) {
    isActive = b.icmp_eq(b.and_(warpId, b.i32_val(warpFreeMask)), b.i32_val(0));
    pred = b.select(isActive, pred, b.i32_val(0));
  }

  // The index encoding may cover fewer warps than the CTA actually has.
  // applyLinearLayout wraps extra warp IDs via modular arithmetic,
  // causing silent duplication. Predicate off explicitly.
  int numLayoutWarps = indexLL.getInDimSize(kWarp);
  if (numLayoutWarps < numWarps) {
    Value inRange = b.icmp_ult(warpId, b.i32_val(numLayoutWarps));
    pred = b.select(inRange, pred, b.i32_val(0));
    isActive = isActive ? b.and_(isActive, inRange) : inRange;
  }

  // chunk 0's LDS row offset (per warp); chunks 1..N-1 derive theirs as a
  // compile-time-constant delta off chunk 0 below.
  auto kBlock = rewriter.getStringAttr("block");
  Value chunk0RowOffset = applyLinearLayout(loc, rewriter, indexLL,
                                            {{kRegister, b.i32_val(0)},
                                             {kLane, b.i32_val(0)},
                                             {kWarp, warpId},
                                             {kBlock, b.i32_val(0)}})[0]
                              .second;

  // Map an LDS tile row to its (offset, partition) in shared memory, as
  // emitTDMIntrinsic does for TDM load/store.
  auto kDim0 = rewriter.getStringAttr("dim0");
  auto kDim1 = rewriter.getStringAttr("dim1");
  auto kOffset = rewriter.getStringAttr("offset");
  auto kPartition = rewriter.getStringAttr("partition");
  auto rowToShared = sharedLayout.pseudoinvert();
  Value chunk0Offset = b.i32_val(0);
  Value chunk0Partition = b.i32_val(0);
  for (auto &[name, val] :
       applyLinearLayout(loc, rewriter, rowToShared,
                         {{kDim0, chunk0RowOffset}, {kDim1, b.i32_val(0)}})) {
    if (name == kOffset)
      chunk0Offset = val;
    else if (name == kPartition)
      chunk0Partition = val;
  }

  size_t numIndicesPerWarp = effectiveRowIndices.size();

  // Get the descriptor groups (gather/scatter uses 2D format — desc has 2
  // vector entries: group0 = <4 x i32>, group1 = <8 x i32>)
  Value group0In = desc[0];
  Value group1In = desc[1];

  // For TDM gather/scatter, we need group2 and group3 for indices
  auto v4i32Ty = VectorType::get(4, rewriter.getI32Type());
  Value group2Zero = LLVM::ZeroOp::create(rewriter, loc, v4i32Ty);
  Value group3Zero = LLVM::ZeroOp::create(rewriter, loc, v4i32Ty);

  Type sharedPtrTy = ptr_ty(rewriter.getContext(), 3);

  // The lds-trick scales each chunk's element-offset delta to bytes; the
  // gather/scatter verifier guarantees >=1-byte elements, so this never
  // truncates to 0.
  unsigned elemBytes = elementType.getIntOrFloatBitWidth() / 8;

  bool hasPadding = padInterval > 0 && padAmount > 0;
  if (hasPadding) {
    Value iVal = b.i32_val(log2(padInterval));
    Value pVal = b.i32_val(log2(padAmount));
    Value padOffset = b.shl(i32_ty, b.ashr(chunk0Offset, iVal), pVal);
    chunk0Offset = b.add(chunk0Offset, padOffset);
  }

  // chunk 0's LDS address in partition buffer chunk0Partition ^ partXor,
  // built once per buffer.
  llvm::SmallDenseMap<int32_t, Value> chunk0LdsAddrs;
  auto getChunk0LdsAddr = [&](int32_t partXor) -> Value {
    if (Value addr = chunk0LdsAddrs.lookup(partXor))
      return addr;
    Value base = ldsPtrs[0];
    if (ldsPtrs.size() > 1) {
      auto vecTy = VectorType::get({static_cast<int64_t>(ldsPtrs.size())},
                                   ldsPtrs[0].getType());
      Value basesVec = b.undef(vecTy);
      for (size_t i = 0; i < ldsPtrs.size(); ++i)
        basesVec = b.insert_element(basesVec, ldsPtrs[i], b.i32_val(i));
      base = b.extract_element(basesVec,
                               b.xor_(chunk0Partition, b.i32_val(partXor)));
    }
    Value addr =
        b.ptrtoint(i32_ty, b.gep(sharedPtrTy, elementType, base, chunk0Offset));
    chunk0LdsAddrs[partXor] = addr;
    return addr;
  };

  // Build the chunk-invariant base once; the loop below only re-stamps the
  // per-chunk lds_addr and indices.
  Value baseGroup0 = group0In;
  Value baseGroup1 = group1In;
  prepareGatherScatterDescriptorBase(
      rewriter, loc, elementType, to_vector(blockShape), padInterval, padAmount,
      baseGroup0, baseGroup1, pred, multicastMask, cgaLayout, ctaId,
      use32BitIndices, isGather);

  // Carry group0 forward so each chunk updates the descriptor produced for the
  // preceding chunk rather than independently rebuilding it from the base.
  Value g0 = baseGroup0;
  // Issue multiple TDM instructions if needed
  for (size_t instrIdx = 0; instrIdx < analysis.numInstructions; ++instrIdx) {
    g0 = sequenceGroup0(rewriter, loc, g0);
    size_t startIdx = instrIdx * maxIndicesPerInstr;
    size_t endIdx = std::min(startIdx + maxIndicesPerInstr, numIndicesPerWarp);

    // Get the subset of indices for this batch
    SmallVector<Value> batchIndices(effectiveRowIndices.begin() + startIdx,
                                    effectiveRowIndices.begin() + endIdx);

    Value g1 = baseGroup1;
    Value g2 = group2Zero;
    Value g3 = group3Zero;

    // Per-chunk lds_addr (g0[1]): chunk0_addr in the chunk's partition buffer
    // + a compile-time-constant byte delta, so the backend emits
    // `s_add_co_i32 sX, chunk0_addr, <imm>` per chunk instead of a separate
    // per-chunk LDS-address SGPR.
    //
    // chunk i's register-offset delta from chunk 0, evaluated at warp 0.
    // applyLinearLayout is linear in `register`, so the per-warp term cancels
    // (LL(register=0) == 0) and the delta is a compile-time constant.  Adding
    // it to chunk0's address (rather than XOR-ing, as applyLinearLayout
    // would) is exact because the index layout is a permutation matrix
    // (distributed / LinearEncodingAttr invariant): register and warp own
    // disjoint output bits, so XOR == integer add for these layouts.  The
    // unswizzled shared layout keeps those row bits disjoint in the offset.
    int64_t rowDelta = indexLL
                           .apply({{kRegister, (int32_t)startIdx},
                                   {kLane, 0},
                                   {kWarp, 0},
                                   {kBlock, 0}})[0]
                           .second;
    int64_t elemDelta = 0;
    int32_t partDelta = 0;
    for (auto [name, val] :
         rowToShared.apply({{kDim0, (int32_t)rowDelta}, {kDim1, 0}})) {
      if (name == kOffset)
        elemDelta = val;
      else if (name == kPartition)
        partDelta = val;
    }
    if (hasPadding) {
      // padInterval divides the innermost block dim (enforced by the
      // verifier) and elemDelta is a multiple of it, so pad() distributes:
      // pad(a+delta) == pad(a) + pad(delta).
      elemDelta += (elemDelta / padInterval) * padAmount;
    }
    Value ldsAddr = getChunk0LdsAddr(partDelta);
    if (elemDelta != 0)
      ldsAddr = b.add(ldsAddr, b.i32_val(elemDelta * (int64_t)elemBytes));

    fillGatherScatterChunk(rewriter, loc, g0, g1, g2, g3, ldsAddr, batchIndices,
                           use32BitIndices);

    // Only the last chunk signals the barrier; in-order completion per wave
    // makes its arrival cover the earlier chunks.
    if (barrierPtr && instrIdx == analysis.numInstructions - 1) {
      if (isActive) {
        g0 =
            vecSet(b, g0, 0,
                   b.or_(userPred,
                         b.i32_val(getGatherScatterModeBits(use32BitIndices))));
        predicateTDMViaTileDim0(b, g1, isActive);
      }
      setTDMBarrier(b, g1, barrierPtr);
    }

    auto v8i32Ty = VectorType::get(8, rewriter.getI32Type());
    Value group4Zero = LLVM::ZeroOp::create(rewriter, loc, v8i32Ty);

    const char *intrinsicName = isGather ? "llvm.amdgcn.tensor.load.to.lds"
                                         : "llvm.amdgcn.tensor.store.from.lds";
    LLVM::createLLVMIntrinsicCallOp(
        rewriter, loc, intrinsicName, {},
        {g0, g1, g2, g3, group4Zero, b.i32_val(auxBits)});
  }
  return success();
}

SmallVector<Value>
emitTDMPrefetch(RewriterBase &rewriter, Location loc, ArrayRef<Value> desc,
                ArrayRef<int64_t> prefetchShape, Attribute issueEncoding,
                ArrayRef<Value> offset, Value pred, Type elementType,
                Value laneId, Value warpId, Value ctaId, bool isSpeculative) {
  // TDM prefetch uses the same syntax as a regular load. Each lane can prefetch
  // a different address; hardware aligns to a 256-byte boundary and makes that
  // 256-byte region available in L2. We distribute the nD tile across CTAs,
  // warps, and lanes so the whole tile is covered by prefetches.
  // Speculative prefetches may go out of bounds: hardware drops a prefetch
  // whose translation is not cached. Non-speculative prefetches walk the page
  // table, so each coordinate is clamped to its dimension, as TDM loads.
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  int numDims = prefetchShape.size();
  Type globalPtrTy = ptr_ty(loc.getContext(), 1);

  // Decode TDM descriptor to get the base pointer, shape, and strides.
  // desc has 2 (2D) or 4 (3D-5D) vector entries.
  auto [basePtr, tensorShape, tensorStride] =
      mlir::LLVM::AMD::decodeTDMDescriptorFull(rewriter, loc, desc, numDims);

  auto dot64 = [&](ArrayRef<Value> indices, ArrayRef<Value> strides) {
    Value ret = b.i64_val(0);
    for (auto [index, stride] : llvm::zip(indices, strides)) {
      assert(stride.getType() == i64_ty && "Expected TDM stride to be i64.");
      ret = b.add(ret, b.mul(b.zext(i64_ty, index), stride));
    }
    return ret;
  };

  // Apply the passed offsets to the base pointer.
  Value tileOffset = dot64(offset, tensorStride);
  auto tilePtr = b.gep(globalPtrTy, elementType, basePtr, tileOffset);

  SmallVector<Value> lastIndex;
  for (Value dim : tensorShape)
    lastIndex.push_back(b.sub(dim, b.i32_val(1)));

  // Offset of the last element from tilePtr; rows may be padded.
  Value maxInBoundsLocalOffset =
      b.sub(dot64(lastIndex, tensorStride), tileOffset);

  int elemPerPrefetch = triton::amdgpu::getTDMPrefetchWidthInElem(elementType);

  auto ll = triton::gpu::toLinearLayout(prefetchShape, issueEncoding);

  auto kRegister = rewriter.getStringAttr("register");
  auto kLane = rewriter.getStringAttr("lane");
  auto kWarp = rewriter.getStringAttr("warp");
  auto kBlock = rewriter.getStringAttr("block");

  // Adjust the inner stride (always 1) to the number of elements per prefetch
  auto scaledStride = tensorStride;
  scaledStride.back() = b.i64_val(elemPerPrefetch);

  auto baseIndices = applyLinearLayout(loc, rewriter, ll,
                                       {{kRegister, b.i32_val(0)},
                                        {kLane, laneId},
                                        {kWarp, warpId},
                                        {kBlock, ctaId}});

  constexpr int cacheScope = 8; // (8) = L2 scope
  const int hintValue = cacheScope | static_cast<int>(!isSpeculative);
  IntegerAttr hint = rewriter.getI32IntegerAttr(hintValue);

  auto freeMasks = ll.getFreeVariableMasks();
  assert(freeMasks.lookup(kRegister) == 0 &&
         "TDM prefetch issue layout does not repeat registers");
  // Warps and CTAs that repeat lines of another warp or CTA are inactive, like
  // a false pred.
  Value active = pred;
  for (auto [dim, id] : {std::pair(kWarp, warpId), std::pair(kBlock, ctaId)}) {
    int32_t mask = freeMasks.lookup(dim);
    if (mask == 0)
      continue;
    Value ownsLines = b.icmp_eq(b.and_(id, b.i32_val(mask)), b.i32_val(0));
    active = b.and_(active, ownsLines);
  }

  // Iterate over each register and emit a prefetch intrinsic
  SmallVector<Value> offsets(ll.getInDimSize(kRegister));
  for (int reg = 0; reg < ll.getInDimSize(kRegister); reg++) {
    auto regIndices =
        ll.apply({{kRegister, reg}, {kLane, 0}, {kWarp, 0}, {kBlock, 0}});

    // XOR the base indices with the register specific indices
    SmallVector<Value> indices;
    for (auto [base, regIdx] : llvm::zip(baseIndices, regIndices)) {
      assert(base.first == regIdx.first);
      Value combined = b.xor_(base.second, b.i32_val(regIdx.second));
      indices.emplace_back(combined);
    }

    // Compute the local offset from tile ptr for this prefetch based on the
    // computed indices
    Value localOffset = dot64(indices, scaledStride);

    // Non-speculative prefetches clamp each coordinate to its dimension.
    Value addrOffset = localOffset;
    if (!isSpeculative) {
      SmallVector<Value> coords;
      for (int d = 0; d < numDims; ++d) {
        Value local = indices[d];
        if (d == numDims - 1)
          local = b.mul(local, b.i32_val(elemPerPrefetch));
        Value coord = b.add(offset[d], local);
        // Unsigned min also clamps negative coordinates.
        coords.push_back(b.umin(coord, lastIndex[d]));
      }
      addrOffset = b.sub(dot64(coords, tensorStride), tileOffset);
    }

    // Predicate and emit prefetch
    // For inactive threads we clamp the address to the last valid address
    Value clampedLocalOffset =
        b.select(active, addrOffset, maxInBoundsLocalOffset);
    Value prefetchPtr =
        b.gep(globalPtrTy, elementType, tilePtr, clampedLocalOffset);

    ROCDL::GlobalPrefetchOp::create(rewriter, loc, prefetchPtr, hint, {}, {},
                                    {});

    // For unit testing, return the prefetched offset from basePtr.
    offsets[reg] = b.add(clampedLocalOffset, tileOffset);
  }
  return offsets;
}

// ---------------------------------------------------------------------------
// TDM fused copy emit.

namespace {

// Fill one member descriptor for the fused load emit.
SmallVector<Value, 4>
fillFusedTDMDescriptorMember(RewriterBase &rewriter, Location loc,
                             const LLVMTypeConverter *typeConverter,
                             const TDMFusedLoadMemberInfo &m, int numWarps,
                             Value ctaId, uint32_t hint) {
  int effectiveWarps = static_cast<int>(llvm::popcount(hint));
  auto [warpsPerCTA, numTDMInstructions] =
      ::mlir::LLVM::AMD::distributeTDMWarpsAlignToPartition(
          m.shapePerCTA, effectiveWarps, m.sharedEncoding);
  assert(numTDMInstructions == 1 &&
         "verifier guarantees single-instruction emission for hinted ops");
  (void)numTDMInstructions;

  SmallVector<Value, 4> filled(m.desc.begin(), m.desc.end());
  SmallVector<Value> offsets(m.copyOffsets.begin(), m.copyOffsets.end());
  SmallVector<unsigned> instrsPerCTA(m.shapePerCTA.size(), 1);
  fillTDMDescriptor(rewriter, loc, typeConverter, m.elementType, m.shapePerCTA,
                    numWarps, m.padInterval, m.padAmount, filled, offsets,
                    m.dstPtrs, m.pred, m.multicastMask, /*barrierPtr=*/Value(),
                    m.sharedLayout, ctaId, /*isStore=*/false, warpsPerCTA,
                    instrsPerCTA, /*instrIdx=*/0, hint);
  return filled;
}

// Returns a wave-uniform i1 (all lanes agree, since it depends only on warpId):
// true for the waves whose warp belongs to `hint`, i.e. bit `warpId` is set.
// Drives the per-member `select` that picks this wave's descriptor.
Value buildTDMFusedMemberActivePredicate(RewriterBase &rewriter, Location loc,
                                         uint32_t hint) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto [_laneId, warpId] = getLaneAndWarpId(rewriter, loc);
  Value bit = b.and_(b.lshr(b.i32_val(hint), warpId), b.i32_val(1));
  return b.icmp_ne(bit, b.i32_val(0));
}

} // namespace

// Emit one fused TDM load for a group.  Store fusion is not supported.
void emitTDMLoadFused(RewriterBase &rewriter, Location loc,
                      const LLVMTypeConverter *typeConverter,
                      ArrayRef<TDMFusedLoadMemberInfo> members, int numWarps,
                      Value ctaId, int32_t auxBits,
                      ArrayRef<uint32_t> memberHints) {
  size_t N = members.size();
  assert(N >= 2 && N <= 4 && members.size() == N && memberHints.size() == N &&
         "fused TDM load invariants");

  auto b = TritonLLVMOpBuilder(loc, rewriter);
  ArrayRef<uint32_t> hintPerMember = memberHints;

  SmallVector<SmallVector<Value, 4>, 4> filledPerMember(N);
  for (size_t i = 0; i < N; ++i)
    filledPerMember[i] =
        fillFusedTDMDescriptorMember(rewriter, loc, typeConverter, members[i],
                                     numWarps, ctaId, hintPerMember[i]);

  // A fused load can mix native padding and iteration. Supply a zero
  // group 2 for members that do not need iteration.
  size_t numGroups = 0;
  for (auto &filled : filledPerMember)
    numGroups = std::max(numGroups, filled.size());
  for (auto &filled : filledPerMember)
    if (filled.size() < numGroups)
      filled.push_back(
          LLVM::ZeroOp::create(rewriter, loc, filled[0].getType()));

  // Build predicates for all but the last member; the last is the default.
  SmallVector<Value, 4> memberActive(N - 1);
  for (size_t s = 0; s + 1 < N; ++s)
    memberActive[s] =
        buildTDMFusedMemberActivePredicate(rewriter, loc, hintPerMember[s]);

  // Pick the descriptor for this wave with a scalar select chain.
  // FIXME(perf): descriptor groups that are loop-invariant across members
  // (e.g. identical across the group) produce redundant selects; hoist those
  // out of the per-group loop instead of rebuilding a full chain for each.
  SmallVector<Value, 6> args(numGroups);
  for (size_t g = 0; g < numGroups; ++g) {
    Value acc = filledPerMember[N - 1][g];
    for (size_t s = N - 1; s-- > 0;)
      acc = b.select(memberActive[s], filledPerMember[s][g], acc);
    args[g] = acc;
  }

  emitBoundedTDM(rewriter, loc, args, /*isLoad=*/true, auxBits);
}
} // namespace mlir::LLVM::AMD

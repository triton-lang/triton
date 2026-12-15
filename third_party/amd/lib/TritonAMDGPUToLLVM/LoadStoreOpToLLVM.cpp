#include "AsyncUtility.h"
#include "AtomicRMWOpsEmitter.h"
#include "BufferOpsEmitter.h"
#include "Dialect/TritonAMDGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TDMUtility.h"
#include "TargetInfo.h"
#include "Utility.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"

using namespace mlir;
using namespace mlir::triton::gpu;

using ::mlir::LLVM::AMD::getVectorSize;
using ::mlir::LLVM::AMD::llLoad;
using ::mlir::LLVM::AMD::llStore;
using ::mlir::triton::AMD::TargetInfo;
using ::mlir::triton::gpu::getTotalElemsPerThread;
using triton::amdgpu::ISAFamily;

namespace {

Value emitCtaMulticastMaskIfSupported(RewriterBase &rewriter, Location loc,
                                      const AMD::TargetInfo &targetInfo,
                                      const LinearLayout &layout,
                                      Value ctaId = Value()) {
  if (!targetInfo.supportsMulticast())
    return Value();
  if (!ctaId)
    ctaId = targetInfo.getClusterCTAId(rewriter, loc);
  return LLVM::AMD::emitCtaMulticastMask(
      rewriter, loc, ctaId, layout, targetInfo.getMaxMulticastMaskPopcount());
}

// Returns the shared memory base of a TDM access, i.e. the allocation base
// advanced by the subview's offset. TDM lowerings pad the offsets they add to
// this base, so the subview's offset is padded separately, which is exact
// because the memdesc_subslice verifier keeps it bitwise disjoint from them.
Value getTDMSharedMemoryBase(Location loc, RewriterBase &rewriter,
                             const LLVM::SharedMemoryObject &smemObj,
                             MemDescType memDescTy) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Value offset = smemObj.getShmemOffset(loc, rewriter, memDescTy);
  offset =
      applyPadding(loc, rewriter, offset,
                   getPaddedSharedShifts(memDescTy.getEncoding(),
                                         memDescTy.getElementTypeBitWidth(),
                                         /*offsetInBytes=*/false));
  Value base = smemObj.getBase();
  return b.gep(base.getType(), smemObj.getBaseElemType(), base, offset);
}

// Partitioned layouts take one base per partition; the TDM verifiers reject
// subviews of them.
SmallVector<Value>
getTDMSharedMemoryBases(Location loc, RewriterBase &rewriter,
                        const LLVM::SharedMemoryObject &smemObj,
                        MemDescType memDescTy) {
  if (isa<PartitionedSharedEncodingAttr>(memDescTy.getEncoding()))
    return llvm::to_vector(smemObj.getBases());
  return {getTDMSharedMemoryBase(loc, rewriter, smemObj, memDescTy)};
}

// TDM addresses shared memory through the layout of the whole allocation, with
// one dimension per descriptor dimension. Restore leading unit dimensions for
// rank-reducing accesses. The verifiers require pipeline buffers to be selected
// before the transfer.
triton::LinearLayout getTDMSharedLayout(MemDescType memDescTy, int rank) {
  triton::LinearLayout layout = toLinearLayoutIgnoringPadding(memDescTy);
  assert(layout.getNumOutDims() <= rank &&
         "TDM verifiers reject allocations of higher rank than the descriptor");
  SmallVector<int64_t> shape(rank - layout.getNumOutDims(), 1);
  llvm::append_range(shape, layout.getOutDimSizes());
  return triton::reshapeLayout(memDescTy.getContext(), layout, shape);
}

std::optional<const char *> getAMDGPUMemScopeStr(MemSyncScope scope) {
  switch (scope) {
  case MemSyncScope::GPU:
    return "agent";
  case MemSyncScope::CTA:
    return "workgroup";
  // The default AMDHSA LLVM Sync Scope is "system", so no string is
  // provided here
  case MemSyncScope::SYSTEM:
  default:
    return "";
  }
}

std::pair<bool, bool> getOrderingFlags(MemSemantic memOrdering) {
  bool emitReleaseFence = false;
  bool emitAcquireFence = false;
  switch (memOrdering) {
  case MemSemantic::RELAXED:
    // In this case, no memory fences are needed
    break;
  case MemSemantic::RELEASE:
    emitReleaseFence = true;
    break;
  case MemSemantic::ACQUIRE:
    emitAcquireFence = true;
    break;
  case MemSemantic::ACQUIRE_RELEASE:
    emitAcquireFence = true;
    emitReleaseFence = true;
  default:
    // default == acq_rel, so we emit the same barriers
    emitAcquireFence = true;
    emitReleaseFence = true;
  }
  return {emitAcquireFence, emitReleaseFence};
}

LogicalResult emitFence(Operation *op, ConversionPatternRewriter &rewriter,
                        Location loc, MemSemantic memOrdering,
                        MemSyncScope memScope, bool preAtomic) {
  // This function emits an LLVM::FenceOp which will get lowered by the
  // LLVM backend to the right scope and ordering instructions, as
  // described in the "atomicrmw" entries for "global" address-space,
  // in the "AMDHSA Memory Model Code Sequences GFX942"
  // table in https://llvm.org/docs/AMDGPUUsage.html#memory-model-gfx942
  //
  // Triton supports three scopes for atomic access
  // 1. System
  // 2. GPU (default) ('Agent' for AMDGPU)
  // 3. CTA ('Workgroup' for AMDGPU)
  //
  // and 4 orderings
  // 1. Relaxed
  // 2. Acquire
  // 3. Release
  // 4. AcquireRelease
  //
  // The following table shows the scope and ordering instructions that
  // are emitted by this function for each combination of scope and ordering
  // for buffer-atomic instructions.
  //
  // Note: In the following comments, "[buffer-atomic_0.. buffer-atomic_n]"
  // represents a sequence of buffer-atomic instructions that are lowered from
  // a single tl.atomic_*
  //
  // Unordered(Relaxed):
  //   agent/workgroup: Instr seq: [buffer-atomic_0.. buffer-atomic_n]
  //                    No scope/ordering instrs are required.
  //   system: //TODO:
  // Acquire:
  //   workgroup: Instr seq: [buffer-atomic_0.. buffer-atomic_n]
  //              All waves in the workgroup use same L1 and L2.
  //              No scope/ordering instrs are required.
  //   agent: Instr seq: [buffer-atomic_0.. buffer-atomic_n],
  //                     s_waitcnt vmcnt(0), buffer_inv sc1=1
  //          Waves across an agent may use different L1 and L2.
  //          Atomic ops bypass L1 and operate on L2.
  //          s_waitcnt vmcnt(0) ensures that the atomicrmw has completed
  //          before invalidating the cache. buffer_inv sc1=1 will a) L1:
  //          invalidate cache b) L2: Invalidate non-coherently modified lines
  //          if multiple L2s are configured, NOP otherwise. This buffer_inv
  //          ensures that following loads do not see stale global values.
  //   system: //TODO:
  //
  // Release:
  //   workgroup: Instr seq: [buffer-atomic_0.. buffer-atomic_n]
  //              All waves in the workgroup use same L1 and L2 so all
  //              previous global writes of a waver are visible to all other
  //              waves in the workgroup. LDS operations for all waves are
  //              executed in a total global ordering and are observed by all
  //              waves in the workgroup. So LDS stores issued before the
  //              release will be visible to LDS loads after the read of the
  //              released buffer-atomic. So, swait_cnt lgkmcnt is not
  //              required.
  //   agent: Instr seq: buffer_wbl2 sc1=1, s_waitcnt vmcnt(0),
  //                     [buffer-atomic_0.. buffer-atomic_n]
  //          buffer_wbl2 sc1=1 ensures that dirtly L2 lines are visible to
  //          CUs that don't use the same L2.
  //          From SIMemoryLegalizer.cpp SIGfx940CacheControl::insertRelease:
  //            "Inserting a "S_WAITCNT vmcnt(0)" before is not required
  //             because the hardware does not reorder memory operations by
  //             the same wave with respect to a following "BUFFER_WBL2".
  //             The "BUFFER_WBL2" is guaranteed to initiate writeback of
  //             any dirty cache lines of earlier writes by the same wave.
  //             A "S_WAITCNT vmcnt(0)" is needed after to ensure the writeback
  //             has completed.""
  //   system: //TODO:
  //
  // AcquireRelease:
  //   Instr seq: Release scope/order insts,
  //              [buffer-atomic_0..buffer-atomic_n],
  //              Acquire scope/order instrs.
  //
  // LLVM::FenceOp lowering will emit the required cache ops and s_waitcnt
  // vmcnt(0) instrs

  auto [emitAcquireFence, emitReleaseFence] = getOrderingFlags(memOrdering);
  if (MemSyncScope::SYSTEM == memScope)
    return rewriter.notifyMatchFailure(
        op, "System memory scope is not supported for Buffer Atomic Ops");
  auto scopeStr = getAMDGPUMemScopeStr(memScope);
  if (!scopeStr)
    return rewriter.notifyMatchFailure(
        op, "Unsupported memory scope for Buffer Atomic Ops");

  StringAttr scope = mlir::StringAttr::get(loc.getContext(), *scopeStr);

  if (emitReleaseFence && preAtomic) {
    LLVM::FenceOp::create(rewriter, loc, TypeRange{},
                          LLVM::AtomicOrdering::release, scope);
  }

  if (emitAcquireFence && !preAtomic) {
    LLVM::FenceOp::create(rewriter, loc, TypeRange{},
                          LLVM::AtomicOrdering::acquire, scope);
  }
  return success();
}

Value emitRedundantThreadPredicateNonNull(
    const llvm::MapVector<StringAttr, int32_t> &freeVarMasks,
    ConversionPatternRewriter &rewriter, Location loc,
    const TargetInfo &targetInfo) {
  auto res =
      emitRedundantThreadPredicate(freeVarMasks, rewriter, loc, targetInfo);
  if (!res) {
    TritonLLVMOpBuilder b(loc, rewriter);
    return b.i1_val(true);
  }
  return res;
}

std::pair<Block *, Block *> emitBranch(RewriterBase &rewriter, Location loc,
                                       Value cond) {
  Block *currentBlock = rewriter.getInsertionBlock();
  Block *after = currentBlock->splitBlock(rewriter.getInsertionPoint());
  Block *body = rewriter.createBlock(after);
  rewriter.setInsertionPointToEnd(currentBlock);
  LLVM::CondBrOp::create(rewriter, loc, cond, body, after);
  rewriter.setInsertionPointToStart(body);
  LLVM::BrOp::create(rewriter, loc, after);
  rewriter.setInsertionPointToStart(body);
  return {body, after};
}

Value selectLdsAddressForPredicate(TritonLLVMOpBuilder &b, Value pred,
                                   Value shmemAddr) {
  Value outOfRangeAddress =
      b.inttoptr(shmemAddr.getType(), b.i32_val(0x7FFFFFFF));
  return b.select(pred, shmemAddr, outOfRangeAddress);
}

FailureOr<int32_t> getTDMCtrlBits(Operation *op, triton::CacheModifier cache,
                                  Attribute cachePolicy,
                                  std::optional<MemSyncScope> scope,
                                  bool isLoad, const TargetInfo &targetInfo) {
  // The verifier keeps cache modifier apart from the cache policy and scope.
  if (cache != triton::CacheModifier::NONE)
    return LLVM::AMD::getCtrlBitsForCacheModifierOnTarget(cache, isLoad,
                                                          targetInfo);
  return LLVM::AMD::getBufferLoadStoreCtrlBits(op, cachePolicy, scope, isLoad,
                                               targetInfo);
}

// Contains some helper functions for both Load and Store conversions.
// The resource descriptor of a buffer op: the converted descriptor operand,
// or a default one built from a pointer base.
Value getResourceDescriptor(LLVM::AMD::BufferEmitter &bufferEmitter, Value base,
                            Value llBase) {
  if (isa<triton::amdgpu::BufferDescType>(base.getType()))
    return llBase;
  return bufferEmitter.createResourceDescriptor(llBase,
                                                /*numRecords=*/Value());
}

struct LoadStoreConversionBase {
  explicit LoadStoreConversionBase(const AMD::TargetInfo &targetInfo,
                                   ModuleAxisInfoAnalysis &axisAnalysisPass)
      : targetInfo(targetInfo), axisAnalysisPass(axisAnalysisPass) {}

  // Whether a tensor `soffset` has the same value in every lane of an
  // instruction: each lane basis of its layout stays within a block of equal
  // values (AxisInfo constancy), so the first lane's value is every lane's.
  bool isLaneUniform(Value soffset) const {
    auto tensorTy = cast<RankedTensorType>(soffset.getType());
    auto *axisInfo = axisAnalysisPass.getAxisInfo(soffset);
    if (!axisInfo)
      return false;
    LinearLayout layout = triton::gpu::toLinearLayout(tensorTy);
    StringAttr kLane = StringAttr::get(tensorTy.getContext(), "lane");
    for (const auto &basis : layout.getBases().lookup(kLane)) {
      for (auto [dim, coord] : llvm::enumerate(basis)) {
        uint64_t constancy =
            llvm::bit_floor(static_cast<uint64_t>(axisInfo->getConstancy(dim)));
        if (static_cast<uint64_t>(coord) >= constancy)
          return false;
      }
    }
    return true;
  }

  // Read one element of a lane-uniform tensor `soffset` from the first lane,
  // as the scalar offset in bytes.
  Value getTensorScalarOffsetBytes(RewriterBase &rewriter, Location loc,
                                   LLVM::AMD::BufferEmitter &bufferEmitter,
                                   Type elemTy, Value soffset) const {
    Value uniform =
        ROCDL::ReadfirstlaneOp::create(rewriter, loc, {i32_ty}, soffset);
    return bufferEmitter.getScalarOffsetBytes(elemTy, uniform);
  }

  // Get the scalar offset in bytes of each unique element of an atomic
  // load/store.
  FailureOr<SmallVector<Value>> getAtomicScalarOffsetBytes(
      Operation *op, RewriterBase &rewriter, Location loc,
      LLVM::AMD::BufferEmitter &bufferEmitter, Type elemTy, Value soffset,
      Value llSoffset, size_t numElems) const {
    if (!soffset || !isa<RankedTensorType>(soffset.getType()))
      return SmallVector<Value>(
          numElems, bufferEmitter.getScalarOffsetBytes(elemTy, llSoffset));
    if (!isLaneUniform(soffset))
      return op->emitOpError(
          "can't prove the soffset tensor is the same across the lanes of a "
          "wave");
    SmallVector<Value> soffsetBytes;
    for (Value elem : unpackUniqueTensorElements(loc, llSoffset, rewriter))
      soffsetBytes.push_back(getTensorScalarOffsetBytes(
          rewriter, loc, bufferEmitter, elemTy, elem));
    return soffsetBytes;
  }

  // Create a LLVM vector of type `vecTy` containing all zeros
  Value createZeroVector(OpBuilder &builder, Location loc,
                         VectorType vecTy) const {
    mlir::Attribute zeroAttr = builder.getZeroAttr(vecTy.getElementType());
    auto denseValue =
        DenseElementsAttr::get(cast<mlir::ShapedType>(vecTy), zeroAttr);
    Value zeroVal = LLVM::ConstantOp::create(builder, loc, vecTy, denseValue);
    return zeroVal;
  }

  // Given a vector of values `elems` and a starting point `start`, create a
  // LLVM vector of length `vec` whose elements are `elems[start, ...,
  // elems+vec-1]`
  Value packElementRangeIntoVector(RewriterBase &rewriter,
                                   const LLVMTypeConverter *typeConverter,
                                   Location loc, VectorType vecTy,
                                   ArrayRef<Value> elems, int64_t start) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    int64_t vec = vecTy.getNumElements();
    // If we need to mask the loaded value with other elements
    Value v = b.undef(vecTy);
    for (size_t s = 0; s < vec; ++s) {
      Value otherElem = elems[start + s];
      Value indexVal =
          LLVM::createIndexConstant(rewriter, loc, typeConverter, s);
      v = b.insert_element(vecTy, v, otherElem, indexVal);
    }
    return v;
  }

  // Return a tensor of pointers with the same type of `basePtr` (or of a
  // buffer descriptor's element type) and the same shape of `offset`
  Type getPointerTypeWithShape(Value basePtr, Value offset) const {
    return LLVM::AMD::getPointerTypeWithShape(basePtr, offset);
  }

  // Unpack the elements contained in a `llvmStruct` into a `SmallVector` of
  // `Value`s. While you do that, check also the alignment of the mask and
  // update the vector length `vec` accordingly
  SmallVector<Value>
  getMaskElemsAndUpdateVeclen(ConversionPatternRewriter &rewriter, Location loc,
                              Value llMask, Value mask, unsigned &vec) const {
    SmallVector<Value> maskElems;
    if (llMask) {
      vec = std::min<size_t>(vec, getMaskAlignment(mask));
      maskElems = unpackTensorElements(loc, llMask, rewriter, mask.getType());
    }
    return maskElems;
  }

  unsigned getMaskAlignment(Value mask) const {
    return axisAnalysisPass.getMaskAlignment(mask);
  }

protected:
  const AMD::TargetInfo &targetInfo;
  ModuleAxisInfoAnalysis &axisAnalysisPass;
};

// Contains some helper functions for direct to lds loads.
struct DirectToLdsLoadConversionBase : public LoadStoreConversionBase {
  explicit DirectToLdsLoadConversionBase(
      const AMD::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass)
      : LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  // Like `getMaskElemsAndUpdateVeclen` but also records the vector sizes the
  // pointers/offsets and the mask each allow in `vecInfo`
  SmallVector<Value> getMaskElemsAndDirectToLdsVec(
      ConversionPatternRewriter &rewriter, Location loc, Value llMask,
      Value mask, unsigned &vec, LLVM::AMD::DirectToLdsVecInfo &vecInfo) const {
    vecInfo.fromPtr = vec;
    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);
    vecInfo.fromMask = mask ? getMaskAlignment(mask) : vec;
    return maskElems;
  }

  LogicalResult
  checkCanLoadDirectToLDS(Operation *op, RankedTensorType srcTy,
                          Attribute dstEnc, ArrayRef<int64_t> dstAllocShape,
                          unsigned &vec,
                          LLVM::AMD::DirectToLdsVecInfo vecInfo) const {
    std::string reason;
    if (LLVM::AMD::canLoadDirectToLDS(targetInfo, srcTy, dstEnc, dstAllocShape,
                                      vec, vecInfo, &reason))
      return success();
    return op->emitError() << "cannot lower '" << op->getName()
                           << "' to a direct-to-LDS copy: " << reason;
  }

  // For each load emit the computation to get the lane id offset which holds
  // the source pointers/offsets we need to store to shared memory
  SmallVector<Value>
  emitSwizzledLaneOffsets(RewriterBase &rewriter, Operation *op,
                          RankedTensorType srcTy, MemDescType swizzledTy,
                          MemDescType flatTy, Value llDst, Type resElemTy,
                          unsigned vec) const {
    auto loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);

    // Create regToShared layout for the swizzled and flat encoding
    auto regLayout = triton::gpu::toLinearLayout(srcTy);

    auto sharedSwizz = triton::gpu::toLinearLayout(swizzledTy);
    auto sharedFlat = triton::gpu::toLinearLayout(flatTy);

    auto regToSharedSwizzled = regLayout.invertAndCompose(sharedSwizz);
    auto regToSharedFlat = regLayout.invertAndCompose(sharedFlat);

    MLIRContext *ctx = rewriter.getContext();
    StringAttr kBlock = str_attr("block");
    StringAttr kRegister = str_attr("register");
    StringAttr kLane = str_attr("lane");
    StringAttr kWarp = str_attr("warp");
    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    Value blockId = b.i32_val(0);

    int numberOfLoads = regToSharedSwizzled.getInDimSize(kRegister) / vec;

    // For each load compute the difference between the flat and the swizzled
    // linear offsets into shared memory
    // TODO (alex): this is only correct as long as the lds view is a contiguous
    // block. So this can break if we slice along the 2 minor dimensions
    SmallVector<Value> swizzledOffsets;
    swizzledOffsets.reserve(numberOfLoads);
    auto vecVal = b.i32_val(vec);
    for (int i = 0; i < numberOfLoads; i++) {
      auto regId = b.i32_val(i * vec);

      std::array<std::pair<StringAttr, Value>, 4> indices{{
          {kRegister, regId},
          {kLane, laneId},
          {kWarp, warpId},
          {kBlock, blockId},
      }};

      Value swizzledOffset =
          applyLinearLayout(loc, rewriter, regToSharedSwizzled, indices)[0]
              .second;
      Value flatOffset =
          applyLinearLayout(loc, rewriter, regToSharedFlat, indices)[0].second;

      // Normalize the offset by vecTy to obtain the offset in lanes
      auto laneOffet = b.sdiv(b.sub(swizzledOffset, flatOffset), vecVal);
      swizzledOffsets.push_back(laneOffet);
    }
    return swizzledOffsets;
  }

  // Swizzle the mask (1bit) based on selectLane via ballot
  Value shuffleMask(RewriterBase &rewriter, TritonLLVMOpBuilder &b,
                    Location loc, const TargetInfoBase &targetInfo,
                    Value selectLane, Value mask) const {
    auto warpMask =
        targetInfo.ballot(rewriter, loc, rewriter.getI64Type(), mask);
    // Extract the selectLane bit
    auto bitMask = b.lshr(warpMask, b.zext(rewriter.getI64Type(), selectLane));
    return b.trunc(i1_ty, bitMask);
  }

  SmallVector<Value>
  zipAsyncCopyValues(RewriterBase &rewriter, Location loc, unsigned vec,
                     ArrayRef<Value> srcElems, Type srcTy,
                     ArrayRef<Value> maskElems, ArrayRef<Value> otherElems,
                     Type otherTy, ArrayRef<Value> swizzledLaneOffsets) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    SmallVector<Value> loadVals;
    auto structTy = LLVM::LLVMStructType::getLiteral(
        rewriter.getContext(), ArrayRef<Type>{srcTy, i1_ty, otherTy, i32_ty});
    for (int i = 0; i < srcElems.size(); i++) {
      Value packedArr = LLVM::UndefOp::create(rewriter, loc, structTy);
      // src
      packedArr = b.insert_val(packedArr, srcElems[i], 0);
      // mask
      auto maskElem = maskElems.empty() ? b.true_val() : maskElems[i];
      packedArr = b.insert_val(packedArr, maskElem, 1);
      // other
      if (!otherElems.empty())
        packedArr = b.insert_val(packedArr, otherElems[i], 2);
      // swizzleOffset are per vec so we need to duplicate values vec times
      auto swizzleOffset = swizzledLaneOffsets.empty()
                               ? b.i32_val(0)
                               : swizzledLaneOffsets[i / vec];
      packedArr = b.insert_val(packedArr, swizzleOffset, 3);

      loadVals.push_back(packedArr);
    }
    return loadVals;
  }

  auto unzipAsyncCopyValues(RewriterBase &rewriter, Location loc, int startIdx,
                            ArrayRef<Value> values, Type srcTy, Type otherTy,
                            bool hasOther, unsigned vec) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    auto structElem = values[startIdx];
    Value offsetElem = b.extract_val(srcTy, structElem, 0);
    Value maskElem = b.extract_val(i1_ty, structElem, 1);
    // Gather other elements
    SmallVector<Value> otherElems;
    if (hasOther) {
      for (int i = 0; i < vec; i++) {
        otherElems.push_back(b.extract_val(otherTy, values[startIdx + i], 2));
      }
    }

    Value swizzleLaneOffset = b.extract_val(i32_ty, structElem, 3);

    return std::make_tuple(offsetElem, maskElem, std::move(otherElems),
                           swizzleLaneOffset);
  }

  void applySwizzling(RewriterBase &rewriter, Location loc, Value &srcOrOffset,
                      Value &mask, Value laneId,
                      Value swizzleLaneOffset) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    // laneId + swizzleOffset will always stay inside the warp [0,
    // threadsPerWarp) because we only swizzle inside a warp
    Value swizzledLaneId = b.add(laneId, swizzleLaneOffset);
    // Shuffle based on swizzleLaneId to apply the swizzling
    srcOrOffset =
        targetInfo.shuffleIdx(rewriter, loc, srcOrOffset, swizzledLaneId);

    if (mask) {
      mask = shuffleMask(rewriter, b, loc, targetInfo, swizzledLaneId, mask);
    }
  }

  // Unified helper for async copy between global and shared memory.
  // Works for both load (global→shared) and store (shared→global).
  // Parameters:
  //   globalTy: The global memory tensor type (src for load, dst for store)
  //   sharedTy: The shared memory descriptor type (dst for load, src for store)
  //   vals: Values to process (packed pointers/masks)
  //   llShared: LLVM value for shared memory struct
  //   isLoad: true for global→shared, false for shared→global
  //   isaFamily: ISA family (only used for load multicast)
  //   lowerInst: Callback to emit the actual load/store instruction
  LogicalResult lowerDirectLDSAsyncCopy(
      RewriterBase &rewriter, Location loc, RankedTensorType globalTy,
      MemDescType sharedTy, SmallVector<Value> vals, Value llShared,
      Type resElemTy, unsigned vec, bool isLoad,
      std::function<SmallVector<Value>(RewriterBase &, Location,
                                       ArrayRef<Value>, Value, int, VectorType,
                                       Value)>
          lowerInst) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    auto *ctx = rewriter.getContext();

    // Build global to shared layout and remove broadcasted registers
    auto globalLayout = triton::gpu::toLinearLayout(globalTy);
    auto removeBroadcast = actionRemoveBroadcastedRegs(globalLayout);
    globalLayout = removeBroadcast.apply(globalLayout);
    vals = removeBroadcast.apply(vals);

    LinearLayout sharedLayout =
        triton::gpu::toLinearLayoutIgnoringPadding(sharedTy);
    auto cvt = globalLayout.invertAndCompose(sharedLayout);
    if (!cvt.isTrivialOver({str_attr("block")})) {
      return emitError(loc, isLoad ? "direct to lds loads do not support "
                                     "non-trivial block dimension"
                                   : "direct from lds stores do not support "
                                     "non-trivial block dimension");
    }

    // Multicast is only supported for loads
    Value ctaMulticastMask;
    if (isLoad) {
      ctaMulticastMask = emitCtaMulticastMaskIfSupported(
          rewriter, loc, targetInfo, globalLayout);
    }

    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, llShared,
                                                         resElemTy, rewriter);
    auto affineOffset = smemObj.getShmemOffset(loc, rewriter, sharedTy);
    auto maskSpanAffineOffset = getSharedSubviewMasks(sharedTy).offset;

    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);

    auto paddingShifts = getPaddedSharedShifts(
        sharedTy.getEncoding(), sharedTy.getElementTypeBitWidth(),
        /*offsetInBytes=*/true);

    auto lowerInstForwardMulticastMask =
        [&](RewriterBase &rewriter, Location loc, ArrayRef<Value> vals,
            Value shmemAddr, int idx, VectorType vecTy, Value ctaId) {
          assert(!ctaId && "NYI");
          return lowerInst(rewriter, loc, vals, shmemAddr, idx, vecTy,
                           ctaMulticastMask);
        };

    // For loads on GFX9 (no scattering support), the address should be the
    // start address (scalar) of the warp
    if (isLoad && !targetInfo.supportsDirectToLdsScatter()) {
      laneId = b.i32_val(0);
    }

    SmallVector<Value> smemBases(smemObj.getBases().begin(),
                                 smemObj.getBases().end());
    lowerLdSt(loc, ctx, cvt, vals, resElemTy, smemBases, paddingShifts,
              affineOffset, maskSpanAffineOffset, /*affineBlockOffset=*/Value(),
              /*maskSpanAffineBlock=*/0, laneId, warpId, rewriter, targetInfo,
              vec, lowerInstForwardMulticastMask);
    return success();
  }

  void emitOtherStore(RewriterBase &rewriter, Location loc,
                      const LLVMTypeConverter *typeConverter, VectorType vecTy,
                      Value mask, ArrayRef<Value> otherElems, Value shmemAddr,
                      Value laneId, bool requiresSrcPtrSwizzling,
                      Value swizzleLaneOffset) const {
    TritonLLVMOpBuilder b(loc, rewriter);
    Value storeVal = packElementRangeIntoVector(rewriter, typeConverter, loc,
                                                vecTy, otherElems, 0);
    Type ptrTy = shmemAddr.getType();
    Value ldsAddr = shmemAddr;
    // When scattering is unsupported, shmemAddr is the warp base address.
    // Use shmemAddr + lane_id [+ swizzleOffset] to compute each lane's address.
    if (!targetInfo.supportsDirectToLdsScatter()) {
      ldsAddr = b.gep(ptrTy, vecTy, shmemAddr, laneId);
      if (requiresSrcPtrSwizzling)
        ldsAddr = b.gep(ptrTy, vecTy, ldsAddr, swizzleLaneOffset);
    }

    // For architectures supporting scattering to LDS we mask without a branch
    // so we also mask the local writes by selecting OOB LDS address to avoid
    // adding a branch just for other writes
    if (targetInfo.supportsDirectToLdsScatter()) {
      auto invMask = b.icmp_ne(mask, b.true_val());
      ldsAddr = selectLdsAddressForPredicate(b, invMask, shmemAddr);
      // Set the mask to false since we mask via the LDS address. False mask
      // means that others values are written to LDS, see icmp_ne below
      mask = b.false_val();
    }

    llStore(rewriter, loc, ldsAddr, storeVal, b.icmp_ne(mask, b.true_val()),
            CacheModifier::NONE, targetInfo.requiresAliasInfoForAsyncOps());
  }
};

struct LoadOpConversion : public ConvertOpToLLVMPattern<triton::LoadOp>,
                          public LoadStoreConversionBase {
  LoadOpConversion(LLVMTypeConverter &converter,
                   const AMD::TargetInfo &targetInfo,
                   ModuleAxisInfoAnalysis &axisAnalysisPass,
                   PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cacheModifier = LLVM::AMD::getCacheModifier(op.getCachePolicyAttr());
    if (failed(cacheModifier)) {
      op.emitOpError("target cache policy is not supported on AMD targets");
      return failure();
    }
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // original values
    Value ptr = op.getPtr();
    Value mask = op.getMask();
    Value other = op.getOther();

    // adaptor values
    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // Determine the vectorization size
    Type valueTy = op.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    unsigned vec = getVectorSize(ptr, axisAnalysisPass);
    unsigned numElems = getTotalElemsPerThread(ptr.getType());

    // Get the LLVM values for pointers
    auto ptrElems = unpackTensorElements(loc, llPtr, rewriter, ptr.getType());
    assert(ptrElems.size() == numElems);

    // Get the LLVM values for mask
    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);

    SmallVector<Value> otherElems;
    if (other)
      otherElems =
          unpackTensorElements(loc, llOther, rewriter, other.getType());

    Value multicastMask;
    if (auto tensorTy = dyn_cast<RankedTensorType>(ptr.getType())) {
      multicastMask = emitCtaMulticastMaskIfSupported(
          rewriter, loc, targetInfo, triton::gpu::toLinearLayout(tensorTy));
    }

    // vectorized iteration through all the pointer/mask/other elements
    const int valueElemNBits =
        std::max(8u, valueElemTy.getIntOrFloatBitWidth());
    const int numVecs = numElems / vec;

    auto cacheMod = *cacheModifier;
    SmallVector<Value> loadedVals;
    Type vecTy = LLVM::getVectorType(valueElemTy, vec);
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      assert(wordNElems * nWords * numVecs == numElems);

      Value pred = mask ? maskElems[vecStart] : b.int_val(1, 1);
      Value ptr = ptrElems[vecStart];

      Value falseVal = createZeroVector(rewriter, loc, cast<VectorType>(vecTy));
      // If we need to mask the loaded value with other elements
      if (otherElems.size() != 0)
        falseVal = packElementRangeIntoVector(
            rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
            otherElems, vecStart);

      Value loadVal = llLoad(rewriter, loc, ptr, vecTy, pred, falseVal,
                             multicastMask, cacheMod, op.getIsVolatile());
      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        Value loaded = b.extract_element(valueElemTy, loadVal, vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    Value resultStruct = packTensorElements(loc, getTypeConverter(), loadedVals,
                                            rewriter, valueTy);

    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};

struct BufferLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferLoadOp>,
      public LoadStoreConversionBase {
  BufferLoadOpConversion(LLVMTypeConverter &converter,
                         const AMD::TargetInfo &targetInfo,
                         ModuleAxisInfoAnalysis &axisAnalysisPass,
                         PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/true,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(
        rewriter, loc, targetInfo,
        isa<triton::PointerType>(op.getPtr().getType()));

    // original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value mask = op.getMask();

    // Converted values
    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    // Determine the vectorization size
    Type valueTy = op.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    Type ptrType = getPointerTypeWithShape(ptr, offset);
    unsigned numElems = getTotalElemsPerThread(ptrType);
    unsigned vec = getVectorSize(ptr, offset, axisAnalysisPass);
    // If the op has a contiguity hint use it to increase the vector size.
    vec = std::max(vec, op.getContiguity());

    // Get the offset
    SmallVector<Value> offsetElems =
        unpackTensorElements(loc, llOffset, rewriter, offset.getType());
    assert(offsetElems.size() == numElems);

    // Get the scalar offset. A tensor soffset needs one value per vector.
    Value soffset = op.getSoffset();
    bool tensorSoffset = soffset && isa<RankedTensorType>(soffset.getType());
    SmallVector<Value> soffsetElems;
    Value soffsetBytes;
    if (tensorSoffset) {
      // It goes in the scalar offset register, so it must be the same across
      // the lanes of an access, and across the elements of a vector.
      if (!isLaneUniform(soffset))
        return op.emitOpError(
            "can't prove the soffset tensor is the same across the lanes of "
            "a wave");
      vec = std::min<unsigned>(vec, axisAnalysisPass.getMaskAlignment(soffset));
      soffsetElems = unpackTensorElements(loc, adaptor.getSoffset(), rewriter,
                                          soffset.getType());
    } else {
      soffsetBytes =
          bufferEmitter.getScalarOffsetBytes(valueElemTy, adaptor.getSoffset());
    }

    // Get the mask
    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);

    // Get the `other` value (if any)
    SmallVector<Value> otherElems;
    if (llOther)
      otherElems =
          unpackTensorElements(loc, llOther, rewriter, op.getOther().getType());

    // Create the resource descriptor and then emit the buffer_load intrinsic(s)
    Value rsrcDesc = getResourceDescriptor(bufferEmitter, ptr, llPtr);
    SmallVector<Value> loadedVals;
    Type vecTy = LLVM::getVectorType(valueElemTy, vec);
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      Value pred = mask ? maskElems[vecStart] : b.int_val(1, 1);
      Value falseVal = createZeroVector(rewriter, loc, cast<VectorType>(vecTy));
      if (otherElems.size() != 0)
        falseVal = packElementRangeIntoVector(
            rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
            otherElems, vecStart);
      Value vecSoffsetBytes =
          tensorSoffset
              ? getTensorScalarOffsetBytes(rewriter, loc, bufferEmitter,
                                           valueElemTy, soffsetElems[vecStart])
              : soffsetBytes;
      Value loadVal =
          bufferEmitter.emitLoad(vecTy, rsrcDesc, offsetElems[vecStart],
                                 vecSoffsetBytes, pred, falseVal, *aux);
      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        Value loaded = b.extract_element(valueElemTy, loadVal, vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    Value resultStruct = packTensorElements(loc, getTypeConverter(), loadedVals,
                                            rewriter, valueTy);

    rewriter.replaceOp(op, {resultStruct});
    return success();
  }
};

struct BufferLoadToLocalOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferLoadToLocalOp>,
      public DirectToLdsLoadConversionBase {
  BufferLoadToLocalOpConversion(LLVMTypeConverter &converter,
                                const AMD::TargetInfo &targetInfo,
                                ModuleAxisInfoAnalysis &axisAnalysisPass,
                                PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        DirectToLdsLoadConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferLoadToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/true,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(
        rewriter, loc, targetInfo,
        isa<triton::PointerType>(op.getPtr().getType()));

    // Original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value mask = op.getMask();

    // Converted values
    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llDst = adaptor.getDest();
    Value llMask = adaptor.getMask();
    Value llOther = adaptor.getOther();

    RankedTensorType ptrType =
        cast<RankedTensorType>(getPointerTypeWithShape(ptr, offset));

    // We can load N elements at a time if:
    //  1. Every group of N source pointers are contiguous.  For example, if
    //     N=2, then the pointers should be [x, x+1, y, y+1, ...].
    //  2. The mask (if present) has "alignment" N, meaning that each group of N
    //     mask bits are the same.  For example if N=2, the mask must be
    //     [x, x, y, y, ...].
    unsigned vec = getVectorSize(ptr, offset, axisAnalysisPass);
    LLVM::AMD::DirectToLdsVecInfo vecInfo;
    SmallVector<Value> maskElems = getMaskElemsAndDirectToLdsVec(
        rewriter, loc, llMask, mask, vec, vecInfo);

    SmallVector<Value> offsetElems =
        unpackTensorElements(loc, llOffset, rewriter, offset.getType());
    SmallVector<Value> otherElems;
    if (llOther)
      otherElems =
          unpackTensorElements(loc, llOther, rewriter, op.getOther().getType());

    auto dstTy = op.getDest().getType();
    auto resElemTy = getTypeConverter()->convertType(dstTy.getElementType());
    auto dstEnc = dstTy.getEncoding();

    // If the op has a contiguity hint use it to increase the vector size.
    vec = std::max(vec, op.getContiguity());

    if (failed(checkCanLoadDirectToLDS(op, ptrType, dstEnc,
                                       dstTy.getAllocShape(), vec, vecInfo)))
      return failure();

    // For swizzled layouts we need to use the non swizzled layout to compute
    // the LDS addresses since we gather into LDS
    auto flatDstTy = dstTy;
    SmallVector<Value> swizzledLaneOffsets;

    auto maybeSwizzledEnc = dyn_cast<SwizzledSharedEncodingAttr>(dstEnc);
    bool requiresSrcPtrSwizzling = !targetInfo.supportsDirectToLdsScatter() &&
                                   maybeSwizzledEnc &&
                                   maybeSwizzledEnc.getMaxPhase() != 1;
    if (requiresSrcPtrSwizzling) {
      // TODO (alex): this is only correct as long as the lds view is a
      // contiguous block. So this can break if we slice along the 2 minor
      // dimensions.
      auto flatSharedEnc = SwizzledSharedEncodingAttr::get(
          op->getContext(), maybeSwizzledEnc.getVec(), 1, 1,
          maybeSwizzledEnc.getOrder(), maybeSwizzledEnc.getCGALayout());
      flatDstTy = MemDescType::get(dstTy.getShape(), dstTy.getElementType(),
                                   flatSharedEnc, dstTy.getMemorySpace());
      swizzledLaneOffsets = emitSwizzledLaneOffsets(
          rewriter, op, ptrType, dstTy, flatDstTy, llDst, resElemTy, vec);
    }

    auto offsetTy = offsetElems[0].getType();
    bool hasOther = !otherElems.empty();
    auto otherTy = hasOther ? otherElems[0].getType() : i1_ty;
    // Zip buffer_offset, mask, other, swizzleOffsets for lowerLdSt
    auto loadVals =
        zipAsyncCopyValues(rewriter, loc, vec, offsetElems, offsetTy, maskElems,
                           otherElems, otherTy, swizzledLaneOffsets);

    // Create the resource descriptor and then emit the buffer_loads to lds
    // based on the collected shared addresses and vector size
    Value soffsetBytes =
        bufferEmitter.getScalarOffsetBytes(resElemTy, adaptor.getSoffset());
    Value rsrcDesc = getResourceDescriptor(bufferEmitter, ptr, llPtr);

    auto freeVarMasks = getFreeVariableMasks(ptrType);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    bool masksViaLdsAddress =
        AMD::bufferLoadToLdsMasksViaLdsAddress(ptrType, hasOther);

    auto laneId = getLaneId(rewriter, loc);
    auto emitBufferLoadLds = [&](RewriterBase &rewriter, Location loc,
                                 ArrayRef<Value> loadVals, Value shmemAddr,
                                 int startIdx, VectorType vecTy,
                                 Value multicastMask) -> SmallVector<Value> {
      auto [offsetElem, maskElem, otherElems, swizzleLaneOffset] =
          unzipAsyncCopyValues(rewriter, loc, startIdx, loadVals, offsetTy,
                               otherTy, hasOther, vecTy.getNumElements());
      int vecBits = vecTy.getNumElements() * vecTy.getElementTypeBitWidth();
      assert(targetInfo.supportsDirectToLdsLoadBitWidth(vecBits));
      Value vecBytesVal = b.i32_val(vecBits / 8);

      Value maybeSwizzledMaskElem = maskElem;
      if (requiresSrcPtrSwizzling)
        applySwizzling(rewriter, loc, offsetElem, maybeSwizzledMaskElem, laneId,
                       swizzleLaneOffset);

      // Buffer-load-to-local supports zero-fill for per-lane masks by adjusting
      // the src offset to be OOB. Redundant-thread predication still needs a
      // branch when there are other values, otherwise inactive threads
      // zero-fill values loaded by active lanes from another warp.
      // Optimization: for warp-uniform thread predicates and no other values we
      // can avoid the branch by selecting an out-of-range *shared* address. The
      // HW will drop the load before fetching the data from global memory so we
      // will not overwrite values. This LDS address is scalar for the whole
      // instruction, so it can only mask threads uniformly across the warp.
      if (masksViaLdsAddress) {
        Value predicatedAddress =
            selectLdsAddressForPredicate(b, threadPred, shmemAddr);
        auto bufferLoadToLds = bufferEmitter.emitLoadToLds(
            vecTy, vecBytesVal, rsrcDesc, offsetElem, soffsetBytes,
            predicatedAddress, maybeSwizzledMaskElem, *aux);
        if (targetInfo.requiresAliasInfoForAsyncOps())
          AMD::addAsyncCopyAliasScope(bufferLoadToLds);
      } else {
        Value pred =
            hasOther ? b.and_(threadPred, maybeSwizzledMaskElem) : threadPred;
        auto [loadBlock, afterLoadBlock] = emitBranch(rewriter, loc, pred);

        auto bufferLoadToLds = bufferEmitter.emitLoadToLds(
            vecTy, vecBytesVal, rsrcDesc, offsetElem, soffsetBytes, shmemAddr,
            hasOther ? b.true_val() : maybeSwizzledMaskElem, *aux);
        if (targetInfo.requiresAliasInfoForAsyncOps())
          AMD::addAsyncCopyAliasScope(bufferLoadToLds);

        rewriter.setInsertionPointToStart(afterLoadBlock);

        if (hasOther) {
          emitOtherStore(rewriter, loc, this->getTypeConverter(), vecTy,
                         maskElem, otherElems, shmemAddr, laneId,
                         requiresSrcPtrSwizzling, swizzleLaneOffset);
        }
      }

      return {};
    };

    auto res = lowerDirectLDSAsyncCopy(rewriter, loc, ptrType, flatDstTy,
                                       loadVals, llDst, resElemTy, vec,
                                       /*isLoad=*/true, emitBufferLoadLds);
    if (failed(res)) {
      return failure();
    }

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }
};

struct AsyncCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
      public DirectToLdsLoadConversionBase {
  AsyncCopyGlobalToLocalOpConversion(LLVMTypeConverter &converter,
                                     const AMD::TargetInfo &targetInfo,
                                     ModuleAxisInfoAnalysis &axisAnalysisPass,
                                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        DirectToLdsLoadConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::gpu::AsyncCopyGlobalToLocalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Global loads to LDS encode their cache bits like buffer loads.
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), /*scope=*/std::nullopt, /*isLoad=*/true,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto srcTy = op.getSrc().getType();

    auto dstTy = op.getResult().getType();
    auto dstEnc = dstTy.getEncoding();
    auto resElemTy = getTypeConverter()->convertType(dstTy.getElementType());
    Value llDst = adaptor.getResult();

    // We can load N elements at a time if:
    //  1. Every group of N source pointers are contiguous.  For example, if
    //     N=2, then the pointers should be [x, x+1, y, y+1, ...].
    //  2. The mask (if present) has "alignment" N, meaning that each group of N
    //     mask bits are the same.  For example if N=2, the mask must be
    //     [x, x, y, y, ...].
    unsigned vec = getVectorSize(op.getSrc(), axisAnalysisPass);
    LLVM::AMD::DirectToLdsVecInfo vecInfo;
    auto maskElements = getMaskElemsAndDirectToLdsVec(
        rewriter, loc, adaptor.getMask(), op.getMask(), vec, vecInfo);

    auto srcElems = unpackTensorElements(loc, adaptor.getSrc(), rewriter,
                                         op.getSrc().getType());
    SmallVector<Value> otherElems;
    if (op.getOther())
      otherElems = unpackTensorElements(loc, adaptor.getOther(), rewriter,
                                        op.getOther().getType());

    // If the op has a contiguity hint use it to increase the vector size.
    vec = std::max(vec, op.getContiguity());

    if (failed(checkCanLoadDirectToLDS(op, srcTy, dstEnc, dstTy.getAllocShape(),
                                       vec, vecInfo)))
      return failure();

    // For swizzled layouts we need to use the non swizzled layout to compute
    // the LDS addresses since we gather into LDS
    auto flatDstTy = dstTy;
    SmallVector<Value> swizzledLaneOffsets;
    auto maybeSwizzledEnc = dyn_cast<SwizzledSharedEncodingAttr>(dstEnc);
    bool requiresSrcPtrSwizzling = !targetInfo.supportsDirectToLdsScatter() &&
                                   maybeSwizzledEnc &&
                                   maybeSwizzledEnc.getMaxPhase() != 1;
    if (requiresSrcPtrSwizzling) {
      auto flatSharedEnc = SwizzledSharedEncodingAttr::get(
          op->getContext(), maybeSwizzledEnc.getVec(), 1, 1,
          maybeSwizzledEnc.getOrder(), maybeSwizzledEnc.getCGALayout());
      flatDstTy = MemDescType::get(dstTy.getShape(), dstTy.getElementType(),
                                   flatSharedEnc, dstTy.getMemorySpace());
      swizzledLaneOffsets = emitSwizzledLaneOffsets(
          rewriter, op, srcTy, dstTy, flatDstTy, llDst, resElemTy, vec);
    }

    Type srcPtrTy = srcElems[0].getType();
    bool hasOther = !otherElems.empty();
    Type otherTy = hasOther ? otherElems[0].getType() : i1_ty;
    // Zip buffer_offset, mask, other, swizzleOffsets for lowerLdSt
    SmallVector<Value> loadVals =
        zipAsyncCopyValues(rewriter, loc, vec, srcElems, srcPtrTy, maskElements,
                           otherElems, otherTy, swizzledLaneOffsets);

    auto freeVarMasks = getFreeVariableMasks(srcTy);
    // We load redundant data on different CTAs so each CTA has a copy in its
    // shared memory; the multicast mask will be used by the hardware to
    // efficiently broadcast to different CTAs.
    freeVarMasks[rewriter.getStringAttr("block")] = 0;
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    bool masksViaLdsAddress = AMD::globalLoadToLdsMasksViaLdsAddress(
        targetInfo.supportsDirectToLdsScatter(), srcTy,
        /*hasMask=*/static_cast<bool>(op.getMask()));

    auto laneId = getLaneId(rewriter, loc);
    auto emitGlobalLoadLds = [&](RewriterBase &rewriter, Location loc,
                                 ArrayRef<Value> loadValues, Value shmemAddr,
                                 int startIdx, VectorType vecTy,
                                 Value multicastMask) -> SmallVector<Value> {
      auto [srcElem, maskElem, otherElems, swizzleLaneOffset] =
          unzipAsyncCopyValues(rewriter, loc, startIdx, loadValues, srcPtrTy,
                               otherTy, hasOther, vecTy.getNumElements());
      int vecBits = vecTy.getNumElements() * vecTy.getElementTypeBitWidth();
      assert(targetInfo.supportsDirectToLdsLoadBitWidth(vecBits));
      Value maybeSwizzledMaskElem = maskElem;

      if (requiresSrcPtrSwizzling)
        applySwizzling(rewriter, loc, srcElem, maybeSwizzledMaskElem, laneId,
                       swizzleLaneOffset);

      // Predicate load based on threadPred && swizzledMask
      auto cond = b.and_(threadPred, maybeSwizzledMaskElem);

      if (masksViaLdsAddress) {
        // For architectures supporting per lane LDS addresses or if the
        // predicate is warp-uniform, mask loads by setting the *shared* address
        // to out of range, the HW will drop the load before fetching the data
        // from global memory.
        Value predicatedAddress =
            selectLdsAddressForPredicate(b, cond, shmemAddr);

        emitAsyncLoad(rewriter, loc, targetInfo, vecBits, srcElem,
                      predicatedAddress, *aux, multicastMask);
      } else {
        // For architectures not supporting per lane LDS addresses we need to
        // emit a branch.
        auto [loadBlock, afterLoadBlock] = emitBranch(rewriter, loc, cond);

        emitAsyncLoad(rewriter, loc, targetInfo, vecBits, srcElem, shmemAddr,
                      *aux, multicastMask);

        rewriter.setInsertionPointToStart(afterLoadBlock);
      }

      if (hasOther) {
        emitOtherStore(rewriter, loc, this->getTypeConverter(), vecTy, maskElem,
                       otherElems, shmemAddr, laneId, requiresSrcPtrSwizzling,
                       swizzleLaneOffset);
      }

      return {};
    };

    auto res = lowerDirectLDSAsyncCopy(rewriter, loc, srcTy, flatDstTy,
                                       loadVals, llDst, resElemTy, vec,
                                       /*isLoad=*/true, emitGlobalLoadLds);
    if (failed(res)) {
      return failure();
    }

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }

  void emitAsyncLoad(RewriterBase &rewriter, Location loc,
                     AMD::TargetInfo targetInfo, int vecBits, Value srcPtr,
                     Value shmemAddr, int32_t aux, Value multicastMask) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto auxAttr = rewriter.getI32IntegerAttr(aux);

    if (targetInfo.useAsyncMarks()) {
      // Use the async intrinsic so LLVM tracks these via asyncmark
      auto asyncLoadOp = ROCDL::GlobalLoadAsyncLDSOp::create(
          rewriter, loc, srcPtr, shmemAddr, vecBits / 8, /*offset=*/0u, auxAttr,
          nullptr, nullptr, nullptr);
      if (targetInfo.requiresAliasInfoForAsyncOps())
        AMD::addAsyncCopyAliasScope(asyncLoadOp);
    } else if (targetInfo.getISAFamily() == ISAFamily::CDNA5) {
      switch (vecBits) {
      case 32:
        if (multicastMask)
          ROCDL::ClusterLoadAsyncToLDSB32Op::create(
              rewriter, loc, srcPtr, shmemAddr, 0u, auxAttr, multicastMask,
              nullptr, nullptr, nullptr);
        else
          ROCDL::GlobalLoadAsyncToLDSB32Op::create(rewriter, loc, srcPtr,
                                                   shmemAddr, 0u, auxAttr,
                                                   nullptr, nullptr, nullptr);
        break;
      case 64:
        if (multicastMask)
          ROCDL::ClusterLoadAsyncToLDSB64Op::create(
              rewriter, loc, srcPtr, shmemAddr, 0u, auxAttr, multicastMask,
              nullptr, nullptr, nullptr);
        else
          ROCDL::GlobalLoadAsyncToLDSB64Op::create(rewriter, loc, srcPtr,
                                                   shmemAddr, 0u, auxAttr,
                                                   nullptr, nullptr, nullptr);
        break;
      case 128:
        if (multicastMask)
          ROCDL::ClusterLoadAsyncToLDSB128Op::create(
              rewriter, loc, srcPtr, shmemAddr, 0u, auxAttr, multicastMask,
              nullptr, nullptr, nullptr);
        else
          ROCDL::GlobalLoadAsyncToLDSB128Op::create(rewriter, loc, srcPtr,
                                                    shmemAddr, 0u, auxAttr,
                                                    nullptr, nullptr, nullptr);
        break;
      default:
        llvm_unreachable("Unsupported vec size for async load");
      }
    }
  }
};

struct AsyncCopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncCopyLocalToGlobalOp>,
      public DirectToLdsLoadConversionBase {
  AsyncCopyLocalToGlobalOpConversion(LLVMTypeConverter &converter,
                                     const AMD::TargetInfo &targetInfo,
                                     ModuleAxisInfoAnalysis &axisAnalysisPass,
                                     PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        DirectToLdsLoadConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncCopyLocalToGlobalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (targetInfo.getISAFamily() != ISAFamily::CDNA5) {
      return rewriter.notifyMatchFailure(
          op, "async_copy_local_to_global only supported on CDNA5");
    }

    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/false,
        targetInfo);
    if (failed(aux))
      return failure();

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto srcTy = op.getSrc().getType();

    auto dstTy = op.getDst().getType();
    auto resElemTy = getTypeConverter()->convertType(srcTy.getElementType());
    Value llSrc = adaptor.getSrc();

    // We can store N elements at a time if:
    //  1. Every group of N destination pointers are contiguous.
    //  2. The mask (if present) has "alignment" N.
    unsigned vec = getVectorSize(op.getDst(), axisAnalysisPass);
    auto maskElements = getMaskElemsAndUpdateVeclen(
        rewriter, loc, adaptor.getMask(), op.getMask(), vec);

    auto dstElems = unpackTensorElements(loc, adaptor.getDst(), rewriter,
                                         op.getDst().getType());

    // If the op has a contiguity hint use it to increase the vector size.
    vec = std::max(vec, op.getContiguity());

    // For padded encodings restrict vec by the min interval
    auto srcEnc = srcTy.getEncoding();
    if (triton::gpu::isPaddedEncoding(srcEnc)) {
      vec = std::min(vec, triton::gpu::getMinInterval(srcEnc));
    }

    Type dstPtrTy = dstElems[0].getType();
    // Zip dst_ptr, mask for lowerLdSt
    SmallVector<Value> storeVals = zipAsyncCopyValues(
        rewriter, loc, vec, dstElems, dstPtrTy, maskElements, {}, i1_ty, {});

    auto freeVarMasks = getFreeVariableMasks(dstTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);

    auto emitGlobalStoreLds =
        [this, &op, &b, threadPred, dstPtrTy, aux = *aux](
            RewriterBase &rewriter, Location loc, ArrayRef<Value> storeValues,
            Value shmemAddr, int startIdx, VectorType vecTy,
            Value /*multicastMask*/) -> SmallVector<Value> {
      auto [dstElem, maskElem, unused1, unused2] =
          unzipAsyncCopyValues(rewriter, loc, startIdx, storeValues, dstPtrTy,
                               i1_ty, false, vecTy.getNumElements());
      int vecBits = vecTy.getNumElements() * vecTy.getElementTypeBitWidth();

      // Predicate store based on threadPred && mask
      auto cond = b.and_(threadPred, maskElem);
      auto [storeBlock, afterStoreBlock] = emitBranch(rewriter, loc, cond);

      emitAsyncStore(rewriter, loc, targetInfo, vecBits, dstElem, shmemAddr,
                     aux);

      rewriter.setInsertionPointToStart(afterStoreBlock);

      return {};
    };

    auto res = lowerDirectLDSAsyncCopy(rewriter, loc, dstTy, srcTy, storeVals,
                                       llSrc, resElemTy, vec,
                                       /*isLoad=*/false, emitGlobalStoreLds);
    if (failed(res)) {
      return failure();
    }

    // Drop the result token.
    Value zero = LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                          IntegerType::get(op.getContext(), 32),
                                          rewriter.getI32IntegerAttr(0));
    rewriter.replaceOp(op, zero);
    return success();
  }

  void emitAsyncStore(RewriterBase &rewriter, Location loc,
                      AMD::TargetInfo targetInfo, int vecBits, Value dstPtr,
                      Value shmemAddr, int32_t aux) const {
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto emitStore = [&](int bits, Value dst, Value shmem) {
      std::string intrinsic =
          "llvm.amdgcn.global.store.async.from.lds.b" + std::to_string(bits);
      LLVM::createLLVMIntrinsicCallOp(
          rewriter, loc, intrinsic, {},
          {dst, shmem, b.i32_val(0), b.i32_val(aux)});
    };

    // If vecBits is not supported but vecBits/2 is, split into two
    // stores
    if (!targetInfo.supportsDirectFromLdsStoreBitWidth(vecBits) &&
        targetInfo.supportsDirectFromLdsStoreBitWidth(vecBits / 2)) {
      int halfVecBits = vecBits / 2;
      int halfVecBytes = halfVecBits / 8;
      // First half store
      emitStore(halfVecBits, dstPtr, shmemAddr);
      // Second half store (advance pointers by halfVecBytes)
      Value dstPtr2 = b.gep(ptr_ty(rewriter.getContext(), 1), i8_ty, dstPtr,
                            b.i32_val(halfVecBytes));
      Value shmemAddr2 = b.gep(ptr_ty(rewriter.getContext(), 3), i8_ty,
                               shmemAddr, b.i32_val(halfVecBytes));
      emitStore(halfVecBits, dstPtr2, shmemAddr2);
    } else {
      assert(targetInfo.supportsDirectFromLdsStoreBitWidth(vecBits));
      emitStore(vecBits, dstPtr, shmemAddr);
    }
  }
};

struct AsyncTDMCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::amdgpu::AsyncTDMCopyGlobalToLocalOp>,
      public LoadStoreConversionBase {
  AsyncTDMCopyGlobalToLocalOpConversion(
      LLVMTypeConverter &converter, const AMD::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMCopyGlobalToLocalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = getTDMCtrlBits(op, op.getCache(), op.getCachePolicyAttr(),
                                  op.getScope(), /*isLoad=*/true, targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tensorDescTy = op.getDesc().getType();
    auto smemTy = op.getResult().getType();
    auto encoding = tensorDescTy.getSharedLayout();
    Type elementType =
        getTypeConverter()->convertType(tensorDescTy.getElementType());
    triton::LinearLayout sharedLayout =
        getTDMSharedLayout(smemTy, tensorDescTy.getShape().size());
    // Extract padding information if present
    unsigned padInterval = 0;
    unsigned padAmount = 0;
    if (auto padEnc = getPaddedEncoding(encoding)) {
      assert(padEnc.getIntervals().size() == 1 &&
             padEnc.getPaddings().size() == 1);
      padInterval = padEnc.getIntervals()[0];
      padAmount = padEnc.getPaddings()[0];
    }

    Value multicastMask = emitCtaMulticastMaskIfSupported(
        rewriter, loc, targetInfo, sharedLayout);

    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());

    SmallVector<int64_t> blockShape = llvm::to_vector(tensorDescTy.getShape());

    // 2D tensors: 2 vector groups (group0: <4 x i32>, group1: <8 x i32>)
    // 3D-5D tensors: 4 vector groups (+group2, group3: <4 x i32>)
    assert((blockShape.size() <= 2 && desc.size() == 2) ||
           (blockShape.size() > 2 && desc.size() == 4));

    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getResult(), elementType, rewriter);
    // Get all base pointers (multiple for partitioned encoding)
    SmallVector<Value> dstPtrs =
        getTDMSharedMemoryBases(loc, rewriter, dstMemObj, smemTy);
    // Positioning lives in the descriptor; the copy only does per-warp
    // distribution, so the user offset is zero.
    SmallVector<Value> offset(blockShape.size(), b.i32_val(0));
    int numWarps = triton::gpu::lookupNumWarps(op);

    Value barrierPtr = nullptr;
    if (op.getBarrier()) {
      auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          typeConverter->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      barrierPtr = smemObj.getBase();
    }

    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    auto shapePerCTA =
        triton::gpu::getShapePerCTA(encoding, tensorDescTy.getShape());

    std::optional<uint32_t> warpUsedHint;
    if (auto hintAttr = op.getWarpUsedHintAttr())
      warpUsedHint = static_cast<uint32_t>(hintAttr.getInt());

    // Placeholder: the copy inherits pred from the descriptor.
    Value pred = b.i32_val(1);
    mlir::LLVM::AMD::emitTDMLoadStore(
        rewriter, loc, getTypeConverter(), desc, shapePerCTA, numWarps,
        padInterval, padAmount, offset, dstPtrs, pred, multicastMask,
        elementType, barrierPtr, /*isLoad=*/true, sharedLayout, encoding, ctaId,
        *auxBits, warpUsedHint, /*isPureForm=*/true);

    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTDMFusedCopyGlobalToLocalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::amdgpu::AsyncTDMFusedCopyGlobalToLocalOp>,
      public LoadStoreConversionBase {
  AsyncTDMFusedCopyGlobalToLocalOpConversion(
      LLVMTypeConverter &converter, const AMD::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMFusedCopyGlobalToLocalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = getTDMCtrlBits(op, op.getCache(), op.getCachePolicyAttr(),
                                  op.getScope(), /*isLoad=*/true, targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    size_t numMembers = op.getDescs().size();
    int numWarps = triton::gpu::lookupNumWarps(op);
    Value ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    SmallVector<mlir::LLVM::AMD::TDMFusedLoadMemberInfo, 4> members(numMembers);
    SmallVector<uint32_t, 4> memberHints;

    for (size_t i = 0; i < numMembers; ++i) {
      auto descTy = cast<triton::TensorDescType>(op.getDescs()[i].getType());
      auto dstTy = cast<MemDescType>(op.getDests()[i].getType());
      auto enc = descTy.getSharedLayout();
      mlir::LLVM::AMD::TDMFusedLoadMemberInfo &m = members[i];

      m.elementType = getTypeConverter()->convertType(descTy.getElementType());
      m.sharedLayout = getTDMSharedLayout(dstTy, descTy.getShape().size());
      if (auto padEnc = getPaddedEncoding(enc)) {
        assert(padEnc.getIntervals().size() == 1 &&
               padEnc.getPaddings().size() == 1);
        m.padInterval = padEnc.getIntervals()[0];
        m.padAmount = padEnc.getPaddings()[0];
      }
      m.multicastMask = emitCtaMulticastMaskIfSupported(
          rewriter, loc, targetInfo, m.sharedLayout, ctaId);

      m.sharedEncoding = enc;
      m.shapePerCTA =
          llvm::to_vector(triton::gpu::getShapePerCTA(enc, descTy.getShape()));
      m.desc = mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc,
                                                    adaptor.getDescs()[i]);
      m.copyOffsets.append(descTy.getShape().size(), b.i32_val(0));

      auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getDests()[i], m.elementType, rewriter);
      m.dstPtrs = getTDMSharedMemoryBases(loc, rewriter, dstMemObj, dstTy);
      m.pred = Value();
      memberHints.push_back(static_cast<uint32_t>(op.getWarpUsedHints()[i]));
    }

    mlir::LLVM::AMD::emitTDMLoadFused(rewriter, loc, getTypeConverter(),
                                      members, numWarps, ctaId, *auxBits,
                                      memberHints);

    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTDMCopyLocalToGlobalOpConversion
    : public ConvertOpToLLVMPattern<
          triton::amdgpu::AsyncTDMCopyLocalToGlobalOp>,
      public LoadStoreConversionBase {
  AsyncTDMCopyLocalToGlobalOpConversion(
      LLVMTypeConverter &converter, const AMD::TargetInfo &targetInfo,
      ModuleAxisInfoAnalysis &axisAnalysisPass, PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMCopyLocalToGlobalOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = getTDMCtrlBits(op, op.getCache(), op.getCachePolicyAttr(),
                                  op.getScope(), /*isLoad=*/false, targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tensorDescTy = op.getDesc().getType();
    auto smemTy = op.getSrc().getType();
    Type elementType = getTypeConverter()->convertType(smemTy.getElementType());

    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());

    SmallVector<int64_t> blockShape = llvm::to_vector(tensorDescTy.getShape());

    // 2D tensors: 2 vector groups (group0: <4 x i32>, group1: <8 x i32>)
    // 3D-5D tensors: 4 vector groups (+group2, group3: <4 x i32>)
    assert((blockShape.size() <= 2 && desc.size() == 2) ||
           (blockShape.size() > 2 && desc.size() == 4));

    auto srcMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(), elementType, rewriter);
    // Get all base pointers (multiple for partitioned encoding)
    SmallVector<Value> srcPtrs =
        getTDMSharedMemoryBases(loc, rewriter, srcMemObj, smemTy);
    // Positioning lives in the descriptor; the copy only does per-warp
    // distribution, so the user offset is zero.
    SmallVector<Value> offset(blockShape.size(), b.i32_val(0));
    int numWarps = triton::gpu::lookupNumWarps(op);

    Value barrierPtr = nullptr;
    if (op.getBarrier()) {
      auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          typeConverter->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      barrierPtr = smemObj.getBase();
    }

    auto encoding = smemTy.getEncoding();
    auto paddedEnc = getPaddedEncoding(encoding);
    unsigned padInterval = 0;
    unsigned padAmount = 0;

    if (paddedEnc) {
      padInterval = paddedEnc.getIntervals()[0];
      padAmount = paddedEnc.getPaddings()[0];
    }

    triton::LinearLayout sharedLayout = toLinearLayoutIgnoringPadding(smemTy);

    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);

    // Placeholder: the copy inherits pred from the descriptor.
    Value pred = arith::ConstantIntOp::create(rewriter, loc, 1, 32);
    mlir::LLVM::AMD::emitTDMLoadStore(
        rewriter, loc, getTypeConverter(), desc, shapePerCTA, numWarps,
        padInterval, padAmount, offset, srcPtrs, pred,
        /*multicastMask=*/{}, elementType, barrierPtr,
        /*isLoad=*/false, sharedLayout, encoding, ctaId, *auxBits,
        /*warpUsedHint=*/std::nullopt, /*isPureForm=*/true);

    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTDMScatterOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncTDMScatterOp>,
      public LoadStoreConversionBase {
  AsyncTDMScatterOpConversion(LLVMTypeConverter &converter,
                              const AMD::TargetInfo &targetInfo,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/false,
        targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tensorDescTy = op.getDesc().getType();
    auto smemTy = op.getSrc().getType();
    Type elementType = getTypeConverter()->convertType(smemTy.getElementType());

    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());

    SmallVector<int64_t> blockShape = llvm::to_vector(tensorDescTy.getShape());

    // Scatter only supports 2D tensors
    assert(blockShape.size() == 2 &&
           "TDM scatter mode only supports 2D tensors");

    auto srcMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(), elementType, rewriter);
    SmallVector<Value> srcPtrs =
        getTDMSharedMemoryBases(loc, rewriter, srcMemObj, smemTy);

    Value barrierPtr = nullptr;
    if (op.getBarrier()) {
      auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          typeConverter->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      barrierPtr = smemObj.getBase();
    }

    // Get the destination row indices for scatter
    SmallVector<Value> dstRowIndices =
        unpackTensorElements(loc, adaptor.getDstRowIndices(), rewriter,
                             op.getDstRowIndices().getType());

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);

    auto dstRowIndicesType =
        cast<RankedTensorType>(op.getDstRowIndices().getType());

    // Extract padding information if present
    auto paddedEnc = getPaddedEncoding(smemTy.getEncoding());
    unsigned padInterval = 0;
    unsigned padAmount = 0;
    if (paddedEnc) {
      assert(paddedEnc.getIntervals().size() == 1 &&
             paddedEnc.getPaddings().size() == 1);
      padInterval = paddedEnc.getIntervals()[0];
      padAmount = paddedEnc.getPaddings()[0];
    }

    // Create the CGA layout
    triton::LinearLayout sharedLayout =
        triton::gpu::toLinearLayoutIgnoringPadding(smemTy);
    auto kBlock = rewriter.getStringAttr("block");
    auto cgaLayout = sharedLayout.sublayout(
        {kBlock}, to_vector(sharedLayout.getOutDimNames()));
    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);
    int numWarps = triton::gpu::lookupNumWarps(op);

    if (failed(mlir::LLVM::AMD::emitTDMGatherScatter(
            rewriter, loc, getTypeConverter(), desc, shapePerCTA, padInterval,
            padAmount, srcPtrs, /*multicastMask=*/{}, elementType, barrierPtr,
            sharedLayout, cgaLayout, ctaId, dstRowIndices,
            /*isGather=*/false, numWarps, dstRowIndicesType, *auxBits)))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

struct AsyncTDMGatherOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncTDMGatherOp>,
      public LoadStoreConversionBase {
  AsyncTDMGatherOpConversion(LLVMTypeConverter &converter,
                             const AMD::TargetInfo &targetInfo,
                             ModuleAxisInfoAnalysis &axisAnalysisPass,
                             PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto auxBits = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/true,
        targetInfo);
    if (failed(auxBits))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tensorDescTy = op.getDesc().getType();
    auto smemTy = op.getDst().getType();
    auto paddedEnc = getPaddedEncoding(smemTy.getEncoding());
    Type elementType = getTypeConverter()->convertType(smemTy.getElementType());

    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());

    SmallVector<int64_t> blockShape = llvm::to_vector(tensorDescTy.getShape());

    // Gather only supports 2D tensors
    assert(blockShape.size() == 2 &&
           "TDM gather mode only supports 2D tensors");

    auto dstMemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getDst(), elementType, rewriter);
    SmallVector<Value> dstPtrs =
        getTDMSharedMemoryBases(loc, rewriter, dstMemObj, smemTy);

    Value barrierPtr = nullptr;
    if (op.getBarrier()) {
      auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
          loc, adaptor.getBarrier(),
          typeConverter->convertType(
              op.getBarrier().getType().getElementType()),
          rewriter);
      barrierPtr = smemObj.getBase();
    }

    // Get the source row indices for gather
    SmallVector<Value> srcRowIndices =
        unpackTensorElements(loc, adaptor.getSrcRowIndices(), rewriter,
                             op.getSrcRowIndices().getType());

    auto shapePerCTA = triton::gpu::getShapePerCTA(smemTy);

    auto srcRowIndicesType =
        cast<RankedTensorType>(op.getSrcRowIndices().getType());

    // Create the CGA layout
    triton::LinearLayout sharedLayout =
        triton::gpu::toLinearLayoutIgnoringPadding(smemTy);
    unsigned padInterval = 0;
    unsigned padAmount = 0;
    if (paddedEnc) {
      assert(paddedEnc.getIntervals().size() == 1 &&
             paddedEnc.getPaddings().size() == 1);
      padInterval = paddedEnc.getIntervals()[0];
      padAmount = paddedEnc.getPaddings()[0];
    }

    auto kBlock = rewriter.getStringAttr("block");
    auto cgaLayout = sharedLayout.sublayout(
        {kBlock}, to_vector(sharedLayout.getOutDimNames()));
    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);
    int numWarps = triton::gpu::lookupNumWarps(op);

    Value multicastMask = emitCtaMulticastMaskIfSupported(
        rewriter, loc, targetInfo, sharedLayout, ctaId);

    if (failed(mlir::LLVM::AMD::emitTDMGatherScatter(
            rewriter, loc, getTypeConverter(), desc, shapePerCTA, padInterval,
            padAmount, dstPtrs, multicastMask, elementType, barrierPtr,
            sharedLayout, cgaLayout, ctaId, srcRowIndices,
            /*isGather=*/true, numWarps, srcRowIndicesType, *auxBits)))
      return failure();

    rewriter.eraseOp(op);
    return success();
  }
};

struct StoreOpConversion : public ConvertOpToLLVMPattern<triton::StoreOp>,
                           public LoadStoreConversionBase {
  StoreOpConversion(LLVMTypeConverter &converter,
                    const AMD::TargetInfo &targetInfo,
                    ModuleAxisInfoAnalysis &axisAnalysisPass,
                    PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto cacheModifier = LLVM::AMD::getCacheModifier(op.getCachePolicyAttr());
    if (failed(cacheModifier)) {
      op.emitOpError("target cache policy is not supported on AMD targets");
      return failure();
    }
    Value ptr = op.getPtr();
    Value value = op.getValue();
    Value mask = op.getMask();

    Value llPtr = adaptor.getPtr();
    Value llMask = adaptor.getMask();
    Value llValue = adaptor.getValue();

    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    auto valueTy = value.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));

    // Determine the vectorization size
    unsigned vec = getVectorSize(ptr, axisAnalysisPass);
    unsigned elemsPerThread = getTotalElemsPerThread(ptr.getType());

    auto ptrElems = unpackTensorElements(loc, llPtr, rewriter, ptr.getType());
    auto valueElems =
        unpackTensorElements(loc, llValue, rewriter, op.getValue().getType());
    assert(ptrElems.size() == valueElems.size());

    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);

    const size_t valueElemNBits =
        std::max<int>(8, valueElemTy.getIntOrFloatBitWidth());

    auto cacheMod = *cacheModifier;
    const int numVecs = elemsPerThread / vec;
    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    uint32_t regMask = freeVarMasks[str_attr("register")];
    for (size_t vecStart = 0; vecStart < elemsPerThread; vecStart += vec) {
      if (!isCanonicalIndex(vecStart, regMask)) {
        // Don't emit store ops for redundant elements within a thread
        continue;
      }

      Value pred =
          llMask ? b.and_(threadPred, maskElems[vecStart]) : threadPred;

      auto vecTy = LLVM::getVectorType(valueElemTy, vec);

      const size_t maxWordWidth = std::max<size_t>(32, valueElemNBits);
      const size_t totalWidth = valueElemNBits * vec;
      const size_t width = std::min(totalWidth, maxWordWidth);
      const size_t nWords = std::max<size_t>(1, totalWidth / width);
      const size_t wordNElems = width / valueElemNBits;
      assert(wordNElems * nWords * numVecs == elemsPerThread);

      SmallVector<std::pair<Value, std::string>> asmArgs;
      Value ptr = ptrElems[vecStart];

      // Create the store val
      Value storeVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          valueElems, vecStart);
      llStore(rewriter, loc, ptr, storeVal, pred, cacheMod);
    } // end vec
    rewriter.eraseOp(op);
    return success();
  }
};

struct BufferAtomicRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferAtomicRMWOp>,
      public LoadStoreConversionBase {
  BufferAtomicRMWOpConversion(LLVMTypeConverter &converter,
                              const AMD::TargetInfo &targetInfo,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferAtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    // original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value mask = op.getMask();
    Value data = op.getValue();
    auto atomicRmwAttr = op.getAtomicRmwOp();

    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llMask = adaptor.getMask();
    Value llData = adaptor.getValue();

    // Determine the vectorization size
    Type valueTy = data.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    Type ptrType = getPointerTypeWithShape(ptr, offset);

    unsigned numElems = getUniqueElemsPerThread(ptrType);
    unsigned vec = getVectorSize(ptr, offset, axisAnalysisPass);

    // Descriptor APIs share frontend dispatch across architectures. Preserve
    // legacy pointer lowering while validating newly exposed descriptor ops.
    if (isa<triton::amdgpu::BufferDescType>(ptr.getType()) &&
        (!targetInfo.supportsBufferAtomicRMW() ||
         (atomicRmwAttr == RMWOp::FADD &&
          !targetInfo.supportsBufferAtomicFadd(valueElemTy)) ||
         ((atomicRmwAttr == RMWOp::MIN || atomicRmwAttr == RMWOp::MAX) &&
          isa<FloatType>(valueElemTy) &&
          !targetInfo.supportsBufferAtomicFMinMax(valueElemTy))))
      return op.emitOpError(
          "buffer atomic operation/type is unsupported on this target");

    Value soffset = op.getSoffset();
    bool tensorSoffset = soffset && isa<RankedTensorType>(soffset.getType());
    if (tensorSoffset && !isLaneUniform(soffset))
      return op.emitOpError("can't prove the soffset tensor is the same across "
                            "the lanes of a wave");
    if (mask)
      vec = std::min<unsigned>(vec, getMaskAlignment(mask));
    if (tensorSoffset)
      vec = std::min<unsigned>(vec, getMaskAlignment(soffset));

    // Hardware half atomics operate on aligned, contiguous pairs. Check the
    // final access width, including mask and scalar-offset constancy, before
    // changing IR. Direct Gluon ops do not pass through ConvertToBufferOps.
    if (valueElemTy.isBF16() || valueElemTy.isF16()) {
      bool alignedSoffset = true;
      if (soffset) {
        auto *info = axisAnalysisPass.getAxisInfo(soffset);
        alignedSoffset =
            info && llvm::all_of(info->getDivisibility(),
                                 [](int64_t d) { return d % 2 == 0; });
      }
      if (vec < 2 || numElems % 2 != 0 || !alignedSoffset)
        return op.emitOpError("buffer half atomics require aligned contiguous "
                              "pairs with a common mask and soffset");
      vec = 2;
    } else {
      vec = 1;
    }
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);

    // Get the offsets and value
    SmallVector<Value> offsetElems =
        unpackUniqueTensorElements(loc, llOffset, rewriter);
    SmallVector<Value> valueElems =
        unpackUniqueTensorElements(loc, llData, rewriter);

    // Get the mask
    SmallVector<Value> maskElems;
    if (llMask) {
      maskElems = unpackUniqueTensorElements(loc, llMask, rewriter);
    }

    auto soffsetBytes = getAtomicScalarOffsetBytes(
        op, rewriter, loc, bufferEmitter, valueElemTy, op.getSoffset(),
        adaptor.getSoffset(), numElems);
    if (failed(soffsetBytes))
      return failure();
    Value rsrcDesc = getResourceDescriptor(bufferEmitter, ptr, llPtr);
    SmallVector<Value> loadedVals;

    // We need to manually emit memory fences (LLVM doesn't do this for buffer
    // ops) see: https://llvm.org/docs/AMDGPUUsage.html#memory-model-gfx942
    auto memOrdering = op.getSem();
    auto memScope = op.getScope();
    if (failed(emitFence(op, rewriter, loc, memOrdering, memScope,
                         true /*preAtomic*/))) {
      return failure();
    }

    //    We set GLC=1, to return the old value. Atomics in GFX942 execute with
    //    either device (default) or system scope (controlled by the sc1 flag).
    //    This is distinct from the memory scope of the atomic (i.e, the memory
    //    fences which appear before/after the ops).

    // Check if the op has users, if it does we set GLC=1, otherwise GLC=0
    bool hasUsers = !op.getResult().use_empty();

    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      Value pred =
          llMask ? b.and_(threadPred, maskElems[vecStart]) : threadPred;

      Type vecTy = LLVM::getVectorType(valueElemTy, vec);
      // Create the store val
      Value storeVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          valueElems, vecStart);

      Value loadVal = bufferEmitter.emitAtomicRMW(
          atomicRmwAttr, vecTy, rsrcDesc, offsetElems[vecStart], storeVal, pred,
          hasUsers, (*soffsetBytes)[vecStart]);

      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        Value loaded = b.extract_element(valueElemTy, loadVal, vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    // Acquire Fence post-atomic
    if (failed(emitFence(op, rewriter, loc, memOrdering, memScope,
                         false /*preAtomic*/))) {
      return failure();
    }

    finalizeAtomicResults(op, rewriter, loadedVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct BufferAtomicCASOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferAtomicCASOp>,
      public LoadStoreConversionBase {
  BufferAtomicCASOpConversion(LLVMTypeConverter &converter,
                              const AMD::TargetInfo &targetInfo,
                              ModuleAxisInfoAnalysis &axisAnalysisPass,
                              PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferAtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getSoffset() && isa<RankedTensorType>(op.getSoffset().getType()) &&
        !isLaneUniform(op.getSoffset()))
      return op.emitOpError("can't prove the soffset tensor is the same across "
                            "the lanes of a wave");
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, loc, targetInfo);

    // original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value val = op.getVal();

    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llVal = adaptor.getVal();
    Value llCmp = adaptor.getCmp();

    // Determine the vectorization size
    Type valueTy = val.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    Type ptrType = getPointerTypeWithShape(ptr, offset);

    unsigned numElems = getUniqueElemsPerThread(ptrType);
    // Max supported vectorization for i32 and i64 is 1x
    // on CDNA3 and CDNA4
    // BUFFER_ATOMIC_CMPSWAP(i32) and BUFFER_ATOMIC_CMPSWAP_X2(i64)
    unsigned vec = 1u;

    // Get the offsets, val, and cmp
    SmallVector<Value> offsetElems =
        unpackUniqueTensorElements(loc, llOffset, rewriter);
    SmallVector<Value> valElems =
        unpackUniqueTensorElements(loc, llVal, rewriter);
    SmallVector<Value> cmpElems =
        unpackUniqueTensorElements(loc, llCmp, rewriter);

    auto soffsetBytes = getAtomicScalarOffsetBytes(
        op, rewriter, loc, bufferEmitter, valueElemTy, op.getSoffset(),
        adaptor.getSoffset(), numElems);
    if (failed(soffsetBytes))
      return failure();
    Value rsrcDesc = getResourceDescriptor(bufferEmitter, ptr, llPtr);
    SmallVector<Value> loadedVals;

    // We need to manually emit memory fences (LLVM doesn't do this for buffer
    // ops)
    auto memOrdering = op.getSem();
    auto memScope = op.getScope();
    // Release Fence pre-atomic
    if (failed(emitFence(op, rewriter, loc, memOrdering, memScope,
                         true /*preAtomic*/))) {
      return failure();
    }

    // Check if the op has users, if it does we set GLC=1, otherwise GLC=0
    bool hasUsers = !op.getResult().use_empty();
    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);

    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      Type vecTy = LLVM::getVectorType(valueElemTy, vec);
      Value pred = threadPred;
      // Create the store val
      Value casStoreVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          valElems, vecStart);
      // Create the cmp val
      Value casCmpVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          cmpElems, vecStart);

      Value loadVal = bufferEmitter.emitAtomicCAS(
          vecTy, rsrcDesc, offsetElems[vecStart], casCmpVal, casStoreVal, pred,
          hasUsers, (*soffsetBytes)[vecStart]);

      for (size_t ii = 0; ii < vec; ++ii) {
        Value vecIdx = createIndexAttrConstant(
            rewriter, loc, getTypeConverter()->getIndexType(), ii);
        Value loaded = b.extract_element(valueElemTy, loadVal, vecIdx);
        loadedVals.push_back(loaded);
      }
    } // end vec

    // Emit post-atomic acquire fence
    if (failed(emitFence(op, rewriter, loc, memOrdering, memScope,
                         false /*preAtomic*/))) {
      return failure();
    }

    finalizeAtomicResults(op, rewriter, loadedVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct BufferAtomicLoadOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferAtomicLoadOp>,
      public LoadStoreConversionBase {
  BufferAtomicLoadOpConversion(LLVMTypeConverter &converter,
                               const AMD::TargetInfo &targetInfo,
                               ModuleAxisInfoAnalysis &axisAnalysisPass,
                               PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferAtomicLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The access is coherent at the op's scope; ordering comes from the
    // barriers and fence below, as for tt.atomic_load.
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, /*cachePolicy=*/Attribute(), op.getScope(), /*isLoad=*/true,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto sem = op.getSem();
    insertAtomicOrderingBarriers(op, sem, op.getScope(), rewriter, targetInfo);
    LLVM::AMD::BufferEmitter bufferEmitter(
        rewriter, loc, targetInfo,
        isa<triton::PointerType>(op.getPtr().getType()));

    Type resultTy = op.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(resultTy));
    SmallVector<Value> offsetElems =
        unpackUniqueTensorElements(loc, adaptor.getOffsets(), rewriter);
    SmallVector<Value> maskElems;
    if (adaptor.getMask())
      maskElems = unpackUniqueTensorElements(loc, adaptor.getMask(), rewriter);
    auto soffsetBytes = getAtomicScalarOffsetBytes(
        op, rewriter, loc, bufferEmitter, valueElemTy, op.getSoffset(),
        adaptor.getSoffset(), offsetElems.size());
    if (failed(soffsetBytes))
      return failure();
    Value rsrcDesc =
        getResourceDescriptor(bufferEmitter, op.getPtr(), adaptor.getPtr());

    // Only one thread loads each element; finalizeAtomicResults broadcasts
    // its value so that every copy of the element agrees.
    Value threadPred = emitRedundantThreadPredicateNonNull(
        getFreeVariableMasks(resultTy), rewriter, loc, targetInfo);
    Type vecTy = LLVM::getVectorType(valueElemTy, 1);
    SmallVector<Value> loadedVals;
    for (size_t i = 0; i < offsetElems.size(); ++i) {
      Value pred =
          maskElems.empty() ? threadPred : b.and_(threadPred, maskElems[i]);
      Value loaded = bufferEmitter.emitAtomicLoad(
          vecTy, rsrcDesc, offsetElems[i], (*soffsetBytes)[i], pred, *aux);
      loadedVals.push_back(
          b.extract_element(valueElemTy, loaded, b.i32_val(0)));
    }

    if (sem == triton::MemSemantic::ACQUIRE)
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::acquire,
                            targetInfo.getAtomicSyncScope(op.getScope()));
    finalizeAtomicResults(op, rewriter, loadedVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

struct BufferAtomicStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferAtomicStoreOp>,
      public LoadStoreConversionBase {
  BufferAtomicStoreOpConversion(LLVMTypeConverter &converter,
                                const AMD::TargetInfo &targetInfo,
                                ModuleAxisInfoAnalysis &axisAnalysisPass,
                                PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferAtomicStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // LLVM has no atomic buffer store intrinsic; like its own lowering of
    // atomic stores through buffer pointers, emit a store coherent at the
    // op's scope, after a release fence when required.
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, /*cachePolicy=*/Attribute(), op.getScope(), /*isLoad=*/false,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    LLVM::AMD::BufferEmitter bufferEmitter(
        rewriter, loc, targetInfo,
        isa<triton::PointerType>(op.getPtr().getType()));

    Type valueTy = op.getValue().getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    SmallVector<Value> offsetElems =
        unpackUniqueTensorElements(loc, adaptor.getOffsets(), rewriter);
    SmallVector<Value> valueElems =
        unpackUniqueTensorElements(loc, adaptor.getValue(), rewriter);
    SmallVector<Value> maskElems;
    if (adaptor.getMask())
      maskElems = unpackUniqueTensorElements(loc, adaptor.getMask(), rewriter);
    auto soffsetBytes = getAtomicScalarOffsetBytes(
        op, rewriter, loc, bufferEmitter, valueElemTy, op.getSoffset(),
        adaptor.getSoffset(), offsetElems.size());
    if (failed(soffsetBytes))
      return failure();
    Value rsrcDesc =
        getResourceDescriptor(bufferEmitter, op.getPtr(), adaptor.getPtr());

    if (op.getSem() == triton::MemSemantic::RELEASE)
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::release,
                            targetInfo.getAtomicSyncScope(op.getScope()));

    // Only one thread stores each element.
    Value threadPred = emitRedundantThreadPredicateNonNull(
        getFreeVariableMasks(valueTy), rewriter, loc, targetInfo);
    auto vecTy = cast<VectorType>(LLVM::getVectorType(valueElemTy, 1));
    for (size_t i = 0; i < offsetElems.size(); ++i) {
      Value pred =
          maskElems.empty() ? threadPred : b.and_(threadPred, maskElems[i]);
      Value value = packElementRangeIntoVector(rewriter, getTypeConverter(),
                                               loc, vecTy, valueElems, i);
      bufferEmitter.emitStore(rsrcDesc, offsetElems[i], (*soffsetBytes)[i],
                              value, pred, *aux);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct BufferStoreOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::BufferStoreOp>,
      public LoadStoreConversionBase {
  BufferStoreOpConversion(LLVMTypeConverter &converter,
                          const AMD::TargetInfo &targetInfo,
                          ModuleAxisInfoAnalysis &axisAnalysisPass,
                          PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::BufferStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto aux = LLVM::AMD::getBufferLoadStoreCtrlBits(
        op, op.getCachePolicyAttr(), op.getScope(), /*isLoad=*/false,
        targetInfo);
    if (failed(aux))
      return failure();
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    LLVM::AMD::BufferEmitter bufferEmitter(
        rewriter, loc, targetInfo,
        isa<triton::PointerType>(op.getPtr().getType()));

    // original values
    Value ptr = op.getPtr();
    Value offset = op.getOffsets();
    Value mask = op.getMask();
    Value data = op.getValue();

    Value llPtr = adaptor.getPtr();
    Value llOffset = adaptor.getOffsets();
    Value llMask = adaptor.getMask();
    Value llData = adaptor.getValue();

    // Determine the vectorization size
    Type valueTy = data.getType();
    Type valueElemTy =
        typeConverter->convertType(getElementTypeOrSelf(valueTy));
    Type ptrType = getPointerTypeWithShape(ptr, offset);

    unsigned numElems = getTotalElemsPerThread(ptrType);
    unsigned vec = getVectorSize(ptr, offset, axisAnalysisPass);
    // If the op has a contiguity hint use it to increase the vector size.
    vec = std::max(vec, op.getContiguity());

    // Get the offsets and value
    SmallVector<Value> offsetElems = unpackTensorElements(
        loc, llOffset, rewriter, op.getOffsets().getType());
    SmallVector<Value> valueElems =
        unpackTensorElements(loc, llData, rewriter, data.getType());

    // Get the scalar offset. A tensor soffset needs one value per vector.
    Value soffset = op.getSoffset();
    bool tensorSoffset = soffset && isa<RankedTensorType>(soffset.getType());
    SmallVector<Value> soffsetElems;
    Value soffsetBytes;
    if (tensorSoffset) {
      // It goes in the scalar offset register, so it must be the same across
      // the lanes of an access, and across the elements of a vector.
      if (!isLaneUniform(soffset))
        return op.emitOpError(
            "can't prove the soffset tensor is the same across the lanes of "
            "a wave");
      vec = std::min<unsigned>(vec, axisAnalysisPass.getMaskAlignment(soffset));
      soffsetElems = unpackTensorElements(loc, adaptor.getSoffset(), rewriter,
                                          soffset.getType());
    } else {
      soffsetBytes =
          bufferEmitter.getScalarOffsetBytes(valueElemTy, adaptor.getSoffset());
    }

    // Get the mask
    SmallVector<Value> maskElems =
        getMaskElemsAndUpdateVeclen(rewriter, loc, llMask, mask, vec);

    Value rsrcDesc = getResourceDescriptor(bufferEmitter, ptr, llPtr);
    MLIRContext *ctx = rewriter.getContext();
    auto freeVarMasks = getFreeVariableMasks(valueTy);
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);
    uint32_t regMask = freeVarMasks[str_attr("register")];
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      if (!isCanonicalIndex(vecStart, regMask)) {
        // Don't emit store ops for redundant elements within a thread
        continue;
      }

      Value pred =
          llMask ? b.and_(threadPred, maskElems[vecStart]) : threadPred;

      Type vecTy = LLVM::getVectorType(valueElemTy, vec);
      // Create the store val
      Value storeVal = packElementRangeIntoVector(
          rewriter, this->getTypeConverter(), loc, cast<VectorType>(vecTy),
          valueElems, vecStart);
      Value vecSoffsetBytes =
          tensorSoffset
              ? getTensorScalarOffsetBytes(rewriter, loc, bufferEmitter,
                                           valueElemTy, soffsetElems[vecStart])
              : soffsetBytes;
      bufferEmitter.emitStore(rsrcDesc, offsetElems[vecStart], vecSoffsetBytes,
                              storeVal, pred, *aux);
    } // end vec

    rewriter.eraseOp(op);
    return success();
  }
};

static bool isMaskConstantPerLine(Value mask, unsigned vec,
                                  unsigned lanesPerLine,
                                  ModuleAxisInfoAnalysis &axisAnalysis) {
  auto *axisInfo = axisAnalysis.getAxisInfo(mask);
  auto type = cast<RankedTensorType>(mask.getType());
  if (!axisInfo || axisInfo->getRank() != type.getRank())
    return false;
  ArrayRef<int64_t> constancy = axisInfo->getConstancy();
  if (llvm::any_of(constancy, [](int64_t size) {
        return size <= 0 || !llvm::isPowerOf2_64(size);
      }))
    return false;

  LinearLayout layout = toLinearLayout(type);
  auto kRegister = StringAttr::get(mask.getContext(), "register");
  auto kLane = StringAttr::get(mask.getContext(), "lane");
  // Each register and lane basis within a line must be smaller than the mask's
  // constancy along every dim, so the whole line sits in one constant block. A
  // line may span several logical dims.
  for (auto [dim, size] :
       {std::pair{kRegister, vec}, std::pair{kLane, lanesPerLine}}) {
    for (unsigned bit = 0; bit < llvm::Log2_32(size); ++bit) {
      for (auto [basis, constant] :
           llvm::zip(layout.getBasis(dim, bit), constancy))
        if (basis >= constant)
          return false;
    }
  }
  return true;
}

template <typename OpTy>
struct CooperativeAtomicOpConversion : public ConvertOpToLLVMPattern<OpTy>,
                                       public LoadStoreConversionBase {
  CooperativeAtomicOpConversion(LLVMTypeConverter &converter,
                                const AMD::TargetInfo &targetInfo,
                                ModuleAxisInfoAnalysis &axisAnalysisPass,
                                PatternBenefit benefit)
      : ConvertOpToLLVMPattern<OpTy>(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool isLoad =
        std::is_same_v<OpTy, triton::amdgpu::CooperativeAtomicLoadOp>;
    Type elementType = this->getTypeConverter()->convertType(
        triton::getPointeeType(op.getPtr().getType()));
    unsigned bytesPerLane = op.getBytesPerLane();
    unsigned vec = bytesPerLane * 8 / elementType.getIntOrFloatBitWidth();
    if (Value mask = op.getMask();
        mask &&
        !isMaskConstantPerLine(mask, vec, 128 / bytesPerLane, axisAnalysisPass))
      return op.emitOpError("mask must be provably constant over each 128-byte "
                            "line");
    Type intrinsicType = rewriter.getI32Type();
    if (bytesPerLane != 4)
      intrinsicType = LLVM::getVectorType(intrinsicType, bytesPerLane / 4);
    Type packedType =
        vec == 1 ? elementType : LLVM::getVectorType(elementType, vec);
    std::string intrinsic = std::string("llvm.amdgcn.cooperative.atomic.") +
                            (isLoad ? "load." : "store.") +
                            std::to_string(128 / bytesPerLane) + "x" +
                            std::to_string(bytesPerLane) + "B";

    // As for tt.atomic_load/store, every intrinsic call is relaxed and the
    // operation is ordered by barriers and fences executed by all participating
    // lanes.
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    Location loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    // A uniform base plus a zero-extended i32 byte offset selects the SADDR
    // form.
    Value base = adaptor.getPtr();
    unsigned elementBytes = elementType.getIntOrFloatBitWidth() / 8;
    auto offsets = unpackTensorElements(loc, adaptor.getOffsets(), rewriter,
                                        op.getOffsets().getType());
    auto address = [&](unsigned index) {
      Value bytes = b.mul(offsets[index], b.i32_val(elementBytes),
                          LLVM::IntegerOverflowFlags::nuw);
      return b.gep(base.getType(), rewriter.getI8Type(), base,
                   Value(b.zext(i64_ty, bytes)),
                   LLVM::GEPNoWrapFlags::inbounds);
    };
    SmallVector<Value> masks, values, others;
    if (op.getMask())
      masks = unpackTensorElements(loc, adaptor.getMask(), rewriter,
                                   op.getMask().getType());
    if constexpr (isLoad) {
      if (op.getOther())
        others = unpackTensorElements(loc, adaptor.getOther(), rewriter,
                                      op.getOther().getType());
    } else {
      values = unpackTensorElements(loc, adaptor.getValue(), rewriter,
                                    op.getValue().getType());
    }
    StringRef syncScope = targetInfo.getAtomicSyncScope(op.getScope());
    auto scopeNode = LLVM::MDNodeAttr::get(
        rewriter.getContext(),
        {LLVM::MDStringAttr::get(rewriter.getContext(),
                                 rewriter.getStringAttr(syncScope))});
    Value scope = LLVM::MetadataAsValueOp::create(rewriter, loc, scopeNode);
    // The intrinsic takes the C ABI memory order.
    Value ordering = b.i32_val(/*relaxed=*/0);
    if (!isLoad && op.getSem() == triton::MemSemantic::RELEASE)
      LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::release,
                            syncScope);
    // One intrinsic call per vector. The verifier fixed which lanes form each
    // line, so skip the generic vectorization and redundant-lane elimination.
    // The intrinsic has no mask operand, so a mask becomes a branch around each
    // call, or one branch for all calls when it is uniform over the tensor.
    unsigned numVecs = offsets.size() / vec;
    unsigned vecsPerBranch = 1;
    if (Value mask = op.getMask()) {
      auto *axisInfo = axisAnalysisPass.getAxisInfo(mask);
      auto shape = cast<RankedTensorType>(mask.getType()).getShape();
      if (axisInfo && llvm::equal(axisInfo->getConstancy(), shape))
        vecsPerBranch = numVecs;
    } else {
      vecsPerBranch = numVecs;
    }
    auto pack = [&](ArrayRef<Value> elements, unsigned i) {
      Value packed =
          vec == 1 ? elements[i * vec]
                   : packLLVector(loc, elements.slice(i * vec, vec), rewriter);
      return Value(b.bitcast(packed, intrinsicType));
    };
    SmallVector<Value> results;
    for (unsigned first = 0; first < numVecs; first += vecsPerBranch) {
      auto vecs = llvm::seq(first, first + vecsPerBranch);
      Value pred = masks.empty() ? Value() : masks[first * vec];
      if constexpr (isLoad) {
        SmallVector<Value> fallback;
        for (unsigned i : vecs)
          fallback.push_back(others.empty() ? Value(b.undef(intrinsicType))
                                            : pack(others, i));
        auto loaded = emitPredicated(rewriter, loc, pred, fallback, [&] {
          SmallVector<Value> values;
          for (unsigned i : vecs)
            values.push_back(LLVM::createLLVMIntrinsicCallOp(
                                 rewriter, loc, intrinsic, intrinsicType,
                                 {address(i * vec), ordering, scope})
                                 .getResult(0));
          return values;
        });
        for (Value value : loaded)
          llvm::append_range(
              results,
              unpackLLVector(loc, b.bitcast(value, packedType), rewriter));
      } else {
        emitPredicated(rewriter, loc, pred, {}, [&] {
          for (unsigned i : vecs)
            LLVM::createLLVMIntrinsicCallOp(
                rewriter, loc, intrinsic, {},
                {address(i * vec), pack(values, i), ordering, scope});
          return SmallVector<Value>{};
        });
      }
    }
    if constexpr (isLoad) {
      if (op.getSem() == triton::MemSemantic::ACQUIRE)
        LLVM::FenceOp::create(rewriter, loc, LLVM::AtomicOrdering::acquire,
                              syncScope);
      rewriter.replaceOp(op,
                         packTensorElements(loc, this->getTypeConverter(),
                                            results, rewriter, op.getType()));
    } else {
      rewriter.eraseOp(op);
    }
    return success();
  }
};

struct AtomicCASOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicCASOp>,
      public LoadStoreConversionBase {
  AtomicCASOpConversion(LLVMTypeConverter &converter,
                        const AMD::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (lookupNumCTAs(op) > 1 &&
        !isa<RankedTensorType>(op.getResult().getType()))
      return op.emitError(
          "scalar atomic CAS is not supported in multi-CTA kernels on AMD");

    // extract relevant info from Module
    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    MLIRContext *ctx = rewriter.getContext();

    Value llPtr = adaptor.getPtr();
    Value llCmp = adaptor.getCmp();
    Value llVal = adaptor.getVal();

    // prep data by unpacking to get data ready
    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    auto cmpElements = unpackUniqueTensorElements(loc, llCmp, rewriter);
    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);

    auto memOrdering = op.getSem();
    auto atomicMemOrdering = getMemoryOrdering(memOrdering);
    if (!atomicMemOrdering)
      return rewriter.notifyMatchFailure(op, "Unknown AMDGPU memory ordering");
    auto scope = getAMDGPUMemScopeStr(op.getScope());
    if (!scope)
      return rewriter.notifyMatchFailure(op, "Unknown AMDGPU memory scope");

    Type valueElemTy = valElements.front().getType();
    auto valueElemNBits = valueElemTy.getIntOrFloatBitWidth();
    Type valueElemIntTy{};
    if (!valueElemTy.isSignlessInteger()) {
      valueElemIntTy = rewriter.getIntegerType(valueElemNBits);
    }
    auto elemsPerThread = getUniqueElemsPerThread(op.getVal().getType());
    SmallVector<Value> resultVals(elemsPerThread);

    auto successOrdering = *atomicMemOrdering;
    auto failureOrdering = LLVM::AtomicOrdering::monotonic;
    auto scopeStr = StringRef(scope.value());

    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);

    // atomic ops
    for (size_t i = 0; i < elemsPerThread; i += 1) {
      Value casVal = valElements[i];
      Value casCmp = cmpElements[i];
      Value casPtr = ptrElements[i];
      if (valueElemIntTy) {
        casVal = LLVM::BitcastOp::create(rewriter, loc, valueElemIntTy, casVal);
        casCmp = LLVM::BitcastOp::create(rewriter, loc, valueElemIntTy, casCmp);
      }
      auto results = emitPredicated(
          rewriter, loc, threadPred, ValueRange{b.undef(valueElemTy)}, [&] {
            auto cmpxchg = LLVM::AtomicCmpXchgOp::create(
                rewriter, loc, casPtr, casCmp, casVal, successOrdering,
                failureOrdering, scopeStr);
            Value ret = b.extract_val(
                valueElemIntTy ? valueElemIntTy : valueElemTy, cmpxchg, 0);
            if (valueElemIntTy)
              ret = LLVM::BitcastOp::create(rewriter, loc, valueElemTy, ret);
            return SmallVector<Value>{ret};
          });
      resultVals[i] = results.front();
    }

    finalizeAtomicResults(op, rewriter, resultVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

bool supportsGlobalAtomicF16PackedAndDpp(ISAFamily isaFamily) {
  switch (isaFamily) {
  case ISAFamily::CDNA2:
  case ISAFamily::CDNA3:
  case ISAFamily::CDNA4:
    return true;
  default:
    break;
  }
  return false;
}

struct AtomicRMWOpConversion
    : public ConvertOpToLLVMPattern<triton::AtomicRMWOp>,
      public LoadStoreConversionBase {
  AtomicRMWOpConversion(LLVMTypeConverter &converter,
                        const AMD::TargetInfo &targetInfo,
                        ModuleAxisInfoAnalysis &axisAnalysisPass,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit),
        LoadStoreConversionBase(targetInfo, axisAnalysisPass) {}

  LogicalResult
  matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (lookupNumCTAs(op) > 1 &&
        !isa<RankedTensorType>(op.getResult().getType()))
      return op.emitError(
          "scalar atomic RMW is not supported in multi-CTA kernels on AMD");

    auto loc = op.getLoc();
    insertAtomicOrderingBarriers(op, op.getSem(), op.getScope(), rewriter,
                                 targetInfo);
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    Type atomicElementType = getElementTypeOrSelf(op.getVal().getType());
    auto binOp = matchAtomicOp(op.getAtomicRmwOp());
    // MAX/MIN normally denote signed integer atomics. Float-typed Triton IR
    // uses the same RMW enum values, so select LLVM's floating operations.
    if (isa<FloatType>(atomicElementType)) {
      if (op.getAtomicRmwOp() == RMWOp::MAX)
        binOp = LLVM::AtomicBinOp::fmax;
      else if (op.getAtomicRmwOp() == RMWOp::MIN)
        binOp = LLVM::AtomicBinOp::fmin;
    }
    if (!binOp)
      return rewriter.notifyMatchFailure(op, "Unsupported RMW operation");

    auto memOrder = getMemoryOrdering(op.getSem());
    if (!memOrder)
      return rewriter.notifyMatchFailure(op, "Unsupported RMW memory order");

    auto scopeStr = getAMDGPUMemScopeStr(op.getScope());
    if (!scopeStr)
      return rewriter.notifyMatchFailure(op, "Unsupported RMW scope");

    auto emitter =
        LLVM::AMD::AtomicRMWEmitter(targetInfo, *binOp, *memOrder, *scopeStr);

    Value val = op.getVal();
    Value ptr = op.getPtr();
    Value opResult = op.getResult();
    auto atomicRmwAttr = op.getAtomicRmwOp();

    Value llPtr = adaptor.getPtr();
    Value llVal = adaptor.getVal();
    Value llMask = adaptor.getMask();

    auto valElements = unpackUniqueTensorElements(loc, llVal, rewriter);
    auto ptrElements = unpackUniqueTensorElements(loc, llPtr, rewriter);
    SmallVector<Value> maskElements;
    if (llMask)
      maskElements = unpackUniqueTensorElements(loc, llMask, rewriter);

    auto tensorTy = dyn_cast<RankedTensorType>(opResult.getType());
    Type valueElemTy =
        tensorTy ? getTypeConverter()->convertType(tensorTy.getElementType())
                 : opResult.getType();

    // In the case of unpaired f16 elements utilize dpp instructions to
    // accelerate atomics. Here is an algorithm of lowering
    // tt::atomicRmwOp(%ptr, %val, %mask):
    // 0. Group thread by pairs. Master thread is (tid % 2 == 0);
    // 1. All the threads send %val to (tid - 1) thread via dppUpdateOp shl, so
    //    all the masters receive value from secondary threads;
    // 2. Take into account parity in the %mask value, build control flow
    //    structures according to it;
    // 3. Generate llvm::atomicRmwOp in the threads enabled by %mask value;
    // 4. All the threads send result of generated operation to (tid + 1) thread
    //    via dppUpdateOp shl, so all secondary thread also receive their
    //    result.
    //
    // This approach enables us to use half the active threads committing atomic
    // requests to avoid generating of code providing unified access to f16
    // element and reduce contention.
    bool applyPackingF16 = false;
    auto vec = getVectorSize(ptr, axisAnalysisPass);
    if (llMask) {
      vec = std::min<unsigned>(vec, getMaskAlignment(op.getMask()));
    }

    // CDNA3/CDNA4/CDNA5 accelerate their atomics with LDS reduction algorithm,
    // which is only applicable for atomics with no return. Otherwise we have to
    // deal with an additional overhead.
    bool enableIntraWaveReduce =
        llvm::is_contained(
            {ISAFamily::CDNA3, ISAFamily::CDNA4, ISAFamily::CDNA5},
            targetInfo.getISAFamily()) &&
        tensorTy && opResult.use_empty();

    // TODO: support data types less than 32 bits
    enableIntraWaveReduce &= valueElemTy.getIntOrFloatBitWidth() >= 32;

    if (tensorTy) {
      bool isF16Ty = valueElemTy.isF16() || valueElemTy.isBF16();
      unsigned availableVecSize = isF16Ty ? 2 : 1;
      vec = std::min<unsigned>(vec, availableVecSize);
      // Force F16 packing in the case it's not coming in as packed, but the
      // ISA can support packed atomic instructions.
      applyPackingF16 =
          supportsGlobalAtomicF16PackedAndDpp(targetInfo.getISAFamily()) &&
          vec == 1 && isF16Ty && atomicRmwAttr == RMWOp::FADD &&
          !enableIntraWaveReduce;

      auto threadOrder = getThreadOrder(tensorTy);
      unsigned contigWithinLanes =
          axisAnalysisPass.getAxisInfo(ptr)->getContiguity(threadOrder.front());
      enableIntraWaveReduce &= contigWithinLanes == 1;
    }

    auto vecTy = vec_ty(valueElemTy, vec);
    auto elemsPerThread = getUniqueElemsPerThread(val.getType());

    auto freeVarMasks = getFreeVariableMasks(op.getPtr().getType());
    Value threadPred = emitRedundantThreadPredicateNonNull(
        freeVarMasks, rewriter, loc, targetInfo);

    SmallVector<Value> resultVals(elemsPerThread);
    for (size_t i = 0; i < elemsPerThread; i += vec) {
      // TODO: in case llMask is zero we can create only one branch for all
      // elemsPerThread.
      Value rmwMask = llMask ? b.and_(threadPred, maskElements[i]) : threadPred;
      if (applyPackingF16) {
        resultVals[i] = emitter.emitPairedAtomicForEvenTID(
            rewriter, ptrElements[i], valElements[i], rmwMask);
      } else {
        Value valElement;
        if (vec == 1) {
          valElement = valElements[i];
        } else {
          Value vecVal = b.undef(vecTy);
          for (size_t ii = 0; ii < vec; ++ii)
            vecVal = b.insert_element(vecTy, vecVal, valElements[i + ii],
                                      b.i32_val(ii));
          valElement = vecVal;
        }

        // If we have a single tl.atomic_rmw that is lowered into multiple
        // llvm.atomic_rmw, and we set the ordering for each to aql_rel (the
        // default if no sem value is explicitly set in the DSL level
        // tl.atomic_add. The llvm backend will insert extra buffer invalidates
        // and L2 write backs causing a performance degradation. To avoid this
        // we set the ordering to release for the first, acquire for the last,
        // and relaxed for anything in between so that only a single set of
        // buffer_inv and buffer_wbl2 instructions are inserted by the backend
        // for any "cluster" of atomic ops.
        if ((vec > 1 || elemsPerThread > 1) &&
            op.getSem() == MemSemantic::ACQUIRE_RELEASE) {
          if (i == 0) {
            // First
            emitter.setAtomicOrdering(LLVM::AtomicOrdering::release);
          } else if (i == elemsPerThread - vec) {
            // Last
            emitter.setAtomicOrdering(LLVM::AtomicOrdering::acquire);
          } else {
            // Middle
            emitter.setAtomicOrdering(LLVM::AtomicOrdering::monotonic);
          }
        }

        Value retVal =
            emitter.emitAtomicRMW(rewriter, ptrElements[i], valElement, rmwMask,
                                  enableIntraWaveReduce);

        for (int ii = 0; ii < vec; ++ii) {
          resultVals[i + ii] =
              vec == 1 ? retVal
                       : b.extract_element(valueElemTy, retVal, b.i32_val(ii));
        }
      }
    }
    finalizeAtomicResults(op, rewriter, resultVals, threadPred, targetInfo,
                          getTypeConverter());
    return success();
  }
};

// Lower ttg.async_wait directly to wait_asyncmark for architectures that use
// asyncmark-based synchronization (CDNA3/CDNA4). The commit group count from
// ttg.async_wait is passed through without clamping since LLVM will compute
// the final waitcnt based on #instructions instead of #commitGroups.
struct TTGAsyncWaitOpConversion : public ConvertOpToLLVMPattern<AsyncWaitOp> {
  TTGAsyncWaitOpConversion(LLVMTypeConverter &converter,
                           const AMD::TargetInfo &targetInfo,
                           PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(AsyncWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!targetInfo.useAsyncMarks())
      return rewriter.notifyMatchFailure(
          op, "ttg.async_wait should have been lowered to amdg.async_wait by "
              "UpdateAsyncWaitCount for non-asyncmark targets");

    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // Pass through the commit group count. LLVM will compute the correct
    // vmcnt based on asyncmark/wait_asyncmark markers.
    ROCDL::WaitAsyncmarkOp::create(rewriter, loc, op.getNum());

    // Drop the result AsyncToken
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};

struct AsyncWaitOpConversion
    : public ConvertOpToLLVMPattern<amdgpu::AsyncWaitOp> {
  AsyncWaitOpConversion(LLVMTypeConverter &converter,
                        const AMD::TargetInfo &targetInfo,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(amdgpu::AsyncWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    if (targetInfo.getISAFamily() == ISAFamily::CDNA5) {
      // Clamp asyncCnt to 6bits(hw limit); lower means conservative
      unsigned asyncCnt = std::min(63u, op.getNumInst());
      ROCDL::WaitAsynccntOp::create(rewriter, loc, asyncCnt);
    } else {
      return rewriter.notifyMatchFailure(
          op, "async wait not supported on this target architecture");
    }

    // Drop the result AsyncToken
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};

struct AsyncTDMIntrinsicWaitConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncTDMIntrinsicWait> {
  AsyncTDMIntrinsicWaitConversion(LLVMTypeConverter &converter,
                                  PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncTDMIntrinsicWait op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    ROCDL::WaitTensorcntOp::create(rewriter, loc, op.getCount());
    // ROCDL::WaitTensorcntOp produces no value, but the result AsyncToken may
    // still have uses, so replace it with a dummy instead of erasing the op.
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }
};

struct AsyncCommitGroupOpConversion
    : public ConvertOpToLLVMPattern<AsyncCommitGroupOp> {
  AsyncCommitGroupOpConversion(LLVMTypeConverter &converter,
                               const AMD::TargetInfo &targetInfo,
                               PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(AsyncCommitGroupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    // Emit asyncmark for architectures that use async tracking
    if (targetInfo.useAsyncMarks())
      ROCDL::AsyncmarkOp::create(rewriter, loc);

    // Drop the result AsyncToken
    rewriter.replaceOp(op, b.i32_val(0));
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};

struct AsyncCopyMbarrierArriveOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::AsyncCopyMbarrierArriveOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::AsyncCopyMbarrierArriveOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getBarrier(),
        typeConverter->convertType(op.getBarrier().getType().getElementType()),
        rewriter);
    auto newOp = ROCDL::DsAtomicAsyncBarrierArriveOp::create(
        rewriter, loc, TypeRange{}, smemObj.getBase(),
        ROCDL::DsAtomicAsyncBarrierArriveOp::Properties{});
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct TDMPrefetchConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::TDMPrefetchOp> {
  TDMPrefetchConversion(LLVMTypeConverter &converter,
                        const AMD::TargetInfo &targetInfo,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::amdgpu::TDMPrefetchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);

    auto tdescType = op.getDesc().getType();
    SmallVector<int64_t> prefetchShape =
        triton::amdgpu::getTDMPrefetchShape(tdescType);
    Type elementType =
        getTypeConverter()->convertType(tdescType.getElementType());
    SmallVector<Value> desc =
        mlir::LLVM::AMD::unpackTDMDescriptor(rewriter, loc, adaptor.getDesc());
    SmallVector<Value> offset = adaptor.getIndices();

    auto mod = op->getParentOfType<ModuleOp>();
    int threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
    int numWarps = lookupNumWarps(op);
    int numCTAs = lookupNumCTAs(op);

    auto [laneId, warpId] = getLaneAndWarpId(rewriter, loc);
    auto ctaId = targetInfo.getClusterCTAId(rewriter, loc);
    Attribute issueEncoding = triton::amdgpu::getTDMPrefetchIssueEncoding(
        op.getContext(), tdescType, numWarps, threadsPerWarp, numCTAs);

    auto offsets = mlir::LLVM::AMD::emitTDMPrefetch(
        rewriter, loc, desc, prefetchShape, issueEncoding, offset, op.getPred(),
        elementType, laneId, warpId, ctaId, op.getSpeculative());

    // If the op has no results, just erase it
    if (op->getNumResults() == 0) {
      rewriter.eraseOp(op);
      return success();
    }

    // Return offsets
    Value resultStruct = packTensorElements(loc, getTypeConverter(), offsets,
                                            rewriter, op.getType(0));
    rewriter.replaceOp(op, {resultStruct});
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};
struct MakeBufferDescOpConversion
    : public ConvertOpToLLVMPattern<triton::amdgpu::MakeBufferDescOp> {
  MakeBufferDescOpConversion(LLVMTypeConverter &converter,
                             const AMD::TargetInfo &targetInfo,
                             PatternBenefit benefit)
      : ConvertOpToLLVMPattern(converter, benefit), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::amdgpu::MakeBufferDescOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LLVM::AMD::BufferEmitter bufferEmitter(rewriter, op.getLoc(), targetInfo);
    rewriter.replaceOp(op, bufferEmitter.createResourceDescriptor(
                               adaptor.getBase(), adaptor.getNumRecords()));
    return success();
  }

private:
  const AMD::TargetInfo &targetInfo;
};
} // namespace

namespace mlir::triton::AMD {
void populateLoadStoreOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                       const TargetInfo &targetInfo,
                                       RewritePatternSet &patterns,
                                       ModuleAxisInfoAnalysis &axisInfoAnalysis,
                                       PatternBenefit benefit) {
  patterns.add<AtomicCASOpConversion, AtomicRMWOpConversion, LoadOpConversion,
               StoreOpConversion, BufferLoadOpConversion,
               BufferLoadToLocalOpConversion, BufferStoreOpConversion,
               BufferAtomicLoadOpConversion, BufferAtomicStoreOpConversion,
               BufferAtomicRMWOpConversion, AsyncCopyGlobalToLocalOpConversion,
               AsyncCopyLocalToGlobalOpConversion, BufferAtomicCASOpConversion,
               AsyncTDMCopyGlobalToLocalOpConversion,
               AsyncTDMFusedCopyGlobalToLocalOpConversion,
               AsyncTDMCopyLocalToGlobalOpConversion,
               AsyncTDMScatterOpConversion, AsyncTDMGatherOpConversion>(
      typeConverter, targetInfo, axisInfoAnalysis, benefit);
  patterns.add<
      CooperativeAtomicOpConversion<triton::amdgpu::CooperativeAtomicLoadOp>,
      CooperativeAtomicOpConversion<triton::amdgpu::CooperativeAtomicStoreOp>>(
      typeConverter, targetInfo, axisInfoAnalysis, benefit);
  patterns.add<TTGAsyncWaitOpConversion>(typeConverter, targetInfo, benefit);
  patterns.add<MakeBufferDescOpConversion>(typeConverter, targetInfo, benefit);
  patterns.add<AsyncWaitOpConversion>(typeConverter, targetInfo, benefit);
  patterns.add<TDMPrefetchConversion>(typeConverter, targetInfo, benefit);
  patterns.add<AsyncTDMIntrinsicWaitConversion>(typeConverter, benefit);
  patterns.add<AsyncCommitGroupOpConversion>(typeConverter, targetInfo,
                                             benefit);
  patterns.add<AsyncCopyMbarrierArriveOpConversion>(typeConverter, benefit);
}
} // namespace mlir::triton::AMD

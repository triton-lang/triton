#ifndef TRITON_DIALECT_TRITONGPU_IR_DIALECT_H_
#define TRITON_DIALECT_TRITONGPU_IR_DIALECT_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

// TritonGPU depends on Triton
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Traits.h"
#include "triton/Dialect/TritonGPU/IR/Types.h"

#include <type_traits>
#include <unordered_map>

namespace mlir {
class AsmParser;
class AsmPrinter;
} // namespace mlir

// LinearLayoutCache Utils
using CacheKey = std::tuple<std::vector<int64_t>, mlir::Attribute>;

namespace llvm {
template <typename T> size_t hash_value(const std::vector<T> &vec) {
  return hash_combine_range(vec.begin(), vec.end());
}
} // namespace llvm

namespace std {
template <> struct hash<CacheKey> {
  size_t operator()(const CacheKey &key) const noexcept {
    using llvm::hash_value;
    size_t seed = 0;
    std::apply(
        [&seed](const auto &...elems) {
          ((seed = llvm::hash_combine(seed, hash_value(elems))), ...);
        },
        key);
    return seed;
  }
};
} // namespace std

namespace mlir::triton::gpu {

// Backend dialects own tensor-memory layouts and effects. Generic TTGIR
// dispatches through this interface without importing backend dialect headers.
class DialectTensorMemoryInterface
    : public DialectInterface::Base<DialectTensorMemoryInterface> {
public:
  DialectTensorMemoryInterface(Dialect *dialect) : Base(dialect) {}

  virtual bool supportsEncoding(Attribute encoding) const = 0;
  virtual bool isMemorySpace(Attribute memorySpace) const = 0;
  virtual SideEffects::Resource *getMemoryResource() const = 0;
  virtual LinearLayout toLinearLayout(ArrayRef<int64_t> shape,
                                      Attribute encoding) const = 0;
  virtual LinearLayout toLinearLayout(MemDescType type) const = 0;
  virtual LogicalResult
  verifyRank(Attribute encoding, ArrayRef<int64_t> shape,
             function_ref<InFlightDiagnostic()> emitError) const = 0;
  virtual LogicalResult
  verifyDescriptor(Attribute encoding, Attribute memorySpace, Type elementType,
                   ArrayRef<int64_t> shape, ArrayRef<int64_t> allocShape,
                   function_ref<InFlightDiagnostic()> emitError) const = 0;
  virtual LogicalResult
  verifyReinterpretRows(MemDescType src, MemDescType dst,
                        const LinearLayout &srcAllocation,
                        const LinearLayout &dstAllocation,
                        function_ref<InFlightDiagnostic()> emitError) const = 0;
  virtual LogicalResult
  verifyIndex(MemDescType src, MemDescType dst,
              function_ref<InFlightDiagnostic()> emitError) const = 0;

  static const DialectTensorMemoryInterface *forEncoding(Attribute attr) {
    if (!attr)
      return nullptr;
    const auto *iface =
        attr.getDialect()
            .getRegisteredInterface<DialectTensorMemoryInterface>();
    return iface && iface->supportsEncoding(attr) ? iface : nullptr;
  }

  static const DialectTensorMemoryInterface *forMemorySpace(Attribute attr) {
    if (!attr)
      return nullptr;
    const auto *iface =
        attr.getDialect()
            .getRegisteredInterface<DialectTensorMemoryInterface>();
    return iface && iface->isMemorySpace(attr) ? iface : nullptr;
  }
};

constexpr static char AttrMaxRegistersName[] = "ttg.maxnreg";
constexpr static char AttrNumWarpsName[] = "ttg.num-warps";
constexpr static char AttrWarpIdOffsetName[] = "ttg.warp-id-offset";
constexpr static char AttrNumCTAsName[] = "ttg.num-ctas";
constexpr static char AttrTargetName[] = "ttg.target";
constexpr static char AttrNumThreadsPerWarp[] = "ttg.threads-per-warp";

// Find the contextual number of warps on which this operation is executed.
int lookupNumWarps(Operation *op);
int lookupNumWarps(Region *region);
// Try to find the contextual number of warps on which this operation is
// executed. Returns nullopt if a warp size cannot be find. This is used for
// verifiers.
std::optional<int> maybeLookupNumWarps(Operation *op);

// FIXME: Make this API and that of maybeLookupNumWarps consistent!
// Utility to find the number of threads per warp
int lookupThreadsPerWarp(OpBuilder &rewriter);
int lookupNumCTAs(OpBuilder &rewriter);
int lookupNumCTAs(Operation *op);

template <typename Key, typename Value> class Cache {
public:
  std::optional<Value> get(const Key &key) {
    std::shared_lock lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
      return it->second;
    }
    return std::nullopt;
  }

  void set(Key key, Value result) {
    std::scoped_lock lock(mutex);
    cache.emplace(std::move(key), std::move(result));
  }

private:
  std::unordered_map<Key, Value> cache;
  llvm::sys::SmartRWMutex<true> mutex;
};

using LinearLayoutCache = Cache<CacheKey, LinearLayout>;
using LinearEncodingCache = Cache<CacheKey, LinearEncodingAttr>;
} // namespace mlir::triton::gpu

#define GET_OP_CLASSES
#include "triton/Dialect/TritonGPU/IR/Dialect.h.inc"
#include "triton/Dialect/TritonGPU/IR/Ops.h.inc"

namespace mlir::triton::gpu {
// A synchronous transfer preserves logical coordinates between registers
// and shared memory. Stores can also write replicas in other CTAs.
struct LocalLoadStore {
  MemDescType memTy;
  RankedTensorType regTy;
  bool isStore;

  static std::optional<LocalLoadStore> create(Operation *op);
  bool operator==(const LocalLoadStore &) const = default;
};

struct SharedMemory : public SideEffects::Resource::Base<SharedMemory> {
  StringRef getName() const final { return "<SharedMemory>"; }
  SideEffects::Resource *getParent() const override { return nullptr; }
};

class SharedMemoryEffect {
public:
  SharedMemoryEffect(std::nullptr_t) : effect(nullptr) {}
  explicit SharedMemoryEffect(const MemoryEffects::EffectInstance *effect)
      : effect(effect) {}

  explicit operator bool() const { return effect != nullptr; }

  static bool classof(const MemoryEffects::EffectInstance *effect) {
    return isa<SharedMemory>(effect->getResource()) &&
           isa_and_present<SharedKindAttr>(effect->getParameters());
  }

  SharedKind getKind() const {
    return cast<SharedKindAttr>(effect->getParameters()).getValue();
  }

private:
  const MemoryEffects::EffectInstance *effect;
};

template <typename Effect, typename ValueT>
MemoryEffects::EffectInstance makeShared(ValueT value, SharedKind kind) {
  Value effectValue;
  if constexpr (std::is_same_v<ValueT, OpOperand *>)
    effectValue = value->get();
  else
    effectValue = value;
  return {Effect::get(), value,
          SharedKindAttr::get(effectValue.getContext(), kind),
          SharedMemory::get()};
}

// Returns true iff every non-broadcast basis of `ll`, after flattening in and
// out dimensions, maps to a single power-of-2 in the flattened output.
bool hasPowerOfTwoBases(const LinearLayout &ll);

// Check whether after removing broadcast bases the flattened layout is a
// permutation matrix (each non-broadcast basis maps to a distinct power-of-2
// and the remaining layout is bijective).
bool isPermutationMatrixLayout(const LinearLayout &ll);

// Returns whether the attribute is a GenericLinearEncoding, a WMMA with warp
// swizzling or a slice or DotOp of one of these.
bool isGenericLinearEncoding(Attribute attr);

// Create a GenericLinearEncoding if the source isGenericLinearEncoding, and a
// LinearEncoding otherwise.
Attribute inferEncodingFromLinearLayout(MLIRContext *ctx, LinearLayout ll,
                                        Attribute srcEnc);

// Convert a distributed layout to a linear encoding
LinearEncodingAttr toLinearEncoding(RankedTensorType type);
LinearEncodingAttr toLinearEncoding(DistributedEncodingTrait layout,
                                    ArrayRef<int64_t> shape);

// Convert a distributed layout to a generic linear encoding
GenericLinearEncodingAttr toGenericLinearEncoding(RankedTensorType type);
GenericLinearEncodingAttr
toGenericLinearEncoding(DistributedEncodingTrait layout,
                        ArrayRef<int64_t> shape);

unsigned getTotalElemsPerThread(Type type);

unsigned getTotalElemsPerThread(Attribute layout, ArrayRef<int64_t> shape);

// Get the number of elements in each thread, ignoring register broadcasting.
unsigned getUniqueElemsPerThread(Type type);
unsigned getUniqueElemsPerThread(Attribute layout, ArrayRef<int64_t> shape);

SmallVector<unsigned> getElemsPerThread(Type type);

FailureOr<RankedTensorType> inferFp4ToFpResultType(RankedTensorType srcType,
                                                   Type elemType, int32_t axis,
                                                   std::optional<Location> loc);

FailureOr<RankedTensorType> inferFpToFp4ResultType(RankedTensorType srcType,
                                                   int32_t axis,
                                                   std::optional<Location> loc);

// Returns the number of warps per CTA that have access to non-replicated
// elements of the tensor. E.g. for a blocked layout with sizePerThread = [1,
// 1], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4] and tensor shape = [2, 2],
// returns [1, 1], since the first warp has access to the full tensor, whereas
// the other warps have access to replicated elements.
SmallVector<unsigned> getWarpsPerCTA(Attribute layout,
                                     ArrayRef<int64_t> tensorShape);
inline SmallVector<unsigned> getWarpsPerCTA(RankedTensorType type) {
  return getWarpsPerCTA(type.getEncoding(), type.getShape());
}

// Returns the number of contiguous elements of the logical tensor that each
// thread has access to, on each dimension of the tensor. For a blocked layout
// with sizePerThread = [1, 4] and tensor shape = [128, 1], the elements
// for thread 0 would be [A_{0, 0}, A_{0, 0}, A_{0, 0}, A_{0, 0}], returns [1,
// 1]. Whereas for a tensor shape [128, 128], the elements for thread 0 would be
// [A_{0, 0}, A_{0, 1}, A_{0, 2}, A_{0, 3}], returns [1, 4].
SmallVector<unsigned> getContigPerThread(RankedTensorType tensorType);

// Returns the number of threads per warp that have access to non-replicated
// elements of the tensor. E.g. for a blocked layout with sizePerThread = [1,
// 1], threadsPerWarp = [2, 16] and tensor shape = [2, 2], threads 0, 1, 16, 17
// have access to the full tensor, whereas the other threads have access to
// replicated elements, so this function returns [2, 2].
SmallVector<unsigned> getThreadsPerWarp(Attribute layout,
                                        ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getThreadsPerWarp(RankedTensorType type) {
  return getThreadsPerWarp(type.getEncoding(), type.getShape());
}

// Returns the dimensions of the tensor from minor (fast-varying) to
// major (slow-varying). For distributed layouts, this represents
// the order of the elements within a thread.
// For shared Layout, the order refers to which dimension of the original tensor
// is contiguous in shared memory.
SmallVector<unsigned> getOrder(DistributedEncodingTrait layout,
                               ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getOrder(RankedTensorType type) {
  return getOrder(cast<DistributedEncodingTrait>(type.getEncoding()),
                  type.getShape());
}

SmallVector<unsigned> getOrder(SharedEncodingTrait layout,
                               ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getOrder(MemDescType type) {
  return getOrder(cast<SharedEncodingTrait>(type.getEncoding()),
                  type.getShape());
}
inline SmallVector<unsigned> getOrder(TensorOrMemDesc type) {
  if (auto memDesc = dyn_cast<MemDescType>(type)) {
    return getOrder(memDesc);
  } else {
    auto tensorTy = cast<RankedTensorType>(type);
    return getOrder(tensorTy);
  }
}

// To be removed once we implement arbitrary swizzled layouts
// It chooses heuristically an order for the memory layout in which to save
// a distributed layout taking into account the order of the elements
// and the threads.
SmallVector<unsigned> getOrderForMemory(DistributedEncodingTrait layout,
                                        ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getOrderForMemory(RankedTensorType type) {
  return getOrderForMemory(cast<DistributedEncodingTrait>(type.getEncoding()),
                           type.getShape());
}
inline SmallVector<unsigned> getOrderForMemory(TensorOrMemDesc type) {
  if (auto memDesc = dyn_cast<MemDescType>(type)) {
    return getOrder(memDesc);
  } else {
    auto tensorTy = cast<RankedTensorType>(type);
    return getOrderForMemory(tensorTy);
  }
}

// Returns the dimensions along which warpId's are distributed.
// warpsPerCTA only tells the warp layout in the CTA, e.g. warpsPerCTA = [2, 4]
// tells there are 2 warps along dim0 and 4 warps along dim1.
// warpOrder tells the specific order when distributing warp IDs.
// E.g. warpOrder = [0, 1] means the warp IDs are distributed as follows
// [warp0  warp2  warp4 warp6]
// [warp1  warp3  warp5 warp7]
SmallVector<unsigned> getWarpOrder(DistributedEncodingTrait layout,
                                   ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getWarpOrder(RankedTensorType type) {
  return getWarpOrder(cast<DistributedEncodingTrait>(type.getEncoding()),
                      type.getShape());
}

// Returns the dimensions along which threadId's are distributed.
// Similar to warpOrder, threadOrder is necessary to tell the specific thread
// distribution in the warp.
SmallVector<unsigned> getThreadOrder(DistributedEncodingTrait layout,
                                     ArrayRef<int64_t> shape);
inline SmallVector<unsigned> getThreadOrder(RankedTensorType type) {
  return getThreadOrder(cast<DistributedEncodingTrait>(type.getEncoding()),
                        type.getShape());
}

std::optional<CGAEncodingAttr> parseCGAAttr(AsmParser &parser, Attribute attr,
                                            unsigned rank);

void printCGAAttr(AsmPrinter &printer, CGAEncodingAttr layout);

// Return the CGA factor if layout = CTA * CGA, preserving broadcast block bits.
// Pass a shape-instantiated layout when querying a tensor's CTA distribution.
FailureOr<CGAEncodingAttr>
maybeLinearToCGAEncodingAttr(const LinearLayout &layout);

CGAEncodingAttr getCGALayout(Attribute layout);

// Projects the CGA layout of a dot accumulator onto operand `opIdx`.
CGAEncodingAttr inferDotOperandCGALayout(CGAEncodingAttr accCGALayout,
                                         int opIdx);

// Derives the CGA layout of the scale for dot operand `opIdx`. For operand A,
// the scale shares the same CGA layout. For operand B, the last two dimensions
// are swapped.
CGAEncodingAttr
inferDotScaleCGALayoutFromOperand(CGAEncodingAttr operandCGALayout, int opIdx);

SmallVector<unsigned> getCTAsPerCGA(Attribute layout);

SmallVector<unsigned> getCTASplitNum(Attribute layout, ArrayRef<int64_t> shape);

// Returns the "logical" shape per CTA.
// When shape and CTASplitNum have different number of dimensions, we assume
// only the last N between common dimensions are split.
// Example1: shape = [2, 4, 8], CTASplitNum = [2, 2], ret = [2, 2, 4].
// It can be caused by pipelining.
// Example2: shape = [2, 4], CTASplitNum = [2, 2, 2], ret = [1, 2].
// It can be caused by memory slicing.
SmallVector<int64_t> getShapePerCTA(ArrayRef<unsigned> CTASplitNum,
                                    ArrayRef<int64_t> shape);
SmallVector<int64_t> getShapePerCTA(Attribute layout, ArrayRef<int64_t> shape);
SmallVector<int64_t> getShapePerCTA(Type type);

// Returns the layout-ranked suffix, dropping a leading pipelining dimension.
template <typename T>
ArrayRef<T> dropPipeliningDim(ArrayRef<T> shape, Attribute layout) {
  return shape.take_back(cast<LayoutEncodingTrait>(layout).getRank());
}

// Returns the number of elements per CTA in the allocation's linear address
// space. This does not include padding introduced by padded shared layouts.
// Leading pipelining dimensions count full allocation stages, including any
// gaps between visible subslices of consecutive stages.
// If allocShape is provided, shape may describe a subslice of that allocation.
// For a pipelined slice, it computes the length of the smallest (perhaps
// non-contiguous) run from its first element to its last element.
int64_t getAllocationElems(Attribute layout, ArrayRef<int64_t> shape,
                           ArrayRef<int64_t> allocShape = {});

unsigned getNumCTAs(Attribute layout);

// Returns the MMAv2 warp distribution for a matrix tile. This does not apply
// dot-chain policy and may oversubscribe tiles with fewer instruction
// repetitions than warps.
SmallVector<unsigned> getMmaV2WarpsPerCTA(ArrayRef<int64_t> shape,
                                          int numWarps);

// Return the order that represents that the batch is in row-major or
// column-major order for a batch of matrices of shape [*, m, n] with
// len(shape) == rank.
SmallVector<unsigned> getMatrixOrder(unsigned rank, bool rowMajor);

// Return the order that represents that the dot operand is in kContig
// (contiguous in the inner dimension) or it's contiguous on the outer
// dimension.
SmallVector<unsigned> getOrderForDotOperand(unsigned opIdx, unsigned rank,
                                            bool kContig);

// Return true if a view between the two types cannot be implemented as a no-op.
bool isExpensiveView(ArrayRef<int64_t> srcShape, Attribute srcEncoding,
                     ArrayRef<int64_t> dstShape, Attribute dstEncoding);
inline bool isExpensiveView(Type srcType, Type dstType) {
  auto tensorSrcType = cast<RankedTensorType>(srcType);
  auto tensorDstType = cast<RankedTensorType>(dstType);
  return isExpensiveView(tensorSrcType.getShape(), tensorSrcType.getEncoding(),
                         tensorDstType.getShape(), tensorDstType.getEncoding());
}

// Return a blocked encoding where the shape is distributed contiguously amongst
// the threads, warps, CTAs with 1 element per threads.
triton::gpu::BlockedEncodingAttr
getDefaultBlockedEncoding(MLIRContext *context, ArrayRef<int64_t> shape,
                          int numWarps, int threadsPerWarp, int numCTAs);

// Dump information about which threads/registers contain each of the tensor
// elements.
void dumpLayout(RankedTensorType tensorType);

// Dump the layout from HW point of view and prints what tensor element is held
// by each thread and register.
void dumpHWLayout(RankedTensorType tensorType);

// Return a string representation of the layout of the tensor.
std::string getLayoutStr(RankedTensorType tensorType, bool useHWPointOfView);

// Return a string representation of the shared layout of the tensor.
std::string getSharedLayoutStr(LinearLayout &ll, bool useHWPointOfView);

// Return a string representation of the distributed layout of the tensor.
std::string getDistributedLayoutStr(LinearLayout &ll, bool useHWPointOfView);

template <typename T>
llvm::SmallVector<T> expandMatrixShapeWithBatch(llvm::ArrayRef<T> s);

llvm::SmallVector<unsigned>
expandMatrixOrderWithBatch(llvm::ArrayRef<unsigned> o);

// Return true if the two layouts represent the exact same mapping.
bool areLayoutsEquivalent(ArrayRef<int64_t> shape, LayoutEncodingTrait lhs,
                          LayoutEncodingTrait rhs);

// Return true if the innermost numElems are contiguous.
bool isInnermostContiguous(MemDescType type, unsigned numElems);

// Return true for a full buffer with rank-one swizzled_shared(1, 1, 1).
bool isContiguousSharedMemoryLayout(MemDescType type);

LinearLayout inferReshapeLinearLayout(TensorOrMemDesc srcTy,
                                      ArrayRef<int64_t> dstShape);

// TMA tensor access modes
enum class TMAMode {
  Tiled, // Regular tiled tensor memory access
  Im2Col // Im2col mode for convolution-friendly access patterns
};

FailureOr<SmallVector<int64_t>>
getTMABlockShape(ArrayRef<int64_t> shapePerCTA, int elementBitWidth,
                 int swizzleBytes, bool fp4Padded, bool isTransposed,
                 bool packedSize, function_ref<InFlightDiagnostic()> emitError,
                 TMAMode mode);
SmallVector<int64_t> getTMABlockShape(ArrayRef<int64_t> shapePerCTA,
                                      int elementBitWidth, int swizzleBytes,
                                      bool fp4Padded, bool isTransposed,
                                      bool packedSize, TMAMode mode);

// Verify the types of operations that operate on memory.
LogicalResult verifyMemoryOpTypes(Operation *op, ShapedType srcTy,
                                  ShapedType dstTy);
// For shared-memory operands, check that the subview origin cannot change CTAs.
LogicalResult verifyLocalSharedSubview(Operation *op, Type type,
                                       StringRef role);
// Verify a memory allocation operation.
LogicalResult verifyAllocOp(Operation *op, Value src, MemDescType dstTy);
/// Returns the size in bytes of a scalar type when stored in shared memory.
size_t getSharedMemorySize(Type type);

// Extract the PaddedSharedEncodingAttr from an encoding, whether standalone
// or wrapped inside a PartitionedSharedEncodingAttr. Returns nullptr if the
// encoding does not involve padding.
PaddedSharedEncodingAttr getPaddedEncoding(Attribute encoding);

// Returns true if the encoding is a PaddedSharedEncodingAttr, or a
// PartitionedSharedEncodingAttr wrapping a PaddedSharedEncodingAttr.
bool isPaddedEncoding(Attribute encoding);

// Returns the minInterval for a padded encoding (standalone or
// wrapped in partitioned).
unsigned getMinInterval(Attribute encoding);

} // namespace mlir::triton::gpu

namespace llvm {
template <typename T>
struct CastInfo<
    mlir::triton::gpu::SharedMemoryEffect, T *,
    std::enable_if_t<std::is_same_v<std::remove_const_t<T>,
                                    mlir::MemoryEffects::EffectInstance>>>
    : ValueFromPointerCast<mlir::triton::gpu::SharedMemoryEffect, T> {};
} // namespace llvm

#endif // TRITON_DIALECT_TRITONGPU_IR_DIALECT_H_

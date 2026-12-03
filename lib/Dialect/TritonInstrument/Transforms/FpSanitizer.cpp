#include "FpSanNativeMma.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/FpSan.h"
#include "triton/Dialect/TritonInstrument/IR/Utility.h"
#include "triton/Dialect/TritonInstrument/Transforms/Passes.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TensorMemoryUtils.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <functional>

namespace mlir {
namespace triton {
namespace instrument {

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;

#define GEN_PASS_DEF_TRITONINSTRUMENTPREPAREFPSAN
#define GEN_PASS_DEF_TRITONINSTRUMENTFPSANITIZER
#include "triton/Dialect/TritonInstrument/Transforms/Passes.h.inc"

namespace {

Type getIntTypeLike(Type ty);
Region *getScratchScopeRegion(Operation *anchor);
bool isFloatLike(Type ty) { return isa<FloatType>(getElementTypeOrSelf(ty)); }
bool isIntLike(Type ty) { return isa<IntegerType>(getElementTypeOrSelf(ty)); }

bool isNumericLike(Type ty) {
  Type elemTy = getElementTypeOrSelf(ty);
  return isa<FloatType>(elemTy) || isa<IntegerType>(elemTy);
}

static bool isValueAvailableInScope(Value value, Region *scope) {
  if (!scope)
    return false;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    Region *argRegion = arg.getOwner()->getParent();
    return argRegion == scope || scope->isAncestor(argRegion);
  }
  if (Operation *def = value.getDefiningOp()) {
    Region *defRegion = def->getParentRegion();
    return defRegion == scope || scope->isAncestor(defRegion);
  }
  return false;
}

constexpr int64_t kTileM = 8;
constexpr int64_t kTileN = 8;
constexpr int64_t kI8MmaM = 16;
constexpr int64_t kI8MmaN = 8;
constexpr int64_t kI8MmaK = 32;
constexpr llvm::StringLiteral kHomomorphicCastsAttr =
    "triton.instrument.fpsan_homomorphic_casts";

bool supportsI8DotDecomposition(PatternRewriter &rewriter,
                                IntegerType accElem) {
  auto moduleOp =
      rewriter.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
  // The decomposition emits NVIDIA MMA layouts.
  auto target = moduleOp->getAttrOfType<StringAttr>(ttg::AttrTargetName);
  if (target && target.getValue().split(':').first != "cuda")
    return false;
  return llvm::is_contained({16, 32, 64}, accElem.getWidth());
}

bool canUseI8MmaTile(int64_t m, int64_t n, int numWarps) {
  return m >= kI8MmaM && n >= kI8MmaN &&
         (m / kI8MmaM) * (n / kI8MmaN) >= numWarps;
}

bool supportsI8K(int64_t k, bool scaled, Operation *op) {
  // Block scales are expanded in K=32 groups. Keep clustered descriptors on
  // the existing path, where the K extent per CTA can differ from logical K.
  return k % kI8MmaK == 0 ||
         (k == 16 && !scaled && ttg::lookupNumCTAs(op) == 1);
}

std::pair<int64_t, int64_t> getMmaEmulationTileShape(PatternRewriter &rewriter,
                                                     Operation *op, int64_t m,
                                                     int64_t n, int64_t k,
                                                     IntegerType accElem) {
  std::pair<int64_t, int64_t> tile = {std::min<int64_t>(kTileM, m),
                                      std::min<int64_t>(kTileN, n)};
  int64_t numWarps =
      ttg::lookupNumWarps(rewriter.getInsertionBlock()->getParent());
  bool scaled = isa<tt::DotScaledOp, ttng::TCGen5MMAScaledOp>(op);
  if (!supportsI8DotDecomposition(rewriter, accElem) ||
      !supportsI8K(k, scaled, op))
    return tile;

  int64_t registerBudget = std::min(ttng::getContextualMaxNReg(op), 32);
  // The budget is per thread in a CTA. A cluster can hold a larger
  // logical tile when it distributes the accumulator across CTAs.
  int64_t splits = 1;
  if (auto mma = dyn_cast<ttng::MMAv5OpInterface>(op)) {
    auto d = mma.getAccumulator().getType();
    splits = product(ttg::getCGALayout(d.getEncoding()).getCTASplitNum());
  }
  int64_t maxTileArea = registerBudget * 32 * numWarps * splits /
                        (accElem.getWidth() == 64 ? 2 : 1);
  for (int64_t tileM = kI8MmaM; tileM <= m; tileM *= 2) {
    if ((m % tileM) != 0)
      continue;
    for (int64_t tileN = kI8MmaN; tileN <= n; tileN *= 2) {
      if ((n % tileN) == 0 && tileM <= 2 * tileN && tileN <= 2 * tileM &&
          canUseI8MmaTile(tileM, tileN, numWarps) &&
          tileM * tileN <= maxTileArea &&
          tileM * tileN > tile.first * tile.second)
        tile = {tileM, tileN};
    }
  }
  return tile;
}

Operation *createGlobalScratchBarrier(PatternRewriter &rewriter, Location loc,
                                      bool sharedClusterState = false) {
  Operation *barrier = ttg::BarrierOp::create(rewriter, loc,
                                              ttg::AddrSpace::GlobalRead |
                                                  ttg::AddrSpace::GlobalWrite)
                           .getOperation();
  if (sharedClusterState)
    barrier = ttng::ClusterBarrierOp::create(rewriter, loc).getOperation();
  return barrier;
}

void fenceEmulatedSharedReads(PatternRewriter &rewriter, Operation *op) {
  // The proxy fence pass cannot follow a handoff between partitions. A
  // producer may refill the buffer through the async proxy as soon as
  // completion is signaled. Fence the generic loads before that handoff,
  // including in private helpers called from a partition.
  if (!op->getParentOfType<ttg::WarpSpecializeOp>() &&
      op->getParentOfType<tt::FuncOp>().isPublic())
    return;
  ttng::FenceAsyncSharedOp::create(rewriter, op->getLoc(),
                                   /*bCluster=*/ttg::lookupNumCTAs(op) > 1);
}

void createSynchronousCompletionArrive(PatternRewriter &rewriter, Location loc,
                                       Value barrier, Value pred) {
  // Hardware two-CTA tcgen05 completion is issued by the lead CTA and
  // multicast to its partner. Since FPSAN erases that instruction, each CTA
  // performs the corresponding arrival on its local barrier copy.
  ttng::ArriveBarrierOp::create(rewriter, loc, barrier, 1, pred);
}

enum class UnaryOpId : uint64_t {
  Exp = 0,
  Log,
  Exp2,
  Log2,
  Cos,
  Sin,
  Sqrt,
  Rsqrt,
  Erf,
  Floor,
  Ceil,
  PreciseSqrt,
  Barrier,
};

constexpr uint64_t getUnaryOpId(UnaryOpId opId) {
  return static_cast<uint64_t>(opId);
}

// ------------------------------------------------------------
// Scratch memory management
// ------------------------------------------------------------

ttg::BlockedEncodingAttr getOptimizedBlockedEncoding(PatternRewriter &rewriter,
                                                     ArrayRef<int64_t> shape,
                                                     Type elemType) {
  int numWarps = ttg::lookupNumWarps(rewriter.getInsertionBlock()->getParent());
  int threadsPerWarp = ttg::lookupThreadsPerWarp(rewriter);
  int numCTAs = ttg::lookupNumCTAs(rewriter.getInsertionBlock()->getParentOp());
  auto base = ttg::getDefaultBlockedEncoding(rewriter.getContext(), shape,
                                             numWarps, threadsPerWarp, numCTAs);
  SmallVector<unsigned> order = llvm::to_vector(base.getOrder());
  SmallVector<unsigned> sizePerThread(shape.size(), 1);
  unsigned elemBits = elemType.getIntOrFloatBitWidth();
  unsigned maxElems = std::max(128u / elemBits, 1u);
  if (!order.empty()) {
    unsigned dim = order.front();
    sizePerThread[dim] =
        static_cast<unsigned>(std::min<int64_t>(shape[dim], maxElems));
  }
  // Recompute lane and warp distribution after increasing vector width;
  // retaining the scalar layout can duplicate a narrow row across many lanes.
  return ttg::BlockedEncodingAttr::get(rewriter.getContext(), shape,
                                       sizePerThread, order, numWarps,
                                       threadsPerWarp, base.getCGALayout());
}

struct ScratchInfo {
  Value ptr;
  RankedTensorType tensorType;
  ttg::MemDescType scaleSourceType;
  // A proven unit scale needs no backing storage and has a null pointer.
  bool unitScale = false;
};

struct MmaOperandSource {
  Value scratchPtr;
  Value sharedMemdesc;
  RankedTensorType tileType;
  int64_t rowStride;
  int64_t stride;
  Type probabilityFormat{};
  bool preEmbedded = false;

  bool isShared() const { return static_cast<bool>(sharedMemdesc); }
};

struct ScratchState {
  std::optional<ScratchInfo> canonical;
  DenseMap<Region *, ScratchInfo> byScope;
};

Type getScratchStorageElementType(Type elemTy) {
  if (auto floatTy = dyn_cast<FloatType>(elemTy))
    return IntegerType::get(elemTy.getContext(), floatTy.getWidth());
  return elemTy;
}

RankedTensorType getScratchStorageType(RankedTensorType tensorTy) {
  auto elemTy = getScratchStorageElementType(tensorTy.getElementType());
  return tensorTy.clone(elemTy);
}

Value embedToInt(PatternRewriter &rewriter, Location loc, Value v) {
  if (isa<IntegerType>(getElementTypeOrSelf(v.getType())))
    return v;
  return ExperimentalFPSanEmbedOp::create(rewriter, loc,
                                          getIntTypeLike(v.getType()), v);
}

Value unembedToFloat(PatternRewriter &rewriter, Location loc, Value v,
                     Type floatTy) {
  return ExperimentalFPSanUnembedOp::create(rewriter, loc, floatTy, v);
}

Value loadFpSanScratchMemory(PatternRewriter &rewriter, Location loc,
                             Value alloc, RankedTensorType tensorTy) {
  auto storageTy = getScratchStorageType(tensorTy);
  Value stored = createLoadScratchMemory(rewriter, loc, alloc, storageTy);
  if (isFloatLike(tensorTy))
    return unembedToFloat(rewriter, loc, stored, tensorTy);
  return stored;
}

Operation *storeFpSanScratchMemory(PatternRewriter &rewriter, Location loc,
                                   Value alloc, Value tensor,
                                   RankedTensorType tensorTy) {
  auto storageTy = getScratchStorageType(tensorTy);
  Value stored = tensor;
  if (isFloatLike(tensorTy))
    stored = embedToInt(rewriter, loc, tensor);
  return createStoreScratchMemory(rewriter, loc, alloc, stored, storageTy);
}

static Value getCaptureSource(Value value) {
  auto arg = dyn_cast<BlockArgument>(value);
  if (!arg)
    return {};
  auto partitions =
      dyn_cast<ttg::WarpSpecializePartitionsOp>(arg.getOwner()->getParentOp());
  return partitions ? partitions.getExplicitCaptures()[arg.getArgNumber()]
                    : Value{};
}

// Return one forwarding step, preserving view operations for scratch emission.
static Value getFpSanTmemSource(Value value) {
  if (Value capture = getCaptureSource(value))
    return capture;
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    Operation *parent = arg.getOwner()->getParentOp();
    if (auto loop = dyn_cast<scf::ForOp>(parent)) {
      if (arg.getArgNumber() != 0)
        return loop.getInitArgs()[arg.getArgNumber() - 1];
    }
  }
  if (auto view = value.getDefiningOp<ttng::TMEMSubSliceOp>())
    return view.getSrc();
  if (auto view = value.getDefiningOp<ttg::MemDescIndexOp>())
    return view.getSrc();
  if (auto view = value.getDefiningOp<ttg::MemDescReinterpretOp>())
    return view.getSrc();
  return {};
}

// Four adjacent f32 accumulator elements fill a 128-bit access.
static constexpr int64_t columnsPerVector = 4;

static Value getTmemRoot(Value value) {
  while (Value source = getFpSanTmemSource(value))
    value = source;
  return value;
}

static bool hasTwoCTAMma(ModuleOp module) {
  bool twoCTAs = false;
  module.walk([&](ttng::MMAv5OpInterface mma) { twoCTAs |= mma.getTwoCtas(); });
  return twoCTAs;
}

enum class FpSanMmaKind { Integer, Floating, Mixed };

static FpSanMmaKind getFpSanMmaKind(ttng::TCGen5MMAOp mma) {
  bool aIsFloat = isa<FloatType>(mma.getA().getType().getElementType());
  bool bIsFloat = isa<FloatType>(mma.getB().getType().getElementType());
  bool dIsFloat = isa<FloatType>(mma.getD().getType().getElementType());
  if (aIsFloat && bIsFloat && dIsFloat)
    return FpSanMmaKind::Floating;
  if (!aIsFloat && !bIsFloat && !dIsFloat)
    return FpSanMmaKind::Integer;
  return FpSanMmaKind::Mixed;
}

// Inspect all explicit captures. Callers opt in to the descriptor views
// that preserve the property they are checking.
static bool checkBufferUses(Value root, function_ref<bool(OpOperand &)> accept,
                            function_ref<bool(Operation *)> isView = {}) {
  SmallVector<Value> pending{root};
  while (!pending.empty()) {
    for (OpOperand &use : pending.pop_back_val().getUses()) {
      Operation *op = use.getOwner();
      if (auto ws = dyn_cast<ttg::WarpSpecializePartitionsOp>(op)) {
        for (Region &region : ws->getRegions())
          pending.push_back(region.getArgument(use.getOperandNumber()));
        continue;
      }
      if (isView && isView(op)) {
        pending.push_back(op->getResult(0));
        continue;
      }
      if (!accept(use))
        return false;
    }
  }
  return true;
}

static bool isE8M0One(Value value) {
  DenseIntElementsAttr bits;
  return value && matchPattern(value, m_Constant(&bits)) && bits.isSplat() &&
         bits.getSplatValue<APInt>() == 127;
}

// A copy can permute scale elements, but cannot change a splat. The producer
// may run in another partition. Every defined read must see the same value
// if the only writer initializes the entire buffer with that splat.
static bool copiesUnitScale(ttng::TMEMCopyOp copy) {
  if (copy.getPred() && !matchPattern(copy.getPred(), m_One()))
    return false;
  Value root = copy.getSrc();
  while (true) {
    if (auto view = root.getDefiningOp<ttg::MemDescTransOp>())
      root = view.getSrc();
    else if (auto view = root.getDefiningOp<ttg::MemDescReshapeOp>())
      root = view.getSrc();
    else if (Value capture = getCaptureSource(root))
      root = capture;
    else
      break;
  }
  auto alloc = root.getDefiningOp<ttg::LocalAllocOp>();
  if (!alloc || alloc->hasAttr("allocation.offset") ||
      !alloc.getType().getElementType().isInteger(8))
    return false;
  bool initialized = isE8M0One(alloc.getSrc());
  if (alloc.getSrc() && !initialized)
    return false;
  return checkBufferUses(
             root,
             [&](OpOperand &use) {
               if (use.getOwner() == copy)
                 return true;
               auto store = dyn_cast<ttg::LocalStoreOp>(use.getOwner());
               if (!store || initialized || !isE8M0One(store.getSrc()))
                 return false;
               initialized = true;
               return true;
             },
             [](Operation *op) {
               return isa<ttg::MemDescTransOp, ttg::MemDescReshapeOp>(op);
             }) &&
         initialized;
}

// Recognize a single full write of E8M0 one before rewriting any accesses.
// Reject unknown aliases, including calls that can use the descriptor.
static bool isUnitScale(ttng::TMEMAllocOp alloc) {
  Value root = alloc.getResult();
  if (!alloc.getResult().getType().getElementType().isInteger(8) ||
      alloc.getToken() || alloc->hasAttr("tensor_memory_col_offset") ||
      alloc->hasAttr("tensor_memory_row_offset") ||
      (alloc.getSrc() && !isE8M0One(alloc.getSrc())))
    return false;
  Operation *write = nullptr;
  SmallVector<Operation *> reads;
  bool known = checkBufferUses(root, [&](OpOperand &use) {
    Value value = use.get();
    Operation *user = use.getOwner();
    if (auto mma = dyn_cast<ttng::TCGen5MMAScaledOp>(user)) {
      if (mma.getA() == value || mma.getB() == value || mma.getD() == value ||
          (mma.getAScale() != value && mma.getBScale() != value))
        return false;
      reads.push_back(user);
      return true;
    }
    if (write || alloc.getSrc())
      return false;
    write = user;
    if (auto store = dyn_cast<ttng::TMEMStoreOp>(user))
      return !store.getToken() && !store.getDep() &&
             matchPattern(store.getPred(), m_One()) &&
             isE8M0One(store.getSrc());
    auto copy = dyn_cast<ttng::TMEMCopyOp>(user);
    return copy && copy.getDst() == value && copiesUnitScale(copy);
  });
  if (!known || !write)
    return known && static_cast<bool>(alloc.getSrc());
  return llvm::all_of(reads, [&](Operation *read) {
    Operation *parent = write->getBlock()->findAncestorOpInBlock(*read);
    return parent && write->isBeforeInBlock(parent);
  });
}

class TmemScratchManager {
public:
  explicit TmemScratchManager(bool sharedClusterState)
      : sharedClusterState(sharedClusterState) {}

  // Only the products created by the native rewrite bypass emulation.
  void keepNative(Value acc) { native.insert(acc); }
  bool isNative(Value acc) const { return native.contains(getTmemRoot(acc)); }

  void interleaveColumns(Value root) { interleaved.insert(root); }
  int64_t columnGroup(Value value) const {
    return interleaved.contains(getTmemRoot(value)) ? columnsPerVector : 1;
  }

  bool usesSharedClusterState() const { return sharedClusterState; }

  ttg::GlobalScratchAllocOp createScratchAlloc(PatternRewriter &rewriter,
                                               Location loc, Type ptrType,
                                               int64_t sizeInBytes,
                                               int64_t alignment) {
    return createThirdPartyScratchAlloc(rewriter, loc, ptrType, sizeInBytes,
                                        alignment, sharedClusterState);
  }

  ttg::BlockedEncodingAttr getScratchEncoding(PatternRewriter &rewriter,
                                              Value memdesc,
                                              ttg::MemDescType memTy) {
    auto layout = getOptimizedBlockedEncoding(rewriter, memTy.getShape(),
                                              memTy.getElementType());
    auto cgaLayout = ttg::getCGALayout(memTy.getEncoding());
    if (cgaLayout.getRank() != memTy.getRank()) {
      assert(cgaLayout.getRank() + 1 == memTy.getRank() &&
             "expected at most one extra multibuffering dimension");

      // Ignore the leading pipelining dim when forwarding the CGA layout.
      SmallVector<int64_t> cgaShape = {1};
      llvm::append_range(cgaShape,
                         cgaLayout.getLinearLayout().getOutDimSizes());
      cgaLayout = ttg::CGAEncodingAttr::get(
          rewriter.getContext(),
          cgaLayout.getLinearLayout().reshapeOuts(
              standardOutDimPairs(rewriter.getContext(), cgaShape)));
    }
    return ttg::BlockedEncodingAttr::get(
        rewriter.getContext(), layout.getSizePerThread(),
        layout.getThreadsPerWarp(), layout.getWarpsPerCTA(), layout.getOrder(),
        cgaLayout);
  }

  static Value castToI32(PatternRewriter &rewriter, Location loc, Value value) {
    auto i32Ty = rewriter.getI32Type();
    auto ty = value.getType();
    if (ty == i32Ty)
      return value;
    if (ty.isIndex())
      return arith::IndexCastOp::create(rewriter, loc, i32Ty, value);
    if (auto intTy = dyn_cast<IntegerType>(ty)) {
      if (intTy.getWidth() > 32)
        return arith::TruncIOp::create(rewriter, loc, i32Ty, value);
      return arith::ExtSIOp::create(rewriter, loc, i32Ty, value);
    }
    return Value();
  }

  std::optional<ScratchInfo>
  getOrCreate(Value memdesc, PatternRewriter &rewriter, Region *scope) {
    if (isa<BlockArgument>(memdesc)) {
      if (Value source = getFpSanTmemSource(memdesc))
        return getOrCreate(source, rewriter, scope);
      return std::nullopt;
    }

    auto memTy = dyn_cast<ttg::MemDescType>(memdesc.getType());
    if (!memTy || !isa<ttng::TensorMemorySpaceAttr>(memTy.getMemorySpace())) {
      return std::nullopt;
    }

    if (auto alloc = memdesc.getDefiningOp<ttng::TMEMAllocOp>()) {
      ScratchState &state = scratchMap[memdesc];
      // Decide on the first access, while the store and all descriptor
      // users are still visible. A constant scale needs no scratch
      // allocation in any scope. Keep the original synchronization.
      if (!state.canonical && isUnitScale(alloc)) {
        if (alloc.getSrc()) {
          OpBuilder::InsertionGuard guard(rewriter);
          rewriter.setInsertionPointAfter(alloc);
          createGlobalScratchBarrier(rewriter, alloc.getLoc(),
                                     sharedClusterState);
        }
        state.canonical = ScratchInfo{{}, {}, {}, /*unitScale=*/true};
      }
      if (state.canonical && state.canonical->unitScale)
        return state.canonical;
      auto itRegion = state.byScope.find(scope);
      if (itRegion != state.byScope.end()) {
        if (itRegion->second.ptr && itRegion->second.ptr.getType())
          return itRegion->second;
        state.byScope.erase(itRegion);
      }
      if (state.canonical) {
        Value ptr =
            remapToScope(state.canonical->ptr, rewriter, scope, alloc.getLoc());
        ScratchInfo info{ptr, state.canonical->tensorType};
        state.byScope[scope] = info;
        return info;
      }

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(alloc);
      auto loc = alloc.getLoc();
      auto layout = getScratchEncoding(rewriter, memdesc, memTy);
      auto tensorTy = RankedTensorType::get(memTy.getShape(),
                                            memTy.getElementType(), layout);
      auto storageElemTy = getScratchStorageElementType(memTy.getElementType());

      int64_t elSize = memTy.getElementType().getIntOrFloatBitWidth() / 8;
      int64_t alignment = std::max<int64_t>(elSize, 16);
      int64_t sizeInBytes = product(memTy.getShape()) * elSize;
      auto ptrTy = triton::getPointerType(storageElemTy);
      auto allocOp =
          createScratchAlloc(rewriter, loc, ptrTy, sizeInBytes, alignment);
      Value ptr = allocOp.getResult();

      if (Value init = alloc.getSrc()) {
        auto initTy = cast<RankedTensorType>(init.getType());
        if (!storeFpSanScratchMemory(rewriter, loc, ptr, init, initTy))
          return std::nullopt;
        createGlobalScratchBarrier(rewriter, loc, sharedClusterState);
      }

      state.canonical = ScratchInfo{ptr, tensorTy};

      ptr = remapToScope(ptr, rewriter, scope, loc);
      ScratchInfo info{ptr, tensorTy};
      state.byScope[scope] = info;
      return info;
    }

    // Build view pointers in the scope of their definitions, then remap the
    // completed pointers to the consumer's scope.
    Value source = getFpSanTmemSource(memdesc);
    if (auto subslice = memdesc.getDefiningOp<ttng::TMEMSubSliceOp>()) {
      auto baseInfo =
          getOrCreate(source, rewriter, getScratchScopeRegion(subslice));
      if (!baseInfo || baseInfo->scaleSourceType)
        return std::nullopt;

      auto baseTy = cast<ttg::MemDescType>(source.getType());
      if (baseTy.getRank() != memTy.getRank() ||
          baseTy.getRank() != baseInfo->tensorType.getRank())
        return std::nullopt;

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(subslice);
      auto loc = subslice.getLoc();
      // Keep the parent shape so successive slices retain the original
      // stride. Interleaved buffers only admit whole column groups.
      auto layoutShape = ttg::dropPipeliningDim(baseInfo->tensorType.getShape(),
                                                baseTy.getEncoding());
      int64_t stride =
          subslice.getDim() == baseTy.getRank() - 1 ? layoutShape.front() : 1;
      if (baseTy.getRank() == 3 && subslice.getDim() == 0)
        stride = product(layoutShape);
      int64_t offset = subslice.getOffset();
      auto offsetVal = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(offset));
      auto strideVal = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(stride));
      auto offsetEls = arith::MulIOp::create(
          rewriter, loc, rewriter.getI32Type(), offsetVal, strideVal);
      Value ptr = tt::AddPtrOp::create(rewriter, loc, baseInfo->ptr.getType(),
                                       baseInfo->ptr, offsetEls);
      ptr = remapToScope(ptr, rewriter, scope, loc);
      ScratchInfo info{ptr, baseInfo->tensorType};
      return info;
    }

    if (auto view = memdesc.getDefiningOp<ttg::MemDescIndexOp>()) {
      auto baseInfo =
          getOrCreate(source, rewriter, getScratchScopeRegion(view));
      if (!baseInfo || baseInfo->scaleSourceType)
        return std::nullopt;

      auto baseTy = cast<ttg::MemDescType>(source.getType());
      if (baseTy.getRank() < 2)
        return std::nullopt;

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(view);
      auto loc = view.getLoc();
      Value idx = view.getIndex();
      idx = castToI32(rewriter, loc, idx);
      int64_t stride = product(baseTy.getShape().drop_front(1));
      auto strideVal = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(stride));
      auto offset = arith::MulIOp::create(rewriter, loc, rewriter.getI32Type(),
                                          idx, strideVal);
      Value ptr = tt::AddPtrOp::create(rewriter, loc, baseInfo->ptr.getType(),
                                       baseInfo->ptr, offset);
      ptr = remapToScope(ptr, rewriter, scope, loc);
      auto layout = getScratchEncoding(rewriter, memdesc, memTy);
      auto tensorTy = RankedTensorType::get(memTy.getShape(),
                                            memTy.getElementType(), layout);

      ScratchInfo info{ptr, tensorTy};
      return info;
    }

    if (auto view = memdesc.getDefiningOp<ttg::MemDescReinterpretOp>()) {
      auto baseInfo =
          getOrCreate(source, rewriter, getScratchScopeRegion(view));
      if (!baseInfo)
        return std::nullopt;

      auto baseTy = cast<ttg::MemDescType>(source.getType());
      if (isa<ttng::TensorMemoryScalesEncodingAttr>(baseTy.getEncoding()) &&
          !isa<ttng::TensorMemoryScalesEncodingAttr>(memTy.getEncoding())) {
        Value ptr = remapToScope(baseInfo->ptr, rewriter, scope, view.getLoc());
        return ScratchInfo{ptr, baseInfo->tensorType, baseTy};
      }
      if (baseInfo->scaleSourceType) {
        if (isa<ttng::TensorMemoryScalesEncodingAttr>(memTy.getEncoding()))
          return std::nullopt;
        baseInfo->ptr =
            remapToScope(baseInfo->ptr, rewriter, scope, view.getLoc());
        return baseInfo;
      }

      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(view);
      auto loc = view.getLoc();
      Value ptr = baseInfo->ptr;
      auto ptrTy = triton::getPointerType(
          getScratchStorageElementType(memTy.getElementType()));
      if (ptr.getType() != ptrTy) {
        ptr = tt::BitcastOp::create(rewriter, loc, ptrTy, ptr);
      }
      ptr = remapToScope(ptr, rewriter, scope, loc);

      auto layout = getScratchEncoding(rewriter, memdesc, memTy);
      auto tensorTy = RankedTensorType::get(memTy.getShape(),
                                            memTy.getElementType(), layout);

      ScratchInfo info{ptr, tensorTy};
      return info;
    }

    return std::nullopt;
  }

private:
  Value remapToScope(Value value, PatternRewriter &rewriter, Region *scope,
                     Location loc) {
    if (!scope || isValueAvailableInScope(value, scope))
      return value;

    auto *parentOp = scope->getParentOp();
    auto partitions = dyn_cast_or_null<ttg::WarpSpecializePartitionsOp>(
        parentOp ? parentOp : nullptr);
    if (!partitions)
      return value;

    unsigned captureIdx = partitions.getNumOperands();
    for (auto [i, capture] :
         llvm::enumerate(partitions.getExplicitCaptures())) {
      if (capture == value) {
        captureIdx = i;
        break;
      }
    }

    if (captureIdx == partitions.getNumOperands()) {
      partitions->insertOperands(captureIdx, value);
      for (Region &region : partitions.getPartitionRegions()) {
        region.addArgument(value.getType(), loc);
      }
    }

    return scope->getArgument(captureIdx);
  }

  DenseMap<Value, ScratchState> scratchMap;
  DenseSet<Value> native, interleaved;
  bool sharedClusterState;
};

Value createScratchAndStore(PatternRewriter &rewriter, Location loc, Value val,
                            RankedTensorType tensorTy) {
  auto storageTy = getScratchStorageType(tensorTy);
  int64_t elSize = tensorTy.getElementType().getIntOrFloatBitWidth() / 8;
  int64_t alignment = std::max<int64_t>(elSize, 16);
  int64_t sizeInBytes = product(tensorTy.getShape()) * elSize;
  auto ptrTy = triton::getPointerType(storageTy.getElementType());
  auto allocOp = createThirdPartyScratchAlloc(rewriter, loc, ptrTy, sizeInBytes,
                                              alignment);
  if (!storeFpSanScratchMemory(rewriter, loc, allocOp.getResult(), val,
                               tensorTy))
    return Value();
  return allocOp.getResult();
}

Region *getScratchScopeRegion(Operation *anchor) {
  Region *region = anchor->getParentRegion();
  while (region) {
    if (auto wsOp = dyn_cast<ttg::WarpSpecializeOp>(region->getParentOp())) {
      if (region == &wsOp.getDefaultRegion()) {
        region = wsOp->getParentRegion();
        continue;
      }
      return region;
    }
    if (isa<ttg::WarpSpecializePartitionsOp>(region->getParentOp()))
      return region;
    if (isa<tt::FuncOp>(region->getParentOp()))
      return region;
    region = region->getParentRegion();
  }
  llvm::report_fatal_error("getScratchScopeRegion called on an op that is not "
                           "contained in a function");
}

// ------------------------------------------------------------
// Utility functions
// ------------------------------------------------------------

LogicalResult emitFpSanUnsupported(Operation *op) {
  op->emitOpError() << "unsupported by fpsan";
  return failure();
}

LogicalResult emitFpSanCodegenError(Operation *op) {
  op->emitOpError() << "fpsan codegen error";
  return failure();
}

LogicalResult emitFpSanInvariantError(Operation *op) {
  assert(false && "unexpected invalid IR in FpSanitizer");
  op->emitOpError() << "fpsan invariant violation";
  return failure();
}

Type getIntTypeLike(Type ty) {
  auto elem = dyn_cast<FloatType>(getElementTypeOrSelf(ty));
  if (!elem)
    return Type();

  auto *ctx = ty.getContext();
  auto intElem = IntegerType::get(ctx, elem.getWidth());
  if (auto ranked = dyn_cast<RankedTensorType>(ty)) {
    return RankedTensorType::get(ranked.getShape(), intElem,
                                 ranked.getEncoding());
  }
  if (isa<FloatType>(ty))
    return intElem;
  llvm::report_fatal_error("expected FloatType or RankedTensorType");
}

unsigned getIntBitwidth(Type ty) {
  auto elem = cast<IntegerType>(getElementTypeOrSelf(ty));
  return elem.getWidth();
}

Type getTypeWithElement(Type ty, Type elemTy) {
  return cast<RankedTensorType>(ty).clone(elemTy);
}

Value getIntConstantLike(PatternRewriter &rewriter, Location loc, Type targetTy,
                         int64_t value) {
  if (auto shaped = dyn_cast<ShapedType>(targetTy)) {
    auto elem = cast<IntegerType>(shaped.getElementType());
    auto intAttr = IntegerAttr::get(
        elem, APInt(elem.getWidth(), static_cast<uint64_t>(value),
                    /*isSigned=*/true, /*implicitTrunc=*/true));
    auto attr = DenseElementsAttr::get(shaped, intAttr);
    return arith::ConstantOp::create(rewriter, loc, attr);
  }
  auto intTy = cast<IntegerType>(targetTy);
  auto attr = IntegerAttr::get(
      intTy, APInt(intTy.getWidth(), static_cast<uint64_t>(value),
                   /*isSigned=*/true, /*implicitTrunc=*/true));
  return arith::ConstantOp::create(rewriter, loc, attr);
}

Value getUIntConstantLike(PatternRewriter &rewriter, Location loc,
                          Type targetTy, uint64_t value) {
  if (auto shaped = dyn_cast<ShapedType>(targetTy)) {
    auto elem = cast<IntegerType>(shaped.getElementType());
    auto intAttr = IntegerAttr::get(elem, APInt(elem.getWidth(), value,
                                                /*isSigned=*/false,
                                                /*implicitTrunc=*/true));
    auto attr = DenseElementsAttr::get(shaped, intAttr);
    return arith::ConstantOp::create(rewriter, loc, attr);
  }
  auto intTy = cast<IntegerType>(targetTy);
  auto attr = IntegerAttr::get(intTy, APInt(intTy.getWidth(), value,
                                            /*isSigned=*/false,
                                            /*implicitTrunc=*/true));
  return arith::ConstantOp::create(rewriter, loc, attr);
}

Value getU32ConstantLike(PatternRewriter &rewriter, Location loc, Type targetTy,
                         uint32_t value) {
  return getUIntConstantLike(rewriter, loc, targetTy, value);
}

Value castSignedIntValueToType(PatternRewriter &rewriter, Location loc, Value v,
                               Type targetTy) {
  if (v.getType() == targetTy)
    return v;

  unsigned srcWidth = getIntBitwidth(v.getType());
  unsigned dstWidth = getIntBitwidth(targetTy);
  if (dstWidth > srcWidth) {
    return arith::ExtSIOp::create(rewriter, loc, targetTy, v);
  }
  if (srcWidth > dstWidth) {
    return arith::TruncIOp::create(rewriter, loc, targetTy, v);
  }
  return v;
}

// The generic expansion creates a separate tensor and then an LLVM
// aggregate for every scalar arithmetic step. On NVIDIA, keep long i32
// chains in one pure elementwise operation. PTXAS can schedule the integer
// instructions across elements without expanding those aggregates.
static bool usePtxMath(PatternRewriter &rw, Value input) {
  auto type = dyn_cast<RankedTensorType>(input.getType());
  if (!type || !type.getElementType().isInteger(32))
    return false;
  auto module =
      rw.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
  auto target = module->getAttrOfType<StringAttr>(ttg::AttrTargetName);
  return target && target.getValue().starts_with("cuda:");
}

// Keep generated PTX on a single line so LLVM preserves the source location.
static Value emitPtxMath(PatternRewriter &rw, Location loc, Value input,
                         StringRef code) {
  return tt::ElementwiseInlineAsmOp::create(rw, loc, TypeRange{input.getType()},
                                            code, "=r,r", true, 1,
                                            ValueRange{input})
      .getResult()
      .front();
}

// If t is odd, (3*t) xor 2 is its inverse modulo 32. Each update
// x <- x + x*y squares the error y = 1-t*x, so three updates give
// at least 40 correct bits. Computing y*y independently shortens the
// dependency chain. For zero, k=31 and the even x shifts out entirely.
static Value emitPtxInverse(PatternRewriter &rw, Location loc, Value input) {
  return emitPtxMath(rw, loc, input,
                     "{ "
                     ".reg .b32 k, t, x, y; "
                     "or.b32 k, $1, 0x80000000; "
                     "brev.b32 k, k; "
                     "clz.b32 k, k; "
                     "shr.u32 t, $1, k; "
                     "mul.lo.u32 x, t, 3; "
                     "xor.b32 x, x, 2; "
                     "neg.s32 t, t; "
                     "mad.lo.u32 y, t, x, 1; "
                     "mad.lo.u32 x, x, y, x; "
                     "mul.lo.u32 y, y, y; "
                     "mad.lo.u32 x, x, y, x; "
                     "mul.lo.u32 y, y, y; "
                     "mad.lo.u32 x, x, y, x; "
                     "shl.b32 $0, x, k; "
                     "}");
}

// Evaluate the same polynomial as the generic path. Use the low two
// bits to select 3^r from the bytes [1, 3, 9, 27].
static Value emitPtxExp2(PatternRewriter &rw, Location loc, Value input,
                         ArrayRef<uint64_t> coefficients) {
  std::string code;
  llvm::raw_string_ostream os(code);
  os << "{ .reg .b32 u, r, x; and.b32 u, $1, 0x3ffffffc; "
     << "mov.b32 x, " << static_cast<uint32_t>(coefficients.back()) << "; ";
  for (uint64_t c : llvm::reverse(coefficients.drop_back()))
    os << "mad.lo.u32 x, x, u, " << static_cast<uint32_t>(c) << "; ";
  os << "and.b32 r, $1, 3; "
        "prmt.b32 r, 0x1b090301, 0, r; "
        "and.b32 r, r, 255; "
        "mul.lo.u32 $0, x, r; "
        "}";
  return emitPtxMath(rw, loc, input, code);
}

static constexpr uint64_t narrowMultiplier = 3511;

// prmt sign extends the low half. The residual has 16 trailing zeros,
// so only the low half of the repeated multiplier affects the product.
static Value emitPtxNarrow(PatternRewriter &rw, Location loc, Value input) {
  return emitPtxMath(rw, loc, input,
                     "{ "
                     ".reg .b32 x, y; "
                     "prmt.b32 x, $1, 0, 0x9910; "
                     "xor.b32 x, x, $1; "
                     "mul.lo.u32 x, x, " +
                         std::to_string(narrowMultiplier) +
                         "; "
                         "shr.u32 y, x, 24; "
                         "shr.u32 x, x, 16; "
                         "lop3.b32 $0, $1, x, y, 0x96; "
                         "}");
}

// Widening a floating-point payload is signed extension. When narrowing, the
// xor with the sign extension of the retained low bits vanishes for widened
// payloads. A repeated odd multiplier folds every discarded residual bit into
// the high word; a final xor shift diffuses it into the retained low bits.
Value castFloatPayloadToType(PatternRewriter &rewriter, Location loc, Value v,
                             Type targetTy) {
  if (v.getType() == targetTy)
    return v;

  unsigned srcWidth = getIntBitwidth(v.getType());
  unsigned dstWidth = getIntBitwidth(targetTy);
  if (dstWidth > srcWidth)
    return arith::ExtSIOp::create(rewriter, loc, targetTy, v);

  assert(srcWidth > dstWidth && "expected a narrowing payload cast");
  auto moduleOp =
      rewriter.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
  auto homomorphicCasts =
      moduleOp->getAttrOfType<BoolAttr>(kHomomorphicCastsAttr);
  if (homomorphicCasts && homomorphicCasts.getValue())
    return arith::TruncIOp::create(rewriter, loc, targetTy, v);

  assert(srcWidth <= 64 && "expected at most a 64-bit floating-point payload");
  if (dstWidth == 16 && usePtxMath(rewriter, v))
    return arith::TruncIOp::create(rewriter, loc, targetTy,
                                   emitPtxNarrow(rewriter, loc, v));

  uint64_t dstMask = (uint64_t{1} << dstWidth) - 1;
  uint64_t repeatedMultiplier =
      (narrowMultiplier & dstMask) * (~uint64_t{0} / dstMask);

  Value low = arith::TruncIOp::create(rewriter, loc, targetTy, v);
  Value canonical = arith::ExtSIOp::create(rewriter, loc, v.getType(), low);
  Value residual = arith::XOrIOp::create(rewriter, loc, v, canonical);
  Value multiplier =
      getUIntConstantLike(rewriter, loc, v.getType(), repeatedMultiplier);
  Value product = arith::MulIOp::create(rewriter, loc, residual, multiplier);
  Value highShift = getUIntConstantLike(
      rewriter, loc, v.getType(), static_cast<uint64_t>(srcWidth - dstWidth));
  Value highWide = arith::ShRUIOp::create(rewriter, loc, product, highShift);
  Value high = arith::TruncIOp::create(rewriter, loc, targetTy, highWide);
  Value diffusionShift = getUIntConstantLike(
      rewriter, loc, targetTy, static_cast<uint64_t>(dstWidth / 2));
  Value diffusion = arith::ShRUIOp::create(rewriter, loc, high, diffusionShift);
  Value mixed = arith::XOrIOp::create(rewriter, loc, high, diffusion);
  return arith::XOrIOp::create(rewriter, loc, low, mixed);
}

Value castScalarIntToIntLike(PatternRewriter &rewriter, Location loc,
                             Value scalar, Type targetTy) {
  auto elemTy = cast<IntegerType>(getElementTypeOrSelf(targetTy));
  if (scalar.getType() != elemTy)
    scalar = castSignedIntValueToType(rewriter, loc, scalar, elemTy);
  if (isa<ShapedType>(targetTy))
    return tt::SplatOp::create(rewriter, loc, targetTy, scalar);
  return scalar;
}

uint64_t invOddU64(uint64_t a) {
  assert((a & 1) == 1);
  uint64_t x = 2 - a;
  for (unsigned correctBits = 2; correctBits < 64; correctBits *= 2)
    x *= 2 - a * x;
  return x;
}

Value embedFloatBitsToInt(PatternRewriter &rewriter, Location loc,
                          Value rawBits, FloatType floatElemTy) {
  Type floatTy = floatElemTy;
  if (auto ranked = dyn_cast<RankedTensorType>(rawBits.getType()))
    floatTy = ranked.clone(floatElemTy);
  Value rawFloat = tt::BitcastOp::create(rewriter, loc, floatTy, rawBits);
  return embedToInt(rewriter, loc, rawFloat);
}

uint64_t stableStringHash(StringRef str) {
  uint64_t h = 14695981039346656037ull;
  for (uint8_t c : str.bytes()) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

uint64_t murmur64Mixer(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccd;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53;
  h ^= h >> 33;
  return h;
}

constexpr uint32_t kUnaryTagMultiplier = 314159u;

Value fpsanUnaryTagged(PatternRewriter &rewriter, Location loc, Value input,
                       UnaryOpId opId) {
  auto inI = embedToInt(rewriter, loc, input);
  uint64_t opIdHash = murmur64Mixer(getUnaryOpId(opId));
  auto opIdVal = getIntConstantLike(rewriter, loc, inI.getType(),
                                    static_cast<int64_t>(opIdHash));
  if (opId == UnaryOpId::Barrier) {
    // Unlike the other unary tags, a barrier must not commute with payload
    // truncation. Each xor-right-shift mixes high bits into low bits; odd
    // multipliers and xor-right-shifts keep the full-width mapping bijective.
    Value mixed = arith::XOrIOp::create(rewriter, loc, inI, opIdVal);
    Value shift = getUIntConstantLike(rewriter, loc, inI.getType(),
                                      getIntBitwidth(inI.getType()) / 2);
    for (uint64_t multiplier : {0xff51afd7ed558ccdULL, 0xc4ceb9fe1a85ec53ULL}) {
      Value high = arith::ShRUIOp::create(rewriter, loc, mixed, shift);
      mixed = arith::XOrIOp::create(rewriter, loc, mixed, high);
      mixed = arith::MulIOp::create(
          rewriter, loc, mixed,
          getUIntConstantLike(rewriter, loc, inI.getType(), multiplier));
    }
    Value high = arith::ShRUIOp::create(rewriter, loc, mixed, shift);
    mixed = arith::XOrIOp::create(rewriter, loc, mixed, high);
    return unembedToFloat(rewriter, loc, mixed, input.getType());
  }
  auto multiplier =
      getU32ConstantLike(rewriter, loc, inI.getType(), kUnaryTagMultiplier);
  auto mixedIn = arith::MulIOp::create(rewriter, loc, inI, multiplier);
  auto tagged = arith::XOrIOp::create(rewriter, loc, mixedIn, opIdVal);
  auto outI = arith::MulIOp::create(rewriter, loc, tagged, multiplier);
  return unembedToFloat(rewriter, loc, outI, input.getType());
}

Value fpsanIntInv(PatternRewriter &rewriter, Location loc, Value u) {
  // For u = 2^k * t with t odd, return 2^k * inv(t). Setting the high bit
  // before counting trailing zeros keeps both shifts in range for u = 0.
  unsigned width = getIntBitwidth(u.getType());
  if (usePtxMath(rewriter, u))
    return emitPtxInverse(rewriter, loc, u);
  Value highBit = getUIntConstantLike(rewriter, loc, u.getType(),
                                      uint64_t{1} << (width - 1));
  Value nonzero = arith::OrIOp::create(rewriter, loc, u, highBit);
  Value k = math::CountTrailingZerosOp::create(rewriter, loc, nonzero);
  Value t = arith::ShRUIOp::create(rewriter, loc, u, k);

  // Every odd t is its own inverse modulo 8. Starting Newton iteration at t
  // also keeps x = 0 throughout when u = 0.
  Value two = getUIntConstantLike(rewriter, loc, u.getType(), 2);
  Value x = t;
  for (unsigned correctBits = 3; correctBits < width; correctBits *= 2) {
    Value tx = arith::MulIOp::create(rewriter, loc, t, x);
    Value factor = arith::SubIOp::create(rewriter, loc, two, tx);
    x = arith::MulIOp::create(rewriter, loc, x, factor);
  }
  return arith::ShLIOp::create(rewriter, loc, x, k);
}

Value fpsanFDiv(PatternRewriter &rewriter, Location loc, Value num, Value den) {
  auto numI = embedToInt(rewriter, loc, num);
  auto denI = embedToInt(rewriter, loc, den);
  auto inv = fpsanIntInv(rewriter, loc, denI);
  auto resI = arith::MulIOp::create(rewriter, loc, numI, inv);
  return unembedToFloat(rewriter, loc, resI, num.getType());
}

Value fpsanFma(PatternRewriter &rewriter, Location loc, Value a, Value b,
               Value c) {
  auto aI = embedToInt(rewriter, loc, a);
  auto bI = embedToInt(rewriter, loc, b);
  auto cI = embedToInt(rewriter, loc, c);
  auto mul = arith::MulIOp::create(rewriter, loc, aI, bI);
  auto sum = arith::AddIOp::create(rewriter, loc, mul, cI);
  return unembedToFloat(rewriter, loc, sum, a.getType());
}

Value fpsanSRem(PatternRewriter &rewriter, Location loc, Value num, Value den) {
  auto numI = embedToInt(rewriter, loc, num);
  auto denI = embedToInt(rewriter, loc, den);
  auto one = getIntConstantLike(rewriter, loc, denI.getType(), 1);
  auto denSafe = arith::OrIOp::create(rewriter, loc, denI, one);
  auto resI = arith::RemSIOp::create(rewriter, loc, numI, denSafe);
  return unembedToFloat(rewriter, loc, resI, num.getType());
}

// Interpolate base^(u/stride) at multiples u of stride, where base = 3^stride.
// The kth binomial term is delta^k / k! times u(u-stride)...(u-(k-1)*stride)
// for delta = (base-1)/stride. Generate its coefficients on the host.
SmallVector<uint64_t, 8> getExp2Coefficients(uint64_t base, unsigned stride,
                                             unsigned degree) {
  // delta is divisible by 4, enough to cancel the powers of two in each
  // divisor k <= 7 before taking the modular inverse of its odd part.
  uint64_t delta = (base - 1) / stride;
  assert(degree <= 7 && delta % 4 == 0);
  SmallVector<uint64_t, 8> coeffs{1};
  for (unsigned k = 1; k <= degree; ++k) {
    int twos = llvm::countr_zero(k);
    coeffs.push_back(coeffs.back() * (delta >> twos) * invOddU64(k >> twos));
  }
  // Expand the Newton basis into powers of u for Horner evaluation.
  for (unsigned k = degree; k > 0; --k) {
    uint64_t node = (k - 1) * stride;
    for (unsigned i = k; i <= degree; ++i)
      coeffs[i - 1] -= node * coeffs[i];
  }
  return coeffs;
}

// Use 3^x modulo 2^w at every width. Its period is 2^(w-2), maximal
// for an odd base, and truncating the payload commutes with exponentiation.
Value fpsanExp2FromInt(PatternRewriter &rewriter, Location loc, Value xI,
                       Type floatTy) {
  unsigned bitWidth = getIntBitwidth(xI.getType());
  assert(bitWidth >= 4 && bitWidth <= 64);
  auto constant = [&](uint64_t value) {
    return getUIntConstantLike(rewriter, loc, xI.getType(), value);
  };

  // Split off the low s bits r. For stride = 2^s, base = 3^stride is
  // 1 mod 2^(s+2) since each squaring after 3^2 = 9 adds one trailing
  // zero to base-1. The kth binomial term vanishes when k*(s+2) >= w.
  // Taking s = 2 for FP32 and s = 6 for FP64 limits the degree to seven.
  unsigned lowBits = bitWidth > 32 ? 6 : 2;
  unsigned stride = 1u << lowBits;
  SmallVector<uint64_t, 7> powers{3};
  for (unsigned i = 0; i < lowBits; ++i)
    powers.push_back(powers.back() * powers.back());

  // u = x-r modulo the period. Evaluate directly in u to avoid shifting it.
  uint64_t period = uint64_t{1} << (bitWidth - 2);
  unsigned degree = (bitWidth - 1) / (lowBits + 2);
  auto coeffs = getExp2Coefficients(powers.back(), stride, degree);
  if (lowBits == 2 && usePtxMath(rewriter, xI)) {
    Value result = emitPtxExp2(rewriter, loc, xI, coeffs);
    return unembedToFloat(rewriter, loc, result, floatTy);
  }

  Value u = arith::AndIOp::create(rewriter, loc, xI, constant(period - stride));
  Value result = constant(coeffs.pop_back_val());
  for (uint64_t c : llvm::reverse(coeffs)) {
    result = arith::MulIOp::create(rewriter, loc, result, u);
    result = arith::AddIOp::create(rewriter, loc, result, constant(c));
  }

  // Multiply by 3^r, one set bit at a time.
  for (unsigned i = 0; i < lowBits; ++i) {
    Value bit = arith::AndIOp::create(rewriter, loc, xI, constant(1u << i));
    Value set = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::ne,
                                      bit, constant(0));
    Value next =
        arith::MulIOp::create(rewriter, loc, result, constant(powers[i]));
    result = arith::SelectOp::create(rewriter, loc, set, next, result);
  }
  return unembedToFloat(rewriter, loc, result, floatTy);
}

Value fpsanExp2(PatternRewriter &rewriter, Location loc, Value input) {
  auto elemTy = dyn_cast<FloatType>(getElementTypeOrSelf(input.getType()));
  if (!elemTy)
    return Value();
  return fpsanExp2FromInt(rewriter, loc, embedToInt(rewriter, loc, input),
                          input.getType());
}

Value fpsanExp(PatternRewriter &rewriter, Location loc, Value input) {
  auto elemTy = dyn_cast<FloatType>(getElementTypeOrSelf(input.getType()));
  if (!elemTy)
    return Value();

  auto inputI = embedToInt(rewriter, loc, input);
  auto rcpLog2 =
      getU32ConstantLike(rewriter, loc, inputI.getType(), 0x26a29a75u);
  auto scaledI = arith::MulIOp::create(rewriter, loc, inputI, rcpLog2);
  return fpsanExp2FromInt(rewriter, loc, scaledI, input.getType());
}

// Let C(x) + i S(x) = z^x for z = (-3 + 4i)/5 and t = z + 1/z - 2 = -16/5.
// By Pascal's identity the sums below satisfy f(x+1) - 2f(x) + f(x-1) = t f(x)
// with the same values at 0 and 1 as the real and imaginary parts of z^x.
//   C(x) = sum_k t^k (binom(x+k, 2k) + binom(x+k-1, 2k)) / 2
//   S(x) = (4/5) sum_k t^k binom(x+k, 2k+1)
// The kth terms vanish modulo 2^w for 4k-1 >= w and 4k+2 >= w respectively.
// Factoring the binomials gives C(x) = P(x^2) and S(x) = x Q(x^2) in the
// Newton basis at consecutive squares starting at 0 for P and 1 for Q.
SmallVector<uint64_t, 17> getTrigCoefficients(int bitWidth, bool isSin) {
  assert(bitWidth > 0 && bitWidth <= 64);
  int degree = isSin ? (bitWidth - 3) / 4 : bitWidth / 4;
  int firstNode = isSin ? 1 : 0;

  // The Newton coefficients are t^k/(2k)! for P and (4/5)t^k/(2k+1)! for Q.
  // Each step multiplies by -16/(5n(n-1)). Track powers of two separately
  // so we only invert odd denominators.
  uint64_t odd = isSin ? invOddU64(5) : 1;
  int shift = isSin ? 2 : 0;
  SmallVector<uint64_t, 17> coeffs{odd << shift};
  for (int k = 1; k <= degree; ++k) {
    int n = 2 * k + firstNode;
    unsigned denominator = 5 * n * (n - 1);
    int twos = llvm::countr_zero(denominator);
    odd *= uint64_t{0} - invOddU64(denominator >> twos);
    shift += 4 - twos;
    coeffs.push_back(odd << shift);
  }

  // Expand the nested factors (x^2 - j^2) into powers of x^2 on the host.
  for (int k = degree - 1; k >= 0; --k) {
    int j = k + firstNode;
    for (int i = k; i < degree; ++i)
      coeffs[i] -= j * j * coeffs[i + 1];
  }
  return coeffs;
}

Value fpsanTrig(PatternRewriter &rewriter, Location loc, Value input,
                bool isSin) {
  if (!isFloatLike(input.getType()))
    return Value();
  Value x = embedToInt(rewriter, loc, input);
  Value x2 = arith::MulIOp::create(rewriter, loc, x, x);
  auto coeffs = getTrigCoefficients(getIntBitwidth(x.getType()), isSin);
  auto constant = [&](uint64_t c) {
    return getUIntConstantLike(rewriter, loc, x.getType(), c);
  };
  Value result = constant(coeffs.pop_back_val());
  for (uint64_t c : llvm::reverse(coeffs)) {
    result = arith::MulIOp::create(rewriter, loc, result, x2);
    result = arith::AddIOp::create(rewriter, loc, result, constant(c));
  }
  if (isSin)
    result = arith::MulIOp::create(rewriter, loc, result, x);
  return unembedToFloat(rewriter, loc, result, input.getType());
}

Value fpsanCos(PatternRewriter &rewriter, Location loc, Value input) {
  return fpsanTrig(rewriter, loc, input, /*isSin=*/false);
}

Value fpsanSin(PatternRewriter &rewriter, Location loc, Value input) {
  return fpsanTrig(rewriter, loc, input, /*isSin=*/true);
}

bool hasNumericOperands(ValueRange operands) {
  return llvm::all_of(
      operands, [](Value operand) { return isNumericLike(operand.getType()); });
}

Value castOperandToResultInt(PatternRewriter &rewriter, Location loc,
                             Value operand, Type resultIntTy) {
  if (isFloatLike(operand.getType())) {
    return castSignedIntValueToType(
        rewriter, loc, embedToInt(rewriter, loc, operand), resultIntTy);
  }
  if (isIntLike(operand.getType())) {
    return castSignedIntValueToType(rewriter, loc, operand, resultIntTy);
  }
  return Value();
}

Value rotateLeftIntByAmount(PatternRewriter &rewriter, Location loc,
                            Value value, unsigned amount) {
  unsigned bitWidth = getIntBitwidth(value.getType());
  if (bitWidth == 0)
    return value;
  amount %= bitWidth;
  if (amount == 0)
    return value;

  auto leftShift = getIntConstantLike(rewriter, loc, value.getType(),
                                      static_cast<int64_t>(amount));
  auto rightShift = getIntConstantLike(rewriter, loc, value.getType(),
                                       static_cast<int64_t>(bitWidth - amount));
  auto left = arith::ShLIOp::create(rewriter, loc, value, leftShift);
  auto right = arith::ShRUIOp::create(rewriter, loc, value, rightShift);
  return arith::OrIOp::create(rewriter, loc, left, right);
}

Value fpsanVariadicTagged(PatternRewriter &rewriter, Location loc,
                          ValueRange operands, Type resultTy, uint64_t hash) {
  Type resultIntTy = getIntTypeLike(resultTy);

  Value sumI = getIntConstantLike(rewriter, loc, resultIntTy, 0);
  for (auto [argIdx, operand] : llvm::enumerate(operands)) {
    Value operandI =
        castOperandToResultInt(rewriter, loc, operand, resultIntTy);
    if (!operandI)
      return Value();
    Value rotated = rotateLeftIntByAmount(rewriter, loc, operandI,
                                          static_cast<unsigned>(argIdx));
    sumI = arith::AddIOp::create(rewriter, loc, sumI, rotated);
  }

  auto hashVal = getIntConstantLike(rewriter, loc, resultIntTy,
                                    static_cast<int64_t>(hash));
  auto outI = arith::XOrIOp::create(rewriter, loc, sumI, hashVal);
  return unembedToFloat(rewriter, loc, outI, resultTy);
}

static Value createPointerTensorStrided2D(PatternRewriter &rewriter,
                                          Location loc, Value base,
                                          RankedTensorType resultTy,
                                          int64_t stride0, int64_t stride1,
                                          int64_t group = 1) {
  auto shape = resultTy.getShape();
  auto encoding = cast<ttg::DistributedEncodingTrait>(resultTy.getEncoding());
  auto ptrTy = base.getType();
  auto ptrTensorTy = RankedTensorType::get(shape, ptrTy, encoding);
  Value ptrTensor = tt::SplatOp::create(rewriter, loc, ptrTensorTy, base);
  auto i32Ty = rewriter.getI32Type();
  auto offsetsTy = RankedTensorType::get(shape, i32Ty, encoding);

  auto dim0Ty = getSlicedTensorType(offsetsTy, {0}, i32Ty);
  auto range0 = tt::MakeRangeOp::create(rewriter, loc, dim0Ty, 0, shape[0]);
  auto stride0Const =
      createConstIntTensor(rewriter, loc, stride0 * group, dim0Ty);
  auto off0 =
      arith::MulIOp::create(rewriter, loc, dim0Ty, range0, stride0Const);
  auto off0Exp = reshapeAndBroadcast(rewriter, loc, off0, {0}, offsetsTy);
  ptrTensor =
      tt::AddPtrOp::create(rewriter, loc, ptrTensorTy, ptrTensor, off0Exp);

  auto dim1Ty = getSlicedTensorType(offsetsTy, {1}, i32Ty);
  auto range1 = tt::MakeRangeOp::create(rewriter, loc, dim1Ty, 0, shape[1]);
  Value off1;
  if (group == 1) {
    auto stride = createConstIntTensor(rewriter, loc, stride1, dim1Ty);
    off1 = arith::MulIOp::create(rewriter, loc, range1, stride);
  } else {
    // Store [column / group, row, column % group]. Express the column
    // offset as a contiguous range plus a gap between groups so axis
    // analysis can infer vector accesses, including through captures.
    assert(stride0 == 1);
    Value width = createConstIntTensor(rewriter, loc, group, dim1Ty);
    Value gap =
        createConstIntTensor(rewriter, loc, group * (stride1 - 1), dim1Ty);
    Value index = arith::DivUIOp::create(rewriter, loc, range1, width);
    Value skip = arith::MulIOp::create(rewriter, loc, index, gap);
    off1 = arith::AddIOp::create(rewriter, loc, range1, skip);
  }
  auto off1Exp = reshapeAndBroadcast(rewriter, loc, off1, {1}, offsetsTy);
  ptrTensor =
      tt::AddPtrOp::create(rewriter, loc, ptrTensorTy, ptrTensor, off1Exp);

  return ptrTensor;
}

static Value loadScratchStrided2D(PatternRewriter &rewriter, Location loc,
                                  Value base, RankedTensorType tensorTy,
                                  int64_t stride0, int64_t stride1,
                                  int64_t group = 1) {
  auto storageTy = getScratchStorageType(tensorTy);
  auto ptrTensor = createPointerTensorStrided2D(rewriter, loc, base, storageTy,
                                                stride0, stride1, group);
  Value stored = tt::LoadOp::create(rewriter, loc, ptrTensor);
  if (isFloatLike(tensorTy))
    return unembedToFloat(rewriter, loc, stored, tensorTy);
  return stored;
}

static Value loadScratchStrided2D(PatternRewriter &rewriter, Location loc,
                                  Value base, RankedTensorType tensorTy,
                                  int64_t stride1) {
  return loadScratchStrided2D(rewriter, loc, base, tensorTy, /*stride0=*/1,
                              stride1);
}

static Operation *storeScratchStrided2D(PatternRewriter &rewriter, Location loc,
                                        Value base, Value tensor,
                                        RankedTensorType tensorTy,
                                        int64_t stride0, int64_t stride1,
                                        bool ignoreCTA = false,
                                        int64_t group = 1) {
  auto storageTy = getScratchStorageType(tensorTy);
  auto ptrTensor = createPointerTensorStrided2D(rewriter, loc, base, storageTy,
                                                stride0, stride1, group);
  Value stored = tensor;
  if (isFloatLike(tensorTy))
    stored = embedToInt(rewriter, loc, tensor);
  return tt::StoreOp::create(rewriter, loc, ptrTensor, stored, Value(),
                             ignoreCTA);
}

std::optional<MmaOperandSource>
createMmaOperandSource(PatternRewriter &rewriter, TmemScratchManager &scratch,
                       Value memdesc, bool isTmem, RankedTensorType tileTy,
                       Region *scope, int64_t rowStride, int64_t stride) {
  if (!isTmem)
    return MmaOperandSource{Value(), memdesc, tileTy, rowStride, stride};

  auto info = scratch.getOrCreate(memdesc, rewriter, scope);
  if (!info || info->scaleSourceType)
    return std::nullopt;
  return MmaOperandSource{info->ptr, Value(), tileTy, rowStride,
                          info->tensorType.getShape().front()};
}

std::optional<ScratchInfo> createWGMMAScratch(PatternRewriter &rewriter,
                                              Location loc, Value operand) {
  if (auto memTy = dyn_cast<ttg::MemDescType>(operand.getType())) {
    auto layout = getOptimizedBlockedEncoding(rewriter, memTy.getShape(),
                                              memTy.getElementType());
    auto tensorTy =
        RankedTensorType::get(memTy.getShape(), memTy.getElementType(), layout);
    Value fullVal =
        ttg::LocalLoadOp::create(rewriter, loc, tensorTy, operand, Value())
            .getResult();
    Value ptr = createScratchAndStore(rewriter, loc, fullVal, tensorTy);
    if (!ptr)
      return std::nullopt;
    return ScratchInfo{ptr, tensorTy};
  }

  auto tensorTy = dyn_cast<RankedTensorType>(operand.getType());
  if (!tensorTy)
    return std::nullopt;
  Value ptr = createScratchAndStore(rewriter, loc, operand, tensorTy);
  if (!ptr)
    return std::nullopt;
  return ScratchInfo{ptr, tensorTy};
}

Value createAsyncToken(PatternRewriter &rewriter, Location loc,
                       ValueRange deps) {
  return ttg::AsyncCommitGroupOp::create(rewriter, loc, deps).getResult();
}

struct CompactExp2Pattern : OpRewritePattern<tt::FpSanCompactExp2Op> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tt::FpSanCompactExp2Op op,
                                PatternRewriter &rw) const override {
    auto loc = op.getLoc();
    Value x = embedToInt(rw, loc, op.getInput());
    // (1 + 2^25)^x = 1 + (x << 25) modulo 2^32.
    Value high = arith::ShLIOp::create(
        rw, loc, x, getIntConstantLike(rw, loc, x.getType(), 25));
    Value power = arith::AddIOp::create(
        rw, loc, high, getIntConstantLike(rw, loc, x.getType(), 1));
    rw.replaceOp(op, unembedToFloat(rw, loc, power, op.getType()));
    return success();
  }
};

// 0 encodes a masked weight. 128..255 encode the 128 compact powers.
// Keep other inputs in a disjoint range so a perturbation that leaves the
// family is observable even when it preserves the top seven bits.
Value packProbability(PatternRewriter &rw, Location loc, Value payload) {
  auto ty = cast<RankedTensorType>(payload.getType());
  auto constant = [&](uint32_t n) {
    return getUIntConstantLike(rw, loc, ty, n);
  };
  Value low = arith::AndIOp::create(rw, loc, payload, constant((1u << 25) - 1));
  Value compact = arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::eq, low,
                                        constant(1));
  Value power = arith::ShRUIOp::create(rw, loc, payload, constant(25));
  Value encoded = arith::OrIOp::create(rw, loc, power, constant(128));
  Value hash = arith::RemUIOp::create(rw, loc, payload, constant(127));
  Value other = arith::AddIOp::create(rw, loc, hash, constant(1));
  Value zero = arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::eq, payload,
                                     constant(0));
  other = arith::SelectOp::create(rw, loc, zero, constant(0), other);
  Value code = arith::SelectOp::create(rw, loc, compact, encoded, other);
  return arith::TruncIOp::create(rw, loc, ty.clone(rw.getI8Type()), code);
}

Value expandProbability(PatternRewriter &rw, Location loc, Value byte,
                        Type format) {
  auto ty = cast<RankedTensorType>(byte.getType()).clone(rw.getI32Type());
  Value code = arith::ExtUIOp::create(rw, loc, ty, byte);
  Value live =
      arith::ShRUIOp::create(rw, loc, code, getIntConstantLike(rw, loc, ty, 7));
  Value exponent =
      arith::ShLIOp::create(rw, loc, code, getIntConstantLike(rw, loc, ty, 25));
  Value payload = arith::OrIOp::create(rw, loc, exponent, live);
  // An odd format marker commutes with rescaling and preserves all 128
  // powers of the compact exponential.
  int tag = isa<Float8E5M2Type>(format) ? 0x71b39a53 : 0x5b7a9d23;
  return arith::MulIOp::create(rw, loc, payload,
                               getIntConstantLike(rw, loc, ty, tag));
}

struct ProbabilityCastPattern
    : OpRewritePattern<ExperimentalFPSanProbabilityCastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ExperimentalFPSanProbabilityCastOp op,
                                PatternRewriter &rw) const override {
    auto loc = op.getLoc();
    Value payload = embedToInt(rw, loc, op.getSrc());
    Type format = op.getSrc().getType().getElementType();
    payload = format.isF32() ? packProbability(rw, loc, payload)
                             : expandProbability(rw, loc, payload, format);
    rw.replaceOp(op, unembedToFloat(rw, loc, payload, op.getType()));
    return success();
  }
};

LogicalResult setProbabilityFormats(Operation *op, Type a, Type b, Type d,
                                    MmaOperandSource &lhs,
                                    MmaOperandSource &rhs) {
  if (op->hasAttr("tti.fpsan_probability_a"))
    lhs.probabilityFormat = a;
  if (op->hasAttr("tti.fpsan_probability_b"))
    rhs.probabilityFormat = b;
  for (Type format : {lhs.probabilityFormat, rhs.probabilityFormat})
    if (format &&
        (!isa<Float8E4M3FNType, Float8E5M2Type>(format) || !d.isF32()))
      return op->emitOpError(
          "expected FP8 probability operand and FP32 accumulator");
  return success();
}

Value loadSharedTile(PatternRewriter &rewriter, Location loc, Value shared,
                     RankedTensorType resultTy, bool isLhs, Value tileOffset,
                     Value kOffset) {
  Value rowOffset = isLhs ? tileOffset : kOffset;
  Value colOffset = isLhs ? kOffset : tileOffset;
  auto shape = resultTy.getShape();
  if (cast<ttg::MemDescType>(shared.getType()).getShape() == shape)
    return ttg::LocalLoadOp::create(rewriter, loc, resultTy, shared);

  auto tileIndex = [&](Value offset, int64_t extent) -> Value {
    Value size = arith::ConstantOp::create(rewriter, loc,
                                           rewriter.getI32IntegerAttr(extent));
    return arith::DivUIOp::create(rewriter, loc, offset, size);
  };
  return ExperimentalLocalLoadTileOp::create(
      rewriter, loc, resultTy, shared,
      ValueRange{tileIndex(rowOffset, shape[0]),
                 tileIndex(colOffset, shape[1])});
}

Value loadMmaOperand(PatternRewriter &rewriter, Location loc,
                     const MmaOperandSource &source, RankedTensorType resultTy,
                     bool isLhs, Value tileOffset, Value kOffset) {
  Value rowOffset = isLhs ? tileOffset : kOffset;
  Value colOffset = isLhs ? kOffset : tileOffset;
  if (!source.isShared()) {
    Value rowStride = arith::ConstantOp::create(
        rewriter, loc, rewriter.getI32IntegerAttr(source.rowStride));
    Value stride = arith::ConstantOp::create(
        rewriter, loc, rewriter.getI32IntegerAttr(source.stride));
    Value row = arith::MulIOp::create(rewriter, loc, rowOffset, rowStride);
    Value col = arith::MulIOp::create(rewriter, loc, colOffset, stride);
    Value offset = arith::AddIOp::create(rewriter, loc, row, col);
    Value ptr = tt::AddPtrOp::create(rewriter, loc, source.scratchPtr.getType(),
                                     source.scratchPtr, offset);
    return loadScratchStrided2D(rewriter, loc, ptr, resultTy, source.rowStride,
                                source.stride);
  }

  return loadSharedTile(rewriter, loc, source.sharedMemdesc, resultTy, isLhs,
                        tileOffset, kOffset);
}

Value unpackPackedFp4Slice(PatternRewriter &rewriter, Location loc,
                           Value packedSlice, Value kI32) {
  Value packedI = embedToInt(rewriter, loc, packedSlice);
  auto intTy = packedI.getType();

  Value one =
      arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(1));
  Value four =
      arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(4));
  Value isOdd = arith::AndIOp::create(rewriter, loc, kI32, one);
  Value shiftI32 = arith::MulIOp::create(rewriter, loc, isOdd, four);
  Value shiftI8 =
      arith::TruncIOp::create(rewriter, loc, rewriter.getI8Type(), shiftI32);
  Value shiftTensor = tt::SplatOp::create(rewriter, loc, intTy, shiftI8);

  Value shifted = arith::ShRUIOp::create(rewriter, loc, packedI, shiftTensor);
  Value mask = getIntConstantLike(rewriter, loc, intTy, 0x0F);
  return arith::AndIOp::create(rewriter, loc, shifted, mask);
}

FloatType getDotScaledComputeFloatType(PatternRewriter &rewriter,
                                       tt::ScaleDotElemType aElemType,
                                       tt::ScaleDotElemType bElemType) {
  if (aElemType == tt::ScaleDotElemType::FP16 ||
      bElemType == tt::ScaleDotElemType::FP16)
    return Float16Type::get(rewriter.getContext());
  return BFloat16Type::get(rewriter.getContext());
}

FloatType getDotScaledStorageFloatType(PatternRewriter &rewriter,
                                       tt::ScaleDotElemType elemType) {
  MLIRContext *ctx = rewriter.getContext();
  switch (elemType) {
  case tt::ScaleDotElemType::E4M3:
    return Float8E4M3FNType::get(ctx);
  case tt::ScaleDotElemType::E5M2:
    return Float8E5M2Type::get(ctx);
  case tt::ScaleDotElemType::BF16:
    return BFloat16Type::get(ctx);
  case tt::ScaleDotElemType::FP16:
    return Float16Type::get(ctx);
  default:
    return {};
  }
}

Value castDotScaledOperandToComputePayload(PatternRewriter &rewriter,
                                           Location loc, Value slice,
                                           tt::ScaleDotElemType elemType,
                                           FloatType computeElem) {
  Type computeIntTy = getTypeWithElement(
      slice.getType(), IntegerType::get(rewriter.getContext(),
                                        computeElem.getIntOrFloatBitWidth()));

  if (auto storageFloat = getDotScaledStorageFloatType(rewriter, elemType)) {
    Value payload;
    if (isFloatLike(slice.getType())) {
      payload = embedToInt(rewriter, loc, slice);
    } else {
      Value raw = castSignedIntValueToType(
          rewriter, loc, slice,
          getTypeWithElement(slice.getType(),
                             IntegerType::get(rewriter.getContext(),
                                              storageFloat.getWidth())));
      payload = embedFloatBitsToInt(rewriter, loc, raw, storageFloat);
    }
    return castFloatPayloadToType(rewriter, loc, payload, computeIntTy);
  }

  // Match ttg.fp4_to_fp sanitization: unpacked e2m1 nibbles are payloads in
  // the destination floating type.  The 6-bit formats are not packed here, but
  // use the same payload-preserving integer cast until we add a float6 mixer.
  Value rawPayload = embedToInt(rewriter, loc, slice);
  return castSignedIntValueToType(rewriter, loc, rawPayload, computeIntTy);
}

Value scaleI8ToF32Payload(PatternRewriter &rewriter, Location loc,
                          Value scaleI) {
  auto i32Elem = rewriter.getI32Type();
  auto i32Ty = getTypeWithElement(scaleI.getType(), i32Elem);
  Value scaleI32 = arith::ExtUIOp::create(rewriter, loc, i32Ty, scaleI);
  auto shift = getUIntConstantLike(rewriter, loc, i32Ty, 23);
  Value rawF32 = arith::ShLIOp::create(rewriter, loc, scaleI32, shift);
  return embedFloatBitsToInt(rewriter, loc, rawF32, rewriter.getF32Type());
}

Value scaleI8ToComputePayload(PatternRewriter &rewriter, Location loc,
                              Value scaleI, FloatType computeElem) {
  unsigned computeWidth = computeElem.getIntOrFloatBitWidth();
  Type computeIntTy = getTypeWithElement(
      scaleI.getType(), IntegerType::get(rewriter.getContext(), computeWidth));

  if (computeElem == rewriter.getF16Type()) {
    // The real decomposition builds an f32 E8M0 scale and truncates it to f16.
    // Under FPSan, truncf means mix-f32, fold/truncate, unmix-f16.
    Value payloadF32 = scaleI8ToF32Payload(rewriter, loc, scaleI);
    return castFloatPayloadToType(rewriter, loc, payloadF32, computeIntTy);
  }

  Value scaleComputeI =
      arith::ExtUIOp::create(rewriter, loc, computeIntTy, scaleI);
  unsigned shiftValue = computeElem.getFPMantissaWidth() - 1;
  auto shift = getUIntConstantLike(rewriter, loc, computeIntTy, shiftValue);
  Value rawCompute = arith::ShLIOp::create(rewriter, loc, scaleComputeI, shift);
  if (computeElem == rewriter.getBF16Type()) {
    auto minScale = getUIntConstantLike(rewriter, loc, computeIntTy, 0x0040);
    rawCompute = arith::MaxUIOp::create(rewriter, loc, rawCompute, minScale);
  }
  return embedFloatBitsToInt(rewriter, loc, rawCompute, computeElem);
}

Value castDotScaledScaleToComputePayload(PatternRewriter &rewriter,
                                         Location loc, Value scaleSlice,
                                         FloatType computeElem) {
  if (isa<Float8E8M0FNUType>(getElementTypeOrSelf(scaleSlice.getType())))
    scaleSlice = arith::BitcastOp::create(
        rewriter, loc, getIntTypeLike(scaleSlice.getType()), scaleSlice);
  Type computeIntTy =
      getTypeWithElement(scaleSlice.getType(),
                         IntegerType::get(rewriter.getContext(),
                                          computeElem.getIntOrFloatBitWidth()));
  if (isFloatLike(scaleSlice.getType())) {
    Value payload = embedToInt(rewriter, loc, scaleSlice);
    return castFloatPayloadToType(rewriter, loc, payload, computeIntTy);
  }
  return scaleI8ToComputePayload(
      rewriter, loc, embedToInt(rewriter, loc, scaleSlice), computeElem);
}

struct DotScaleConfig {
  Value aScalePtr;
  Value bScalePtr;
  RankedTensorType aScaleTileTy;
  RankedTensorType bScaleTileTy;
  int64_t aScaleStride = 0;
  int64_t bScaleStride = 0;
  int64_t aKPackFactor = 1;
  int64_t bKPackFactor = 1;
  int64_t aScaleFactor = 0;
  int64_t bScaleFactor = 0;
  tt::ScaleDotElemType aElemType;
  tt::ScaleDotElemType bElemType;
  FloatType computeElem;
};

Value loadScaleSlice(PatternRewriter &rewriter, Location loc, bool isLhs,
                     const DotScaleConfig &scale, Value tileIdx, Value kI32) {
  Value ptr = isLhs ? scale.aScalePtr : scale.bScalePtr;
  int64_t sFactor = isLhs ? scale.aScaleFactor : scale.bScaleFactor;
  int64_t sStride = isLhs ? scale.aScaleStride : scale.bScaleStride;
  int64_t loadStride = isLhs ? scale.aScaleStride : 1;
  auto tileTy = isLhs ? scale.aScaleTileTy : scale.bScaleTileTy;
  Value tilePtr =
      tt::AddPtrOp::create(rewriter, loc, ptr.getType(), ptr, tileIdx);
  Value sFactorConst = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(sFactor));
  Value kGrp = arith::DivUIOp::create(rewriter, loc, kI32, sFactorConst);
  Value sStrideConst = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(sStride));
  Value offset = arith::MulIOp::create(rewriter, loc, kGrp, sStrideConst);
  Value slicePtr =
      tt::AddPtrOp::create(rewriter, loc, ptr.getType(), tilePtr, offset);
  return loadScratchStrided2D(rewriter, loc, slicePtr, tileTy, loadStride);
}

Value getMmaOperandPayload(PatternRewriter &rw, Location loc, Value raw,
                           const MmaOperandSource &source, bool isLhs,
                           const DotScaleConfig &scale) {
  if (source.preEmbedded && isFloatLike(raw.getType()))
    raw = tt::BitcastOp::create(rw, loc, getIntTypeLike(raw.getType()), raw);
  if (source.probabilityFormat)
    return expandProbability(rw, loc, embedToInt(rw, loc, raw),
                             source.probabilityFormat);
  if (scale.computeElem && source.preEmbedded) {
    auto elem = IntegerType::get(rw.getContext(),
                                 scale.computeElem.getIntOrFloatBitWidth());
    return castFloatPayloadToType(rw, loc, raw,
                                  getTypeWithElement(raw.getType(), elem));
  }
  if (scale.computeElem)
    return castDotScaledOperandToComputePayload(
        rw, loc, raw, isLhs ? scale.aElemType : scale.bElemType,
        scale.computeElem);
  return embedToInt(rw, loc, raw);
}

// Keep the usual interpretation of the block scale. Multiply a tagged
// weight in its expanded ring so the scale preserves its exponent bits.
Value getMmaScalePayload(PatternRewriter &rw, Location loc, Value raw,
                         const DotScaleConfig &scale, Type elem) {
  Value payload =
      castDotScaledScaleToComputePayload(rw, loc, raw, scale.computeElem);
  return castFloatPayloadToType(rw, loc, payload,
                                getTypeWithElement(payload.getType(), elem));
}

Value emulateDotStep(PatternRewriter &rewriter, Location loc, Value aI,
                     Value bI, Value aScaleSlice, Value bScaleSlice, int64_t m,
                     int64_t n, ttg::DistributedEncodingTrait accLayout,
                     IntegerType accElem, const DotScaleConfig &scale) {
  OpBuilder::InsertionGuard guard(rewriter);
  auto fullTy = RankedTensorType::get({m, n}, accElem, accLayout);
  if (aScaleSlice) {
    Value factor = getMmaScalePayload(rewriter, loc, aScaleSlice, scale,
                                      getElementTypeOrSelf(aI));
    aI = arith::MulIOp::create(rewriter, loc, aI, factor);
  }
  if (bScaleSlice) {
    Value factor = getMmaScalePayload(rewriter, loc, bScaleSlice, scale,
                                      getElementTypeOrSelf(bI));
    bI = arith::MulIOp::create(rewriter, loc, bI, factor);
  }
  aI = castFloatPayloadToType(rewriter, loc, aI,
                              getTypeWithElement(aI.getType(), accElem));
  bI = castFloatPayloadToType(rewriter, loc, bI,
                              getTypeWithElement(bI.getType(), accElem));
  Value aFull = tt::BroadcastOp::create(rewriter, loc, fullTy, aI);
  Value bFull = tt::BroadcastOp::create(rewriter, loc, fullTy, bI);
  return arith::MulIOp::create(rewriter, loc, aFull, bFull);
}

Value unpackPackedFp4Tensor(PatternRewriter &rewriter, Location loc,
                            Value packed, int64_t axis,
                            RankedTensorType logicalTy) {
  Value packedI = embedToInt(rewriter, loc, packed);
  auto packedTy = cast<RankedTensorType>(packedI.getType());
  auto packedI8Ty = packedTy.clone(rewriter.getI8Type());
  packedI = castSignedIntValueToType(rewriter, loc, packedI, packedI8Ty);

  Value mask = getIntConstantLike(rewriter, loc, packedI8Ty, 0x0F);
  Value four = getIntConstantLike(rewriter, loc, packedI8Ty, 4);
  Value lo = arith::AndIOp::create(rewriter, loc, packedI, mask);
  Value hi = arith::ShRUIOp::create(rewriter, loc, packedI, four);
  auto halfTy = packedTy.clone(logicalTy.getElementType());
  lo = castSignedIntValueToType(rewriter, loc, lo, halfTy);
  hi = castSignedIntValueToType(rewriter, loc, hi, halfTy);
  Value joined = tt::JoinOp::create(rewriter, loc, lo, hi);

  int64_t rank = packedTy.getRank();
  auto order = llvm::to_vector(llvm::seq<int32_t>(axis + 1));
  order.push_back(rank);
  llvm::append_range(order, llvm::seq<int32_t>(axis + 1, rank));
  Value transposed = tt::TransOp::create(rewriter, loc, joined, order);

  Value logical =
      tt::ReshapeOp::create(rewriter, loc, logicalTy.getShape(), transposed);
  return ttg::ConvertLayoutOp::create(rewriter, loc, logicalTy, logical);
}

Value loadOperandChunk(PatternRewriter &rewriter, Location loc, bool isLhs,
                       const MmaOperandSource &source, Value tileIdx,
                       Value kI32, ttg::NvidiaMmaEncodingAttr mmaLayout,
                       int64_t packFactor, int64_t chunkK) {
  SmallVector<int64_t> logicalShape{
      isLhs ? source.tileType.getShape()[0] : chunkK,
      isLhs ? chunkK : source.tileType.getShape()[1]};
  SmallVector<int64_t> rawShape = logicalShape;
  rawShape[isLhs ? 1 : 0] /= packFactor;
  auto dotLayout = ttg::DotOperandEncodingAttr::get(
      rewriter.getContext(), !isLhs, mmaLayout, rewriter.getI8Type());
  auto rawLayout = ttg::DotOperandEncodingAttr::get(
      rewriter.getContext(), dotLayout.getOpIdx(), dotLayout.getParent(),
      dotLayout.getKWidth() / packFactor);
  auto rawTy = RankedTensorType::get(rawShape, source.tileType.getElementType(),
                                     rawLayout);

  Value packedKIdx = kI32;
  if (packFactor != 1) {
    Value factor = arith::ConstantOp::create(
        rewriter, loc, rewriter.getI32IntegerAttr(packFactor));
    packedKIdx = arith::DivUIOp::create(rewriter, loc, kI32, factor);
  }
  Value chunk =
      loadMmaOperand(rewriter, loc, source, rawTy, isLhs, tileIdx, packedKIdx);

  if (packFactor == 2) {
    auto logicalTy =
        RankedTensorType::get(logicalShape, rewriter.getI8Type(), dotLayout);
    chunk = unpackPackedFp4Tensor(rewriter, loc, chunk,
                                  /*axis=*/isLhs ? 1 : 0, logicalTy);
  }
  return chunk;
}

Value loadScaledScaleK32(PatternRewriter &rewriter, Location loc, bool isLhs,
                         const DotScaleConfig &scale, Value tileIdx, Value kI32,
                         RankedTensorType targetTy) {
  Value ptr = isLhs ? scale.aScalePtr : scale.bScalePtr;
  if (!ptr)
    return Value();

  int64_t scaleFactor = isLhs ? scale.aScaleFactor : scale.bScaleFactor;
  int64_t scaleStride = isLhs ? scale.aScaleStride : scale.bScaleStride;
  auto scaleTileTy = isLhs ? scale.aScaleTileTy : scale.bScaleTileTy;
  int64_t groups = scaleFactor < kI8MmaK ? kI8MmaK / scaleFactor : 1;
  int64_t repeat = kI8MmaK / groups;
  SmallVector<int64_t> compactShape =
      isLhs ? SmallVector<int64_t>{targetTy.getShape()[0], groups}
            : SmallVector<int64_t>{groups, targetTy.getShape()[1]};
  SmallVector<int64_t> broadcastShape =
      isLhs ? SmallVector<int64_t>{targetTy.getShape()[0], groups, repeat}
            : SmallVector<int64_t>{groups, repeat, targetTy.getShape()[1]};
  int64_t expandAxis = isLhs ? 2 : 1;

  auto compactLoadLayout = getOptimizedBlockedEncoding(
      rewriter, compactShape, scaleTileTy.getElementType());
  auto compactLoadTy = RankedTensorType::get(
      compactShape, scaleTileTy.getElementType(), compactLoadLayout);

  // Dot operand layouts distribute only M or N across CTAs. K is
  // replicated, so a single scale group can broadcast locally even when
  // its rows or columns are distributed across a cluster.
  bool broadcastGroup = groups == 1;
  if (broadcastGroup)
    compactLoadTy = compactLoadTy.cloneWithEncoding(targetTy.getEncoding());

  Value tilePtr =
      tt::AddPtrOp::create(rewriter, loc, ptr.getType(), ptr, tileIdx);
  Value factor = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(scaleFactor));
  Value groupIdx = arith::DivUIOp::create(rewriter, loc, kI32, factor);
  Value stride = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(scaleStride));
  Value groupOffset = arith::MulIOp::create(rewriter, loc, groupIdx, stride);
  Value groupPtr =
      tt::AddPtrOp::create(rewriter, loc, ptr.getType(), tilePtr, groupOffset);
  Value compact = loadScratchStrided2D(rewriter, loc, groupPtr, compactLoadTy,
                                       /*stride0=*/isLhs ? 1 : scaleStride,
                                       /*stride1=*/isLhs ? scaleStride : 1);
  compact = getMmaScalePayload(rewriter, loc, compact, scale,
                               targetTy.getElementType());

  if (broadcastGroup)
    return tt::BroadcastOp::create(rewriter, loc, targetTy, compact);

  auto expandedShape = compactShape;
  expandedShape.insert(expandedShape.begin() + expandAxis, 1);
  Value expanded = tt::ReshapeOp::create(rewriter, loc, expandedShape, compact);
  auto broadcastTy =
      cast<RankedTensorType>(expanded.getType()).clone(broadcastShape);
  Value broadcast =
      tt::BroadcastOp::create(rewriter, loc, broadcastTy, expanded);
  Value reshaped =
      tt::ReshapeOp::create(rewriter, loc, targetTy.getShape(), broadcast);
  if (reshaped.getType() != targetTy)
    reshaped = ttg::ConvertLayoutOp::create(rewriter, loc, targetTy, reshaped);
  return reshaped;
}

Value loadOperandPayloadChunk(PatternRewriter &rewriter, Location loc,
                              bool isLhs, const MmaOperandSource &source,
                              const DotScaleConfig &scale, Value tileIdx,
                              Value kI32, ttg::NvidiaMmaEncodingAttr mmaLayout,
                              int64_t chunkK) {
  int64_t packFactor = isLhs ? scale.aKPackFactor : scale.bKPackFactor;
  Value chunk = loadOperandChunk(rewriter, loc, isLhs, source, tileIdx, kI32,
                                 mmaLayout, packFactor, chunkK);

  Value payload =
      getMmaOperandPayload(rewriter, loc, chunk, source, isLhs, scale);
  auto payloadTy = cast<RankedTensorType>(payload.getType());
  Value scalePayload =
      loadScaledScaleK32(rewriter, loc, isLhs, scale, tileIdx, kI32, payloadTy);
  if (scalePayload)
    payload = arith::MulIOp::create(rewriter, loc, payload, scalePayload);
  return payload;
}

Value extractLimb(PatternRewriter &rewriter, Location loc, Value payload,
                  ttg::DotOperandEncodingAttr layout, int64_t limb) {
  auto payloadTy = cast<RankedTensorType>(payload.getType());
  auto limbTy = payloadTy.clone(rewriter.getI8Type());
  auto dotLimbTy = limbTy.cloneWithEncoding(layout);
  Value shifted = payload;
  if (limb != 0) {
    Value shift = getIntConstantLike(rewriter, loc, payloadTy, 8 * limb);
    shifted = arith::ShRUIOp::create(rewriter, loc, shifted, shift);
  }
  Value truncated = arith::TruncIOp::create(rewriter, loc, limbTy, shifted);
  return ttg::ConvertLayoutOp::create(rewriter, loc, dotLimbTy, truncated);
}

Value emitI8DotDecomposition(PatternRewriter &rewriter, Location loc,
                             Value aPayload, Value bPayload,
                             IntegerType accElem, Value initialAccumulator) {
  // Leave sign-extended bytes narrow when the exact half products
  // can consume mixed widths. Two bytes can use a single integer MMA.
  bool halfProducts =
      accElem.getWidth() == 32 &&
      cast<RankedTensorType>(aPayload.getType()).getShape().back() <= 32 &&
      preferFpSanHalfProducts(rewriter.getInsertionBlock()
                                  ->getParentOp()
                                  ->getParentOfType<ModuleOp>());
  if (halfProducts && getElementTypeOrSelf(aPayload).isInteger(16) &&
      getElementTypeOrSelf(bPayload).isInteger(16)) {
    auto stripExtension = [](Value v) -> Value {
      if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
        if (getElementTypeOrSelf(ext.getIn()).isInteger(8))
          return ext.getIn();
      return v;
    };
    aPayload = stripExtension(aPayload);
    bPayload = stripExtension(bPayload);
  }
  auto aPayloadTy = cast<RankedTensorType>(aPayload.getType());
  auto bPayloadTy = cast<RankedTensorType>(bPayload.getType());
  auto workMmaTy = cast<RankedTensorType>(initialAccumulator.getType());
  assert(aPayloadTy.getRank() == 2 && bPayloadTy.getRank() == 2 &&
         workMmaTy.getRank() == 2);
  auto aShape = aPayloadTy.getShape();
  auto bShape = bPayloadTy.getShape();
  auto workShape = workMmaTy.getShape();
  assert(aShape[1] == bShape[0] &&
         (aShape[1] == 16 || (aShape[1] % kI8MmaK) == 0));
  assert(aShape[0] == workShape[0] && bShape[1] == workShape[1]);
  auto aElem = cast<IntegerType>(aPayloadTy.getElementType());
  auto bElem = cast<IntegerType>(bPayloadTy.getElementType());
  assert((aElem.getWidth() % 8) == 0 && (bElem.getWidth() % 8) == 0);
  int64_t aLimbs = aElem.getWidth() / 8;
  int64_t bLimbs = bElem.getWidth() / 8;
  int64_t accLimbs = accElem.getWidth() / 8;
  int64_t highestDiagonal = std::min(accLimbs - 1, aLimbs + bLimbs - 2);

  auto *ctx = rewriter.getContext();
  auto i8Ty = rewriter.getI8Type();
  auto i32Ty = rewriter.getI32Type();
  auto mmaLayout = cast<ttg::NvidiaMmaEncodingAttr>(workMmaTy.getEncoding());
  auto aDotLayout = ttg::DotOperandEncodingAttr::get(ctx, 0, mmaLayout, i8Ty);
  auto bDotLayout = ttg::DotOperandEncodingAttr::get(ctx, 1, mmaLayout, i8Ty);
  auto aMmaTy = aPayloadTy.cloneWithEncoding(aDotLayout);
  auto bMmaTy = bPayloadTy.cloneWithEncoding(bDotLayout);
  aPayload = ttg::ConvertLayoutOp::create(rewriter, loc, aMmaTy, aPayload);
  bPayload = ttg::ConvertLayoutOp::create(rewriter, loc, bMmaTy, bPayload);
  auto workElem = cast<IntegerType>(workMmaTy.getElementType());
  assert(workElem == (accElem.getWidth() == 64 ? accElem : i32Ty));

  // A one-byte dot with an i32 accumulator is already a native IMMA.
  // There are no higher diagonals to reconstruct, so fragment splitting
  // only creates redundant reshapes and layout conversions.
  if (aLimbs == 1 && bLimbs == 1 && accElem.getWidth() == 32)
    return DotI8Op::create(rewriter, loc, workMmaTy, aPayload, bPayload,
                           initialAccumulator, true, true);

  if (accElem.getWidth() == 32 &&
      ((aLimbs == 2 && bLimbs == 2) || (halfProducts && aLimbs + bLimbs == 3)))
    return DotI16Op::create(rewriter, loc, workMmaTy, aPayload, bPayload,
                            initialAccumulator);

  // Peel register repetitions outside each native IMMA fragment from the
  // largest stride down, then reassemble them in the inverse order.
  SmallVector<std::pair<unsigned, int64_t>> fragmentSplits;
  auto mmaLinearLayout = mmaLayout.toLinearLayout(workShape);
  auto kRegister = StringAttr::get(ctx, "register");
  const auto &registerBases = mmaLinearLayout.getBases().lookup(kRegister);
  for (const auto &basis : llvm::reverse(registerBases)) {
    if (basis[0] >= kI8MmaM && basis[1] == 0)
      fragmentSplits.emplace_back(0, basis[0]);
    else if (basis[0] == 0 && basis[1] >= kI8MmaN)
      fragmentSplits.emplace_back(1, basis[1]);
  }

  auto splitAtRegisterBasis = [&](Value tensor, unsigned axis,
                                  int64_t stride) -> std::pair<Value, Value> {
    auto tensorTy = cast<RankedTensorType>(tensor.getType());
    auto shape = llvm::to_vector(tensorTy.getShape());
    assert(shape.size() == 2 && axis < 2 && (shape[axis] % (2 * stride)) == 0);
    SmallVector<int64_t> expandedShape(shape);
    expandedShape[axis] /= 2 * stride;
    expandedShape.insert(expandedShape.begin() + axis + 1, 2);
    expandedShape.insert(expandedShape.begin() + axis + 2, stride);
    int32_t selectorAxis = axis + 1;
    auto order = llvm::to_vector(llvm::seq<int32_t>(expandedShape.size()));
    order.erase(order.begin() + selectorAxis);
    order.push_back(selectorAxis);
    Value expanded =
        tt::ReshapeOp::create(rewriter, loc, expandedShape, tensor);
    Value transposed = tt::TransOp::create(rewriter, loc, expanded, order);
    auto split = tt::SplitOp::create(rewriter, loc, transposed);

    shape[axis] /= 2;
    return {tt::ReshapeOp::create(rewriter, loc, shape, split.getOutLHS()),
            tt::ReshapeOp::create(rewriter, loc, shape, split.getOutRHS())};
  };

  auto joinAtRegisterBasis = [&](Value lhs, Value rhs, unsigned axis,
                                 int64_t stride) -> Value {
    auto halfTy = cast<RankedTensorType>(lhs.getType());
    auto fullShape = llvm::to_vector(halfTy.getShape());
    assert(fullShape.size() == 2 && axis < 2);
    fullShape[axis] *= 2;
    SmallVector<int64_t> expandedHalfShape(fullShape);
    expandedHalfShape[axis] /= 2 * stride;
    expandedHalfShape.insert(expandedHalfShape.begin() + axis + 1, stride);
    int32_t joinAxis = expandedHalfShape.size();
    auto order = llvm::to_vector(llvm::seq<int32_t>(joinAxis));
    order.insert(order.begin() + axis + 1, joinAxis);
    lhs = tt::ReshapeOp::create(rewriter, loc, expandedHalfShape, lhs);
    rhs = tt::ReshapeOp::create(rewriter, loc, expandedHalfShape, rhs);
    Value joined = tt::JoinOp::create(rewriter, loc, lhs, rhs);
    Value transposed = tt::TransOp::create(rewriter, loc, joined, order);
    return tt::ReshapeOp::create(rewriter, loc, fullShape, transposed);
  };

  auto emitFragments = [&](auto &&self, Value a, Value b, Value accumulator,
                           unsigned splitIdx) -> Value {
    if (splitIdx < fragmentSplits.size()) {
      auto [axis, stride] = fragmentSplits[splitIdx];
      auto aHalves =
          axis == 0 ? splitAtRegisterBasis(a, axis, stride) : std::pair{a, a};
      auto bHalves =
          axis == 1 ? splitAtRegisterBasis(b, axis, stride) : std::pair{b, b};
      auto accHalves = splitAtRegisterBasis(accumulator, axis, stride);
      Value lhs = self(self, aHalves.first, bHalves.first, accHalves.first,
                       splitIdx + 1);
      Value rhs = self(self, aHalves.second, bHalves.second, accHalves.second,
                       splitIdx + 1);
      return joinAtRegisterBasis(lhs, rhs, axis, stride);
    }

    auto tileWorkTy = cast<RankedTensorType>(accumulator.getType())
                          .cloneWithEncoding(mmaLayout);
    auto accMmaTy = tileWorkTy.clone(i32Ty);
    accumulator =
        ttg::ConvertLayoutOp::create(rewriter, loc, tileWorkTy, accumulator);

    for (int64_t diagonal = 0; diagonal <= highestDiagonal; ++diagonal) {
      bool accumulateDirectly = diagonal == 0 && workElem == i32Ty;
      Value diagonalSum = accumulateDirectly
                              ? accumulator
                              : getIntConstantLike(rewriter, loc, accMmaTy, 0);
      int64_t firstALimb = std::max<int64_t>(0, diagonal - bLimbs + 1);
      int64_t lastALimb = std::min(diagonal, aLimbs - 1);
      for (int64_t aLimb = firstALimb; aLimb <= lastALimb; ++aLimb) {
        int64_t bLimb = diagonal - aLimb;
        Value aLimbValue = extractLimb(rewriter, loc, a, aDotLayout, aLimb);
        Value bLimbValue = extractLimb(rewriter, loc, b, bDotLayout, bLimb);
        diagonalSum = DotI8Op::create(rewriter, loc, accMmaTy, aLimbValue,
                                      bLimbValue, diagonalSum,
                                      aLimb == aLimbs - 1, bLimb == bLimbs - 1);
      }
      if (accumulateDirectly) {
        accumulator = diagonalSum;
        continue;
      }

      Value contribution = diagonalSum;
      if (accElem.getWidth() == 64) {
        // K32 keeps each completed diagonal exact in i32 before extension.
        contribution =
            arith::ExtSIOp::create(rewriter, loc, tileWorkTy, contribution);
      }
      if (diagonal != 0) {
        Value shift =
            getIntConstantLike(rewriter, loc, tileWorkTy, 8 * diagonal);
        contribution =
            arith::ShLIOp::create(rewriter, loc, contribution, shift);
      }
      accumulator =
          arith::AddIOp::create(rewriter, loc, accumulator, contribution);
    }
    return accumulator;
  };

  Value product =
      emitFragments(emitFragments, aPayload, bPayload, initialAccumulator, 0);
  return ttg::ConvertLayoutOp::create(rewriter, loc, workMmaTy, product);
}

// Accumulate each byte diagonal independently across K. Wrapping i32
// addition commutes with left shifts, so the final reconstruction is exact.
Value emitByteLoop(PatternRewriter &rw, Location loc, const MmaOperandSource &a,
                   const MmaOperandSource &b, const DotScaleConfig &scale,
                   Value mIdx, Value nIdx, int64_t k,
                   ttg::NvidiaMmaEncodingAttr layout, IntegerType accElem,
                   Value acc) {
  auto accTy = cast<RankedTensorType>(acc.getType());
  int64_t threads =
      32 * ttg::lookupNumWarps(rw.getInsertionBlock()->getParent());
  int64_t registers = llvm::divideCeil(accTy.getNumElements(), threads);
  bool i16Dot =
      accElem.getWidth() == 32 &&
      ttg::lookupNumCTAs(rw.getInsertionBlock()->getParentOp()) == 1 &&
      !scale.computeElem && !a.probabilityFormat && !b.probabilityFormat &&
      a.tileType.getElementType().getIntOrFloatBitWidth() == 16 &&
      b.tileType.getElementType().getIntOrFloatBitWidth() == 16;
  // The exact half products need at most 32 terms in each biased sum.
  bool useIntegerProducts =
      i16Dot &&
      !preferFpSanHalfProducts(
          rw.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>());
  // Three i32 accumulators fit for small tiles. For larger register tiles
  // amortize reconstruction by processing two IMMA K groups together.
  bool accumulateDiagonals = useIntegerProducts && k >= 64 && registers <= 32;
  int64_t chunkK = useIntegerProducts && registers > 32 && k % 64 == 0
                       ? 64
                       : std::min(k, kI8MmaK);
  auto constant = [&](int v) {
    return arith::ConstantOp::create(rw, loc, rw.getI32IntegerAttr(v));
  };
  Value zero = constant(0), upper = constant(k), step = constant(chunkK);
  SmallVector<Value> init{acc};
  if (accumulateDiagonals) {
    auto zeros = getIntConstantLike(rw, loc, accTy, 0);
    init.append({zeros, zeros});
  }
  auto inner = scf::ForOp::create(rw, loc, zero, upper, step, init);
  rw.setInsertionPointToStart(inner.getBody());
  Value idx = inner.getInductionVar();
  Value lhs = loadOperandPayloadChunk(rw, loc, true, a, scale, mIdx, idx,
                                      layout, chunkK);
  Value rhs = loadOperandPayloadChunk(rw, loc, false, b, scale, nIdx, idx,
                                      layout, chunkK);
  if (accumulateDiagonals) {
    auto bytes = [&](Value x, unsigned opIdx) -> std::pair<Value, Value> {
      auto dot = ttg::DotOperandEncodingAttr::get(rw.getContext(), opIdx,
                                                  layout, rw.getI8Type());
      return {extractLimb(rw, loc, x, dot, 0), extractLimb(rw, loc, x, dot, 1)};
    };
    auto [al, ah] = bytes(lhs, 0);
    auto [bl, bh] = bytes(rhs, 1);
    auto args = inner.getRegionIterArgs();
    Value lo = DotI8Op::create(rw, loc, accTy, al, bl, args[0], false, false);
    Value mid = DotI8Op::create(rw, loc, accTy, ah, bl, args[1], true, false);
    mid = DotI8Op::create(rw, loc, accTy, al, bh, mid, false, true);
    Value hi = DotI8Op::create(rw, loc, accTy, ah, bh, args[2], true, true);
    scf::YieldOp::create(rw, loc, ValueRange{lo, mid, hi});
  } else {
    Value next = emitI8DotDecomposition(rw, loc, lhs, rhs, accElem,
                                        inner.getRegionIterArgs()[0]);
    scf::YieldOp::create(rw, loc, next);
  }
  rw.setInsertionPointAfter(inner);
  Value result = inner.getResult(0);
  for (unsigned i = 1; i < inner.getNumResults(); ++i) {
    Value part = arith::ShLIOp::create(
        rw, loc, inner.getResult(i), getIntConstantLike(rw, loc, accTy, 8 * i));
    result = arith::AddIOp::create(rw, loc, result, part);
  }
  return result;
}

std::optional<scf::ForOp> emitMmaEmulationLoops(
    PatternRewriter &rewriter, Location loc, const MmaOperandSource &aSource,
    const MmaOperandSource &bSource, Value dPtr, int64_t m, int64_t n,
    int64_t k, int64_t tileM, int64_t tileN, RankedTensorType accTileTy,
    ttg::DistributedEncodingTrait accLayout, IntegerType accElem, Value useDInt,
    Value predInt, int64_t dStride, const DotScaleConfig &scale = {},
    int64_t dRowStride = 1) {
  if ((m % tileM) != 0 || (n % tileN) != 0)
    return std::nullopt;

  OpBuilder::InsertionGuard guard(rewriter);
  auto i32Ty = rewriter.getI32Type();
  Value zero =
      arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(0));
  Value mUpper =
      arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(m));
  Value nUpper =
      arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(n));
  Value mStep = arith::ConstantOp::create(rewriter, loc,
                                          rewriter.getI32IntegerAttr(tileM));
  Value nStep = arith::ConstantOp::create(rewriter, loc,
                                          rewriter.getI32IntegerAttr(tileN));
  auto mLoop = scf::ForOp::create(rewriter, loc, zero, mUpper, mStep);
  rewriter.setInsertionPointToStart(mLoop.getBody());
  auto nLoop = scf::ForOp::create(rewriter, loc, zero, nUpper, nStep);
  rewriter.setInsertionPointToStart(nLoop.getBody());
  Value mIdxI32 =
      arith::IndexCastOp::create(rewriter, loc, i32Ty, mLoop.getInductionVar());
  Value nIdxI32 =
      arith::IndexCastOp::create(rewriter, loc, i32Ty, nLoop.getInductionVar());

  Value dRowStrideConst = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(dRowStride));
  Value dStrideConst = arith::ConstantOp::create(
      rewriter, loc, rewriter.getI32IntegerAttr(dStride));

  Value mDOffset =
      arith::MulIOp::create(rewriter, loc, mIdxI32, dRowStrideConst);
  Value nDOffset = arith::MulIOp::create(rewriter, loc, nIdxI32, dStrideConst);
  Value dOffset = arith::AddIOp::create(rewriter, loc, mDOffset, nDOffset);
  Value dTilePtr =
      tt::AddPtrOp::create(rewriter, loc, dPtr.getType(), dPtr, dOffset);

  Value sum;
  int numWarps = ttg::lookupNumWarps(rewriter.getInsertionBlock()->getParent());
  auto isScaleK32Aligned = [](Value scalePtr, int64_t scaleFactor) {
    return !scalePtr || (scaleFactor > 0 && ((kI8MmaK % scaleFactor) == 0 ||
                                             (scaleFactor % kI8MmaK) == 0));
  };
  bool canUseI8Decomposition =
      supportsI8K(k, static_cast<bool>(scale.computeElem),
                  rewriter.getInsertionBlock()->getParentOp()) &&
      supportsI8DotDecomposition(rewriter, accElem) &&
      isScaleK32Aligned(scale.aScalePtr, scale.aScaleFactor) &&
      isScaleK32Aligned(scale.bScalePtr, scale.bScaleFactor) &&
      canUseI8MmaTile(tileM, tileN, numWarps);
  ttg::NvidiaMmaEncodingAttr mmaLayout;
  if (canUseI8Decomposition) {
    auto warpsPerCTA = ttg::getMmaV2WarpsPerCTA(accTileTy.getShape(), numWarps);
    mmaLayout = ttg::NvidiaMmaEncodingAttr::get(
        rewriter.getContext(), /*versionMajor=*/2, /*versionMinor=*/0,
        warpsPerCTA, ttg::getCGALayout(accLayout),
        SmallVector<unsigned>{kI8MmaM, kI8MmaN});
    accTileTy = accTileTy.cloneWithEncoding(mmaLayout);
  }
  auto accTileITy = getScratchStorageType(accTileTy);
  Value accTile = loadScratchStrided2D(rewriter, loc, dTilePtr, accTileTy,
                                       dRowStride, dStride);
  Value accTileI = embedToInt(rewriter, loc, accTile);
  if (canUseI8Decomposition) {
    auto workElem = accElem.getWidth() == 64 ? accElem : rewriter.getI32Type();
    accTileI = castSignedIntValueToType(rewriter, loc, accTileI,
                                        accTileITy.clone(workElem));
  }
  Value useDMask =
      castScalarIntToIntLike(rewriter, loc, useDInt, accTileI.getType());
  Value accInit = arith::MulIOp::create(rewriter, loc, accTileI, useDMask);

  if (canUseI8Decomposition) {
    sum = emitByteLoop(rewriter, loc, aSource, bSource, scale, mIdxI32, nIdxI32,
                       k, mmaLayout, accElem, accInit);
  } else {
    auto aSliceTy = RankedTensorType::get(
        {tileM, 1}, aSource.tileType.getElementType(), accLayout);
    auto bSliceTy = RankedTensorType::get(
        {1, tileN}, bSource.tileType.getElementType(), accLayout);
    Value zeroSum = getIntConstantLike(rewriter, loc, accTileITy, 0);
    Value kUpper =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(k));
    Value kStep =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(1));
    auto kLoop =
        scf::ForOp::create(rewriter, loc, zero, kUpper, kStep, zeroSum);
    rewriter.setInsertionPointToStart(kLoop.getBody());
    Value kIdx = kLoop.getInductionVar();
    Value kI32 = arith::IndexCastOp::create(rewriter, loc, i32Ty, kIdx);
    Value aKIdx = kI32;
    Value bKIdx = kI32;
    if (scale.aKPackFactor == 2) {
      Value aPackFactor = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(scale.aKPackFactor));
      aKIdx = arith::DivUIOp::create(rewriter, loc, kI32, aPackFactor);
    }
    if (scale.bKPackFactor == 2) {
      Value bPackFactor = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(scale.bKPackFactor));
      bKIdx = arith::DivUIOp::create(rewriter, loc, kI32, bPackFactor);
    }
    Value aSlice = loadMmaOperand(rewriter, loc, aSource, aSliceTy,
                                  /*isLhs=*/true, mIdxI32, aKIdx);
    Value bSlice = loadMmaOperand(rewriter, loc, bSource, bSliceTy,
                                  /*isLhs=*/false, nIdxI32, bKIdx);
    if (scale.aKPackFactor == 2)
      aSlice = unpackPackedFp4Slice(rewriter, loc, aSlice, kI32);
    if (scale.bKPackFactor == 2)
      bSlice = unpackPackedFp4Slice(rewriter, loc, bSlice, kI32);
    Value aScaleSlice;
    if (scale.aScalePtr) {
      aScaleSlice =
          loadScaleSlice(rewriter, loc, /*isLhs=*/true, scale, mIdxI32, kI32);
    }
    Value bScaleSlice;
    if (scale.bScalePtr) {
      bScaleSlice =
          loadScaleSlice(rewriter, loc, /*isLhs=*/false, scale, nIdxI32, kI32);
    }
    Value aPayload =
        getMmaOperandPayload(rewriter, loc, aSlice, aSource, true, scale);
    Value bPayload =
        getMmaOperandPayload(rewriter, loc, bSlice, bSource, false, scale);
    Value partial =
        emulateDotStep(rewriter, loc, aPayload, bPayload, aScaleSlice,
                       bScaleSlice, tileM, tileN, accLayout, accElem, scale);
    Value acc = kLoop.getRegionIterArgs()[0];
    Value next = arith::AddIOp::create(rewriter, loc, acc, partial);
    scf::YieldOp::create(rewriter, loc, next);
    rewriter.setInsertionPointAfter(kLoop);
    sum = kLoop.getResult(0);
    sum = arith::AddIOp::create(rewriter, loc, sum, accInit);
  }

  Value predMask =
      castScalarIntToIntLike(rewriter, loc, predInt, accTileI.getType());
  Value oneI = getIntConstantLike(rewriter, loc, accTileI.getType(), 1);
  Value predInv = arith::SubIOp::create(rewriter, loc, oneI, predMask);
  Value outMasked = arith::MulIOp::create(rewriter, loc, sum, predMask);
  Value accMasked = arith::MulIOp::create(rewriter, loc, accTileI, predInv);
  Value outSelI = arith::AddIOp::create(rewriter, loc, outMasked, accMasked);
  outSelI = castSignedIntValueToType(rewriter, loc, outSelI, accTileITy);
  Value out = isFloatLike(accTileTy)
                  ? unembedToFloat(rewriter, loc, outSelI, accTileTy)
                  : outSelI;
  createGlobalScratchBarrier(rewriter, loc);
  storeScratchStrided2D(rewriter, loc, dTilePtr, out, accTileTy, dRowStride,
                        dStride);
  return mLoop;
}

std::optional<scf::ForOp> emitMmaEmulationLoops(
    PatternRewriter &rewriter, Location loc, Value aPtr, Value bPtr, Value dPtr,
    int64_t m, int64_t n, int64_t k, int64_t tileM, int64_t tileN,
    RankedTensorType aTileTy, RankedTensorType bTileTy,
    RankedTensorType accTileTy, ttg::DistributedEncodingTrait accLayout,
    IntegerType accElem, Value useDInt, Value predInt, int64_t aStride,
    int64_t bStride, int64_t dStride, const DotScaleConfig &scale = {},
    int64_t aRowStride = 1, int64_t bRowStride = 1, int64_t dRowStride = 1) {
  MmaOperandSource aSource{aPtr, Value(), aTileTy, aRowStride, aStride};
  MmaOperandSource bSource{bPtr, Value(), bTileTy, bRowStride, bStride};
  return emitMmaEmulationLoops(rewriter, loc, aSource, bSource, dPtr, m, n, k,
                               tileM, tileN, accTileTy, accLayout, accElem,
                               useDInt, predInt, dStride, scale, dRowStride);
}

//----------------------------------------
// Patterns
//----------------------------------------

template <typename OpF, typename OpI>
struct BinaryFloatToIntPattern : public OpRewritePattern<OpF> {
  using OpRewritePattern<OpF>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpF op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    auto loc = op.getLoc();
    auto lhsI = embedToInt(rewriter, loc, op.getLhs());
    auto rhsI = embedToInt(rewriter, loc, op.getRhs());
    auto resI = OpI::create(rewriter, loc, lhsI, rhsI);
    auto resF = unembedToFloat(rewriter, loc, resI, op.getType());
    rewriter.replaceOp(op, resF);
    return success();
  }
};

// If the loop only consumes the embedded value, carry the payload directly.
// The two conversions are inverses even when the loop executes zero times.
struct PayloadLoopPattern : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rw) const override {
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
      auto unembed =
          yield.getOperand(i).getDefiningOp<ExperimentalFPSanUnembedOp>();
      if (!unembed || arg.use_empty())
        continue;
      Type type = unembed.getVal().getType();
      // Each consumer may have inserted its own embed before CSE.
      if (!llvm::all_of(arg.getUsers(), [&](Operation *user) {
            auto embed = dyn_cast<ExperimentalFPSanEmbedOp>(user);
            return embed && embed.getType() == type;
          }))
        continue;
      Value result = loop.getResult(i);
      auto outputType = result.getType();
      Value init = ExperimentalFPSanEmbedOp::create(rw, loop.getLoc(), type,
                                                    loop.getInitArgs()[i]);
      rw.modifyOpInPlace(loop, [&] {
        loop.getInitArgsMutable()[i].set(init);
        arg.setType(init.getType());
        result.setType(init.getType());
      });
      for (Operation *embed : llvm::to_vector(arg.getUsers()))
        rw.replaceOp(embed, arg);
      rw.modifyOpInPlace(yield, [&] { yield.setOperand(i, unembed.getVal()); });
      rw.setInsertionPointAfter(loop);
      auto out = ExperimentalFPSanUnembedOp::create(rw, unembed.getLoc(),
                                                    outputType, result);
      rw.replaceAllUsesExcept(result, out, out);
      return success();
    }
    return failure();
  }
};

// Keep the accumulator in payload space across the entire reduction. Otherwise
// each combine unembeds its result only for the next combine to embed it again.
struct PayloadReducePattern : OpRewritePattern<tt::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tt::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumOperands() != 1 || !isFloatLike(op.getOperand(0).getType()))
      return failure();
    Block &body = op.getCombineOp().front();
    auto unembed = body.getTerminator()
                       ->getOperand(0)
                       .getDefiningOp<ExperimentalFPSanUnembedOp>();
    if (!unembed ||
        unembed.getVal().getType() !=
            getIntTypeLike(body.getArgument(0).getType()) ||
        !llvm::all_of(body.getArguments(), [](BlockArgument arg) {
          return llvm::all_of(arg.getUsers(), [](Operation *user) {
            auto embed = dyn_cast<ExperimentalFPSanEmbedOp>(user);
            return embed &&
                   embed.getType() == getIntTypeLike(embed.getVal().getType());
          });
        }))
      return failure();

    auto loc = op.getLoc();
    Value input = embedToInt(rewriter, loc, op.getOperand(0));
    auto reduce =
        tt::ReduceOp::create(rewriter, loc, ValueRange{input}, op.getAxis());
    reduce->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.inlineRegionBefore(op.getCombineOp(), reduce.getCombineOp(),
                                reduce.getCombineOp().end());
    for (BlockArgument arg : body.getArguments()) {
      arg.setType(getIntTypeLike(arg.getType()));
      for (Operation *user : llvm::make_early_inc_range(arg.getUsers()))
        rewriter.replaceOp(user, arg);
    }
    rewriter.modifyOpInPlace(body.getTerminator(), [&] {
      body.getTerminator()->setOperand(0, unembed.getVal());
    });
    rewriter.replaceOp(op, unembedToFloat(rewriter, loc, reduce->getResult(0),
                                          op->getResult(0).getType()));
    return success();
  }
};

struct ClampFOpPattern : public OpRewritePattern<tt::ClampFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::ClampFOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Value result;
    // Pre-lower to the matching float min/max pair so clamp inherits the
    // payload semantics of the corresponding FPSan min/max patterns.
    if (op.getPropagateNan() == tt::PropagateNan::ALL) {
      auto lowerBounded =
          arith::MaximumFOp::create(rewriter, loc, op.getX(), op.getMin());
      result =
          arith::MinimumFOp::create(rewriter, loc, lowerBounded, op.getMax());
    } else {
      assert(op.getPropagateNan() == tt::PropagateNan::NONE);
      auto lowerBounded =
          arith::MaxNumFOp::create(rewriter, loc, op.getX(), op.getMin());
      result =
          arith::MinNumFOp::create(rewriter, loc, lowerBounded, op.getMax());
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct NegFOpPattern : public OpRewritePattern<arith::NegFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::NegFOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();

    auto loc = op.getLoc();
    auto inputI = embedToInt(rewriter, loc, op.getOperand());
    auto zeroI = getIntConstantLike(rewriter, loc, inputI.getType(), 0);
    auto resI = arith::SubIOp::create(rewriter, loc, zeroI, inputI);
    auto resF = unembedToFloat(rewriter, loc, resI, op.getType());
    rewriter.replaceOp(op, resF);
    return success();
  }
};

struct AbsFOpPattern : public OpRewritePattern<math::AbsFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(math::AbsFOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto inputI = embedToInt(rewriter, loc, op.getOperand());
    // Use integer abs to preserve NaN bits.
    auto absI = math::AbsIOp::create(rewriter, loc, inputI);
    unsigned width =
        getElementTypeOrSelf(inputI.getType()).getIntOrFloatBitWidth();
    auto mask = getIntConstantLike(rewriter, loc, inputI.getType(),
                                   (uint64_t{1} << (width - 1)) - 1);
    // Map INT_MIN (negative zero) to zero.
    auto result = arith::AndIOp::create(rewriter, loc, absI, mask);
    rewriter.replaceOp(op, unembedToFloat(rewriter, loc, result, op.getType()));
    return success();
  }
};

struct DivFOpPattern : public OpRewritePattern<arith::DivFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    rewriter.replaceOp(
        op, fpsanFDiv(rewriter, op.getLoc(), op.getLhs(), op.getRhs()));
    return success();
  }
};

template <typename OpTy>
struct TritonDivFOpPattern : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    rewriter.replaceOp(op,
                       fpsanFDiv(rewriter, op.getLoc(), op.getX(), op.getY()));
    return success();
  }
};

struct RemFOpPattern : public OpRewritePattern<arith::RemFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::RemFOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    rewriter.replaceOp(
        op, fpsanSRem(rewriter, op.getLoc(), op.getLhs(), op.getRhs()));
    return success();
  }
};

struct FmaPattern : public OpRewritePattern<math::FmaOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    rewriter.replaceOp(
        op, fpsanFma(rewriter, op.getLoc(), op.getA(), op.getB(), op.getC()));
    return success();
  }
};

struct ExpOpPattern : public OpRewritePattern<math::ExpOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::ExpOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    Value result = fpsanExp(rewriter, op.getLoc(), op.getOperand());
    if (!result)
      result = fpsanUnaryTagged(rewriter, op.getLoc(), op.getOperand(),
                                UnaryOpId::Exp);
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct Exp2OpPattern : public OpRewritePattern<math::Exp2Op> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::Exp2Op op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    Value result = fpsanExp2(rewriter, op.getLoc(), op.getOperand());
    if (!result)
      result = fpsanUnaryTagged(rewriter, op.getLoc(), op.getOperand(),
                                UnaryOpId::Exp2);
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct CosOpPattern : public OpRewritePattern<math::CosOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::CosOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    Value result = fpsanCos(rewriter, op.getLoc(), op.getOperand());
    if (!result)
      result = fpsanUnaryTagged(rewriter, op.getLoc(), op.getOperand(),
                                UnaryOpId::Cos);
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct SinOpPattern : public OpRewritePattern<math::SinOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::SinOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    Value result = fpsanSin(rewriter, op.getLoc(), op.getOperand());
    if (!result)
      result = fpsanUnaryTagged(rewriter, op.getLoc(), op.getOperand(),
                                UnaryOpId::Sin);
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct ExtFOpPattern : public OpRewritePattern<arith::ExtFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::ExtFOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    auto loc = op.getLoc();
    auto inI = embedToInt(rewriter, loc, op.getIn());
    auto outI = castFloatPayloadToType(rewriter, loc, inI,
                                       getIntTypeLike(op.getType()));
    auto outF = unembedToFloat(rewriter, loc, outI, op.getType());
    rewriter.replaceOp(op, outF);
    return success();
  }
};

struct TruncFOpPattern : public OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    auto loc = op.getLoc();
    auto inI = embedToInt(rewriter, loc, op.getIn());
    auto outI = castFloatPayloadToType(rewriter, loc, inI,
                                       getIntTypeLike(op.getType()));
    auto outF = unembedToFloat(rewriter, loc, outI, op.getType());
    rewriter.replaceOp(op, outF);
    return success();
  }
};

struct FpToFpPattern : public OpRewritePattern<tt::FpToFpOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tt::FpToFpOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    auto loc = op.getLoc();
    auto inI = embedToInt(rewriter, loc, op.getSrc());
    auto outI = castFloatPayloadToType(rewriter, loc, inI,
                                       getIntTypeLike(op.getType()));
    auto outF = unembedToFloat(rewriter, loc, outI, op.getType());
    rewriter.replaceOp(op, outF);
    return success();
  }
};

struct FpSanHomomorphicCastPattern
    : public OpRewritePattern<tt::FpSanHomomorphicCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::FpSanHomomorphicCastOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Value payload = embedToInt(rewriter, loc, op.getInput());
    payload = castSignedIntValueToType(rewriter, loc, payload,
                                       getIntTypeLike(op.getType()));
    rewriter.replaceOp(op,
                       unembedToFloat(rewriter, loc, payload, op.getType()));
    return success();
  }
};

struct Fp4ToFpPattern : public OpRewritePattern<ttg::Fp4ToFpOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ttg::Fp4ToFpOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    auto srcTy = dyn_cast<RankedTensorType>(op.getSrc().getType());
    auto dstTy = dyn_cast<RankedTensorType>(op.getType());
    if (!srcTy || !dstTy)
      return emitFpSanInvariantError(op.getOperation());
    auto srcElemTy = dyn_cast<IntegerType>(srcTy.getElementType());
    if (!srcElemTy || srcElemTy.getWidth() != 8)
      return emitFpSanInvariantError(op.getOperation());

    auto dstIntTy = cast<RankedTensorType>(getIntTypeLike(dstTy));
    auto loc = op.getLoc();
    Value result = unpackPackedFp4Tensor(rewriter, loc, op.getSrc(),
                                         op.getAxis(), dstIntTy);
    rewriter.replaceOp(op, unembedToFloat(rewriter, loc, result, dstTy));
    return success();
  }
};

struct PackedArithPattern : public OpRewritePattern<ttng::PackedArithOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ttng::PackedArithOp op,
                                PatternRewriter &rewriter) const override {
    auto resultTy = op.getType();
    auto resultIntTy = cast<RankedTensorType>(getIntTypeLike(resultTy));
    auto loc = op.getLoc();

    SmallVector<Value> payloads;
    for (Value operand : op.getOperands()) {
      auto operandTy = cast<RankedTensorType>(operand.getType());
      if (operandTy.getElementType().isInteger(8)) {
        payloads.push_back(unpackPackedFp4Tensor(
            rewriter, loc, operand, ttng::getPackedArithFp4Axis(op),
            resultIntTy));
        continue;
      }

      Value payload = castDotScaledScaleToComputePayload(
          rewriter, loc, operand, cast<FloatType>(resultTy.getElementType()));
      if (payload.getType() != resultIntTy)
        payload =
            ttg::ConvertLayoutOp::create(rewriter, loc, resultIntTy, payload);
      payloads.push_back(payload);
    }

    Value lhs = payloads[0], rhs = payloads[1];
    Value result;
    using Kind = ttng::PackedArithOpKind;
    switch (op.getOpKind()) {
    case Kind::ADD:
      result = arith::AddIOp::create(rewriter, loc, lhs, rhs);
      break;
    case Kind::SUB:
      result = arith::SubIOp::create(rewriter, loc, lhs, rhs);
      break;
    case Kind::MUL:
      result = arith::MulIOp::create(rewriter, loc, lhs, rhs);
      break;
    case Kind::FMA:
      lhs = arith::MulIOp::create(rewriter, loc, lhs, rhs);
      result = arith::AddIOp::create(rewriter, loc, lhs, payloads[2]);
      break;
    case Kind::MIN:
      result = arith::MinSIOp::create(rewriter, loc, lhs, rhs);
      break;
    case Kind::MAX:
      result = arith::MaxSIOp::create(rewriter, loc, lhs, rhs);
      break;
    }
    rewriter.replaceOp(op, unembedToFloat(rewriter, loc, result, resultTy));
    return success();
  }
};

// A small MMAv2 dot already owns each input and output fragment in
// registers. Preserve its batch dimension and skip scratch allocation,
// stores, tile loops and reloads. Larger K still benefits from tiling.
static Value tryRegisterDot(PatternRewriter &rw, tt::DotOp op) {
  auto aTy = op.getA().getType();
  auto bTy = op.getB().getType();
  auto cTy = op.getC().getType();
  auto mma = dyn_cast<ttg::NvidiaMmaEncodingAttr>(cTy.getEncoding());
  unsigned width = aTy.getElementTypeBitWidth();
  int64_t k = aTy.getShape().back();
  if (!mma || !mma.isAmpere() || mma.isTuring() ||
      ttg::lookupNumCTAs(op) != 1 || (k != 16 && k != 32) ||
      cTy.getElementTypeBitWidth() != 32 || (width != 8 && width != 16) ||
      bTy.getElementTypeBitWidth() != width)
    return {};

  auto loc = op.getLoc();
  // Half products accept native kWidth=2 fragments. Integer MMAs need
  // groups of four bytes per thread.
  unsigned kWidth =
      width == 16 && preferFpSanHalfProducts(op->getParentOfType<ModuleOp>())
          ? 2
          : 4;
  auto operand = [&](Value input, unsigned idx) -> Value {
    Value payload = embedToInt(rw, loc, input);
    auto enc =
        ttg::DotOperandEncodingAttr::get(rw.getContext(), idx, mma, kWidth);
    auto ty = cast<RankedTensorType>(payload.getType()).cloneWithEncoding(enc);
    return ttg::ConvertLayoutOp::create(rw, loc, ty, payload);
  };
  Value a = operand(op.getA(), 0);
  Value b = operand(op.getB(), 1);
  Value c = embedToInt(rw, loc, op.getC());
  if (width == 8)
    return DotI8Op::create(rw, loc, c.getType(), a, b, c, true, true);
  return DotI16Op::create(rw, loc, c.getType(), a, b, c);
}

struct DotPattern : public OpRewritePattern<tt::DotOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tt::DotOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    auto aTy = dyn_cast<RankedTensorType>(op.getA().getType());
    auto bTy = dyn_cast<RankedTensorType>(op.getB().getType());
    auto cTy = dyn_cast<RankedTensorType>(op.getC().getType());
    if (!aTy || !bTy || !cTy)
      return emitFpSanInvariantError(op.getOperation());
    if (aTy.getRank() != bTy.getRank() || aTy.getRank() != cTy.getRank() ||
        (aTy.getRank() != 2 && aTy.getRank() != 3))
      return emitFpSanUnsupported(op.getOperation());
    if (!aTy.getEncoding() || !bTy.getEncoding() || !cTy.getEncoding())
      return emitFpSanUnsupported(op.getOperation());

    if (Value result = tryRegisterDot(rewriter, op)) {
      rewriter.replaceOp(op,
                         unembedToFloat(rewriter, op.getLoc(), result, cTy));
      return success();
    }

    auto aShape = aTy.getShape();
    auto bShape = bTy.getShape();
    auto cShape = cTy.getShape();
    auto loc = op.getLoc();
    int64_t batch = 1;
    int64_t m;
    int64_t k;
    int64_t n;
    int64_t aBatchStride = 0;
    int64_t bBatchStride = 0;
    int64_t dBatchStride = 0;
    int64_t aRowStride;
    int64_t aKStride;
    int64_t bKStride;
    int64_t bNStride;
    int64_t dRowStride;
    int64_t dNStride;
    if (aTy.getRank() == 2) {
      if (aShape[1] != bShape[0] || aShape[0] != cShape[0] ||
          bShape[1] != cShape[1])
        return emitFpSanInvariantError(op.getOperation());
      m = aShape[0];
      k = aShape[1];
      n = bShape[1];
      aRowStride = 1;
      aKStride = m;
      bKStride = 1;
      bNStride = k;
      dRowStride = 1;
      dNStride = m;
    } else {
      if (aShape[0] != bShape[0] || aShape[0] != cShape[0] ||
          aShape[2] != bShape[1] || aShape[1] != cShape[1] ||
          bShape[2] != cShape[2])
        return emitFpSanInvariantError(op.getOperation());
      batch = aShape[0];
      m = aShape[1];
      k = aShape[2];
      n = bShape[2];
      aBatchStride = 1;
      bBatchStride = 1;
      dBatchStride = 1;
      aRowStride = batch;
      aKStride = batch * m;
      bKStride = batch;
      bNStride = batch * k;
      dRowStride = batch;
      dNStride = batch * m;
    }

    auto accElem = IntegerType::get(
        rewriter.getContext(), cTy.getElementType().getIntOrFloatBitWidth());
    Value useDInt = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(accElem, 1));
    Value predInt = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(accElem, 1));

    auto [tileM, tileN] =
        getMmaEmulationTileShape(rewriter, op.getOperation(), m, n, k, accElem);

    // Use optimized blocked layouts for emulation tiles instead of the
    // original dot encodings.  Encodings like AMDWmmaEncodingAttr impose
    // minimum shape requirements that FMA fallback tiles cannot satisfy.
    auto accLayout = getOptimizedBlockedEncoding(rewriter, {tileM, tileN},
                                                 cTy.getElementType());
    auto aLayout =
        getOptimizedBlockedEncoding(rewriter, {tileM, k}, aTy.getElementType());
    auto bLayout =
        getOptimizedBlockedEncoding(rewriter, {k, tileN}, bTy.getElementType());

    auto accTileTy =
        RankedTensorType::get({tileM, tileN}, cTy.getElementType(), accLayout);
    auto aTileTy =
        RankedTensorType::get({tileM, k}, aTy.getElementType(), aLayout);
    auto bTileTy =
        RankedTensorType::get({k, tileN}, bTy.getElementType(), bLayout);

    Value aPtr = createScratchAndStore(rewriter, loc, op.getA(), aTy);
    Value bPtr = createScratchAndStore(rewriter, loc, op.getB(), bTy);
    Value dPtr = createScratchAndStore(rewriter, loc, op.getC(), cTy);
    if (!aPtr || !bPtr || !dPtr)
      return emitFpSanCodegenError(op.getOperation());

    // Each warp may only store a subset of each tile's rows, so a barrier is
    // needed to make all scratch stores visible before the loops read them.
    createGlobalScratchBarrier(rewriter, loc);

    if (batch == 1) {
      auto mLoop = emitMmaEmulationLoops(
          rewriter, loc, aPtr, bPtr, dPtr, m, n, k, tileM, tileN, aTileTy,
          bTileTy, accTileTy, accLayout, accElem, useDInt, predInt,
          /*aStride=*/aKStride, /*bStride=*/bNStride, /*dStride=*/dNStride,
          /*scale=*/{}, aRowStride, bKStride, dRowStride);
      if (!mLoop)
        return emitFpSanUnsupported(op.getOperation());
      rewriter.setInsertionPointAfter(*mLoop);
    } else {
      Value zero = arith::ConstantOp::create(rewriter, loc,
                                             rewriter.getI32IntegerAttr(0));
      Value batchUpper = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(batch));
      Value one = arith::ConstantOp::create(rewriter, loc,
                                            rewriter.getI32IntegerAttr(1));
      auto batchLoop = scf::ForOp::create(rewriter, loc, zero, batchUpper, one);
      rewriter.setInsertionPointToStart(batchLoop.getBody());
      Value batchIdx = arith::IndexCastOp::create(
          rewriter, loc, rewriter.getI32Type(), batchLoop.getInductionVar());
      Value aBatchOffset = arith::MulIOp::create(
          rewriter, loc, batchIdx,
          arith::ConstantOp::create(rewriter, loc,
                                    rewriter.getI32IntegerAttr(aBatchStride)));
      Value bBatchOffset = arith::MulIOp::create(
          rewriter, loc, batchIdx,
          arith::ConstantOp::create(rewriter, loc,
                                    rewriter.getI32IntegerAttr(bBatchStride)));
      Value dBatchOffset = arith::MulIOp::create(
          rewriter, loc, batchIdx,
          arith::ConstantOp::create(rewriter, loc,
                                    rewriter.getI32IntegerAttr(dBatchStride)));
      Value aBatchPtr = tt::AddPtrOp::create(rewriter, loc, aPtr.getType(),
                                             aPtr, aBatchOffset);
      Value bBatchPtr = tt::AddPtrOp::create(rewriter, loc, bPtr.getType(),
                                             bPtr, bBatchOffset);
      Value dBatchPtr = tt::AddPtrOp::create(rewriter, loc, dPtr.getType(),
                                             dPtr, dBatchOffset);
      auto mLoop = emitMmaEmulationLoops(
          rewriter, loc, aBatchPtr, bBatchPtr, dBatchPtr, m, n, k, tileM, tileN,
          aTileTy, bTileTy, accTileTy, accLayout, accElem, useDInt, predInt,
          /*aStride=*/aKStride, /*bStride=*/bNStride,
          /*dStride=*/dNStride, /*scale=*/{}, aRowStride, bKStride, dRowStride);
      if (!mLoop)
        return emitFpSanUnsupported(op.getOperation());
      rewriter.setInsertionPointAfter(batchLoop);
    }

    // Same reason: each warp may only write a subset of D's rows in the loop,
    // so synchronize before the final load.
    createGlobalScratchBarrier(rewriter, loc);

    Value out = aTy.getRank() == 2
                    ? loadScratchStrided2D(rewriter, loc, dPtr, cTy,
                                           /*stride1=*/m)
                    : loadFpSanScratchMemory(rewriter, loc, dPtr, cTy);
    if (!out)
      return emitFpSanCodegenError(op.getOperation());
    rewriter.replaceOp(op, out);
    return success();
  }
};

struct DotScaledPattern : public OpRewritePattern<tt::DotScaledOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tt::DotScaledOp op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    auto aScale = op.getAScale();
    auto bScale = op.getBScale();
    auto aTy = dyn_cast<RankedTensorType>(op.getA().getType());
    auto bTy = dyn_cast<RankedTensorType>(op.getB().getType());
    auto cTy = dyn_cast<RankedTensorType>(op.getC().getType());
    auto aScaleTy = aScale ? dyn_cast<RankedTensorType>(aScale.getType())
                           : RankedTensorType();
    auto bScaleTy = bScale ? dyn_cast<RankedTensorType>(bScale.getType())
                           : RankedTensorType();
    if (!aTy || !bTy || !cTy || (aScale && !aScaleTy) || (bScale && !bScaleTy))
      return emitFpSanInvariantError(op.getOperation());
    if (aTy.getRank() != 2 || bTy.getRank() != 2 || cTy.getRank() != 2 ||
        (aScale && aScaleTy.getRank() != 2) ||
        (bScale && bScaleTy.getRank() != 2))
      return emitFpSanUnsupported(op.getOperation());
    if (!aTy.getEncoding() || !bTy.getEncoding() || !cTy.getEncoding() ||
        (aScale && !aScaleTy.getEncoding()) ||
        (bScale && !bScaleTy.getEncoding()))
      return emitFpSanUnsupported(op.getOperation());
    // TODO: Support M/N packing.
    if (!op.getLhsKPack() || !op.getRhsKPack())
      return emitFpSanUnsupported(op.getOperation());

    auto aShape = aTy.getShape();
    auto bShape = bTy.getShape();
    auto cShape = cTy.getShape();
    if (aShape[0] != cShape[0] || bShape[1] != cShape[1])
      return emitFpSanInvariantError(op.getOperation());

    int64_t aKPackFactor = 1;
    int64_t bKPackFactor = 1;
    if (op.getAElemType() == tt::ScaleDotElemType::E2M1)
      aKPackFactor = 2;
    if (op.getBElemType() == tt::ScaleDotElemType::E2M1)
      bKPackFactor = 2;
    int64_t aPackedK = aShape[1];
    int64_t bPackedK = bShape[0];
    int64_t k = aPackedK * aKPackFactor;
    if (k != bPackedK * bKPackFactor)
      return emitFpSanInvariantError(op.getOperation());

    auto loc = op.getLoc();
    int64_t m = cShape[0];
    int64_t n = cShape[1];
    if ((aScale && aScaleTy.getShape()[0] != m) ||
        (bScale && bScaleTy.getShape()[0] != n))
      return emitFpSanInvariantError(op.getOperation());

    auto accElem = IntegerType::get(
        rewriter.getContext(), cTy.getElementType().getIntOrFloatBitWidth());
    Value useDInt = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(accElem, 1));
    Value predInt = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(accElem, 1));

    auto [tileM, tileN] =
        getMmaEmulationTileShape(rewriter, op.getOperation(), m, n, k, accElem);

    auto accLayout = getOptimizedBlockedEncoding(rewriter, {tileM, tileN},
                                                 cTy.getElementType());
    auto aLayout = getOptimizedBlockedEncoding(rewriter, {tileM, aPackedK},
                                               aTy.getElementType());
    auto bLayout = getOptimizedBlockedEncoding(rewriter, {bPackedK, tileN},
                                               bTy.getElementType());

    auto accTileTy =
        RankedTensorType::get({tileM, tileN}, cTy.getElementType(), accLayout);
    auto aTileTy =
        RankedTensorType::get({tileM, aPackedK}, aTy.getElementType(), aLayout);
    auto bTileTy =
        RankedTensorType::get({bPackedK, tileN}, bTy.getElementType(), bLayout);

    auto aPtr = createScratchAndStore(rewriter, loc, op.getA(), aTy);
    auto bPtr = createScratchAndStore(rewriter, loc, op.getB(), bTy);
    auto dPtr = createScratchAndStore(rewriter, loc, op.getC(), cTy);
    if (!aPtr || !bPtr || !dPtr)
      return emitFpSanCodegenError(op.getOperation());

    auto aElemType = op.getAElemType();
    auto bElemType = op.getBElemType();
    bool skipAScale = aElemType == tt::ScaleDotElemType::BF16 ||
                      aElemType == tt::ScaleDotElemType::FP16;
    bool skipBScale = bElemType == tt::ScaleDotElemType::BF16 ||
                      bElemType == tt::ScaleDotElemType::FP16;

    DotScaleConfig scale;
    scale.aElemType = aElemType;
    scale.bElemType = bElemType;
    scale.computeElem =
        getDotScaledComputeFloatType(rewriter, aElemType, bElemType);
    scale.aKPackFactor = aKPackFactor;
    scale.bKPackFactor = bKPackFactor;
    if (aScale && !skipAScale) {
      scale.aScalePtr = createScratchAndStore(rewriter, loc, aScale, aScaleTy);
      if (!scale.aScalePtr)
        return emitFpSanCodegenError(op.getOperation());
      scale.aScaleStride = aScaleTy.getShape()[0];
      scale.aScaleFactor = op.deduceScaleFactor();
      scale.aScaleTileTy = RankedTensorType::get(
          {tileM, 1}, aScaleTy.getElementType(), accLayout);
    }
    if (bScale && !skipBScale) {
      scale.bScalePtr = createScratchAndStore(rewriter, loc, bScale, bScaleTy);
      if (!scale.bScalePtr)
        return emitFpSanCodegenError(op.getOperation());
      scale.bScaleStride = bScaleTy.getShape()[0];
      scale.bScaleFactor = op.deduceScaleFactor();
      scale.bScaleTileTy = RankedTensorType::get(
          {1, tileN}, bScaleTy.getElementType(), accLayout);
    }

    createGlobalScratchBarrier(rewriter, loc);

    auto mLoop = emitMmaEmulationLoops(
        rewriter, loc, aPtr, bPtr, dPtr, m, n, k, tileM, tileN, aTileTy,
        bTileTy, accTileTy, accLayout, accElem, useDInt, predInt,
        /*aStride=*/m, /*bStride=*/bPackedK, /*dStride=*/m, scale);
    if (!mLoop)
      return emitFpSanUnsupported(op.getOperation());
    rewriter.setInsertionPointAfter(*mLoop);

    createGlobalScratchBarrier(rewriter, loc);

    Value out = loadScratchStrided2D(rewriter, loc, dPtr, cTy, /*stride1=*/m);
    if (!out)
      return emitFpSanCodegenError(op.getOperation());
    rewriter.replaceOp(op, out);
    return success();
  }
};

struct TMEMLoadPattern : public OpRewritePattern<ttng::TMEMLoadOp> {
  TMEMLoadPattern(MLIRContext *ctx, TmemScratchManager *scratch)
      : OpRewritePattern(ctx), scratch(scratch) {}

  LogicalResult matchAndRewrite(ttng::TMEMLoadOp op,
                                PatternRewriter &rewriter) const override {
    if (scratch->isNative(op.getSrc()))
      return failure();
    Region *scope = getScratchScopeRegion(op);
    std::optional<ScratchInfo> info =
        scratch->getOrCreate(op.getSrc(), rewriter, scope);
    if (!info)
      return emitFpSanCodegenError(op.getOperation());

    Location loc = op.getLoc();
    auto resultTy = cast<RankedTensorType>(op.getResult().getType());
    if (!resultTy.getEncoding())
      return emitFpSanUnsupported(op.getOperation());

    Value result;
    if (info->scaleSourceType) {
      auto scaleMemTy = info->scaleSourceType;
      auto physicalMemTy = cast<ttg::MemDescType>(op.getSrc().getType());
      auto scaleShape = scaleMemTy.getShape();

      constexpr int64_t physicalRows = 128;
      auto physicalEncoding =
          cast<ttng::TensorMemoryEncodingAttr>(physicalMemTy.getEncoding());
      int64_t rows = scaleShape[0];
      int64_t cols = scaleShape[1];
      SmallVector<int64_t> physicalShape = {physicalRows, rows * cols / 32};
      if (rows % 32 != 0 || cols % 4 != 0 ||
          ttng::getTmemAllocSizes(scaleMemTy).numRows != physicalRows ||
          physicalMemTy.getElementType().getIntOrFloatBitWidth() != 8 ||
          physicalMemTy.getShape() != ArrayRef<int64_t>(physicalShape) ||
          physicalEncoding.getBlockM() != physicalRows ||
          physicalEncoding.getColStride() != 1)
        return emitFpSanUnsupported(op.getOperation());

      // Reconstruct the scale-copy hardware representation from the latest
      // compact shadow at the point where the raw TMEM alias is consumed.
      result = createLoadScratchMemory(rewriter, loc, info->ptr,
                                       getScratchStorageType(info->tensorType));
      SmallVector<int64_t> shape = {rows / 32, 32, cols / 4, 4};
      result = tt::ReshapeOp::create(rewriter, loc, shape, result);
      result = tt::TransOp::create(rewriter, loc, result, {1, 2, 0, 3});
      shape = {32, physicalShape[1]};
      result = tt::ReshapeOp::create(rewriter, loc, shape, result);
      shape = {1, 32, physicalShape[1]};
      result = tt::ReshapeOp::create(rewriter, loc, shape, result);
      shape[0] = 4;
      auto repeatedTy = cast<RankedTensorType>(result.getType()).clone(shape);
      result = tt::BroadcastOp::create(rewriter, loc, repeatedTy, result);
      result = tt::ReshapeOp::create(rewriter, loc, physicalShape, result);
      result = ttg::ConvertLayoutOp::create(
          rewriter, loc, getScratchStorageType(resultTy), result);
      if (isFloatLike(resultTy))
        result = unembedToFloat(rewriter, loc, result, resultTy);
    } else {
      result = loadScratchStrided2D(rewriter, loc, info->ptr, resultTy, 1,
                                    info->tensorType.getShape().front(),
                                    scratch->columnGroup(op.getSrc()));
    }

    if (!result)
      return emitFpSanCodegenError(op.getOperation());

    Value reduced;
    if (op.getRed()) {
      Value reductionInput = result;
      if (op.getAbs().value_or(false))
        reductionInput =
            math::AbsFOp::create(rewriter, loc, reductionInput).getResult();
      reductionInput = embedToInt(rewriter, loc, reductionInput);

      auto reduce =
          tt::ReduceOp::create(rewriter, loc, ValueRange{reductionInput}, 1);
      Block &block = reduce.getCombineOp().emplaceBlock();
      Type elemTy = getElementTypeOrSelf(reductionInput.getType());
      block.addArguments({elemTy, elemTy}, {loc, loc});

      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(&block);
        Value lhs = block.getArgument(0);
        Value rhs = block.getArgument(1);
        // FPSAN gives both NaN modes the same signed-payload semantics.
        Value combined =
            *op.getRedOp() == ttng::TMEMLoadReduceModifier::MIN
                ? arith::MinSIOp::create(rewriter, loc, lhs, rhs).getResult()
                : arith::MaxSIOp::create(rewriter, loc, lhs, rhs).getResult();
        tt::ReduceReturnOp::create(rewriter, loc, ValueRange{combined});
      }
      reduced = unembedToFloat(rewriter, loc, reduce.getResult().front(),
                               op.getRed().getType());
    }

    createGlobalScratchBarrier(rewriter, loc,
                               scratch->usesSharedClusterState());

    SmallVector<Value> replacements{result};
    if (op.getToken()) {
      SmallVector<Value> deps;
      if (op.getDep())
        deps.push_back(op.getDep());
      replacements.push_back(createAsyncToken(rewriter, loc, deps));
    }
    if (reduced)
      replacements.push_back(reduced);
    rewriter.replaceOp(op, replacements);
    return success();
  }

private:
  TmemScratchManager *scratch;
};

struct TMEMStorePattern : public OpRewritePattern<ttng::TMEMStoreOp> {
  TMEMStorePattern(MLIRContext *ctx, TmemScratchManager *scratch)
      : OpRewritePattern(ctx), scratch(scratch) {}

  LogicalResult matchAndRewrite(ttng::TMEMStoreOp op,
                                PatternRewriter &rewriter) const override {
    if (scratch->isNative(op.getDst()))
      return failure();
    auto scope = getScratchScopeRegion(op);
    auto info = scratch->getOrCreate(op.getDst(), rewriter, scope);
    if (!info)
      return emitFpSanCodegenError(op.getOperation());
    if (info->scaleSourceType)
      return emitFpSanUnsupported(op.getOperation());

    auto loc = op.getLoc();
    if (!info->unitScale) {
      auto srcTy = cast<RankedTensorType>(op.getSrc().getType());
      if (!srcTy.getEncoding())
        return emitFpSanUnsupported(op.getOperation());
      auto storageTy = getScratchStorageType(srcTy);
      int64_t stride = info->tensorType.getShape().front();
      int64_t group = scratch->columnGroup(op.getDst());
      Value stored = embedToInt(rewriter, loc, op.getSrc());
      if (!matchPattern(op.getPred(), m_One())) {
        Value previous = loadScratchStrided2D(rewriter, loc, info->ptr,
                                              storageTy, 1, stride, group);
        Value pred = castScalarIntToIntLike(
            rewriter, loc, op.getPred(), storageTy.clone(rewriter.getI1Type()));
        stored = arith::SelectOp::create(rewriter, loc, pred, stored, previous);
      }
      if (!storeScratchStrided2D(rewriter, loc, info->ptr, stored, storageTy,
                                 /*stride0=*/1, stride, /*ignoreCTA=*/true,
                                 group))
        return emitFpSanCodegenError(op.getOperation());
    }

    createGlobalScratchBarrier(rewriter, loc,
                               scratch->usesSharedClusterState());

    if (op.getNumResults() == 0) {
      rewriter.eraseOp(op);
      return success();
    }
    SmallVector<Value> deps;
    if (op.getDep())
      deps.push_back(op.getDep());
    Value token = createAsyncToken(rewriter, loc, deps);
    rewriter.replaceOp(op, token);
    return success();
  }

private:
  TmemScratchManager *scratch;
};

struct TMEMCopyPattern : public OpRewritePattern<ttng::TMEMCopyOp> {
  TMEMCopyPattern(MLIRContext *ctx, TmemScratchManager *scratch)
      : OpRewritePattern(ctx), scratch(scratch) {}

  LogicalResult matchAndRewrite(ttng::TMEMCopyOp op,
                                PatternRewriter &rewriter) const override {
    auto scope = getScratchScopeRegion(op);
    auto info = scratch->getOrCreate(op.getDst(), rewriter, scope);
    if (!info)
      return emitFpSanCodegenError(op.getOperation());
    if (info->scaleSourceType)
      return emitFpSanUnsupported(op.getOperation());

    auto loc = op.getLoc();
    if (scratch->usesSharedClusterState()) {
      // Make shared operands visible before the CTAs emulate the TMEM copy.
      ttng::ClusterBarrierOp::create(rewriter, loc);
    }
    if (!info->unitScale) {
      auto srcMemTy = cast<ttg::MemDescType>(op.getSrc().getType());
      auto dstMemTy = cast<ttg::MemDescType>(op.getDst().getType());
      auto srcEncoding =
          scratch->getScratchEncoding(rewriter, op.getDst(), dstMemTy);
      auto srcRegTy = RankedTensorType::get(
          srcMemTy.getShape(), srcMemTy.getElementType(), srcEncoding);
      OpBuilder::InsertionGuard guard(rewriter);
      if (Value pred = op.getPred()) {
        auto ifOp = scf::IfOp::create(rewriter, loc, pred, false);
        rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      }
      Value srcReg = ttg::LocalLoadOp::create(rewriter, loc, srcRegTy,
                                              op.getSrc(), Value())
                         .getResult();
      if (!storeScratchStrided2D(rewriter, loc, info->ptr, srcReg, srcRegTy,
                                 /*stride0=*/1,
                                 info->tensorType.getShape().front(),
                                 /*ignoreCTA=*/true))
        return emitFpSanCodegenError(op.getOperation());
    }

    fenceEmulatedSharedReads(rewriter, op);
    createGlobalScratchBarrier(rewriter, loc,
                               scratch->usesSharedClusterState());

    rewriter.eraseOp(op);
    return success();
  }

private:
  TmemScratchManager *scratch;
};

struct TCGen5CommitPattern : public OpRewritePattern<ttng::TCGen5CommitOp> {
  TCGen5CommitPattern(MLIRContext *ctx, bool sharedClusterState)
      : OpRewritePattern(ctx), sharedClusterState(sharedClusterState) {}

  LogicalResult matchAndRewrite(ttng::TCGen5CommitOp op,
                                PatternRewriter &rewriter) const override {
    if (sharedClusterState)
      createGlobalScratchBarrier(rewriter, op.getLoc(),
                                 /*sharedClusterState=*/true);
    createSynchronousCompletionArrive(rewriter, op.getLoc(), op.getBarrier(),
                                      op.getPred());
    rewriter.eraseOp(op);
    return success();
  }

private:
  bool sharedClusterState;
};

struct WarpGroupDotPattern : public OpRewritePattern<ttng::WarpGroupDotOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ttng::WarpGroupDotOp op,
                                PatternRewriter &rewriter) const override {
    auto aTy = dyn_cast<ttg::TensorOrMemDesc>(op.getA().getType());
    auto bMemTy = dyn_cast<ttg::MemDescType>(op.getB().getType());
    auto cTy = dyn_cast<RankedTensorType>(op.getC().getType());
    if (!aTy || !bMemTy || !cTy)
      return emitFpSanInvariantError(op.getOperation());

    if (auto aMemTy = dyn_cast<ttg::MemDescType>(op.getA().getType())) {
      if (!isa<ttg::SharedMemorySpaceAttr>(aMemTy.getMemorySpace()))
        return emitFpSanInvariantError(op.getOperation());
    }
    if (!isa<ttg::SharedMemorySpaceAttr>(bMemTy.getMemorySpace()))
      return emitFpSanInvariantError(op.getOperation());

    bool aIsFloat = isa<FloatType>(aTy.getElementType());
    bool bIsFloat = isa<FloatType>(bMemTy.getElementType());
    bool cIsFloat = isa<FloatType>(cTy.getElementType());
    if (!aIsFloat && !bIsFloat && !cIsFloat)
      return failure();
    if (!aIsFloat || !bIsFloat || !cIsFloat)
      return emitFpSanUnsupported(op.getOperation());

    if (aTy.getRank() != 2 || bMemTy.getRank() != 2 || cTy.getRank() != 2)
      return emitFpSanUnsupported(op.getOperation());
    auto aShape = aTy.getShape();
    auto bShape = bMemTy.getShape();
    auto cShape = cTy.getShape();
    if (aShape[1] != bShape[0] || aShape[0] != cShape[0] ||
        bShape[1] != cShape[1])
      return emitFpSanInvariantError(op.getOperation());

    auto loc = op.getLoc();
    int64_t m = aShape[0];
    int64_t k = aShape[1];
    int64_t n = bShape[1];

    auto *ctx = rewriter.getContext();
    auto accElem =
        IntegerType::get(ctx, cTy.getElementType().getIntOrFloatBitWidth());
    Value useCInt;
    if (op.getUseC()) {
      useCInt = arith::ExtUIOp::create(rewriter, loc, accElem, op.getUseC());
    } else {
      useCInt = arith::ConstantOp::create(rewriter, loc,
                                          rewriter.getIntegerAttr(accElem, 1));
    }
    Value predInt = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(accElem, 1));

    rewriter.setInsertionPoint(op);
    auto aScratch = createWGMMAScratch(rewriter, loc, op.getA());
    auto bScratch = createWGMMAScratch(rewriter, loc, op.getB());
    Value dPtr = createScratchAndStore(rewriter, loc, op.getC(), cTy);
    if (!aScratch || !bScratch || !dPtr)
      return emitFpSanCodegenError(op.getOperation());

    auto [tileM, tileN] =
        getMmaEmulationTileShape(rewriter, op.getOperation(), m, n, k, accElem);

    auto accTileLayout = getOptimizedBlockedEncoding(rewriter, {tileM, tileN},
                                                     cTy.getElementType());
    auto accTileTy = RankedTensorType::get({tileM, tileN}, cTy.getElementType(),
                                           accTileLayout);
    auto aTileLayout =
        getOptimizedBlockedEncoding(rewriter, {tileM, k}, aTy.getElementType());
    auto aTileTy =
        RankedTensorType::get({tileM, k}, aTy.getElementType(), aTileLayout);
    auto bTileLayout = getOptimizedBlockedEncoding(rewriter, {k, tileN},
                                                   bMemTy.getElementType());
    auto bTileTy =
        RankedTensorType::get({k, tileN}, bMemTy.getElementType(), bTileLayout);

    fenceEmulatedSharedReads(rewriter, op);
    createGlobalScratchBarrier(rewriter, loc);

    auto mLoop = emitMmaEmulationLoops(
        rewriter, loc, aScratch->ptr, bScratch->ptr, dPtr, m, n, k, tileM,
        tileN, aTileTy, bTileTy, accTileTy, accTileLayout, accElem, useCInt,
        predInt, /*aStride=*/m, /*bStride=*/k, /*dStride=*/m);
    if (!mLoop)
      return emitFpSanUnsupported(op.getOperation());
    rewriter.setInsertionPointAfter(*mLoop);

    createGlobalScratchBarrier(rewriter, loc);

    Value out = loadScratchStrided2D(rewriter, loc, dPtr, cTy, /*stride1=*/m);
    if (!out)
      return emitFpSanCodegenError(op.getOperation());
    rewriter.replaceOp(op, out);
    return success();
  }
};

// An immutable single-use shared operand can carry payloads directly. Mix
// each element once on the producer side, before tiles and warps replicate it.
void embedSharedOperand(PatternRewriter &rewriter, MmaOperandSource &source) {
  if (!source.isShared() || !source.sharedMemdesc.hasOneUse())
    return;
  auto alloc = source.sharedMemdesc.getDefiningOp<ttg::LocalAllocOp>();
  if (!alloc || !alloc.getSrc() || !isFloatLike(alloc.getSrc().getType()))
    return;
  auto ty = alloc.getType();
  if (ty.getMutableMemory() || !alloc->getDiscardableAttrs().empty())
    return;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(alloc);
  Value payload = embedToInt(rewriter, alloc.getLoc(), alloc.getSrc());
  auto elem = getElementTypeOrSelf(payload.getType());
  auto payloadTy =
      ttg::MemDescType::get(ty.getShape(), elem, ty.getEncoding(),
                            ty.getMemorySpace(), false, ty.getAllocShape());
  source.sharedMemdesc = ttg::LocalAllocOp::create(
      rewriter, alloc.getLoc(), payloadTy, payload, alloc.getAlignmentAttr());
  source.tileType = source.tileType.clone(elem);
  source.preEmbedded = true;
}

// A wait on a reused barrier may complete an earlier transfer. Only overwrite
// the tile for a fresh barrier with one arrival covering this entire copy.
static bool waitsForWholeTile(ttng::AsyncTMACopyGlobalToLocalOp copy,
                              ttng::WaitBarrierOp wait) {
  Value barrier = copy.getBarrier();
  auto alloc = barrier.getDefiningOp<ttg::LocalAllocOp>();
  auto expect = dyn_cast_or_null<ttng::BarrierExpectOp>(copy->getPrevNode());
  if (!alloc || alloc.getSrc() || alloc->hasAttr("allocation.offset") ||
      alloc->getBlock() != copy->getBlock() || !expect ||
      expect.getAlloc() != barrier || expect.getPerWarp() ||
      expect.getFromCTA() || !matchPattern(expect.getPred(), m_One()) ||
      wait.getAlloc() != barrier || wait.getPred() ||
      !matchPattern(wait.getPhase(), m_Zero()))
    return false;
  auto init = dyn_cast_or_null<ttng::InitBarrierOp>(expect->getPrevNode());
  auto ty = copy.getResult().getType();
  if (!init || init.getAlloc() != barrier || init.getCount() != 1 ||
      expect.getSize() * 8LL !=
          product(ty.getShape()) * ty.getElementTypeBitWidth())
    return false;
  return llvm::all_of(barrier.getUsers(), [&](Operation *user) {
    return user == init || user == expect || user == copy || user == wait ||
           isa<ttng::InvalBarrierOp, ttg::LocalDeallocOp>(user);
  });
}

static bool isPlainFloatingMma(ttng::TCGen5MMAOp mma) {
  return mma && getFpSanMmaKind(mma) == FpSanMmaKind::Floating &&
         !mma->hasAttr("tti.fpsan_probability_a") &&
         !mma->hasAttr("tti.fpsan_probability_b") &&
         !mma->getParentOfType<ttg::WarpSpecializeOp>();
}

// A descriptor load followed immediately by its wait has a point at which
// the entire tile is ready. If only emulated MMAs can observe the data, mix
// each element there, once, in the original buffer (including a loop-invariant
// Q tile). Transposing the descriptor commutes with this pointwise transform.
static void embedTmaOperand(PatternRewriter &rw,
                            ttng::AsyncTMACopyGlobalToLocalOp copy,
                            DenseSet<Value> &embedded) {
  auto alloc = copy.getResult().getDefiningOp<ttg::LocalAllocOp>();
  auto wait = dyn_cast_or_null<ttng::WaitBarrierOp>(copy->getNextNode());
  if (!alloc || alloc.getSrc() || alloc->hasAttr("allocation.offset") ||
      alloc->getBlock() != copy->getBlock() || !wait ||
      !waitsForWholeTile(copy, wait) ||
      !matchPattern(copy.getPred(), m_One()) || copy.getMulticast() ||
      ttg::lookupNumCTAs(copy) != 1 ||
      copy->getParentOfType<ttg::WarpSpecializeOp>())
    return;
  auto ty = alloc.getType();
  auto elem = dyn_cast<FloatType>(ty.getElementType());
  auto enc = dyn_cast<ttg::NVMMASharedEncodingAttr>(ty.getEncoding());
  if (ty.getRank() != 2 || !elem || elem.getWidth() != 16 || !enc ||
      enc.isPaddedFp6())
    return;

  // Reject any other writer, escaping descriptor or user that can read
  // ordinary floats. In particular a second TMA cannot refill this buffer.
  SmallVector<Value> pending{alloc.getResult()};
  SmallVector<Value> readers;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (user == copy.getOperation() || isa<ttg::LocalDeallocOp>(user))
        continue;
      if (auto trans = dyn_cast<ttg::MemDescTransOp>(user)) {
        pending.push_back(trans.getResult());
        continue;
      }
      auto mma = dyn_cast<ttng::TCGen5MMAOp>(user);
      if (!isPlainFloatingMma(mma) || (mma.getA() != v && mma.getB() != v))
        return;
      auto *top = wait->getBlock()->findAncestorOpInBlock(*mma);
      if (!top || !wait->isBeforeInBlock(top))
        return;
      readers.push_back(v);
    }
  }
  if (readers.empty())
    return;

  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPointAfter(wait);
  auto loc = copy.getLoc();
  auto shape = ty.getShape();
  unsigned fast = enc.getTransposed() ? 0 : 1;
  SmallVector<unsigned> order{fast, 1 - fast}, vec{1, 1};
  vec[fast] = std::min<int64_t>(128 / elem.getWidth(), shape[fast]);
  auto layout = ttg::BlockedEncodingAttr::get(
      rw.getContext(), shape, vec, order,
      ttg::lookupNumWarps(wait->getParentRegion()),
      ttg::lookupThreadsPerWarp(rw), ttg::getCGALayout(enc));
  auto regTy = RankedTensorType::get(shape, elem, layout);
  Value raw = ttg::LocalLoadOp::create(rw, loc, regTy, alloc.getResult());
  Value bits = tt::BitcastOp::create(rw, loc, regTy, embedToInt(rw, loc, raw));
  ttg::LocalStoreOp::create(rw, loc, bits, alloc.getResult());
  embedded.insert(readers.begin(), readers.end());
}

// For a private pipeline buffer, move the pointwise mix to the producer.
// Synchronous loads/stores put the same payload bits in the same stage slots.
// Leave all commit groups (including empty ones) and waits in order so the
// group counts remain correct for copies of any other operand.
static void embedPipelineOperand(PatternRewriter &rw, ttg::LocalAllocOp alloc,
                                 DenseSet<Value> &embedded) {
  auto ty = alloc.getType();
  auto enc = dyn_cast<ttg::NVMMASharedEncodingAttr>(ty.getEncoding());
  if (ty.getRank() != 3 || alloc.getSrc() ||
      alloc->hasAttr("allocation.offset") || !enc || enc.isPaddedFp6() ||
      (!ty.getElementType().isF16() && !ty.getElementType().isBF16()) ||
      ttg::lookupNumCTAs(alloc) != 1 ||
      alloc->getParentOfType<ttg::WarpSpecializeOp>())
    return;
  SmallVector<ttg::AsyncCopyGlobalToLocalOp> copies;
  SmallVector<Value> readers;
  // Pipelining may also carry a descriptor solely as a wait dependency.
  auto waitsOnly = [](Value v) {
    return llvm::all_of(v.getUses(), [](OpOperand &use) {
      auto wait = dyn_cast<ttng::WaitBarrierOp>(use.getOwner());
      return wait && wait.getAlloc() != use.get();
    });
  };
  for (Operation *user : alloc.getResult().getUsers()) {
    if (isa<ttg::LocalDeallocOp>(user))
      continue;
    auto view = dyn_cast<ttg::MemDescIndexOp>(user);
    if (!view)
      return;
    for (OpOperand &use : view.getResult().getUses()) {
      auto *owner = use.getOwner();
      if (owner->getParentOfType<ttg::WarpSpecializeOp>())
        return;
      if (auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(owner)) {
        if (copy.getResult() != view.getResult() || copy.getIsVolatile() ||
            (copy.getOther() && !isZeroFillConst(copy.getOther())) ||
            !llvm::all_of(copy.getToken().getUsers(), [](Operation *op) {
              return isa<ttg::AsyncCommitGroupOp>(op);
            }))
          return;
        copies.push_back(copy);
      } else if (auto mma = dyn_cast<ttng::TCGen5MMAOp>(owner)) {
        if (!isPlainFloatingMma(mma) ||
            (mma.getA() != view.getResult() && mma.getB() != view.getResult()))
          return;
        readers.push_back(view.getResult());
      } else if (auto loop = dyn_cast<scf::ForOp>(owner)) {
        unsigned i = use.getOperandNumber() - loop.getNumControlOperands();
        if (!waitsOnly(loop.getRegionIterArg(i)) ||
            !waitsOnly(loop.getResult(i)))
          return;
      } else if (auto yield = dyn_cast<scf::YieldOp>(owner)) {
        auto loop = dyn_cast<scf::ForOp>(yield->getParentOp());
        unsigned i = use.getOperandNumber();
        if (!loop || !waitsOnly(loop.getRegionIterArg(i)) ||
            !waitsOnly(loop.getResult(i)))
          return;
      } else if (!isa<ttng::WaitBarrierOp>(owner))
        return;
    }
  }
  if (copies.empty() || readers.empty())
    return;
  OpBuilder::InsertionGuard guard(rw);
  for (auto copy : copies) {
    rw.setInsertionPoint(copy);
    auto loc = copy.getLoc();
    auto rawTy =
        cast<RankedTensorType>(tt::getPointeeType(copy.getSrc().getType()));
    Value other = copy.getOther();
    // A masked cp.async zero-fills the destination.
    if (copy.getMask() && !other)
      other = arith::ConstantOp::create(rw, loc, rw.getZeroAttr(rawTy));
    Value raw =
        tt::LoadOp::create(rw, loc, rawTy, copy.getSrc(), copy.getMask(), other,
                           copy.getCachePolicyAttr(), copy.getIsVolatile());
    Value bits =
        tt::BitcastOp::create(rw, loc, rawTy, embedToInt(rw, loc, raw));
    ttg::LocalStoreOp::create(rw, loc, bits, copy.getResult());
    while (!copy.getToken().use_empty()) {
      auto &use = *copy.getToken().use_begin();
      Operation *commit = use.getOwner();
      rw.modifyOpInPlace(commit,
                         [&] { commit->eraseOperand(use.getOperandNumber()); });
    }
    rw.eraseOp(copy);
  }
  embedded.insert(readers.begin(), readers.end());
}

// A private accumulator can live in SSA across rescales and successive
// loops. Collect every access in execution order. Reject aliases, conditional
// accesses and nested loops. A dominating store supplies the zero-trip value.
static SmallVector<Operation *>
getAccumulatorAccesses(ttng::TMEMAllocOp alloc, bool allowScaled = false) {
  Value d = alloc.getResult();
  auto type = alloc.getResult().getType();
  if (alloc.getSrc() || alloc.getToken() ||
      alloc->hasAttr("tensor_memory_col_offset") ||
      alloc->hasAttr("tensor_memory_row_offset") || type.getRank() != 2 ||
      !type.getElementType().isF32() || ttg::lookupNumCTAs(alloc) != 1)
    return {};
  Block *block = alloc->getBlock();
  auto top = [block](Operation *op) {
    return op->getBlock() == block ? op : op->getParentOp();
  };
  SmallVector<Operation *> accesses;
  bool hasLoopMma = false;
  for (Operation *user : d.getUsers()) {
    if (top(user) != user &&
        (!isa<scf::ForOp>(top(user)) || top(user)->getBlock() != block))
      return {};
    if (auto store = dyn_cast<ttng::TMEMStoreOp>(user)) {
      if (store.getDep() || store.getToken() ||
          !matchPattern(store.getPred(), m_One()))
        return {};
    } else if (auto load = dyn_cast<ttng::TMEMLoadOp>(user)) {
      if (load.getDep() || load.getToken() || load.getRed())
        return {};
    } else if (auto mma = dyn_cast<ttng::TCGen5MMAOp>(user)) {
      auto a = mma.getA().getType(), b = mma.getB().getType();
      if (mma.getD() != d || mma.getNumResults() || mma.getAccDep() ||
          !matchPattern(mma.getPred(), m_One()) || !isPlainFloatingMma(mma) ||
          !isa<ttg::SharedMemorySpaceAttr>(b.getMemorySpace()) ||
          a.getRank() != 2 || b.getRank() != 2 ||
          a.getShape()[0] != type.getShape()[0] ||
          b.getShape()[1] != type.getShape()[1] ||
          a.getShape()[1] != b.getShape()[0] ||
          !supportsI8K(a.getShape()[1], false, mma))
        return {};
      if (!isa<ttg::SharedMemorySpaceAttr>(a.getMemorySpace())) {
        auto lhs = mma.getA().getDefiningOp<ttng::TMEMAllocOp>();
        if (!lhs || !lhs.getSrc() || lhs.getToken() || !lhs->hasOneUse() ||
            a.getMutableMemory() || !lhs->getDiscardableAttrs().empty() ||
            a.getElementType().getIntOrFloatBitWidth() != 16 ||
            !preferFpSanHalfProducts(mma->getParentOfType<ModuleOp>()))
          return {};
      }
      hasLoopMma |= top(user) != user;
    } else if (auto mma = dyn_cast<ttng::TCGen5MMAScaledOp>(user)) {
      if (!allowScaled || mma->hasAttr("tti.fpsan_probability_a") ||
          mma->hasAttr("tti.fpsan_probability_b") || mma.getD() != d ||
          mma.getAccDep() || mma.getToken() ||
          !matchPattern(mma.getPred(), m_One()))
        return {};
      hasLoopMma |= top(user) != user;
    } else {
      return {};
    }
    accesses.push_back(user);
  }
  if (!hasLoopMma)
    return {};
  llvm::sort(accesses, [&](Operation *a, Operation *b) {
    if (top(a) == top(b))
      return a->isBeforeInBlock(b);
    return top(a)->isBeforeInBlock(top(b));
  });
  if (!isa<ttng::TMEMStoreOp>(accesses.front()) ||
      accesses.front()->getBlock() != block)
    return {};
  return accesses;
}

static void promoteMmaAccumulator(PatternRewriter &rw, ttng::TMEMAllocOp alloc,
                                  ArrayRef<Operation *> accesses,
                                  const DenseSet<Value> &embedded,
                                  bool allowStaging) {
  auto dTy = alloc.getResult().getType();
  int64_t m = dTy.getShape()[0], n = dTy.getShape()[1];
  int warps = ttg::lookupNumWarps(alloc->getParentRegion());
  if (!canUseI8MmaTile(m, n, warps) ||
      m * n > ttng::getContextualMaxNReg(alloc) * 32 * warps / 2)
    return;
  // Keep narrow peeled dots tiled to avoid duplicating the product expansion.
  for (auto *access : accesses) {
    auto mma = dyn_cast<ttng::TCGen5MMAOp>(access);
    // Restaging a register-backed TMEM operand needs a new shared buffer.
    if (!allowStaging && mma && mma.getA().getDefiningOp<ttng::TMEMAllocOp>())
      return;
    if (mma && mma->getBlock() == alloc->getBlock() &&
        m * n <= 64 * 32 * warps &&
        mma.getA().getType().getElementTypeBitWidth() == 16 &&
        mma.getB().getType().getElementTypeBitWidth() == 16)
      return;
  }
  auto layout = ttg::NvidiaMmaEncodingAttr::get(
      rw.getContext(), 2, 0, ttg::getMmaV2WarpsPerCTA({m, n}, warps),
      ttg::getCGALayout(dTy.getEncoding()),
      SmallVector<unsigned>{kI8MmaM, kI8MmaN});
  auto accTy = RankedTensorType::get({m, n}, rw.getI32Type(), layout);
  Value current;
  auto rewrite = [&](Operation *access) {
    rw.setInsertionPoint(access);
    auto loc = access->getLoc();
    if (auto store = dyn_cast<ttng::TMEMStoreOp>(access)) {
      current = ttg::ConvertLayoutOp::create(
          rw, loc, accTy, embedToInt(rw, loc, store.getSrc()));
      createGlobalScratchBarrier(rw, loc);
      rw.eraseOp(store);
      return;
    }
    if (auto load = dyn_cast<ttng::TMEMLoadOp>(access)) {
      auto ty = load.getResult().getType();
      Value bits = ttg::ConvertLayoutOp::create(
          rw, loc, ty.clone(rw.getI32Type()), current);
      createGlobalScratchBarrier(rw, loc);
      rw.replaceOp(load, unembedToFloat(rw, loc, bits, ty));
      return;
    }
    auto op = cast<ttng::TCGen5MMAOp>(access);
    auto aTy = op.getA().getType(), bTy = op.getB().getType();
    int64_t k = aTy.getShape()[1];
    MmaOperandSource a{
        Value(), op.getA(),
        RankedTensorType::get(aTy.getShape(), aTy.getElementType()), 1, m};
    MmaOperandSource b{
        Value(), op.getB(),
        RankedTensorType::get(bTy.getShape(), bTy.getElementType()), 1, k};
    if (auto lhs = op.getA().getDefiningOp<ttng::TMEMAllocOp>()) {
      op->getParentOfType<ModuleOp>()->setAttr("tti.fpsan_extra_mma_storage",
                                               rw.getUnitAttr());
      Value bits = embedToInt(rw, loc, lhs.getSrc());
      auto ty = cast<RankedTensorType>(bits.getType());
      auto enc = ttg::NVMMASharedEncodingAttr::get(
          rw.getContext(), ty.getShape(), ArrayRef<unsigned>{1, 0},
          ttg::getCGALayout(aTy.getEncoding()), ty.getElementType(), false);
      auto buf = ttg::MemDescType::get(
          ty.getShape(), ty.getElementType(), enc,
          ttg::SharedMemorySpaceAttr::get(rw.getContext()));
      a.sharedMemdesc = ttg::LocalAllocOp::create(rw, loc, buf, bits);
      a.tileType = ty;
      a.preEmbedded = true;
    } else
      embedSharedOperand(rw, a);
    embedSharedOperand(rw, b);
    createGlobalScratchBarrier(rw, loc);
    a.preEmbedded |= embedded.contains(op.getA());
    b.preEmbedded |= embedded.contains(op.getB());

    Value acc = arith::SelectOp::create(rw, loc, op.getUseD(), current,
                                        getIntConstantLike(rw, loc, accTy, 0));
    Value zero = arith::ConstantOp::create(rw, loc, rw.getI32IntegerAttr(0));
    Value result = emitByteLoop(rw, loc, a, b, {}, zero, zero, k, layout,
                                rw.getI32Type(), acc);
    fenceEmulatedSharedReads(rw, op);
    createGlobalScratchBarrier(rw, loc);
    for (auto [barrier, pred] :
         llvm::zip(op.getBarriers(), op.getBarrierPreds()))
      createSynchronousCompletionArrive(rw, loc, barrier, pred);

    current = result;
    rw.eraseOp(op);
  };
  while (!accesses.empty()) {
    Operation *first = accesses.front();
    if (first->getBlock() == alloc->getBlock()) {
      rewrite(first);
      accesses = accesses.drop_front();
      continue;
    }
    auto old = cast<scf::ForOp>(first->getParentOp());
    rw.setInsertionPoint(old);
    auto loop = addIterArgsToLoop(rw, old, current);
    current = loop.getRegionIterArgs().back();
    while (!accesses.empty() &&
           accesses.front()->getBlock() == loop.getBody()) {
      rewrite(accesses.front());
      accesses = accesses.drop_front();
    }
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    rw.modifyOpInPlace(yield,
                       [&] { yield.getResultsMutable().append(current); });
    current = loop.getResults().back();
  }
  rw.eraseOp(alloc);
}

// Publish the cooperative stores to D before signaling completion.
static void finishMma(PatternRewriter &rw, ttng::MMAv5OpInterface op,
                      bool cluster) {
  auto loc = op.getLoc();
  fenceEmulatedSharedReads(rw, op);
  createGlobalScratchBarrier(rw, loc, cluster);
  for (auto [barrier, enabled] :
       llvm::zip(op.getCompletionBarriers(), op.getCompletionBarrierPreds())) {
    Value pred = arith::AndIOp::create(rw, loc, op.getPredicate(), enabled);
    createSynchronousCompletionArrive(rw, loc, barrier, pred);
  }
  if (!op.getToken()) {
    rw.eraseOp(op);
    return;
  }
  SmallVector<Value> deps;
  if (op.getAccDep())
    deps.push_back(op.getAccDep());
  rw.replaceOp(op, createAsyncToken(rw, loc, deps));
}

struct TCGen5MMAPattern : public OpRewritePattern<ttng::TCGen5MMAOp> {
  TCGen5MMAPattern(MLIRContext *ctx, TmemScratchManager *scratch)
      : OpRewritePattern(ctx), scratch(scratch) {}

  LogicalResult matchAndRewrite(ttng::TCGen5MMAOp op,
                                PatternRewriter &rewriter) const override {
    if (scratch->isNative(op.getD()))
      return failure();
    return rewrite(op, rewriter, false, false);
  }

  LogicalResult rewrite(ttng::TCGen5MMAOp op, PatternRewriter &rewriter,
                        bool embeddedA, bool embeddedB) const {
    auto aMemTy = cast<ttg::MemDescType>(op.getA().getType());
    auto bMemTy = cast<ttg::MemDescType>(op.getB().getType());
    auto dMemTy = cast<ttg::MemDescType>(op.getD().getType());

    auto kind = getFpSanMmaKind(op);
    if (kind == FpSanMmaKind::Integer)
      return failure();
    if (kind == FpSanMmaKind::Mixed)
      return emitFpSanUnsupported(op.getOperation());

    auto scope = getScratchScopeRegion(op);
    auto dInfo = scratch->getOrCreate(op.getD(), rewriter, scope);
    if (!dInfo || dInfo->scaleSourceType)
      return emitFpSanCodegenError(op.getOperation());

    auto loc = op.getLoc();

    bool aIsTmem = isa<ttng::TensorMemorySpaceAttr>(aMemTy.getMemorySpace());
    bool bIsTmem = isa<ttng::TensorMemorySpaceAttr>(bMemTy.getMemorySpace());

    if ((aIsTmem && aMemTy.getRank() != 2) ||
        (bIsTmem && bMemTy.getRank() != 2) || dMemTy.getRank() != 2)
      return emitFpSanUnsupported(op.getOperation());

    auto aShape = aMemTy.getShape();
    auto bShape = bMemTy.getShape();
    if (aShape.size() != 2 || bShape.size() != 2)
      return emitFpSanInvariantError(op.getOperation());
    if (aShape[1] != bShape[0])
      return emitFpSanInvariantError(op.getOperation());
    int64_t m = aShape[0];
    int64_t k = aShape[1];
    int64_t n = bShape[1];

    auto *ctx = rewriter.getContext();
    auto accElem =
        IntegerType::get(ctx, dMemTy.getElementType().getIntOrFloatBitWidth());
    Value useDInt =
        arith::ExtUIOp::create(rewriter, loc, accElem, op.getUseD());
    Value predInt =
        arith::ExtUIOp::create(rewriter, loc, accElem, op.getPred());

    rewriter.setInsertionPoint(op);
    auto [tileM, tileN] =
        getMmaEmulationTileShape(rewriter, op.getOperation(), m, n, k, accElem);
    auto accTileLayout =
        getOptimizedBlockedEncoding(rewriter, {tileM, tileN}, accElem);
    auto accTileTy =
        RankedTensorType::get({tileM, tileN}, accElem, accTileLayout);
    Type aTileElem = aIsTmem
                         ? getScratchStorageElementType(aMemTy.getElementType())
                         : aMemTy.getElementType();
    auto aTileLayout =
        getOptimizedBlockedEncoding(rewriter, {tileM, k}, aTileElem);
    auto aTileTy = RankedTensorType::get({tileM, k}, aTileElem, aTileLayout);
    Type bTileElem = bIsTmem
                         ? getScratchStorageElementType(bMemTy.getElementType())
                         : bMemTy.getElementType();
    auto bTileLayout =
        getOptimizedBlockedEncoding(rewriter, {k, tileN}, bTileElem);
    auto bTileTy = RankedTensorType::get({k, tileN}, bTileElem, bTileLayout);

    auto aSource = createMmaOperandSource(rewriter, *scratch, op.getA(),
                                          aIsTmem, aTileTy, scope,
                                          /*rowStride=*/1, /*stride=*/m);
    auto bSource = createMmaOperandSource(rewriter, *scratch, op.getB(),
                                          bIsTmem, bTileTy, scope,
                                          /*rowStride=*/1, /*stride=*/k);
    if (!aSource || !bSource)
      return emitFpSanCodegenError(op.getOperation());
    if (failed(setProbabilityFormats(
            op, aMemTy.getElementType(), bMemTy.getElementType(),
            dMemTy.getElementType(), *aSource, *bSource)))
      return failure();

    embedSharedOperand(rewriter, *aSource);
    embedSharedOperand(rewriter, *bSource);

    aSource->preEmbedded |= embeddedA;
    bSource->preEmbedded |= embeddedB;
    // TMEM and D scratch are written cooperatively. In two-CTA mode, the
    // cluster barrier also makes both CTAs' shared operands visible before the
    // first direct load.
    createGlobalScratchBarrier(rewriter, loc,
                               scratch->usesSharedClusterState());

    auto mLoop = emitMmaEmulationLoops(
        rewriter, loc, *aSource, *bSource, dInfo->ptr, m, n, k, tileM, tileN,
        accTileTy, accTileLayout, accElem, useDInt, predInt,
        /*dStride=*/dInfo->tensorType.getShape().front());
    if (!mLoop)
      return emitFpSanUnsupported(op.getOperation());
    rewriter.setInsertionPointAfter(*mLoop);

    finishMma(rewriter, op, scratch->usesSharedClusterState());
    return success();
  }

private:
  TmemScratchManager *scratch;
};

struct TCGen5MMAScaledPattern
    : public OpRewritePattern<ttng::TCGen5MMAScaledOp> {
  TCGen5MMAScaledPattern(MLIRContext *ctx, TmemScratchManager *scratch)
      : OpRewritePattern(ctx), scratch(scratch) {}

  LogicalResult matchAndRewrite(ttng::TCGen5MMAScaledOp op,
                                PatternRewriter &rewriter) const override {
    auto aMemTy = cast<ttg::MemDescType>(op.getA().getType());
    auto bMemTy = cast<ttg::MemDescType>(op.getB().getType());
    auto dMemTy = cast<ttg::MemDescType>(op.getD().getType());
    auto aScaleMemTy = cast<ttg::MemDescType>(op.getAScale().getType());
    auto bScaleMemTy = cast<ttg::MemDescType>(op.getBScale().getType());

    bool aIsTmem = isa<ttng::TensorMemorySpaceAttr>(aMemTy.getMemorySpace());
    bool bIsTmem = isa<ttng::TensorMemorySpaceAttr>(bMemTy.getMemorySpace());

    if ((aIsTmem && aMemTy.getRank() != 2) ||
        (bIsTmem && bMemTy.getRank() != 2) || (aScaleMemTy.getRank() != 2) ||
        (bScaleMemTy.getRank() != 2) || dMemTy.getRank() != 2) {
      return emitFpSanUnsupported(op.getOperation());
    }

    auto aShape = aMemTy.getShape();
    auto bShape = bMemTy.getShape();
    auto dShape = dMemTy.getShape();
    auto aScaleShape = aScaleMemTy.getShape();
    auto bScaleShape = bScaleMemTy.getShape();
    if (aShape.size() != 2 || bShape.size() != 2 || dShape.size() != 2 ||
        aScaleShape.size() != 2 || bScaleShape.size() != 2)
      return emitFpSanInvariantError(op.getOperation());

    int64_t m = dShape[0];
    int64_t n = dShape[1];
    int64_t aPackedK = aShape[1];
    int64_t bPackedK = bShape[0];
    int64_t aKPackFactor = 1;
    int64_t bKPackFactor = 1;
    if (op.getAType() == tt::ScaleDotElemType::E2M1) {
      if (op.getBlockK() == aPackedK * 2) {
        aKPackFactor = 2;
      } else {
        return emitFpSanInvariantError(op.getOperation());
      }
    }
    if (op.getBType() == tt::ScaleDotElemType::E2M1) {
      if (op.getBlockK() == bPackedK * 2) {
        bKPackFactor = 2;
      } else {
        return emitFpSanInvariantError(op.getOperation());
      }
    }

    int64_t k = aPackedK * aKPackFactor;
    if (aShape[0] != m || bShape[1] != n || k != bPackedK * bKPackFactor)
      return emitFpSanInvariantError(op.getOperation());

    auto deduceScaleFactor = [&](ArrayRef<int64_t> scaleShape,
                                 int64_t rows) -> std::optional<int64_t> {
      if (scaleShape[0] != rows || scaleShape[1] <= 0 ||
          (k % scaleShape[1]) != 0)
        return std::nullopt;
      return k / scaleShape[1];
    };
    auto aScaleFactor = deduceScaleFactor(aScaleShape, m);
    auto bScaleFactor = deduceScaleFactor(bScaleShape, n);
    if (!aScaleFactor || !bScaleFactor)
      return emitFpSanInvariantError(op.getOperation());

    auto scope = getScratchScopeRegion(op);
    auto dInfo = scratch->getOrCreate(op.getD(), rewriter, scope);
    if (!dInfo || dInfo->scaleSourceType)
      return emitFpSanCodegenError(op.getOperation());

    auto loc = op.getLoc();
    auto *ctx = rewriter.getContext();
    auto accElem =
        IntegerType::get(ctx, dMemTy.getElementType().getIntOrFloatBitWidth());
    Value useDInt =
        arith::ExtUIOp::create(rewriter, loc, accElem, op.getUseD());
    Value predInt =
        arith::ExtUIOp::create(rewriter, loc, accElem, op.getPred());

    rewriter.setInsertionPoint(op);
    auto aScaleScratch = scratch->getOrCreate(op.getAScale(), rewriter, scope);
    if (!aScaleScratch)
      return emitFpSanCodegenError(op.getOperation());
    auto bScaleScratch = scratch->getOrCreate(op.getBScale(), rewriter, scope);
    if (!bScaleScratch)
      return emitFpSanCodegenError(op.getOperation());

    auto [tileM, tileN] =
        getMmaEmulationTileShape(rewriter, op.getOperation(), m, n, k, accElem);

    auto accTileLayout = getOptimizedBlockedEncoding(rewriter, {tileM, tileN},
                                                     dMemTy.getElementType());
    auto accTileTy = RankedTensorType::get(
        {tileM, tileN}, dMemTy.getElementType(), accTileLayout);
    auto aTileLayout = getOptimizedBlockedEncoding(rewriter, {tileM, aPackedK},
                                                   aMemTy.getElementType());
    auto aTileTy = RankedTensorType::get({tileM, aPackedK},
                                         aMemTy.getElementType(), aTileLayout);
    auto bTileLayout = getOptimizedBlockedEncoding(rewriter, {bPackedK, tileN},
                                                   bMemTy.getElementType());
    auto bTileTy = RankedTensorType::get({bPackedK, tileN},
                                         bMemTy.getElementType(), bTileLayout);

    auto aSource = createMmaOperandSource(rewriter, *scratch, op.getA(),
                                          aIsTmem, aTileTy, scope,
                                          /*rowStride=*/1, /*stride=*/m);
    auto bSource = createMmaOperandSource(rewriter, *scratch, op.getB(),
                                          bIsTmem, bTileTy, scope,
                                          /*rowStride=*/1, /*stride=*/bPackedK);
    if (!aSource || !bSource)
      return emitFpSanCodegenError(op.getOperation());
    if (failed(setProbabilityFormats(
            op, aMemTy.getElementType(), bMemTy.getElementType(),
            dMemTy.getElementType(), *aSource, *bSource)))
      return failure();

    DotScaleConfig scale;
    scale.aElemType = op.getAType();
    scale.bElemType = op.getBType();
    scale.computeElem = getDotScaledComputeFloatType(rewriter, scale.aElemType,
                                                     scale.bElemType);
    // E8M0 127 is one in both compute formats and maps to payload one.
    scale.aScalePtr = aScaleScratch->ptr;
    scale.bScalePtr = bScaleScratch->ptr;
    scale.aScaleTileTy = RankedTensorType::get(
        {tileM, 1}, aScaleMemTy.getElementType(), accTileLayout);
    scale.bScaleTileTy = RankedTensorType::get(
        {1, tileN}, bScaleMemTy.getElementType(), accTileLayout);
    scale.aScaleStride = aScaleShape[0];
    scale.bScaleStride = bScaleShape[0];
    scale.aKPackFactor = aKPackFactor;
    scale.bKPackFactor = bKPackFactor;
    scale.aScaleFactor = *aScaleFactor;
    scale.bScaleFactor = *bScaleFactor;

    if (getDotScaledStorageFloatType(rewriter, scale.aElemType))
      embedSharedOperand(rewriter, *aSource);
    if (getDotScaledStorageFloatType(rewriter, scale.bElemType))
      embedSharedOperand(rewriter, *bSource);

    // TMEM scales and D scratch are written cooperatively. In two-CTA mode,
    // rendezvous before either CTA directly reads the shared operands.
    createGlobalScratchBarrier(rewriter, loc,
                               scratch->usesSharedClusterState());

    auto mLoop = emitMmaEmulationLoops(
        rewriter, loc, *aSource, *bSource, dInfo->ptr, m, n, k, tileM, tileN,
        accTileTy, accTileLayout, accElem, useDInt, predInt,
        /*dStride=*/dInfo->tensorType.getShape().front(), scale);
    if (!mLoop)
      return emitFpSanUnsupported(op.getOperation());
    rewriter.setInsertionPointAfter(*mLoop);

    finishMma(rewriter, op, scratch->usesSharedClusterState());
    return success();
  }

private:
  TmemScratchManager *scratch;
};

template <typename OpTy> struct UnaryPattern : public OpRewritePattern<OpTy> {
  UnaryPattern(MLIRContext *context, UnaryOpId unaryOpId)
      : OpRewritePattern<OpTy>(context), unaryOpId(unaryOpId) {}

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (!isFloatLike(op.getType()))
      return failure();
    rewriter.replaceOp(op, fpsanUnaryTagged(rewriter, op.getLoc(),
                                            op.getOperand(), unaryOpId));
    return success();
  }

private:
  UnaryOpId unaryOpId;
};

bool hasFp32Signature(tt::ExternElementwiseOp op, unsigned arity) {
  if (op.getNumOperands() != arity ||
      !getElementTypeOrSelf(op.getType()).isF32())
    return false;
  return llvm::all_of(op.getOperandTypes(), [](Type type) {
    return getElementTypeOrSelf(type).isF32();
  });
}

using KnownExternTransform =
    std::function<Value(PatternRewriter &, tt::ExternElementwiseOp)>;
using UnaryExternTransform =
    std::function<Value(PatternRewriter &, Location, Value)>;
using BinaryExternTransform =
    std::function<Value(PatternRewriter &, Location, Value, Value)>;
using TernaryExternTransform =
    std::function<Value(PatternRewriter &, Location, Value, Value, Value)>;

KnownExternTransform makeUnaryExternTransform(UnaryExternTransform transform) {
  return [transform](PatternRewriter &rewriter, tt::ExternElementwiseOp op) {
    if (!hasFp32Signature(op, 1))
      return Value();
    return transform(rewriter, op.getLoc(), op.getOperand(0));
  };
}

KnownExternTransform makeTaggedUnaryExternTransform(UnaryOpId opId) {
  return [opId](PatternRewriter &rewriter, tt::ExternElementwiseOp op) {
    if (!hasFp32Signature(op, 1))
      return Value();
    return fpsanUnaryTagged(rewriter, op.getLoc(), op.getOperand(0), opId);
  };
}

KnownExternTransform
makeBinaryExternTransform(BinaryExternTransform transform) {
  return [transform](PatternRewriter &rewriter, tt::ExternElementwiseOp op) {
    if (!hasFp32Signature(op, 2))
      return Value();
    return transform(rewriter, op.getLoc(), op.getOperand(0), op.getOperand(1));
  };
}

KnownExternTransform
makeTernaryExternTransform(TernaryExternTransform transform) {
  return [transform](PatternRewriter &rewriter, tt::ExternElementwiseOp op) {
    if (!hasFp32Signature(op, 3))
      return Value();
    return transform(rewriter, op.getLoc(), op.getOperand(0), op.getOperand(1),
                     op.getOperand(2));
  };
}

std::optional<KnownExternTransform> getKnownExtern(StringRef symbol) {
  return llvm::StringSwitch<std::optional<KnownExternTransform>>(symbol)
      .Case("__nv_fast_expf", makeUnaryExternTransform(fpsanExp))
      .Case("__nv_expf", makeUnaryExternTransform(fpsanExp))
      .Case("__nv_exp2f", makeUnaryExternTransform(fpsanExp2))
      .Case("__nv_logf", makeTaggedUnaryExternTransform(UnaryOpId::Log))
      .Case("__nv_log2f", makeTaggedUnaryExternTransform(UnaryOpId::Log2))
      .Case("__nv_cosf", makeUnaryExternTransform(fpsanCos))
      .Case("__nv_sinf", makeUnaryExternTransform(fpsanSin))
      .Case("__nv_rsqrtf", makeTaggedUnaryExternTransform(UnaryOpId::Rsqrt))
      .Case("__nv_erff", makeTaggedUnaryExternTransform(UnaryOpId::Erf))
      .Case("__nv_floorf", makeTaggedUnaryExternTransform(UnaryOpId::Floor))
      .Case("__nv_ceilf", makeTaggedUnaryExternTransform(UnaryOpId::Ceil))
      .Case("__nv_fsqrt_rn",
            makeTaggedUnaryExternTransform(UnaryOpId::PreciseSqrt))
      .Case("__nv_fdiv_rn", makeBinaryExternTransform(fpsanFDiv))
      .Case("__nv_fmaf", makeTernaryExternTransform(fpsanFma))
      .Default(std::nullopt);
}

struct ExternElementwisePattern
    : public OpRewritePattern<tt::ExternElementwiseOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::ExternElementwiseOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getPure() || !isFloatLike(op.getType()) ||
        op.getNumOperands() == 0 || !hasNumericOperands(op.getOperands()))
      return failure();

    Value result;
    // FPSan models the intended operation, so aliases may intentionally ignore
    // backend details such as flushing subnormal inputs or outputs to zero.
    if (auto transform = getKnownExtern(op.getSymbol()))
      result = (*transform)(rewriter, op);
    if (!result) {
      uint64_t hash = stableStringHash(op.getSymbol());
      result = fpsanVariadicTagged(rewriter, op.getLoc(), op.getOperands(),
                                   op.getType(), hash);
    }
    if (!result)
      return emitFpSanCodegenError(op.getOperation());
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct ElementwiseInlineAsmPattern
    : public OpRewritePattern<tt::ElementwiseInlineAsmOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tt::ElementwiseInlineAsmOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getPure() || op.getNumOperands() == 0 || op.getNumResults() == 0 ||
        !hasNumericOperands(op.getOperands()) ||
        !llvm::all_of(op.getResultTypes(), isFloatLike))
      return failure();

    uint64_t hash = stableStringHash(op.getAsmString());
    SmallVector<Value> results;
    for (auto [resultIdx, resultTy] : llvm::enumerate(op.getResultTypes())) {
      Value result = fpsanVariadicTagged(
          rewriter, op.getLoc(), op.getOperands(), resultTy, hash ^ resultIdx);
      if (!result)
        return emitFpSanCodegenError(op.getOperation());
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

// These are the operands whose scratch storage the FPSan patterns resolve.
static SmallVector<Value> getFpSanTmemOperands(Operation *op) {
  if (auto load = dyn_cast<ttng::TMEMLoadOp>(op))
    return {load.getSrc()};
  if (auto store = dyn_cast<ttng::TMEMStoreOp>(op))
    return {store.getDst()};
  if (auto copy = dyn_cast<ttng::TMEMCopyOp>(op))
    return {copy.getDst()};
  if (auto mma = dyn_cast<ttng::TCGen5MMAOp>(op)) {
    if (getFpSanMmaKind(mma) == FpSanMmaKind::Floating)
      return {mma.getA(), mma.getB(), mma.getD()};
  }
  if (auto mma = dyn_cast<ttng::TCGen5MMAScaledOp>(op))
    return {mma.getA(), mma.getB(), mma.getD(), mma.getAScale(),
            mma.getBScale()};
  return {};
}

struct FpSanInliningRequirement {
  Operation *cause;
  StringRef reason;
};

using FpSanCallsRequiringInlining =
    SmallVector<std::pair<tt::CallOp, FpSanInliningRequirement>>;

static FpSanCallsRequiringInlining
getFpSanCallsRequiringInlining(ModuleOp module) {
  DenseMap<Operation *, FpSanInliningRequirement> functions;
  DenseMap<Operation *, FpSanInliningRequirement> producers;
  bool sharedClusterState = ttg::lookupNumCTAs(module) > 1;

  module.walk([&](Operation *op) {
    auto operands = getFpSanTmemOperands(op);
    for (Value operand : operands) {
      auto type = cast<ttg::MemDescType>(operand.getType());
      if (!isa<ttng::TensorMemorySpaceAttr>(type.getMemorySpace()))
        continue;
      Value origin = operand;
      while (Value source = getFpSanTmemSource(origin))
        origin = source;
      if (auto arg = dyn_cast<BlockArgument>(origin)) {
        if (auto function = dyn_cast<tt::FuncOp>(arg.getOwner()->getParentOp());
            function && arg.getOwner()->isEntryBlock())
          functions.try_emplace(
              function, FpSanInliningRequirement{
                            op, "FPSan needs the allocation behind this tensor "
                                "memory argument"});
      } else if (auto call = origin.getDefiningOp<tt::CallOp>()) {
        producers.try_emplace(
            call,
            FpSanInliningRequirement{
                op, "FPSan needs the allocation behind this tensor memory "
                    "call result"});
      }
    }

    auto function = op->getParentOfType<tt::FuncOp>();
    if (!function || function.isPublic())
      return;
    if (isa<ttg::WarpSpecializeOp>(op))
      functions.try_emplace(
          function, FpSanInliningRequirement{
                        op, "warp specialization requires kernel context"});
    // A callee receives a per-CTA scratch base, not the cluster base needed by
    // TMEM emulation. Its generated cluster barriers also need kernel context.
    if (sharedClusterState &&
        (!operands.empty() || isa<ttng::TCGen5CommitOp>(op)))
      functions.try_emplace(
          function, FpSanInliningRequirement{
                        op, "FPSan cluster scratch and barriers require kernel "
                            "context"});
  });

  FpSanCallsRequiringInlining calls;
  module.walk([&](tt::CallOp call) {
    auto producer = producers.find(call);
    if (producer != producers.end()) {
      calls.emplace_back(call, producer->second);
      return;
    }
    auto function = functions.find(call.resolveCallable());
    if (function != functions.end())
      calls.emplace_back(call, function->second);
  });
  return calls;
}

// A statically unrolled MMA pipeline is cheap to issue in hardware, but
// expands to a complete software matrix multiply at every step under FPSan.
// Share that code across iterations. Only constants and descriptor views
// can move across steps. Keep every wait and commit in its original order.
static bool canShareMma(ArrayRef<Operation *> steps) {
  auto *first = steps.front();
  return llvm::all_of(steps, [&](Operation *op) {
    auto sameOperand = [](Value a, Value b) -> LogicalResult {
      if (a.getType() != b.getType())
        return failure();
      if (a == b || isa<IntegerType>(a.getType()))
        return success();
      auto x = a.getDefiningOp<ttg::MemDescIndexOp>();
      auto y = b.getDefiningOp<ttg::MemDescIndexOp>();
      return success(x && y && x.getSrc() == y.getSrc() &&
                     x.getIndex().getType() == y.getIndex().getType());
    };
    return op->use_empty() && OperationEquivalence::isEquivalentTo(
                                  first, op, sameOperand, nullptr,
                                  OperationEquivalence::IgnoreLocations);
  });
}

static void emitSharedMma(OpBuilder &b, ArrayRef<Value> matches,
                          ArrayRef<Operation *> steps) {
  auto loc = b.getFusedLoc(
      llvm::map_to_vector(steps, [](Operation *op) { return op->getLoc(); }));
  SmallVector<Value> operands;
  for (unsigned i = 0; i < steps.front()->getNumOperands(); ++i) {
    auto values = llvm::map_to_vector(
        steps, [i](Operation *op) { return op->getOperand(i); });
    Value first = values.front();
    if (llvm::all_equal(values)) {
      operands.push_back(first);
      continue;
    }
    // Select the stage index, never the descriptor itself. The scratch
    // allocator must still be able to identify the underlying allocation.
    auto view = first.getDefiningOp<ttg::MemDescIndexOp>();
    if (view)
      for (Value &v : values)
        v = v.getDefiningOp<ttg::MemDescIndexOp>().getIndex();
    Value selected = values.back();
    for (auto [match, value] :
         llvm::reverse(llvm::zip_equal(matches, ArrayRef(values).drop_back())))
      selected = arith::SelectOp::create(b, loc, match, value, selected);
    if (view)
      selected = ttg::MemDescIndexOp::create(b, loc, view.getType(),
                                             view.getSrc(), selected);
    operands.push_back(selected);
  }
  Operation *mma = b.clone(*steps.front());
  mma->setOperands(operands);
  mma->setLoc(loc);
}

// Only the MMAs are shared. Synchronization before the first and after
// the last MMA stays in place. Move each intervening group to the end
// of the iteration that issued it.
static void rollMmaPartition(Region &region) {
  SmallVector<Operation *> mmas;
  SmallVector<SmallVector<Operation *>> after;
  for (Operation &op : region.front().without_terminator()) {
    if (isa<ttg::MemDescIndexOp, arith::ConstantOp>(op))
      continue;
    if (auto mma = dyn_cast<ttng::MMAv5OpInterface>(op)) {
      if (!isa<ttng::TCGen5MMAOp, ttng::TCGen5MMAScaledOp>(op) ||
          !isa<FloatType>(mma.getAccumulator().getType().getElementType()))
        return;
      mmas.push_back(&op);
      after.emplace_back();
      continue;
    }
    if (!isa<ttng::WaitBarrierOp, ttng::TCGen5CommitOp>(op))
      return;
    if (!after.empty())
      after.back().push_back(&op);
  }
  // Amortize loop control and stage selection over several emulations.
  if (mmas.size() < 4 || !canShareMma(mmas))
    return;

  OpBuilder b(mmas.back());
  Location loc = mmas.front()->getLoc();
  auto constant = [&](int i) {
    return arith::ConstantIntOp::create(b, loc, i, 32);
  };
  auto loop = scf::ForOp::create(b, loc, constant(0), constant(mmas.size()),
                                 constant(1));
  b.setInsertionPointToStart(loop.getBody());
  SmallVector<Value> matches;
  // The final iteration is the default arm of the operand selects.
  for (unsigned i = 0; i + 1 < mmas.size(); ++i)
    matches.push_back(arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::eq, loop.getInductionVar(), constant(i)));
  emitSharedMma(b, matches, mmas);
  for (auto [match, group] : llvm::zip_equal(matches, llvm::drop_end(after))) {
    if (group.empty())
      continue;
    auto cond = scf::IfOp::create(b, loc, match, false);
    for (auto *op : group)
      op->moveBefore(cond.thenBlock()->getTerminator());
  }
  for (auto *mma : mmas)
    mma->erase();
}

static bool isMmaPartitionControl(Operation *op) {
  return isa<arith::ArithDialect>(op->getDialect()) ||
         isa<scf::ForOp, scf::IfOp, scf::WhileOp, scf::ConditionOp,
             scf::YieldOp, tt::GetProgramIdOp, tt::GetNumProgramsOp,
             ttg::WarpReturnOp, ttg::MemDescIndexOp, ttg::MemDescTransOp,
             ttg::MemDescReshapeOp, ttng::TMEMAllocOp, ttng::TMEMCopyOp,
             ttng::WaitBarrierOp>(op);
}

// A warp that only issues tcgen05 instructions becomes a software matrix
// multiply under FPSan. Its original warp and register budgets are a poor
// fit for the integer tiles. Distribute that work before choosing layouts.
static bool canWidenMmaPartition(Region &region) {
  auto tensor = [](Type t) { return isa<RankedTensorType>(t); };
  if (llvm::any_of(region.getArgumentTypes(), tensor))
    return false;
  bool emulatesMma = false;
  auto result = region.walk([&](Operation *op) {
    // The original warp count is part of every distributed tensor layout.
    if (llvm::any_of(op->getOperandTypes(), tensor) ||
        llvm::any_of(op->getResultTypes(), tensor))
      return WalkResult::interrupt();
    if (auto mma = dyn_cast<ttng::MMAv5OpInterface>(op)) {
      if (!isa<ttng::TCGen5MMAOp, ttng::TCGen5MMAScaledOp>(op))
        return WalkResult::interrupt();
      if (auto plain = dyn_cast<ttng::TCGen5MMAOp>(op);
          plain && getFpSanMmaKind(plain) != FpSanMmaKind::Floating)
        return WalkResult::interrupt();
      auto shape = mma.getAccumulator().getType().getShape();
      if (shape.size() != 2 || shape[0] < 64 || shape[1] < 64)
        return WalkResult::interrupt();
      emulatesMma = true;
      return WalkResult::advance();
    }
    // Only uniform control flow, descriptor views and synchronization with
    // warp-count-independent effects may accompany the emulated operations.
    if (isMmaPartitionControl(op) ||
        isa<ttg::MemDescReinterpretOp, ttng::TCGen5CommitOp>(op))
      return WalkResult::advance();
    return WalkResult::interrupt();
  });
  return emulatesMma && !result.wasInterrupted();
}

static ttng::TMEMAllocOp getCapturedAlloc(Value value) {
  while (Value src = getCaptureSource(value))
    value = src;
  return value.getDefiningOp<ttng::TMEMAllocOp>();
}

// A well-synchronized producer cannot recycle the source of an asynchronous
// tcgen05.cp before its completion is signaled. Forward that shared source
// to its sole reader only across descriptor views and waits. In particular,
// do not cross a commit, a release, or another write.
static ttng::TMEMCopyOp findScaleCopy(ttng::TCGen5MMAScaledOp mma,
                                      Value scale) {
  auto alloc = getCapturedAlloc(scale);
  if (!alloc || alloc.getSrc() || alloc.getToken())
    return {};
  ttng::TMEMCopyOp copy;
  if (!checkBufferUses(alloc.getResult(),
                       [&](OpOperand &use) {
                         if (use.get() != scale)
                           return false;
                         if (use.getOwner() == mma)
                           return true;
                         auto cp = dyn_cast<ttng::TMEMCopyOp>(use.getOwner());
                         if (!cp || copy || cp.getDst() != scale ||
                             (cp.getPred() &&
                              !matchPattern(cp.getPred(), m_One())))
                           return false;
                         copy = cp;
                         return true;
                       }) ||
      !copy || copy->getBlock() != mma->getBlock() ||
      !copy->isBeforeInBlock(mma))
    return {};
  auto src = copy.getSrc().getType(), dst = copy.getDst().getType();
  auto layout = ttg::getCGALayout(src.getEncoding());
  if (src.getRank() != 2 || src.getShape() != dst.getShape() ||
      src.getElementType() != dst.getElementType() ||
      layout != ttg::getCGALayout(dst.getEncoding()) ||
      layout.getCTASplitNum()[1] != 1)
    return {};
  for (Operation *op = copy->getNextNode(); op != mma; op = op->getNextNode())
    if (!isa<ttng::WaitBarrierOp, ttg::MemDescIndexOp, ttg::MemDescTransOp,
             ttg::MemDescReshapeOp, arith::ConstantOp>(op))
      return {};
  return copy;
}

// An intermediate D can be read legally only if there is a happens-before
// path from an iteration to that reader. Restrict readers to the default
// region. Then check that every notification sent by the reduction or by
// another worker stays among workers. The only way to order a read after
// an iteration is through the issuer leaving the loop, by which time the
// complete result must be visible. This does not depend on barrier phases.
static bool canDelayPublication(ttng::MMAv5OpInterface mma, Region &issuer) {
  auto loop = dyn_cast<scf::ForOp>(mma->getParentOp());
  if (!loop || !loop.isDefinedOutsideOfLoop(mma.getAccumulator()) ||
      !matchPattern(mma.getPredicate(), m_One()))
    return false;
  auto ws = mma->getParentOfType<ttg::WarpSpecializeOp>();
  Value root = getTmemRoot(mma.getAccumulator());
  auto d = root.getDefiningOp<ttng::TMEMAllocOp>();
  if (!d || d->hasAttr("tensor_memory_col_offset") ||
      d->hasAttr("tensor_memory_row_offset"))
    return false;
  auto reader = [&](OpOperand &use) {
    Operation *op = use.getOwner();
    if (op == mma.getOperation())
      return use.get() == mma.getAccumulator();
    return isa<ttng::TMEMLoadOp>(op) &&
           ws.getDefaultRegion().isAncestor(op->getParentRegion());
  };
  auto view = [](Operation *op) {
    return isa<ttg::MemDescIndexOp, ttng::TMEMSubSliceOp>(op);
  };
  if (!checkBufferUses(root, reader, view))
    return false;

  auto workers = ws.getPartitionRegions();
  auto privateBarrier = [&](Value value) {
    Value root = getTmemRoot(value);
    auto alloc = root.getDefiningOp<ttg::LocalAllocOp>();
    if (!alloc || alloc->hasAttr("allocation.offset"))
      return false;
    auto internal = [&](OpOperand &use) {
      Operation *op = use.getOwner();
      if (isa<ttng::InitBarrierOp, ttng::InvalBarrierOp, ttg::LocalDeallocOp>(
              op))
        return !ws->isAncestor(op);
      if (llvm::none_of(workers, [&](Region *r) {
            return r->isAncestor(op->getParentRegion());
          }))
        return false;
      if (auto wait = dyn_cast<ttng::WaitBarrierOp>(op))
        return wait.getAlloc() == use.get();
      if (auto copy = dyn_cast<ttng::AsyncTMACopyGlobalToLocalOp>(op))
        return copy.getBarrier() == use.get();
      if (auto expect = dyn_cast<ttng::BarrierExpectOp>(op))
        return expect.getAlloc() == use.get();
      return op == mma.getOperation() &&
             llvm::is_contained(mma.getCompletionBarriers(), use.get());
    };
    return checkBufferUses(root, internal, [](Operation *op) {
      return isa<ttg::MemDescIndexOp>(op);
    });
  };

  auto closed = [&](Operation *op) {
    if (op == mma.getOperation())
      return llvm::all_of(mma.getCompletionBarriers(), privateBarrier);
    if (auto copy = dyn_cast<ttng::AsyncTMACopyGlobalToLocalOp>(op))
      return privateBarrier(copy.getBarrier());
    if (auto expect = dyn_cast<ttng::BarrierExpectOp>(op))
      return privateBarrier(expect.getAlloc());
    return isMmaPartitionControl(op);
  };
  auto check = [&](Operation *op) {
    return closed(op) ? WalkResult::advance() : WalkResult::interrupt();
  };
  return !loop.walk(check).wasInterrupted() &&
         llvm::all_of(workers, [&](Region *r) {
           return r == &issuer || !r->walk(check).wasInterrupted();
         });
}

struct PartitionMma {
  ttng::MMAv5OpInterface op;
  ttng::TMEMCopyOp scale;
  bool delayPublication;
};

// Partition products publish to the same scratch buffer as software MMAs.
// They can be chosen independently. The backend checks the resulting
// allocation sizes, including the lifetime of any other TMEM allocations.
static SmallVector<PartitionMma> matchNativePartition(Region &region) {
  SmallVector<PartitionMma> plan;
  region.walk([&](ttng::MMAv5OpInterface mma) {
    if (mma->getParentOfType<ttg::WarpSpecializeOp>() !=
            region.getParentOfType<ttg::WarpSpecializeOp>() ||
        mma->hasAttr("tti.fpsan_probability_a") ||
        mma->hasAttr("tti.fpsan_probability_b"))
      return;
    bool lhsUnit = false;
    ttng::TMEMCopyOp copy;
    if (auto scaled = dyn_cast<ttng::TCGen5MMAScaledOp>(mma.getOperation())) {
      auto unit = [](Value value) {
        auto alloc = getCapturedAlloc(value);
        return alloc && isUnitScale(alloc);
      };
      lhsUnit = unit(scaled.getAScale());
      if (lhsUnit == unit(scaled.getBScale()))
        return;
      copy = findScaleCopy(scaled,
                           lhsUnit ? scaled.getBScale() : scaled.getAScale());
      if (!copy)
        return;
    }
    if (supportsPartitionProducts(mma, lhsUnit))
      plan.push_back({mma, copy, canDelayPublication(mma, region)});
  });
  return plan;
}

// TMEM loads give each thread adjacent columns. Interleave groups of four
// so those threads can issue 128-bit scratch loads and stores. Decide once,
// before changing any users. Only captures, whole matrices and aligned
// column slices preserve the mapping without further offset adjustments.
static void interleaveAccumulators(ArrayRef<PartitionMma> plan,
                                   TmemScratchManager &scratch) {
  DenseSet<Operation *> writers;
  DenseSet<Value> roots;
  for (auto entry : plan) {
    writers.insert(entry.op.getOperation());
    roots.insert(getTmemRoot(entry.op.getAccumulator()));
  }
  auto isView = [](Operation *op) {
    if (auto index = dyn_cast<ttg::MemDescIndexOp>(op))
      return index.getSrc().getType().getRank() == 3 &&
             index.getType().getRank() == 2;
    auto slice = dyn_cast<ttng::TMEMSubSliceOp>(op);
    return slice && slice.getType().getRank() == 2 && slice.getDim() == 1 &&
           slice.getOffset() % columnsPerVector == 0 &&
           slice.getType().getShape().back() % columnsPerVector == 0;
  };
  for (Value root : roots) {
    auto alloc = root.getDefiningOp<ttng::TMEMAllocOp>();
    if (!alloc || alloc.getSrc())
      continue;
    auto type = alloc.getType();
    if ((type.getRank() != 2 && type.getRank() != 3) ||
        !type.getElementType().isF32() ||
        type.getShape().back() % columnsPerVector)
      continue;
    bool compatible = checkBufferUses(
        root,
        [&](OpOperand &use) {
          auto *op = use.getOwner();
          if (writers.contains(op))
            return cast<ttng::MMAv5OpInterface>(op).getAccumulator() ==
                   use.get();
          return isa<ttng::TMEMLoadOp, ttng::TMEMStoreOp>(op);
        },
        isView);
    if (compatible)
      scratch.interleaveColumns(root);
  }
}

static LogicalResult lowerPartitionMma(PatternRewriter &rw, PartitionMma plan,
                                       TmemScratchManager &scratch,
                                       SmallVectorImpl<Value> &native) {
  auto [mma, copy, delayPublication] = plan;
  auto loc = mma.getLoc();
  auto d =
      scratch.getOrCreate(mma.getAccumulator(), rw, getScratchScopeRegion(mma));
  if (!d || d->scaleSourceType)
    return emitFpSanCodegenError(mma);
  rw.setInsertionPoint(mma);
  auto scaled = dyn_cast<ttng::TCGen5MMAScaledOp>(mma.getOperation());
  Value aScale, bScale;
  if (copy) {
    if (copy.getDst() == scaled.getAScale())
      aScale = copy.getSrc();
    else
      bScale = ttg::MemDescTransOp::create(rw, loc, copy.getSrc(),
                                           ArrayRef<int32_t>{1, 0});
    rw.eraseOp(copy);
  }
  auto load = [&](bool lhs, Value offset, Value group,
                  RankedTensorType tile) -> Value {
    auto desc = lhs ? mma.getA() : mma.getB();
    if (!scaled) {
      Value width = arith::ConstantIntOp::create(
          rw, loc, tile.getShape()[lhs ? 1 : 0], 32);
      Value k = arith::MulIOp::create(rw, loc, group, width);
      auto type = tile.clone(desc.getType().getElementType());
      return embedToInt(rw, loc,
                        loadSharedTile(rw, loc, desc, type, lhs, offset, k));
    }
    Value scale;
    if (Value src = lhs ? aScale : bScale) {
      SmallVector<int64_t> shape(tile.getShape());
      shape[lhs ? 1 : 0] = 1;
      auto type =
          RankedTensorType::get(shape, rw.getI8Type(), tile.getEncoding());
      scale = loadSharedTile(rw, loc, src, type, lhs, offset, group);
    }
    return loadScaledPayload(rw, scaled, lhs, desc, offset, group, tile, scale);
  };
  auto store = [&](Value row, Value col, Value sum, Value useD) {
    auto type = cast<RankedTensorType>(sum.getType());
    int64_t stride = d->tensorType.getShape().front();
    int64_t group = scratch.columnGroup(mma.getAccumulator());
    if (group != 1)
      row = arith::MulIOp::create(
          rw, loc, row, arith::ConstantIntOp::create(rw, loc, group, 32));
    Value pitch = arith::ConstantIntOp::create(rw, loc, stride, 32);
    Value offset = arith::AddIOp::create(
        rw, loc, row, arith::MulIOp::create(rw, loc, col, pitch));
    Value ptr = tt::AddPtrOp::create(rw, loc, d->ptr.getType(), d->ptr, offset);
    Value old = loadScratchStrided2D(rw, loc, ptr, type, 1, stride, group);
    Value zeros = arith::ConstantOp::create(rw, loc, rw.getZeroAttr(type));
    Value seed = arith::SelectOp::create(rw, loc, useD, old, zeros);
    Value result = arith::AddIOp::create(rw, loc, seed, sum);
    storeScratchStrided2D(rw, loc, ptr, result, type, 1, stride,
                          /*ignoreCTA=*/false, group);
  };
  createGlobalScratchBarrier(rw, loc, scratch.usesSharedClusterState());
  if (!matchPattern(mma.getPredicate(), m_One())) {
    auto active = scf::IfOp::create(rw, loc, mma.getPredicate(), false);
    rw.setInsertionPointToStart(active.thenBlock());
  }
  llvm::append_range(
      native, emitPartitionProducts(rw, mma, delayPublication, load, store));
  rw.setInsertionPoint(mma);
  finishMma(rw, mma, scratch.usesSharedClusterState());
  return success();
}

static void widenMmaPartitions(ttg::WarpSpecializeOp ws, bool allowNative,
                               SmallVectorImpl<PartitionMma> &native) {
  auto mod = ws->getParentOfType<ModuleOp>();
  auto target = mod->getAttrOfType<StringAttr>(ttg::AttrTargetName);
  if (!target || target.getValue() != "cuda:103" || ws.getActualRegisters() ||
      ws.getWarpGroupStartIds() || ws->hasAttr("allocation.offset") ||
      mod->hasAttr("ttg.total-num-warps") ||
      mod->hasAttr(ttg::AttrMaxRegistersName))
    return;
  auto warps = llvm::to_vector(ws.getPartitionNumWarps());
  auto regs =
      llvm::to_vector(ws.getRequestedRegisters().value_or(ArrayRef<int32_t>{}));
  int total = ttg::lookupNumWarps(ws) + ws.getTotalPartitionWarps();
  for (auto [i, region] : llvm::enumerate(ws.getPartitionRegions())) {
    if (warps[i] == 4 && allowNative) {
      llvm::append_range(native, matchNativePartition(*region));
      continue;
    }
    if (warps[i] != 1 || !canWidenMmaPartition(*region))
      continue;
    auto plan = allowNative ? matchNativePartition(*region)
                            : SmallVector<PartitionMma>{};
    // One warp group issues native products. Two groups amortize the
    // software tile loop. Leave at least 96 registers per thread on average.
    int targetWarps = plan.empty() ? 8 : 4;
    if (total + targetWarps - 1 > 20)
      continue;
    llvm::append_range(native, plan);
    warps[i] = targetWarps;
    total += targetWarps - 1;
    // The original issuer generally asks for the minimum. Reserve room
    // for the emulated operands and accumulators during register balancing.
    if (!regs.empty())
      regs[i] = std::max(regs[i], 144);
    // All participating warps must finish a wait before a later arrival
    // can let the producer reuse the barrier.
    region->walk([](ttng::WaitBarrierOp wait) {
      OpBuilder builder(wait);
      builder.setInsertionPointAfter(wait);
      ttg::BarrierOp::create(builder, wait.getLoc(), ttg::AddrSpace::Local);
    });
  }
  if (ArrayRef<int32_t>(warps) == ws.getPartitionNumWarps())
    return;
  ws.setPartitionNumWarps(warps);
  if (!regs.empty())
    ws.setRequestedRegisters(regs);
}

// Keep a single copy of the payload arithmetic in the loop. For large
// products, prefetch just the raw tiles. Giving the loads explicit latency
// leaves the MMA in the consumer stage, without peeling another copy.
static tt::LoadOp getDirectLoad(Value operand, scf::ForOp loop) {
  auto alloc = operand.getDefiningOp<ttg::LocalAllocOp>();
  if (!alloc || !alloc.getSrc() || !alloc->hasOneUse())
    return {};
  auto load = alloc.getSrc().getDefiningOp<tt::LoadOp>();
  if (!load || load->getBlock() != loop.getBody() || !load->hasOneUse() ||
      load.getIsVolatile())
    return {};
  return load;
}

static bool shouldPrefetch(ttng::TCGen5MMAOp dot, scf::ForOp loop) {
  auto a = dot.getA().getType(), b = dot.getB().getType();
  if (a.getRank() != 2 || b.getRank() != 2 || a.getShape()[0] != 128 ||
      b.getShape()[1] != 128 || a.getShape()[1] > 64 ||
      !(a.getElementType().isF16() || a.getElementType().isBF16()) ||
      b.getElementType() != a.getElementType())
    return false;
  // For short loops the extra shared-memory traffic brings little benefit.
  auto trips = loop.getStaticTripCount();
  return !trips ||
         trips->getLimitedValue(maxExactK + 1) * a.getShape()[1] > maxExactK;
}

struct PrepareFpSanPass
    : impl::TritonInstrumentPrepareFpSanBase<PrepareFpSanPass> {
  using impl::TritonInstrumentPrepareFpSanBase<
      PrepareFpSanPass>::TritonInstrumentPrepareFpSanBase;
  void runOnOperation() override {
    if (!preferFpSanHalfProducts(getOperation()) ||
        ttg::lookupNumCTAs(getOperation()) != 1)
      return;
    getOperation().walk([&](scf::ForOp loop) {
      if (loop->hasAttr(tt::kNumStagesAttrName) ||
          loop->hasAttr(tt::kWarpSpecializeAttrName))
        return;
      auto dots = loop.getOps<ttng::TCGen5MMAOp>();
      if (!llvm::hasSingleElement(dots))
        return;
      auto dot = *dots.begin();
      auto lhs = getDirectLoad(dot.getA(), loop);
      auto rhs = getDirectLoad(dot.getB(), loop);
      if (!isPlainFloatingMma(dot) || !lhs || !rhs)
        return;
      auto latency =
          tt::TritonDialect::getLoaded(getOperation())->getLatencyAttrHelper();
      if (llvm::any_of(*loop.getBody(), [&](Operation &op) {
            return bool(latency.getAttr(&op));
          }))
        return;
      Builder b(&getContext());
      if (defaultNumStages > 1 && shouldPrefetch(dot, loop)) {
        auto attr = b.getI32IntegerAttr(std::min(2, defaultNumStages - 1));
        latency.setAttr(lhs, attr);
        latency.setAttr(rhs, attr);
      } else {
        loop->setAttr(tt::kNumStagesAttrName, b.getI32IntegerAttr(1));
      }
    });
  }
};

// Gluon helpers can capture an entire pipeline even when they only compute
// indices. Drop unused private TMEM parameters so dead emulated allocations
// can be reclaimed before allocating native products. Keep the calls intact.
static void dropUnusedTmemArguments(ModuleOp mod) {
  for (auto fn : mod.getOps<tt::FuncOp>()) {
    if (!fn.isPrivate() || fn.isExternal())
      continue;
    llvm::BitVector unused(fn.getNumArguments());
    for (BlockArgument arg : fn.getArguments()) {
      auto type = dyn_cast<ttg::MemDescType>(arg.getType());
      if (type && isa<ttng::TensorMemorySpaceAttr>(type.getMemorySpace()) &&
          arg.use_empty())
        unused.set(arg.getArgNumber());
    }
    if (unused.none())
      continue;
    auto uses = SymbolTable::getSymbolUses(fn, mod);
    llvm::SmallSetVector<tt::CallOp, 4> calls;
    if (!uses || !llvm::all_of(*uses, [&](const SymbolTable::SymbolUse &use) {
          auto call = dyn_cast<tt::CallOp>(use.getUser());
          if (!call || call.getCalleeAttr() != use.getSymbolRef() ||
              SymbolTable::lookupNearestSymbolFrom(call,
                                                   call.getCalleeAttr()) != fn)
            return false;
          if (auto attrs = call.getArgAttrsAttr();
              attrs && attrs.size() != fn.getNumArguments())
            return false;
          calls.insert(call);
          return true;
        }))
      continue;
    if (failed(fn.eraseArguments(unused)))
      continue;
    for (tt::CallOp call : calls) {
      if (auto attrs = call.getArgAttrsAttr()) {
        SmallVector<Attribute> kept;
        for (auto [i, attr] : llvm::enumerate(attrs))
          if (!unused.test(i))
            kept.push_back(attr);
        call.setArgAttrsAttr(ArrayAttr::get(mod.getContext(), kept));
      }
      call->eraseOperands(unused);
    }
  }
}

class FpSanitizerPass
    : public impl::TritonInstrumentFpSanitizerBase<FpSanitizerPass> {
public:
  using impl::TritonInstrumentFpSanitizerBase<
      FpSanitizerPass>::TritonInstrumentFpSanitizerBase;

  void runOnOperation() override {
    dropUnusedTmemArguments(getOperation());
    auto calls = getFpSanCallsRequiringInlining(getOperation());
    for (auto [call, requirement] : calls) {
      auto diagnostic = call.emitOpError("must be inlined before FPSan");
      diagnostic.attachNote(requirement.cause->getLoc()) << requirement.reason;
    }
    if (!calls.empty()) {
      signalPassFailure();
      return;
    }

    bool fpSanErrorEmitted = false;
    ScopedDiagnosticHandler diagnosticHandler(
        &getContext(), [&](Diagnostic &diagnostic) {
          if (diagnostic.getSeverity() == DiagnosticSeverity::Error)
            fpSanErrorEmitted = true;
          return failure();
        });

    SmallVector<PartitionMma> partition;
    getOperation().walk([&](ttg::WarpSpecializeOp ws) {
      for (Region *region : ws.getPartitionRegions())
        rollMmaPartition(*region);
      widenMmaPartitions(ws, extraMmaStorage, partition);
    });
    bool twoCTAs = hasTwoCTAMma(getOperation());

    getOperation()->setAttr(ttng::AttrTwoCTAsName,
                            BoolAttr::get(&getContext(), twoCTAs));
    getOperation()->setAttr(kHomomorphicCastsAttr,
                            BoolAttr::get(&getContext(), homomorphicCasts));

    PatternRewriter rw(&getContext());
    DenseSet<Value> embedded;
    // Promotion can replace loops. Collect allocations before rewriting.
    SmallVector<ttng::TMEMAllocOp> allocs;
    getOperation().walk([&](ttng::TMEMAllocOp op) { allocs.push_back(op); });
    bool sharedClusterState = ttg::lookupNumCTAs(getOperation()) > 1;
    TmemScratchManager scratch(sharedClusterState);
    SmallVector<Value> native;
    interleaveAccumulators(partition, scratch);
    for (auto plan : partition)
      if (failed(lowerPartitionMma(rw, plan, scratch, native)))
        return signalPassFailure();
    if (native.empty() && extraMmaStorage &&
        preferFpSanHalfProducts(getOperation())) {
      for (auto alloc : allocs) {
        auto accesses = getAccumulatorAccesses(alloc, /*allowScaled=*/true);
        if (accesses.size() != 3)
          continue;
        auto init = cast<ttng::TMEMStoreOp>(accesses[0]);
        auto load = dyn_cast<ttng::TMEMLoadOp>(accesses[2]);
        if (!load || load->getBlock() != init->getBlock())
          continue;
        native = tryLowerNativeMma(rw, accesses[1], init, load);
        if (!native.empty())
          break;
      }
    }
    if (!native.empty()) {
      getOperation()->setAttr("tti.fpsan_extra_mma_storage", rw.getUnitAttr());
      for (Value storage : native)
        scratch.keepNative(storage);
    } else {
      getOperation().walk([&](ttng::AsyncTMACopyGlobalToLocalOp copy) {
        embedTmaOperand(rw, copy, embedded);
      });
      getOperation().walk([&](ttg::LocalAllocOp alloc) {
        embedPipelineOperand(rw, alloc, embedded);
      });
      for (auto alloc : allocs) {
        auto accesses = getAccumulatorAccesses(alloc);
        if (!accesses.empty())
          promoteMmaAccumulator(rw, alloc, accesses, embedded, extraMmaStorage);
      }
    }

    // Consume the private buffers before greedy folding can replace their
    // descriptors. Only the exact MMA operands checked above carry payloads.
    if (!embedded.empty()) {
      TCGen5MMAPattern lower(&getContext(), &scratch);
      getOperation().walk([&](ttng::TCGen5MMAOp mma) {
        bool a = embedded.contains(mma.getA());
        bool b = embedded.contains(mma.getB());
        if (a || b) {
          rw.setInsertionPoint(mma);
          if (failed(lower.rewrite(mma, rw, a, b)))
            signalPassFailure();
        }
      });
    }
    RewritePatternSet patterns(&getContext());
    patterns.add<
        BinaryFloatToIntPattern<arith::AddFOp, arith::AddIOp>,
        BinaryFloatToIntPattern<arith::SubFOp, arith::SubIOp>,
        BinaryFloatToIntPattern<arith::MulFOp, arith::MulIOp>,
        BinaryFloatToIntPattern<arith::MinimumFOp, arith::MinSIOp>,
        BinaryFloatToIntPattern<arith::MaximumFOp, arith::MaxSIOp>,
        BinaryFloatToIntPattern<arith::MinNumFOp, arith::MinSIOp>,
        BinaryFloatToIntPattern<arith::MaxNumFOp, arith::MaxSIOp>,
        PayloadReducePattern, ClampFOpPattern, NegFOpPattern, AbsFOpPattern,
        DivFOpPattern, TritonDivFOpPattern<tt::PreciseDivFOp>,
        TritonDivFOpPattern<tt::ApproxDivFOp>, RemFOpPattern, FmaPattern,
        ExpOpPattern, Exp2OpPattern, CosOpPattern, SinOpPattern, ExtFOpPattern,
        TruncFOpPattern, FpToFpPattern, Fp4ToFpPattern, PackedArithPattern,
        DotPattern, DotScaledPattern>(&getContext());
    patterns.add<PayloadLoopPattern>(&getContext());
    patterns.add<UnaryPattern<math::LogOp>>(&getContext(), UnaryOpId::Log);
    patterns.add<UnaryPattern<math::Log2Op>>(&getContext(), UnaryOpId::Log2);
    patterns.add<UnaryPattern<math::SqrtOp>>(&getContext(), UnaryOpId::Sqrt);
    patterns.add<UnaryPattern<math::RsqrtOp>>(&getContext(), UnaryOpId::Rsqrt);
    patterns.add<UnaryPattern<math::ErfOp>>(&getContext(), UnaryOpId::Erf);
    patterns.add<UnaryPattern<math::FloorOp>>(&getContext(), UnaryOpId::Floor);
    patterns.add<UnaryPattern<math::CeilOp>>(&getContext(), UnaryOpId::Ceil);
    patterns.add<UnaryPattern<tt::PreciseSqrtOp>>(&getContext(),
                                                  UnaryOpId::PreciseSqrt);
    patterns.add<UnaryPattern<tt::FpSanBarrierOp>>(&getContext(),
                                                   UnaryOpId::Barrier);
    patterns.add<FpSanHomomorphicCastPattern, CompactExp2Pattern,
                 ProbabilityCastPattern>(&getContext());
    patterns.add<ExternElementwisePattern, ElementwiseInlineAsmPattern>(
        &getContext());
    patterns.add<TMEMLoadPattern, TMEMStorePattern, TMEMCopyPattern,
                 TCGen5MMAScaledPattern>(&getContext(), &scratch);
    patterns.add<TCGen5MMAPattern>(&getContext(), &scratch);
    patterns.add<WarpGroupDotPattern>(&getContext());
    patterns.add<TCGen5CommitPattern>(&getContext(), sharedClusterState);

    LogicalResult result =
        applyPatternsGreedily(getOperation(), std::move(patterns));
    getOperation()->removeAttr(kHomomorphicCastsAttr);
    if (failed(result)) {
      llvm::errs() << "FpSanitizer error: Failed to apply patterns\n";
      signalPassFailure();
    }
    if (fpSanErrorEmitted)
      signalPassFailure();

    // TODO: Remove unused tmem usages. This requires unwiring them from the
    // warp specialize partitions.
  }
};

} // namespace

// Use the same unpacking, scale embedding and modular multiplication for
// native products as for the software dot. Each K tile has one E8M0 group.
Value loadScaledPayload(PatternRewriter &rw, ttng::TCGen5MMAScaledOp mma,
                        bool lhs, Value desc, Value offset, Value group,
                        RankedTensorType logical, Value scale) {
  Location loc = mma.getLoc();
  auto format = lhs ? mma.getAType() : mma.getBType();
  auto mem = cast<ttg::MemDescType>(desc.getType());
  unsigned axis = lhs ? 1 : 0;
  bool packed = format == tt::ScaleDotElemType::E2M1;
  SmallVector<int64_t> shape(logical.getShape());
  if (packed)
    shape[axis] /= 2;
  Value width = arith::ConstantIntOp::create(rw, loc, shape[axis], 32);
  Value k = arith::MulIOp::create(rw, loc, group, width);
  auto rawTy =
      RankedTensorType::get(shape, mem.getElementType(), logical.getEncoding());
  Value raw = loadSharedTile(rw, loc, desc, rawTy, lhs, offset, k);
  if (packed)
    raw = unpackPackedFp4Tensor(rw, loc, raw, axis,
                                logical.clone(rw.getI8Type()));
  if (!scale) {
    // A proven E8M0 unit scale leaves a signed FP8 payload unchanged.
    assert(!packed && isFloatLike(raw.getType()));
    return embedToInt(rw, loc, raw);
  }
  auto compute =
      getDotScaledComputeFloatType(rw, mma.getAType(), mma.getBType());
  Value payload =
      castDotScaledOperandToComputePayload(rw, loc, raw, format, compute);
  Value factor = castDotScaledScaleToComputePayload(rw, loc, scale, compute);
  factor = ttg::ConvertLayoutOp::create(
      rw, loc,
      cast<RankedTensorType>(factor.getType())
          .cloneWithEncoding(logical.getEncoding()),
      factor);
  factor = tt::BroadcastOp::create(
      rw, loc, cast<RankedTensorType>(payload.getType()), factor);
  return arith::MulIOp::create(rw, loc, payload, factor);
}

} // namespace instrument
} // namespace triton
} // namespace mlir

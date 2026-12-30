#include "triton/Dialect/TritonInstrument/IR/Utility.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "triton/Analysis/BufferRegion.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/FunctionBuilder.h"
#include "triton/Dialect/TritonInstrument/Transforms/ConSanTargetHooks.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TMAUtils.h"
#include "triton/Tools/LayoutUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <set>

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::nvidia_gpu;
using namespace mlir::triton::instrument;
using mlir::triton::BufferRegion;

namespace {

DistributedEncodingTrait getWarpLocalEncoding(MLIRContext *ctx,
                                              ArrayRef<int64_t> shape,
                                              unsigned threadsPerWarp,
                                              unsigned warps, unsigned numCTAs,
                                              unsigned bitwidth) {
  assert(!shape.empty() && "Expected non-empty shape");
  auto kBlock = StringAttr::get(ctx, "block");
  auto kWarp = StringAttr::get(ctx, "warp");
  auto kLane = StringAttr::get(ctx, "lane");
  auto kRegister = StringAttr::get(ctx, "register");
  constexpr int kMaxVectorLengthBits = 128;

  // A warp-local layout ensures each warp has a copy of the whole tensor, so
  // reductions, layout conversions, etc. don't require shared memory.
  // We pick a layout that vectorises global loads and stores.
  auto dim = StringAttr::get(ctx, "dim0");
  int numel = product(shape);
  auto nlanes = std::min(numel, static_cast<int>(threadsPerWarp));
  auto nregs = numel / nlanes;
  auto vec = std::min<int>(kMaxVectorLengthBits / bitwidth, nregs);
  nregs /= vec;
  auto ll = LinearLayout::identity1D(vec, kRegister, dim) *
            LinearLayout::identity1D(nlanes, kLane, dim) *
            LinearLayout::zeros1D(threadsPerWarp / nlanes, kLane, dim) *
            LinearLayout::zeros1D(warps, kWarp, dim) *
            LinearLayout::zeros1D(numCTAs, kBlock, dim) *
            LinearLayout::identity1D(nregs, kRegister, dim);
  ll = ll.reshapeOuts(standardOutDimPairs(ctx, shape));
  return LinearEncodingAttr::get(ctx, ll);
}

ValueType createBufferDescriptorsTensor(ImplicitLocOpBuilder &builder,
                                        MemType memType,
                                        ArrayRef<BufferRegion> regions) {
  Region *region = builder.getInsertionBlock()->getParent();
  int64_t size = regions.size();
  assert(llvm::isPowerOf2_64(size) && "Expected power of 2");
  auto tensorType = getIntTensorType(region, {size}, 64);
  SmallVector<int32_t> offsets;
  SmallVector<int32_t> lengths;
  offsets.reserve(size);
  lengths.reserve(size);
  for (const auto &region : regions) {
    offsets.push_back(static_cast<int32_t>(region.baseOffset));
    lengths.push_back(static_cast<int32_t>(region.length));
  }
  return {ExperimentalBufferDescriptorsOp::create(builder, tensorType, offsets,
                                                  lengths, memType),
          tensorType};
}

ValueType createInitStateTensor(ImplicitLocOpBuilder &b,
                                ArrayRef<int64_t> shape, int bitWidth,
                                ArrayRef<int64_t> initialValues,
                                FunctionBuilder &funcBuilder) {
  auto type =
      getIntTensorType(b.getInsertionBlock()->getParent(), shape, bitWidth);
  Type elType = type.getElementType();
  int elSize = elType.getIntOrFloatBitWidth() / 8;
  int numEls = product(type.getShape());
  int64_t sizeInBytes = numEls * elSize;
  Type ptrType = triton::getPointerType(elType);
  // Allocate scratch buffers with 16-byte alignment so global loads and stores
  // can be vectorized if possible.
  auto alloc = createThirdPartyScratchAlloc(b, b.getLoc(), ptrType, sizeInBytes,
                                            /*alignment=*/16,
                                            /*sharedClusterState=*/true);
  Value ctaId = ExperimentalClusterCTAIdOp::create(b, b.getLoc());
  Value zero = arith::ConstantIntOp::create(b, 0, 32);
  Value isCTA0 =
      arith::CmpIOp::create(b, arith::CmpIPredicate::eq, ctaId, zero);
  Block *prevBlock = b.getInsertionBlock();
  Block::iterator insertPoint = b.getInsertionPoint();
  Block *ifBlock = prevBlock->splitBlock(insertPoint);
  Block *thenBlock = ifBlock->splitBlock(ifBlock->begin());
  b.setInsertionPointToEnd(ifBlock);
  cf::BranchOp::create(b, thenBlock);
  b.setInsertionPointToEnd(prevBlock);
  cf::CondBranchOp::create(b, isCTA0, ifBlock, ValueRange{}, thenBlock,
                           ValueRange{});
  b.setInsertionPointToStart(ifBlock);
  // The last dimension is the slowest-varying in scratch memory.
  int64_t count = numEls / initialValues.size();
  auto typePerValue =
      getIntTensorType(b.getInsertionBlock()->getParent(), {count}, bitWidth);
  for (auto [idx, initial] : llvm::enumerate(initialValues)) {
    Value ptr = alloc;
    if (idx) {
      Value offset = arith::ConstantIntOp::create(b, idx * count, 32);
      ptr = triton::AddPtrOp::create(b, ptrType, alloc, offset);
    }
    Value val = arith::ConstantIntOp::create(b, initial, bitWidth);
    funcBuilder.createFillGlobalTensorCall(b, ptr, typePerValue, val);
  }
  b.setInsertionPointToStart(thenBlock);
  return {alloc, type};
}

ValueType createZeroInitStateTensor(ImplicitLocOpBuilder &b,
                                    ArrayRef<int64_t> shape, int bitWidth,
                                    FunctionBuilder &funcBuilder) {
  return createInitStateTensor(b, shape, bitWidth, {0}, funcBuilder);
}

bool hasCpAsync(ModuleOp module) {
  bool hasCpAsync = false;
  module.walk([&](Operation *op) {
    if (isa<AsyncCopyGlobalToLocalOp, AsyncCommitGroupOp, AsyncWaitOp>(op)) {
      hasCpAsync = true;
    }
  });
  return hasCpAsync;
}

Value createLockVariable(ImplicitLocOpBuilder &b) {
  Type ptrType = triton::getPointerType(b.getI32Type());
  auto alloc = createThirdPartyScratchAlloc(b, b.getLoc(), ptrType, 4, 4,
                                            /*sharedClusterState=*/true);
  return alloc;
}

LogicalResult verifyConSanCaptureReservation(FuncOp func, int captureCounter,
                                             int64_t requiredBytes) {
  if (requiredBytes == 0)
    return success();

  WalkResult result = func.walk([&](WarpSpecializeOp op) {
    auto reserved =
        op->getAttrOfType<IntegerAttr>(kConSanExtraCaptureBytesAttr);
    if (!reserved) {
      op.emitError("WarpSpecialize op is missing '")
          << kConSanExtraCaptureBytesAttr
          << "'; run TritonInstrumentPrepareConSanCaptures before shared "
             "memory allocation";
      return WalkResult::interrupt();
    }

    int64_t reservedBytes = reserved.getInt();
    if (reservedBytes < requiredBytes) {
      op.emitError("ConSan WarpSpecialize capture reservation is too small: "
                   "reserved ")
          << reservedBytes << " bytes, but " << captureCounter
          << " captures require " << requiredBytes << " bytes";
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  return success();
}

} // namespace

namespace mlir::triton::instrument {

uint32_t translateXorMask(uint32_t mask, uint32_t translation, int numCTAs) {
  uint32_t translated = 0;
  for (int value = 0; value < numCTAs; ++value) {
    if (!(mask & (1u << value)))
      continue;
    uint32_t target = value ^ translation;
    assert(target < static_cast<uint32_t>(numCTAs) &&
           "target CTA exceeds the cluster size");
    translated |= 1u << target;
  }
  return translated;
}

static Value createCurrentCTAMask(OpBuilder &b, Location loc,
                                  RankedTensorType tensorType);

uint32_t getSharedBytesPerCTA(Value buf) {
  auto type = cast<MemDescType>(buf.getType());
  assert(isa<SharedEncodingTrait>(type.getEncoding()) &&
         "expected a shared-memory encoding");
  auto layout = toLinearLayoutIgnoringPadding(type);
  auto block = StringAttr::get(type.getContext(), "block");
  auto dims = llvm::to_vector(layout.getOutDimNames());
  // A broadcast CTA owns a full copy of its shard. Count distinct shards
  // even when a block basis also changes the local offset.
  auto shards = layout.sublayout({block}, dims);
  auto shape = dropPipeliningDim(type.getShape(), type.getEncoding());
  if (shape != dropPipeliningDim(type.getAllocShape(), type.getEncoding())) {
    // Only count the CTAs reached by coordinates within the subview.
    shards = layout.pseudoinvert().sublayout(dims, {block});
    for (auto [dim, size] : llvm::zip_equal(dims, shape))
      shards = shards.resizeInDim(dim, size);
  }
  auto elems = type.getNumElements() >> shards.getImageSizeLog2();
  return elems * type.getElementTypeBitWidth() / 8;
}

gpu::GlobalScratchAllocOp
createThirdPartyScratchAlloc(OpBuilder &b, Location loc, Type ptrType,
                             int64_t sizeInBytes, int64_t alignment,
                             bool sharedClusterState) {
  auto alloc = gpu::GlobalScratchAllocOp::create(
      b, loc, ptrType, sizeInBytes, alignment, b.getUnitAttr(),
      sharedClusterState ? b.getUnitAttr() : UnitAttr());
  alloc->setDiscardableAttr("tt.divisibility", b.getI64IntegerAttr(alignment));
  return alloc;
}

void createAssertInThread(ImplicitLocOpBuilder &b, Value condition,
                          StringRef message) {
  if (isa<RankedTensorType>(condition.getType())) {
    auto conditionTy = cast<RankedTensorType>(condition.getType());
    if (conditionTy.getRank() > 0 && conditionTy.getShape()[0] > 1) {
      Value currentCTAMask = createCurrentCTAMask(b, b.getLoc(), conditionTy);
      Value trueTensor = createConstIntTensor(b, b.getLoc(), 1, conditionTy);
      condition = arith::SelectOp::create(b, b.getLoc(), currentCTAMask,
                                          condition, trueTensor);
    }
    triton::AssertOp::create(b, condition, message);
    return;
  }
  ExperimentalAssertUniformOp::create(b, condition, message);
}

RankedTensorType getIntTensorType(Region *region, ArrayRef<int64_t> shape,
                                  unsigned bitWidth) {
  MLIRContext *ctx = region->getContext();
  unsigned int threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(
      region->getParentOp()->getParentOfType<ModuleOp>());
  unsigned int warps = lookupNumWarps(region);
  unsigned int numCTAs = lookupNumCTAs(region->getParentOp());
  DistributedEncodingTrait encoding = getWarpLocalEncoding(
      ctx, shape, threadsPerWarp, warps, numCTAs, bitWidth);
  Type elType = IntegerType::get(ctx, bitWidth);
  return RankedTensorType::get(shape, elType, encoding);
}

TypedValue<RankedTensorType> createConstIntTensor(OpBuilder &builder,
                                                  Location loc, int64_t val,
                                                  RankedTensorType tensorType,
                                                  bool isSigned /*= false*/) {
  int bitWidth = tensorType.getElementType().getIntOrFloatBitWidth();
  auto denseAttr =
      DenseElementsAttr::get(tensorType, APInt(bitWidth, val, isSigned));
  return cast<TypedValue<RankedTensorType>>(
      arith::ConstantOp::create(builder, loc, tensorType, denseAttr)
          .getResult());
}

static DistributedEncodingTrait
getSliceEncoding(DistributedEncodingTrait encoding, int rank,
                 ArrayRef<int> keptDims) {
  MLIRContext *ctx = encoding.getContext();
  assert(llvm::is_sorted(keptDims) &&
         "expected kept dimensions to preserve source dimension order");
  llvm::SmallDenseSet<int> keptDimsSet(keptDims.begin(), keptDims.end());
  assert(keptDimsSet.size() == keptDims.size() &&
         "expected unique kept dimensions");
  for (int dim : keptDims) {
    assert(dim >= 0 && dim < rank &&
           "expected kept dimension in destination rank");
  }
  DistributedEncodingTrait sliceEncoding = encoding;
  for (int i = rank - 1; i >= 0; --i) {
    if (!keptDimsSet.contains(i)) {
      sliceEncoding = SliceEncodingAttr::get(ctx, i, sliceEncoding);
    }
  }
  return sliceEncoding;
}

RankedTensorType getSlicedTensorType(RankedTensorType tensorType,
                                     ArrayRef<int> keptDims, Type elementType) {
  auto encoding = cast<DistributedEncodingTrait>(tensorType.getEncoding());
  auto sliceEncoding =
      getSliceEncoding(encoding, tensorType.getRank(), keptDims);
  SmallVector<int64_t> shape;
  shape.reserve(keptDims.size());
  for (int dim : keptDims) {
    assert(dim >= 0 && dim < tensorType.getRank() &&
           "expected kept dimension in tensor rank");
    shape.push_back(tensorType.getShape()[dim]);
  }
  return RankedTensorType::get(shape, elementType, sliceEncoding);
}

Value reshapeAndBroadcast(OpBuilder &b, Location loc, Value tensor,
                          ArrayRef<int> keptDims, RankedTensorType dstType) {
  auto tensorType = cast<RankedTensorType>(tensor.getType());
  assert(static_cast<size_t>(tensorType.getRank()) == keptDims.size() &&
         "expected one kept dimension per source tensor rank");
  assert(llvm::is_sorted(keptDims) &&
         "expected kept dimensions to preserve source dimension order");

  SmallVector<int64_t> reshapeShape(dstType.getRank(), 1);
  for (auto [srcDim, dstDim] : llvm::enumerate(keptDims)) {
    assert(dstDim >= 0 && dstDim < dstType.getRank() &&
           "expected kept dimension in destination rank");
    assert(!llvm::is_contained(keptDims.take_front(srcDim), dstDim) &&
           "expected unique kept dimensions");
    assert(tensorType.getShape()[srcDim] == dstType.getShape()[dstDim] &&
           "expected kept dimension to preserve size");
    reshapeShape[dstDim] = tensorType.getShape()[srcDim];
  }

  if (!llvm::equal(tensorType.getShape(), reshapeShape))
    tensor = ReshapeOp::create(b, loc, reshapeShape, tensor);

  tensorType = cast<RankedTensorType>(tensor.getType());
  auto broadcastSrcType = RankedTensorType::get(
      reshapeShape, tensorType.getElementType(), dstType.getEncoding());
  if (tensor.getType() != broadcastSrcType) {
    assert(cvtReordersRegisters(tensorType, broadcastSrcType) &&
           "expected reshaped layout conversion to reorder registers only");
    tensor = ConvertLayoutOp::create(b, loc, broadcastSrcType, tensor);
  }
  if (tensor.getType() != dstType)
    tensor = BroadcastOp::create(b, loc, dstType, tensor);
  return tensor;
}

static Value createPointerTensor(OpBuilder &b, Location loc, Value base,
                                 RankedTensorType tensorType,
                                 ArrayRef<int64_t> explicitStrides = {}) {
  auto encoding = cast<DistributedEncodingTrait>(tensorType.getEncoding());
  Value ptrTensor = SplatOp::create(
      b, loc,
      RankedTensorType::get(tensorType.getShape(), base.getType(), encoding),
      base);
  auto offsetsType =
      RankedTensorType::get(tensorType.getShape(), b.getI32Type(), encoding);
  assert(
      (explicitStrides.empty() ||
       explicitStrides.size() == static_cast<size_t>(tensorType.getRank())) &&
      "expected one stride per scratch tensor dimension");
  SmallVector<int64_t> strides(explicitStrides.begin(), explicitStrides.end());
  if (strides.empty()) {
    strides.resize(tensorType.getRank());
    strides[0] = 1;
    for (int i = 1; i < tensorType.getRank(); ++i)
      strides[i] = strides[i - 1] * tensorType.getShape()[i - 1];
  }
  for (int i = 0; i < tensorType.getRank(); ++i) {
    auto arangeType = getSlicedTensorType(tensorType, {i}, b.getI32Type());
    auto arange =
        MakeRangeOp::create(b, loc, arangeType, 0, arangeType.getShape()[0]);
    auto cstStride = createConstIntTensor(b, loc, strides[i], arangeType);
    auto arangeTimesStride =
        arith::MulIOp::create(b, loc, arangeType, arange, cstStride);
    auto expandDims =
        reshapeAndBroadcast(b, loc, arangeTimesStride, {i}, offsetsType);
    ptrTensor =
        AddPtrOp::create(b, loc, ptrTensor.getType(), ptrTensor, expandDims);
  }
  return ptrTensor;
}

static Value createCurrentCTAMask(OpBuilder &b, Location loc,
                                  RankedTensorType tensorType) {
  assert(tensorType.getRank() > 0 && "expected ranked tensor");
  auto encoding = cast<DistributedEncodingTrait>(tensorType.getEncoding());
  auto indexType = getSlicedTensorType(tensorType, {0}, b.getI32Type());
  Value range = MakeRangeOp::create(b, loc, indexType, /*start=*/0,
                                    tensorType.getShape()[0]);
  Value ctaId = ExperimentalClusterCTAIdOp::create(b, loc);
  Value ctaIdTensor = SplatOp::create(b, loc, indexType, ctaId);
  Value mask1D = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, range,
                                       ctaIdTensor);
  auto maskType =
      RankedTensorType::get(tensorType.getShape(), b.getI1Type(), encoding);
  return reshapeAndBroadcast(b, loc, mask1D, {0}, maskType);
}

Operation *createStoreScratchMemory(OpBuilder &b, Location loc, Value alloc,
                                    Value tensor, RankedTensorType tensorType,
                                    bool currentCTAOnly, Value storeMask,
                                    ArrayRef<int64_t> strides) {
  if (currentCTAOnly) {
    assert(tensorType.getRank() >= 1 &&
           "expected currentCTAOnly tensor to have a leading CTA dimension");
    int64_t numCTAs = lookupNumCTAs(b);
    assert(tensorType.getShape()[0] == numCTAs &&
           "expected leading dimension to match numCTAs");
    if (numCTAs > 1) {
      Value currentCTAMask = createCurrentCTAMask(b, loc, tensorType);
      if (storeMask) {
        storeMask = arith::AndIOp::create(b, loc, storeMask, currentCTAMask);
      } else {
        storeMask = currentCTAMask;
      }
    }
  }
  auto ptrTensor = createPointerTensor(b, loc, alloc, tensorType, strides);
  return StoreOp::create(b, loc, ptrTensor, tensor, storeMask,
                         /*ignore_cta=*/true);
}

Value createLoadScratchMemory(OpBuilder &b, Location loc, Value alloc,
                              RankedTensorType tensorType,
                              ArrayRef<int64_t> strides) {
  auto ptrTensor = createPointerTensor(b, loc, alloc, tensorType, strides);
  Value value = LoadOp::create(b, loc, ptrTensor);
  // Finish replicated reads before another thread can update the scratch.
  auto freeVarMasks = toLinearLayout(tensorType).getFreeVariableMasks();
  if (freeVarMasks.lookup(b.getStringAttr("lane")) ||
      freeVarMasks.lookup(b.getStringAttr("warp")))
    BarrierOp::create(b, loc, AddrSpace::GlobalRead);
  return value;
}

FuncOp getEntryPoint(ModuleOp module) {
  SmallVector<FuncOp> publicFuncs = llvm::to_vector(llvm::make_filter_range(
      module.getOps<FuncOp>(), [](FuncOp func) { return func.isPublic(); }));
  assert(publicFuncs.size() == 1 && "Expected exactly one public function");
  return publicFuncs.front();
}

FailureOr<AuxDataMap::ThreadLayout>
getThreadLayout(FuncOp entryPoint, const ConSanTargetHooks &hooks) {
  AuxDataMap::ThreadLayout layout;
  bool hasTMA = false;
  bool hasTC = false;
  bool hasTCARead = false;
  bool hasCLC = false;
  bool hasAsyncCopyMbarrierArrive = false;

  entryPoint.walk([&](Operation *op) {
    if (auto wsOp = dyn_cast<WarpSpecializeOp>(op))
      layout.numBaseThreads = std::max<int>(
          layout.numBaseThreads, wsOp.getPartitionRegions().size() + 1);
    if (auto wsOp = dyn_cast<WarpSpecializePartitionsOp>(op))
      layout.numBaseThreads = std::max<int>(
          layout.numBaseThreads, wsOp.getPartitionRegions().size() + 1);
    hasTMA |= hooks.isTMAOp(op) || isa<AsyncCopyMbarrierArriveOp>(op);
    hasTC |= isa<MMAv5OpInterface, TCGen5CommitOp, TMEMCopyOp>(op);
    if (auto commit = dyn_cast<TCGen5CommitOp>(op))
      hasTCARead |= commit.getEarlyARelease();
    hasCLC |= hooks.isCLCOp(op);
    hasAsyncCopyMbarrierArrive |= hooks.usesAsyncCopyMbarrierArriveThread(op);
  });

  assert(layout.numBaseThreads <= MAX_NUM_BASE_THREADS &&
         "ConSan waiting bitsets assume at most 16 base threads");
  layout.numBaseThreadSlots = llvm::PowerOf2Ceil(layout.numBaseThreads);
  int nextThread = layout.numBaseThreads;
  if (hasTMA) {
    layout.tmaThreadOffset = nextThread;
    nextThread += layout.numBaseThreads;
  }
  if (hasTC) {
    layout.tcThreadOffset = nextThread;
    nextThread += layout.numBaseThreads;
  }
  if (hasTCARead) {
    layout.tcAReadThreadOffset = nextThread;
    nextThread += layout.numBaseThreads;
  }
  if (hasCLC) {
    layout.clcThreadOffset = nextThread;
    nextThread += layout.numBaseThreads;
  }
  if (hasAsyncCopyMbarrierArrive) {
    layout.asyncCopyMbarrierArriveThreadOffset = nextThread;
    nextThread += layout.numBaseThreads;
  }
  layout.totalNumThreads = nextThread;
  if (layout.totalNumThreads > 64) {
    entryPoint.emitError()
        << "ConSan requires " << layout.totalNumThreads
        << " tracking identities for " << layout.numBaseThreads
        << " base execution regions, but supports at most 64";
    return failure();
  }
  layout.numThreadSlots = llvm::PowerOf2Ceil(layout.totalNumThreads);
  return layout;
}

Region *getClusterBarrierGroupRegion(Operation *op) {
  Region *region = op->getParentRegion();
  while (region) {
    Operation *parent = region->getParentOp();
    if (isa<WarpSpecializeOp, WarpSpecializePartitionsOp, FuncOp>(parent))
      return region;
    region = parent->getParentRegion();
  }
  llvm_unreachable("cluster barrier must be nested in a Triton function");
}

Region *AuxDataMap::RegionToValueMap::getEnclosingParitionOrFunctionRegion(
    Operation *op) {
  Region *region = op->getParentRegion();
  while (region) {
    if (auto wsOp = dyn_cast<WarpSpecializeOp>(region->getParentOp())) {
      if (region == &wsOp.getDefaultRegion()) {
        return getEnclosingParitionOrFunctionRegion(wsOp);
      }
      return region;
    }
    if (auto wsOp =
            dyn_cast<WarpSpecializePartitionsOp>(region->getParentOp())) {
      return region;
    }
    if (isa<FuncOp>(region->getParentOp())) {
      ModuleOp module = op->getParentOfType<ModuleOp>();
      assert(getEntryPoint(module) == region->getParentOp() &&
             "Concurrency sanitizer supports only one instrumented "
             "function in the module");
      return region;
    }
    region = region->getParentRegion();
  }
  llvm_unreachable("Expected to find enclosing partition or function region");
  return nullptr;
}

bool tracksLoadSeparately(Operation *op) {
  return isa<AsyncLoadOpInterface>(op) && lookupNumCTAs(op) > 1;
}

LogicalResult
AuxDataMap::populateAndPassToWarpSpecialize(ModuleOp module, FuncOp entryPoint,
                                            FunctionBuilder &fb,
                                            const ConSanTargetHooks &hooks) {
  SmallVector<BufferRegion> barrierRegions;
  if (failed(getBuffersAndBarriers(module, entryPoint, barrierRegions, hooks)))
    return failure();
  int numCTAs = lookupNumCTAs(module);
  auto layout = getThreadLayout(entryPoint, hooks);
  if (failed(layout))
    return failure();
  threadLayout = *layout;
  bool hasClusterLoads = false;
  entryPoint.walk([&](Operation *op) {
    hasClusterLoads |= tracksLoadSeparately(op);
    std::optional<MemEffectsOpInfo> info = hooks.getMemEffectsOpInfo(op);
    if (info && llvm::any_of(info->barriers, [](const auto &barrier) {
          return barrier.trackingMode ==
                 MemEffectsOpInfo::BarrierTrackingMode::AsyncCopies;
        }))
      hasAsyncCopyMbarriers = true;
  });
  int frontierBitWidth = threadLayout.totalNumThreads <= 32 ? 32 : 64;
  hasAsyncProxyFenceTracking =
      hooks.needsAsyncProxyFenceTracking(module) &&
      bufferStatePlans[(int)MemType::SHARED_MEM].numLanes != 0;
  bool directed = hasDirectedHandoff(module);
  int captureCounter = 0;
  int64_t captureBytes = 0;

  Region *entryRegion = &entryPoint.getBody();

  bool reports = false;
  entryPoint.walk([&](AsyncTMACopyGlobalToLocalOp load) {
    reports |= load.getReportValidity() != ReportValidity::NONE;
  });
  if (reports)
    entryPoint.walk([&](WaitBarrierOp wait) {
      if (wait.getPhaseType() == MBarrierPhaseType::CONDITIONAL)
        conditionalWaits.insert(wait);
    });
  if (!conditionalWaits.empty() && numCTAs != 1)
    return entryPoint.emitError("ConSan conditional reports require one CTA");
  int numMBarriers = barrierRegions.size();
  entryPoint.walk([&](Operation *op) {
    BarrierStages stages = hooks.getClusterBarrierStages(op);
    operations.emplace_back(op, stages);
    if (!stages.hasBarrier() && !isa<ClusterBarrierOp>(op))
      return;
    Region *group = getClusterBarrierGroupRegion(op);
    clusterBarrierSlots.try_emplace(group,
                                    numMBarriers + clusterBarrierSlots.size());
  });
  int numTrackedBarriers = numMBarriers + clusterBarrierSlots.size();
  if (numTrackedBarriers > 0)
    barrierRegions.resize(llvm::NextPowerOf2(numTrackedBarriers - 1));
  if (!conditionalWaits.empty()) {
    // Both halves see the same contributions and lifecycle events.
    auto copy = barrierRegions;
    llvm::append_range(barrierRegions, copy);
  }

  ImplicitLocOpBuilder b(entryPoint.getLoc(), entryPoint);
  b.setInsertionPointToStart(&entryPoint.getBody().front());

  auto passValueToWarpSpecialize = [&](ValueType value, RegionToValueMap &map) {
    passToWarpSpecialize(entryPoint, value, map, captureCounter, captureBytes);
  };

  for (MemType memType : {MemType::SHARED_MEM, MemType::TENSOR_MEM}) {
    int iMemType = (int)memType;
    if (bufferStatePlans[iMemType].numLanes == 0) {
      continue;
    }

    int numBufs = llvm::NextPowerOf2(bufferStatePlans[iMemType].numLanes - 1);

    SmallVector<int64_t> shape{numCTAs, numBufs, numCTAs};
    SmallVector<int64_t> initial{0};
    if (hasClusterLoads && memType == MemType::SHARED_MEM) {
      shape.push_back(2);
      initial.push_back(-1); // No outstanding load before the first issue.
    }
    writeVisibility[iMemType].insert(
        entryRegion,
        createInitStateTensor(b, shape, frontierBitWidth, initial, fb));
    passValueToWarpSpecialize(writeVisibility[iMemType].at(entryRegion),
                              writeVisibility[iMemType]);
    readVisibility[iMemType].insert(
        entryRegion,
        createZeroInitStateTensor(
            b,
            {numCTAs, numBufs, numCTAs, threadLayout.numThreadSlots, numCTAs},
            frontierBitWidth, fb));
    passValueToWarpSpecialize(readVisibility[iMemType].at(entryRegion),
                              readVisibility[iMemType]);

    if (memType == MemType::SHARED_MEM && hasAsyncProxyFenceTracking) {
      proxyAccessVisibility.insert(
          entryRegion,
          createZeroInitStateTensor(b,
                                    {numCTAs, numBufs, numCTAs,
                                     threadLayout.numBaseThreadSlots, numCTAs},
                                    64, fb));
      passValueToWarpSpecialize(proxyAccessVisibility.at(entryRegion),
                                proxyAccessVisibility);
    }
  }

  if (numTrackedBarriers > 0) {
    // Barriers allocations are in shared memory
    barriers.insert(entryRegion, createBufferDescriptorsTensor(
                                     b, MemType::SHARED_MEM, barrierRegions));
    // Barriers allocations are rematerialized in the warp specialize region,
    // not passed as an argument.
    createInWarpSpecialize(entryPoint, barriers, [&](ImplicitLocOpBuilder &b) {
      return createBufferDescriptorsTensor(b, MemType::SHARED_MEM,
                                           barrierRegions);
    });

    int numBarriers = barrierRegions.size();
    barrierStates.insert(entryRegion, createZeroInitStateTensor(
                                          b, {numCTAs, numBarriers}, 64, fb));
    passValueToWarpSpecialize(barrierStates.at(entryRegion), barrierStates);

    // Deadlock detection aux data over [cta, barrier]: waiting
    // stores waiting flag and phase bits per thread (two bits per thread).
    waiting.insert(
        entryRegion,
        createZeroInitStateTensor(b, {numCTAs, numBarriers, numCTAs}, 32, fb));
    passValueToWarpSpecialize(waiting.at(entryRegion), waiting);

    activeMasks.insert(entryRegion,
                       createInitStateTensor(b, {numCTAs}, 32, {1}, fb));
    passValueToWarpSpecialize(activeMasks.at(entryRegion), activeMasks);
    for (MemType memType : {MemType::SHARED_MEM, MemType::TENSOR_MEM}) {
      int iMemType = (int)memType;
      // Create state tensors:
      int numBufs =
          bufferStatePlans[iMemType].numLanes == 0
              ? 0
              : llvm::NextPowerOf2(bufferStatePlans[iMemType].numLanes - 1);
      if (numMBarriers > 0 && numBufs > 0) {
        SmallVector<int64_t> shape{numCTAs, numBufs, numCTAs, numBarriers, 2};
        if (hasClusterLoads && memType == MemType::SHARED_MEM)
          shape.push_back(2);
        if (directed && hasAsyncProxyFenceTracking &&
            memType == MemType::SHARED_MEM) {
          auto allocate = [&](RegionToValueMap &map, ArrayRef<int64_t> dims,
                              int bits) {
            map.insert(entryRegion,
                       createZeroInitStateTensor(b, dims, bits, fb));
            passValueToWarpSpecialize(map.at(entryRegion), map);
          };
          allocate(directedVisibility, {numCTAs, numBufs, numCTAs}, 64);
          allocate(directedTracking,
                   {numCTAs, numBufs, numCTAs, numBarriers, 2}, 8);
        }
        writeTracking[iMemType].insert(
            entryRegion, createZeroInitStateTensor(b, shape, 8, fb));
        passValueToWarpSpecialize(writeTracking[iMemType].at(entryRegion),
                                  writeTracking[iMemType]);
        readTracking[iMemType].insert(
            entryRegion,
            createZeroInitStateTensor(
                b, {numCTAs, numBufs, numCTAs, numBarriers, numCTAs, 2},
                frontierBitWidth, fb));
        passValueToWarpSpecialize(readTracking[iMemType].at(entryRegion),
                                  readTracking[iMemType]);
      }
    }
    if (numMBarriers > 0 && hasAsyncProxyFenceTracking &&
        bufferStatePlans[(int)MemType::SHARED_MEM].numLanes != 0) {
      int numBufs = llvm::NextPowerOf2(
          bufferStatePlans[(int)MemType::SHARED_MEM].numLanes - 1);
      proxyAccessTracking.insert(
          entryRegion,
          createZeroInitStateTensor(
              b, {numCTAs, numBufs, numCTAs, numBarriers, numCTAs, 2}, 64, fb));
      passValueToWarpSpecialize(proxyAccessTracking.at(entryRegion),
                                proxyAccessTracking);
    }
  }

  auto createCommitTensor = [&](CommitKind::Kind commitKind) {
    unsigned numLanes = bufferStatePlans[(int)MemType::SHARED_MEM].numLanes;
    int numBufs = numLanes == 0 ? 0 : llvm::NextPowerOf2(numLanes - 1);
    if (numBufs == 0)
      return;
    // Commit-count tracking operates on base threads.
    commits[commitKind].insert(
        entryRegion,
        createZeroInitStateTensor(
            b, {numCTAs, numBufs, threadLayout.numBaseThreadSlots}, 8, fb));
    passValueToWarpSpecialize(commits[commitKind].at(entryRegion),
                              commits[commitKind]);
  };

  // Create write commits tensor for cp-async
  if (hasCpAsync(module)) {
    createCommitTensor(CommitKind::AsyncCp);
  }

  for (auto kind : hooks.getRequiredCommitKinds(module))
    if (commits[kind].empty())
      createCommitTensor(kind);

  // Create lock variable allocation
  Value lockVal = createLockVariable(b);
  // Initialize the shared-cluster lock once, then synchronize before any CTA
  // can enter the first instrumented critical section. Other CTAs may use the
  // state as soon as they pass the barrier, so CTA0 must fill all of it above.
  Value ctaId = ExperimentalClusterCTAIdOp::create(b, b.getLoc());
  Value zero = arith::ConstantIntOp::create(b, 0, 32);
  Value isCTA0 =
      arith::CmpIOp::create(b, arith::CmpIPredicate::eq, ctaId, zero);
  auto lockRelease = ExperimentalLockReleaseOp::create(b, lockVal, isCTA0);
  lockInitialization = lockRelease;
  if (numCTAs > 1)
    startupClusterBarrierAnchor = lockRelease;
  else
    BarrierOp::create(b, b.getLoc(), AddrSpace::Local);
  lock.insert(entryRegion, {lockVal, lockVal.getType()});
  passValueToWarpSpecialize(lock.at(entryRegion), lock);

  // Verify the actual capture count matches the expected one.
  if (captureCounter > 0) {
    int numActiveMemTypes = 0;
    for (int i = 0; i < numMemTypes; ++i)
      numActiveMemTypes += bufferStatePlans[i].numLanes != 0;
    int numCommitKinds = 0;
    for (int i = 0; i < CommitKind::NumCommitKinds; ++i)
      numCommitKinds += !commits[i].empty();
    int expected = estimateConSanCaptureCount(
        numActiveMemTypes, numMBarriers > 0, !clusterBarrierSlots.empty(),
        numCommitKinds, hasAsyncProxyFenceTracking, directed);
    assert(captureCounter == expected &&
           "capture count changed -- update estimateConSanCaptureCount if this "
           "is expected!");
  }
  if (failed(verifyConSanCaptureReservation(entryPoint, captureCounter,
                                            captureBytes)))
    return failure();
  return success();
}

void AuxDataMap::createStartupClusterBarrier(const ConSanTargetHooks &hooks) {
  if (!startupClusterBarrierAnchor)
    return;
  ImplicitLocOpBuilder b(startupClusterBarrierAnchor->getLoc(),
                         startupClusterBarrierAnchor);
  b.setInsertionPointAfter(startupClusterBarrierAnchor);
  startupClusterBarrierAnchor = nullptr;
  SmallVector<Operation *> barriers = hooks.createInitClusterBarrier(b);
  assert(!barriers.empty() &&
         "target must provide a cluster initialization barrier");
}

static SharedMemoryAccess getTMAAccess(TMALoadLikeOpInterface load) {
  auto type = cast<MemDescType>(load.getResult().getType());
  auto mode = isa<TensorDescIm2ColType>(load.getDesc().getType())
                  ? TMAMode::Im2Col
                  : TMAMode::Tiled;
  auto shape = getTMABlockShape(type, /*packedSize=*/true, mode);
  LinearLayout messages;
  if (auto gather = dyn_cast<AsyncTMAGatherOp>(load.getOperation())) {
    messages = getTMAGatherScatterLayouts(gather.getXOffsets().getType(), type)
                   .messageToShared;
    shape[0] = 1; // messageToShared already enumerates every gathered row.
  } else {
    messages = getTMAMessageLayouts(type, mode).messageToShared;
  }

  // Add the elements within each message to its starting shared address.
  auto shared = toLinearLayoutIgnoringPadding(type);
  auto elements = shared.pseudoinvert();
  auto *ctx = type.getContext();
  for (auto [dim, extent] : standardOutDimPairs(ctx, shape))
    elements = elements.resizeInDim(dim, extent);
  auto block = StringAttr::get(ctx, "block");
  uint32_t mask =
      load.getMulticast() ? shared.getFreeVariableMasks().lookup(block) : 0;
  return {load.getResult(), messages.concatIns(elements), mask};
}

std::optional<SharedMemoryAccess> getSharedMemoryAccess(Operation *op) {
  if (lookupNumCTAs(op) == 1)
    return std::nullopt;
  if (auto load = dyn_cast<TMALoadLikeOpInterface>(op))
    return getTMAAccess(load);
  Value buffer, tensor;
  if (auto load = dyn_cast<LocalLoadOp>(op)) {
    buffer = load.getSrc();
    tensor = load.getResult();
  } else if (auto store = dyn_cast<LocalStoreOp>(op)) {
    buffer = store.getDst();
    tensor = store.getSrc();
  } else if (auto store = dyn_cast<AsyncSharedStoreOp>(op)) {
    buffer = store.getDst();
    tensor = store.getSrc();
  } else if (auto alloc = dyn_cast<LocalAllocOp>(op)) {
    buffer = alloc.getResult();
    tensor = alloc.getSrc();
  }
  if (!tensor || !cast<RankedTensorType>(tensor.getType()).getEncoding())
    return std::nullopt;
  auto elements = toLinearLayout(cast<RankedTensorType>(tensor.getType()));
  auto shared =
      toLinearLayoutIgnoringPadding(cast<MemDescType>(buffer.getType()));
  auto block = StringAttr::get(op->getContext(), "block");
  auto conversion = isa<LocalStoreOp, LocalAllocOp>(op)
                        ? invertAndComposeStore(shared, elements)
                        : invertAndComposeLocal(shared, elements, {block});
  return SharedMemoryAccess{buffer, std::move(conversion), 0};
}

namespace {

SmallVector<BufferAccessRegion>
getSharedAccessRegions(const SharedMemoryAccess &access,
                       BufferRegionAnalysis &analysis) {
  auto block = StringAttr::get(access.buffer.getContext(), "block");
  if (access.conversion.isTrivialOver({block}))
    return {};
  auto type = cast<MemDescType>(access.buffer.getType());
  std::set<BufferAccessRegion> regions;
  for (unsigned issuer = 0; issuer < access.conversion.getInDimSize(block);
       ++issuer) {
    if (issuer & access.multicastMask)
      continue;
    for (const BufferRegionView &view :
         analysis.getRegionInfo(access.buffer).views)
      for (auto &addresses : view.getAccessAddresses(
               type, access.conversion, issuer, access.multicastMask))
        regions.insert({1u << view.affineCTAOffset,
                        issuer,
                        {view.region.baseOffset,
                         view.region.length,
                         {std::move(addresses)}}});
  }
  return llvm::to_vector(regions);
}

} // namespace

std::pair<unsigned, llvm::SmallBitVector> AuxDataMap::getBufferAccessState(
    const BufferAccessRegion &access,
    const BufferStateCandidates &candidates) const {
  auto candidate = llvm::find_if(candidates.cases, [&](const auto &entry) {
    return entry.baseOffset == access.region.baseOffset &&
           entry.ctaMask == access.candidateCTAs;
  });
  assert(candidate != candidates.cases.end());
  const auto &plan = bufferStatePlans[static_cast<int>(MemType::SHARED_MEM)];
  const auto &addresses = access.region.ctaAddresses.front().second;
  llvm::SmallBitVector mask(plan.numLanes);
  for (unsigned lane : candidate->mask.set_bits())
    if (plan.laneAddresses[lane].intersects(addresses))
      mask.set(lane);
  return {std::distance(candidates.cases.begin(), candidate), std::move(mask)};
}

LogicalResult
AuxDataMap::getBuffersAndBarriers(ModuleOp module, FuncOp entryPoint,
                                  SmallVector<BufferRegion> &barrierRegions,
                                  const ConSanTargetHooks &hooks) {
  // Run dataflow over the module so call edges resolve, then collect only the
  // entrypoint regions that this ConSan invocation will instrument.
  std::unique_ptr<DataFlowSolver> solver = createDataFlowSolver();
  triton::BufferRegionAnalysis *analysis =
      solver->load<triton::BufferRegionAnalysis>();
  if (failed(solver->initializeAndRun(module)))
    return failure();

  SmallVector<std::pair<Value, RegionInfo>> candidates[numMemTypes];
  DenseSet<Value> seenValues;
  auto collectCandidates = [&](Value value) {
    SmallVector<Value> pending = {value};
    while (!pending.empty()) {
      Value current = pending.pop_back_val();
      if (!seenValues.insert(current).second)
        continue;
      auto type = dyn_cast<MemDescType>(current.getType());
      if (!type)
        continue;
      std::optional<MemType> memType;
      if (isa<SharedMemorySpaceAttr>(type.getMemorySpace()))
        memType = MemType::SHARED_MEM;
      else if (isa<TensorMemorySpaceAttr>(type.getMemorySpace()))
        memType = MemType::TENSOR_MEM;
      if (!memType)
        continue;
      candidates[static_cast<int>(*memType)].push_back(
          {current, analysis->getLatticeElement(current)->getValue()});
      if (auto select = current.getDefiningOp<arith::SelectOp>())
        pending.append({select.getTrueValue(), select.getFalseValue()});
    }
  };
  SmallVector<BufferRegion> staticSharedRegions;
  unsigned numCTAs = lookupNumCTAs(module);
  entryPoint.walk([&](Operation *op) {
    for (const MemoryAccess &access : getMemoryAccesses(op))
      collectCandidates(access.value);

    if (numCTAs > 1 && !isa<AsyncSharedStoreOp>(op)) {
      if (auto access = getSharedMemoryAccess(op)) {
        auto regions = getSharedAccessRegions(*access, *analysis);
        if (!regions.empty())
          bufferAccessRegions[{op, access->buffer}] = std::move(regions);
      }
    }

    auto info = getConSanMemEffectsOpInfo(hooks, op);
    if (!info)
      return;
    for (const auto &barrier : info->barriers)
      collectCandidates(barrier.barrier);
    for (const auto &effect : info->operandEffects)
      if (auto *buffer =
              std::get_if<MemEffectsOpInfo::Effects::StaticSharedBuffer>(
                  &effect.buffer))
        staticSharedRegions.push_back(buffer->getRegion(numCTAs));
  });

  analysis->calculateUsedBufferRegions(entryPoint);
  barrierRegions = analysis->getAllUsedBufferRegions(
      BufferRegionAnalysis::RegionType::BARRIER);

  for (MemType memType : {MemType::SHARED_MEM, MemType::TENSOR_MEM}) {
    int iMemType = (int)memType;
    auto regionType = memType == MemType::SHARED_MEM
                          ? BufferRegionAnalysis::SHARED_MEMORY
                          : BufferRegionAnalysis::TENSOR_MEMORY;
    SmallVector<BufferRegion> regions =
        analysis->getAllUsedBufferRegions(regionType);
    if (memType == MemType::SHARED_MEM) {
      llvm::append_range(regions, staticSharedRegions);
      // TMA messages define independently completed regions. Register tiles
      // select lanes from this partition without subdividing them further.
      for (const auto &[key, accesses] : bufferAccessRegions) {
        if (!isa<TMALoadLikeOpInterface>(key.first))
          continue;
        for (const auto &access : accesses)
          regions.push_back(access.region);
      }
    }
    llvm::sort(regions);
    regions.erase(std::unique(regions.begin(), regions.end()), regions.end());
    bool hasUnknown = analysis->hasUnknownUsedBufferRegions(regionType);

    if (regions.empty() && !hasUnknown)
      continue;

    bufferRegions[iMemType] = regions;
    bufferStatePlans[iMemType] =
        triton::createBufferStatePlan(bufferRegions[iMemType], hasUnknown);

    if (memType == MemType::SHARED_MEM) {
      for (const BufferRegion &barrier : barrierRegions) {
        auto it = llvm::lower_bound(regions, barrier);
        unsigned id = std::distance(regions.begin(), it);
        barrierBufferMasks.push_back(
            bufferStatePlans[iMemType].regionMasks[id]);
      }
    }

    for (const auto &[value, regionInfo] : candidates[iMemType]) {
      BufferStateCandidates stateCandidates;
      stateCandidates.unknown = regionInfo.isUnknown();
      for (const BufferRegionView &view : regionInfo.views) {
        const BufferRegion &candidate = view.region;
        auto it = llvm::lower_bound(regions, candidate);
        if (it == regions.end() || !(*it == candidate)) {
          InFlightDiagnostic diag = emitError(
              value.getLoc(),
              "accessed exact buffer-region candidate is absent from the "
              "ConSan registry: ");
          candidate.print(diag);
          return failure();
        }
        uint32_t id = std::distance(regions.begin(), it);
        uint32_t ctaMask = 1u << view.affineCTAOffset;

        auto existing = llvm::find_if(
            stateCandidates.cases, [&](const BufferStateCandidate &state) {
              return state.baseOffset == candidate.baseOffset &&
                     state.ctaMask == ctaMask;
            });
        if (existing == stateCandidates.cases.end()) {
          stateCandidates.cases.push_back(
              {candidate.baseOffset, bufferStatePlans[iMemType].regionMasks[id],
               ctaMask});
        } else {
          existing->mask |= bufferStatePlans[iMemType].regionMasks[id];
        }
      }
      // Hash-table iteration must not determine the order of emitted cases.
      llvm::sort(stateCandidates.cases, [](const auto &lhs, const auto &rhs) {
        return std::tie(lhs.baseOffset, lhs.ctaMask) <
               std::tie(rhs.baseOffset, rhs.ctaMask);
      });
      bufferCandidates[iMemType].try_emplace(value, std::move(stateCandidates));
    }
  }
  // Keep descriptor tracking when every issuer covers its full footprint.
  bufferAccessRegions.remove_if([&](const auto &entry) {
    const auto &candidates =
        bufferCandidates[static_cast<int>(MemType::SHARED_MEM)].at(
            entry.first.second);
    return llvm::all_of(entry.second, [&](const auto &access) {
      auto [candidateIndex, mask] = getBufferAccessState(access, candidates);
      return mask == candidates.cases[candidateIndex].mask;
    });
  });
  return success();
}

int AuxDataMap::getClusterBarrierSlot(Operation *op) const {
  Region *group = getClusterBarrierGroupRegion(op);
  auto it = clusterBarrierSlots.find(group);
  assert(it != clusterBarrierSlots.end() &&
         "cluster barrier group must have a virtual barrier slot");
  return it->second;
}

void AuxDataMap::passToWarpSpecialize(FuncOp func, ValueType valueType,
                                      RegionToValueMap &map,
                                      int &captureCounter,
                                      int64_t &captureBytes) {
  ++captureCounter;
  captureBytes += getSharedMemorySize(valueType.value.getType());
  func.walk([&](WarpSpecializePartitionsOp op) {
    op->insertOperands(op.getNumOperands(), {valueType.value});
    for (Region &region : op.getPartitionRegions()) {
      // Pass the value as a pointer type (instead of the type of underlying
      // memory)
      region.addArgument(valueType.value.getType(), op.getLoc());
      Type newType = valueType.type;
      if (auto tensorType = dyn_cast<RankedTensorType>(newType)) {
        // If this is a tensor, make sure the layout matches the region's warp
        // count
        newType = getIntTensorType(
            &region, tensorType.getShape(),
            tensorType.getElementType().getIntOrFloatBitWidth());
      }
      map.insert(
          &region,
          ValueType{region.getArgument(region.getNumArguments() - 1), newType});
    }
  });
}

void AuxDataMap::createInWarpSpecialize(
    FuncOp func, RegionToValueMap &map,
    std::function<ValueType(ImplicitLocOpBuilder &)> createFn) {
  func.walk([&](WarpSpecializeOp op) {
    for (Region *region : op.getNonEmptyPartitionRegions()) {
      ImplicitLocOpBuilder b(region->getLoc(), region);
      b.setInsertionPointToStart(&region->getBlocks().front());
      map.insert(region, createFn(b));
    }
  });
}

std::optional<DirectedFence> getDirectedFence(Operation *op) {
  if (auto fence = dyn_cast<nvidia_gpu::FenceSyncRestrictOp>(op)) {
    using Kind = nvidia_gpu::FenceSyncRestrictKind;
    if (fence.getKind() == Kind::ASYNC_RELEASE)
      return DirectedFence::Release;
    if (fence.getKind() == Kind::ASYNC_ACQUIRE)
      return DirectedFence::Acquire;
  }
  return std::nullopt;
}

bool hasDirectedHandoff(ModuleOp module) {
  bool release = false, acquire = false;
  module.walk([&](nvidia_gpu::FenceSyncRestrictOp fence) {
    auto kind = getDirectedFence(fence);
    release |= kind == DirectedFence::Release;
    acquire |= kind == DirectedFence::Acquire;
  });
  return release && acquire;
}
} // namespace mlir::triton::instrument

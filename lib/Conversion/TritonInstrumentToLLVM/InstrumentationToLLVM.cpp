#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "third_party/nvidia/include/Dialect/NVGPU/IR/Dialect.h"
#include "third_party/nvidia/include/TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"
#include "third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/TritonGPUInterfaces.h"
#include "triton/Dialect/TritonInstrument/IR/Dialect.h"
#include "triton/Dialect/TritonInstrument/IR/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"
#include <limits>

namespace {

namespace tt = mlir::triton;
namespace ttg = tt::gpu;
namespace tti = mlir::triton::instrument;
namespace ttng = mlir::triton::nvidia_gpu;

// The first 24 bits of the shared memory object are CTA-invariant
// The next 4 bits are the CTA index
constexpr uint32_t kSharedMemoryObjectMask = (1u << 24) - 1;

////////////////////////////////////////////
// Patterns
////////////////////////////////////////////

struct AssertUniformOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalAssertUniformOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(tti::ExperimentalAssertUniformOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    TritonLLVMIRRewriter b(op.getLoc(), rewriter);
    Value tid = getThreadId(b, op.getLoc());
    Value threadIdIsNotZero = b.icmp_ne(tid, b.i32_val(0));
    Value condition = b.or_(threadIdIsNotZero, adaptor.getCondition());
    AssertOp::create(rewriter, op.getLoc(), condition, adaptor.getMessage());
    rewriter.eraseOp(op);
    return success();
  }
};

struct BufferDescriptorsOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalBufferDescriptorsOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(tti::ExperimentalBufferDescriptorsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto offsets = adaptor.getOffsets();
    auto lengths = adaptor.getLengths();
    assert(offsets.size() == lengths.size() && "Mismatched descriptor arrays");

    auto tensorType = cast<RankedTensorType>(op.getResult().getType());
    auto encoding =
        cast<ttg::DistributedEncodingTrait>(tensorType.getEncoding());
    assert(tensorType.getRank() == 1 &&
           "descriptor tables must have shape [descriptor]");
    assert(static_cast<int64_t>(offsets.size()) ==
               tensorType.getShape().back() &&
           "Descriptor data must match the descriptor dimension");

    SmallVector<uint64_t> offsetVals;
    offsetVals.reserve(offsets.size());
    for (int32_t offset : offsets)
      offsetVals.push_back(static_cast<uint32_t>(offset));
    Value pointerTensor =
        createInitializedIntArrayTensor(rewriter, loc, encoding, offsetVals);

    TritonLLVMOpBuilder b(loc, rewriter);
    auto i64Ty = rewriter.getIntegerType(64);
    Value baseTensor = nullptr;
    if (op.getMemType() == tti::MemType::SHARED_MEM) {
      auto func = op->getParentOfType<FunctionOpInterface>();
      Value base = getSharedMemoryBase(rewriter, func);
      baseTensor = triton::SplatOp::create(rewriter, loc, tensorType, base);
    } else {
      assert(op.getMemType() == tti::MemType::TENSOR_MEM &&
             "Unsupported memory type");
      Value basePtr = nvgpu::TensorMemoryBaseAddress::create(rewriter, loc);
      Value base = b.ptrtoint(i64Ty, basePtr);
      baseTensor = triton::SplatOp::create(rewriter, loc, tensorType, base);
    }

    pointerTensor = arith::AddIOp::create(
        rewriter, loc, pointerTensor.getType(), pointerTensor, baseTensor);

    SmallVector<uint64_t> maskVals(offsets.size(),
                                   op.getMemType() == tti::MemType::SHARED_MEM
                                       ? kSharedMemoryObjectMask
                                       : 0xffffffffu);
    Value maskTensor =
        createInitializedIntArrayTensor(rewriter, loc, encoding, maskVals);
    Value trimmedPointers = arith::AndIOp::create(
        rewriter, loc, pointerTensor.getType(), pointerTensor, maskTensor);

    SmallVector<uint64_t> lengthVals;
    lengthVals.reserve(lengths.size());
    for (int32_t length : lengths)
      lengthVals.push_back(static_cast<uint64_t>(static_cast<uint32_t>(length))
                           << 32);
    Value lengthTensor =
        createInitializedIntArrayTensor(rewriter, loc, encoding, lengthVals);

    Value bufDescriptors =
        arith::OrIOp::create(rewriter, loc, trimmedPointers.getType(),
                             trimmedPointers, lengthTensor);
    rewriter.replaceOp(op, bufDescriptors);
    return success();
  }

  Value createInitializedIntArrayTensor(OpBuilder &builder, Location loc,
                                        ttg::DistributedEncodingTrait encoding,
                                        ArrayRef<uint64_t> values) const {
    int64_t size = values.size();
    assert(llvm::isPowerOf2_64(size) && "Expected power of 2");
    auto tensorType =
        RankedTensorType::get({size}, builder.getIntegerType(64), encoding);
    SmallVector<APInt> apInts = llvm::to_vector(
        llvm::map_range(values, [](uint64_t v) { return APInt(64, v); }));
    auto denseAttr = DenseElementsAttr::get(tensorType, apInts);
    return arith::ConstantOp::create(builder, loc, tensorType, denseAttr);
  }

  Value getSharedMemoryBase(ConversionPatternRewriter &rewriter,
                            FunctionOpInterface func) const {
    Location loc = func.getLoc();
    Value basePtr = LLVM::getStackPointer(rewriter, func);
    auto i64Ty = rewriter.getIntegerType(64);
    TritonLLVMOpBuilder b(loc, rewriter);
    return b.ptrtoint(i64Ty, basePtr);
  }
};

Value createLockOwnerPredicate(const TargetInfoBase &targetInfo, OpBuilder &b,
                               Location loc) {
  if (targetInfo.isCuda())
    return mlir::LLVM::NVIDIA::createElectPredicateWarp0(loc, b);
  TritonLLVMOpBuilder tb(loc, b);
  auto [laneId, warpId] = getLaneAndWarpId(b, loc);
  Value lane0 = tb.icmp_eq(laneId, tb.i32_val(0));
  Value warp0 = tb.icmp_eq(warpId, tb.i32_val(0));
  return tb.and_(lane0, warp0);
}

struct LockAcquireOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalLockAcquireOp> {
  explicit LockAcquireOpConversion(LLVMTypeConverter &typeConverter,
                                   const TargetInfoBase &targetInfo)
      : ConvertOpToLLVMPattern<tti::ExperimentalLockAcquireOp>(typeConverter),
        targetInfo(targetInfo) {}

  LogicalResult matchAndRewrite(tti::ExperimentalLockAcquireOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    b.setInsertionPoint(op);
    Value lock = op.getLock();

    Type elType = cast<PointerType>(lock.getType()).getPointeeType();
    assert(elType == b.getI32Type() && "Expected i32 lock element type");

    if (targetInfo.isCuda() && op.getUncontended()) {
      triton::gpu::BarrierOp::create(b, loc,
                                     triton::gpu::AddrSpace::GlobalRead |
                                         triton::gpu::AddrSpace::GlobalWrite);
      b.eraseOp(op);
      return success();
    }

    // Build: do { old = atom.global.acquire.cas.b32 [lock], 0, 1; } while (old
    // != 0);
    Block *prevBlock2 = b.getInsertionBlock();
    Block *whileBlock = prevBlock2->splitBlock(b.getInsertionPoint());
    Block *endBlock = whileBlock->splitBlock(whileBlock->begin());
    b.setInsertionPointToEnd(prevBlock2);

    Value elect = createLockOwnerPredicate(targetInfo, b, loc);
    if (op.getPred()) {
      elect = arith::AndIOp::create(b, loc, elect, op.getPred());
    }
    LLVM::CondBrOp::create(b, loc, elect, whileBlock, endBlock);

    b.setInsertionPointToEnd(whileBlock);

    auto i32 = b.getI32Type();
    Value zero =
        arith::ConstantOp::create(b, loc, i32, b.getIntegerAttr(i32, 0));
    Value one =
        arith::ConstantOp::create(b, loc, i32, b.getIntegerAttr(i32, 1));

    if (targetInfo.isCuda()) {
      // PTX acquire also applies when the comparison fails.
      auto scope = op.getCtaLocal() ? MemSyncScope::CTA : MemSyncScope::GPU;
      Value result = LLVM::AtomicCmpXchgOp::create(
          b, loc, adaptor.getLock(), zero, one, LLVM::AtomicOrdering::acquire,
          LLVM::AtomicOrdering::acquire, targetInfo.getAtomicSyncScope(scope));
      Value acquired = TritonLLVMOpBuilder(loc, b).extract_val(result, 1);
      LLVM::CondBrOp::create(b, loc, acquired, endBlock, whileBlock);
    } else {
      Value oldVal = LLVM::AtomicRMWOp::create(
          b, loc, LLVM::AtomicBinOp::xchg, adaptor.getLock(), one,
          LLVM::AtomicOrdering::acquire,
          StringAttr::get(b.getContext(), "agent"));
      Value acquired =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, oldVal, zero);
      LLVM::CondBrOp::create(b, loc, acquired, endBlock, whileBlock);
    }

    b.setInsertionPointToStart(endBlock);
    triton::gpu::BarrierOp::create(b, loc,
                                   triton::gpu::AddrSpace::GlobalRead |
                                       triton::gpu::AddrSpace::GlobalWrite);
    b.eraseOp(op);
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

struct LockReleaseOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalLockReleaseOp> {
  explicit LockReleaseOpConversion(LLVMTypeConverter &typeConverter,
                                   const TargetInfoBase &targetInfo)
      : ConvertOpToLLVMPattern<tti::ExperimentalLockReleaseOp>(typeConverter),
        targetInfo(targetInfo) {}

  LogicalResult matchAndRewrite(tti::ExperimentalLockReleaseOp op,
                                OpAdaptor adaptor,
                                ConversionPatternRewriter &b) const override {
    Location loc = op.getLoc();
    b.setInsertionPoint(op);
    Value lock = op.getLock();
    if (op.getPred()) {
      auto [prevBlock, ifBlock, thenBlock] =
          createIfBlock(b, loc, op.getPred());
      b.setInsertionPointToStart(ifBlock);
    }

    Type elType = cast<PointerType>(lock.getType()).getPointeeType();
    assert(elType == b.getI32Type() && "Expected i32 lock element type");

    triton::gpu::BarrierOp::create(b, loc,
                                   triton::gpu::AddrSpace::GlobalRead |
                                       triton::gpu::AddrSpace::GlobalWrite);

    if (targetInfo.isCuda() && op.getUncontended()) {
      b.eraseOp(op);
      return success();
    }

    auto i32 = b.getI32Type();
    Value zero =
        arith::ConstantOp::create(b, loc, i32, b.getIntegerAttr(i32, 0));

    Value elect = createLockOwnerPredicate(targetInfo, b, loc);
    if (targetInfo.isCuda()) {
      PTXBuilder ptx;
      auto *dstOpr = ptx.newOperand("=r", /*init=*/true);
      auto *ptrOpr = ptx.newAddrOperand(adaptor.getLock(), "l");
      auto *valOpr = ptx.newOperand(zero, "r");
      auto &atom = *ptx.create("atom");
      atom.global()
          .o("release")
          .o(op.getCtaLocal() ? "cta" : "gpu")
          .o("exch")
          .o("b32");
      atom(dstOpr, ptrOpr, valOpr).predicate(elect);
      ptx.launch(b, loc, i32);
    } else {
      auto [prevBlock, ifBlock, thenBlock] = createIfBlock(b, loc, elect);
      b.setInsertionPointToStart(ifBlock);
      LLVM::AtomicRMWOp::create(b, loc, LLVM::AtomicBinOp::xchg,
                                adaptor.getLock(), zero,
                                LLVM::AtomicOrdering::release,
                                StringAttr::get(b.getContext(), "agent"));
    }

    b.eraseOp(op);
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

struct MemDescToI32OpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalMemDescToI32Op> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalMemDescToI32Op>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(tti::ExperimentalMemDescToI32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value converted =
        getMemDescAddress(rewriter, loc, getTypeConverter(),
                          op.getMemdesc().getType(), adaptor.getMemdesc());
    rewriter.replaceOp(op, converted);
    return success();
  }
};

struct MemoryOffsetToI32OpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalMemoryOffsetToI32Op> {
public:
  using ConvertOpToLLVMPattern<
      tti::ExperimentalMemoryOffsetToI32Op>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(tti::ExperimentalMemoryOffsetToI32Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    TritonLLVMOpBuilder b(op.getLoc(), rewriter);
    auto i32Ty = rewriter.getI32Type();
    Value base;
    if (op.getMemType() == tti::MemType::SHARED_MEM) {
      auto func = op->getParentOfType<FunctionOpInterface>();
      assert(func && "memory offset must be inside a function");
      base = b.ptrtoint(i32Ty, LLVM::getStackPointer(rewriter, func));
    } else {
      assert(op.getMemType() == tti::MemType::TENSOR_MEM &&
             "unsupported memory type");
      Value basePtr =
          nvgpu::TensorMemoryBaseAddress::create(rewriter, op.getLoc());
      base = b.ptrtoint(i32Ty, basePtr);
    }

    Value address = b.add(base, b.i32_val(op.getOffset()));
    if (op.getMemType() == tti::MemType::SHARED_MEM)
      address = b.and_(address, b.i32_val(kSharedMemoryObjectMask));
    rewriter.replaceOp(op, address);
    return success();
  }
};

struct ClusterCTAIdOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalClusterCTAIdOp> {
  ClusterCTAIdOpConversion(const LLVMTypeConverter &converter,
                           const TargetInfoBase &targetInfo,
                           PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<tti::ExperimentalClusterCTAIdOp>(converter,
                                                                benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalClusterCTAIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value blockId = targetInfo.getClusterCTAId(rewriter, loc);
    rewriter.replaceOp(op, blockId);
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

struct GatherScatterCTAMasksOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalGatherScatterCTAMasksOp> {
  GatherScatterCTAMasksOpConversion(const LLVMTypeConverter &converter,
                                    const TargetInfoBase &targetInfo)
      : ConvertOpToLLVMPattern(converter), targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalGatherScatterCTAMasksOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    TritonLLVMOpBuilder b(loc, rewriter);
    auto layout =
        ttg::toLinearLayout(op.getIndices().getType())
            .removeZeroBasesAlongDim(rewriter.getStringAttr("register"));
    auto indices =
        unpackUniqueTensorElements(loc, adaptor.getIndices(), rewriter);
    auto addresses =
        computeBlockLocalOffsets(loc, op.getMemdesc(), layout, indices,
                                 op.getAxis(), rewriter, targetInfo);
    SmallVector<Value> mask;
    if (adaptor.getMask())
      mask = unpackUniqueTensorElements(loc, adaptor.getMask(), rewriter);

    Value zero = b.i32_val(0);
    Value one = b.i32_val(1);
    Value currentCTA = targetInfo.getClusterCTAId(rewriter, loc);
    Value laneTargets = zero;
    for (auto [i, address] : llvm::enumerate(addresses)) {
      Value target = address.second ? address.second : currentCTA;
      Value bit = b.shl(one, target);
      if (!mask.empty())
        bit = b.select(mask[i], bit, zero);
      laneTargets = b.or_(laneTargets, bit);
    }

    rewriter.replaceOp(op, packUniqueTensorElements(loc, getTypeConverter(),
                                                    {laneTargets}, rewriter,
                                                    op.getType()));
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

static SmallVector<std::pair<Value, Value>>
computeLocalOffsetsWithLogicalOffsets(Location loc, ttg::MemDescType memDescTy,
                                      RankedTensorType regTy,
                                      ArrayRef<Value> idxValues, unsigned axis,
                                      ArrayRef<Value> offsets,
                                      RewriterBase &rewriter,
                                      const TargetInfoBase &targetInfo) {
  MLIRContext *ctx = memDescTy.getContext();
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto sharedLayout = ttg::toLinearLayoutIgnoringPadding(memDescTy);
  LinearLayout invSharedLayout = sharedLayout.pseudoinvert();
  auto allDims = tt::standardOutDimNames(ctx, memDescTy.getRank());
  auto kOffset = str_attr("offset");
  auto kBlock = str_attr("block");
  bool crossCTA = invSharedLayout.getOutDimSize(kBlock) > 1;
  assert(offsets.size() == allDims.size());

  auto regLayout = ttg::toLinearLayout(regTy);
  auto coords = emitIndices(loc, rewriter, targetInfo, regLayout, regTy,
                            /*withCTAOffset=*/true);
  SmallVector<std::pair<Value, Value>> offsetAndBlock;
  offsetAndBlock.reserve(idxValues.size());
  for (auto [coords, idxVal] : llvm::zip(coords, idxValues)) {
    Value idx = idxVal;
    unsigned idxWidth = idx.getType().getIntOrFloatBitWidth();
    if (idxWidth > 32)
      idx = b.trunc(i32_ty, idx);
    else if (idxWidth < 32)
      idx = b.zext(i32_ty, idx);

    SmallVector<Value> indices(coords);
    indices[axis] = idx;
    for (auto [dim, offset] : llvm::enumerate(offsets))
      indices[dim] = b.add(indices[dim], offset);

    SmallVector<std::pair<StringAttr, Value>> inputs;
    for (auto [dim, index] : llvm::zip(allDims, indices))
      inputs.push_back({dim, index});
    auto outputs = applyLinearLayout(loc, rewriter, invSharedLayout, inputs);
    assert(outputs.size() == 2);
    assert(outputs[0].first == kOffset && outputs[1].first == kBlock);
    offsetAndBlock.push_back(
        {outputs[0].second, crossCTA ? outputs[1].second : Value()});
  }
  return offsetAndBlock;
}

struct LocalLoadTileOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalLocalLoadTileOp> {
  LocalLoadTileOpConversion(const LLVMTypeConverter &converter,
                            const TargetInfoBase &targetInfo,
                            PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<tti::ExperimentalLocalLoadTileOp>(converter,
                                                                 benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalLocalLoadTileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto memDescTy = cast<ttg::MemDescType>(op.getSrc().getType());
    auto regTy = cast<RankedTensorType>(op.getType());
    auto typeConverter = getTypeConverter();

    Type llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    // Treat the aligned tile as a subview of the original allocation. Keep
    // its swizzle, parent offsets and allocation shape when computing
    // addresses.
    auto *ctx = op.getContext();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto tileTy = ttg::MemDescType::get(
        regTy.getShape(), memDescTy.getElementType(), memDescTy.getEncoding(),
        memDescTy.getMemorySpace(), memDescTy.getMutableMemory(),
        memDescTy.getAllocShape());
    auto offsets = smemObj.getOffsets();
    for (auto [offset, tile, size] :
         llvm::zip(offsets, adaptor.getTiles(), regTy.getShape()))
      offset = b.add(offset, b.mul(tile, b.i32_val(size)));
    LLVM::SharedMemoryObject tile(smemObj.getBases(), llvmElemTy, offsets);
    auto reg = ttg::toLinearLayout(regTy).removeZeroBasesAlongDim(
        str_attr("register"));
    auto shared = ttg::toLinearLayoutIgnoringPadding(tileTy);
    auto cvt = reg.compose(shared.pseudoinvert());
    // The dynamic tile origin may swizzle low address bits. Limit each vector
    // to the contiguous elements below the first bit the origin can change.
    uint64_t mask = LLVM::SharedMemoryObject::getMaskSpanOffsets(tileTy);
    std::optional<int> maxVec;
    if (mask)
      maxVec = mask & -mask;
    auto [lane, warp] = getLaneAndWarpId(rewriter, loc);
    auto values = lowerLdSt(loc, ctx, cvt, {}, llvmElemTy, tile.getBases(), {},
                            tile.getShmemOffset(loc, rewriter, tileTy), mask,
                            b.i32_val(0), 0, lane, warp, rewriter, targetInfo,
                            maxVec, makeSharedLoadEmitter(targetInfo, op));
    rewriter.replaceOp(op, packUniqueTensorElements(loc, typeConverter, values,
                                                    rewriter, regTy));
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

struct LocalGatherOpConversion
    : public ConvertOpToLLVMPattern<tti::ExperimentalLocalGatherOp> {
  LocalGatherOpConversion(const LLVMTypeConverter &converter,
                          const TargetInfoBase &targetInfo,
                          PatternBenefit benefit = 1)
      : ConvertOpToLLVMPattern<tti::ExperimentalLocalGatherOp>(converter,
                                                               benefit),
        targetInfo(targetInfo) {}

  LogicalResult
  matchAndRewrite(tti::ExperimentalLocalGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto memDescTy = cast<ttg::MemDescType>(op.getSrc().getType());
    auto regTy = cast<RankedTensorType>(op.getType());
    auto typeConverter = getTypeConverter();

    Type llvmElemTy = typeConverter->convertType(memDescTy.getElementType());
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                         llvmElemTy, rewriter);
    auto idxValues = unpackTensorElements(loc, adaptor.getIndices(), rewriter,
                                          op.getIndices().getType());
    SmallVector<Value> offsets(adaptor.getOffsets());

    auto offsetAndBlock = computeLocalOffsetsWithLogicalOffsets(
        loc, memDescTy, regTy, idxValues, op.getAxis(), offsets, rewriter,
        targetInfo);
    auto addrs = materializeLocalAddrs(loc, memDescTy, smemObj, llvmElemTy,
                                       offsetAndBlock, rewriter);
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    SmallVector<Value> results =
        llvm::map_to_vector(addrs, [&](const LocalSharedMemoryAddress &addr) {
          return targetInfo.loadDShared(rewriter, loc, addr.ptr, addr.ctaId,
                                        llvmElemTy, b.true_val());
        });
    Value result =
        packTensorElements(loc, typeConverter, results, rewriter, regTy);

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  const TargetInfoBase &targetInfo;
};

} // namespace

void mlir::triton::populateInstrumentationToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    const TargetInfoBase &targetInfo) {
  patterns.add<AssertUniformOpConversion>(typeConverter);
  patterns.add<BufferDescriptorsOpConversion>(typeConverter);
  patterns.add<LockAcquireOpConversion>(typeConverter, targetInfo);
  patterns.add<LockReleaseOpConversion>(typeConverter, targetInfo);
  patterns.add<MemDescToI32OpConversion>(typeConverter);
  patterns.add<MemoryOffsetToI32OpConversion>(typeConverter);
  patterns.add<ClusterCTAIdOpConversion>(typeConverter, targetInfo);
  patterns.add<GatherScatterCTAMasksOpConversion>(typeConverter, targetInfo);
  patterns.add<LocalLoadTileOpConversion>(typeConverter, targetInfo);
  patterns.add<LocalGatherOpConversion>(typeConverter, targetInfo);
}

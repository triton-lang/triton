/*
 * Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "Dialect/NVGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TargetInfo.h"
#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/NVGPU/IR/NVGPUDialect.h"
#include "mlir/IR/Matchers.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/Support/MathExtras.h"

#include "Utility.h"
#include <type_traits>

using namespace mlir;
using namespace mlir::triton;

namespace ttg = mlir::triton::gpu;

void mlir::triton::NVIDIA::createFenceMBarrierInitReleaseCluster(
    OpBuilder &builder, Location loc, Value pred) {
  PTXBuilder ptxBuilder;
  auto &fence = *ptxBuilder.create("fence.mbarrier_init.release.cluster");
  fence().predicate(pred);
  ptxBuilder.launch(builder, loc, void_ty(builder.getContext()));
}

void mlir::triton::NVIDIA::createMBarrierInit(OpBuilder &builder, Location loc,
                                              Value pred, Value barrierPtr,
                                              Value count) {
  PTXBuilder ptxBuilder;
  SmallVector<PTXBuilder::Operand *> operands{
      ptxBuilder.newOperand(pred, "b"), ptxBuilder.newOperand(barrierPtr, "r")};
  llvm::APInt constant;
  std::string countOperand;
  if (matchPattern(count, m_ConstantInt(&constant))) {
    countOperand = std::to_string(constant.getZExtValue());
  } else {
    operands.push_back(ptxBuilder.newOperand(count, "r"));
    countOperand = "$2";
  }
  auto &init = *ptxBuilder.create("@$0 mbarrier.init.shared::cta.b64 [$1], " +
                                  countOperand + ";");
  init(operands, /*onlyAttachMLIRArgs=*/true);
  ptxBuilder.launch(builder, loc, void_ty(builder.getContext()));
}

namespace {
template <typename OpTy>
struct GridDependencyOpConversion : public ConvertOpToLLVMPattern<OpTy> {
  using ConvertOpToLLVMPattern<OpTy>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(OpTy op, typename OpTy::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto kind = std::is_same_v<OpTy, triton::GridDependencyWaitOp>
                    ? NVVM::GridDepActionKind::wait
                    : NVVM::GridDepActionKind::launch_dependents;
    rewriter.replaceOpWithNewOp<NVVM::GriddepcontrolOp>(op, kind);
    return success();
  }
};

Value getElectWarp0OrThread0(const NVIDIA::TargetInfo &targetInfo,
                             TritonLLVMOpBuilder &b) {
  if (targetInfo.getComputeCapability() >= 90) {
    return LLVM::NVIDIA::createElectPredicateWarp0(b.loc, *b.builder);
  } else {
    auto tid = getThreadId(*b.builder, b.loc);
    return b.icmp_eq(tid, b.i32_val(0));
  }
}

// Only bit 0 of the CTA rank varies within a fallback pair.
Value getBarrierCount(Location loc, ConversionPatternRewriter &rewriter,
                      unsigned fullCount, unsigned pairCount) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto mod =
      rewriter.getInsertionBlock()->getParentOp()->getParentOfType<ModuleOp>();
  if (fullCount == pairCount ||
      !triton::nvidia_gpu::getModuleClusterFallback(mod))
    return b.i32_val(fullCount);
  Value size = NVVM::ClusterDimBlocksXOp::create(rewriter, loc, i32_ty);
  return b.select(b.icmp_eq(size, b.i32_val(2)), b.i32_val(pairCount),
                  b.i32_val(fullCount));
}

struct FromCTALowering {
  Value pred;
  Value barrierPtr;
  Value multicastMask;
};

FromCTALowering getFromCTALowering(Location loc,
                                   ConversionPatternRewriter &rewriter,
                                   Value barrierPtr, Value id, uint32_t fromCTA,
                                   bool supportsMBarrierMulticast) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  uint32_t broadcastMask =
      (triton::gpu::lookupNumCTAs(rewriter) - 1) & ~fromCTA;
  Type i32Ty = rewriter.getIntegerType(32);

  // Lanes enumerate the destination bits from low to high. In a pair,
  // only the first one or two lanes address CTAs in the running cluster.
  Value pred;
  if (supportsMBarrierMulticast) {
    pred = b.icmp_eq(id, b.i32_val(0));
  } else {
    Value destinations =
        getBarrierCount(loc, rewriter, 1u << llvm::popcount(broadcastMask),
                        1u << (broadcastMask & 1));
    pred = b.icmp_ult(id, destinations);
  }
  Value ctaId = NVVM::ClusterId::create(rewriter, loc, i32Ty);
  Value sourceCTA = b.and_(ctaId, b.i32_val(broadcastMask));
  pred = b.and_(pred, b.icmp_eq(sourceCTA, b.i32_val(0)));

  if (supportsMBarrierMulticast)
    return {
        pred, barrierPtr,
        LLVM::NVIDIA::createMulticastMask(loc, rewriter, broadcastMask, ctaId)};

  Value peerOffset = b.i32_val(0);
  unsigned srcBit = 0;
  for (uint32_t mask = broadcastMask; mask; mask &= mask - 1, ++srcBit) {
    unsigned dstBit = llvm::countr_zero(mask);
    Value bit = b.and_(id, b.i32_val(1u << srcBit));
    peerOffset = b.or_(peerOffset, b.shl(bit, b.i32_val(dstBit + 24 - srcBit)));
  }
  Value barrierInt = b.ptrtoint(i32Ty, barrierPtr);
  Value peerBarrierInt = b.xor_(barrierInt, peerOffset);
  Value peerBarrierPtr = b.inttoptr(barrierPtr.getType(), peerBarrierInt);
  return {pred, peerBarrierPtr, {}};
}

struct FenceAsyncGlobalOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::FenceAsyncGlobalOp> {
  using ConvertOpToLLVMPattern<
      triton::nvidia_gpu::FenceAsyncGlobalOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::FenceAsyncGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<NVVM::FenceProxyOp>(
        op, NVVM::ProxyKind::async_global, NVVM::SharedSpaceAttr{});
    return success();
  }
};

struct FenceAsyncSharedOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::FenceAsyncSharedOp> {
  using ConvertOpToLLVMPattern<
      triton::nvidia_gpu::FenceAsyncSharedOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::FenceAsyncSharedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto kind = NVVM::ProxyKind::async_shared;
    auto space = op.getBCluster() ? NVVM::SharedSpace::shared_cluster
                                  : NVVM::SharedSpace::shared_cta;
    auto ctx = rewriter.getContext();
    auto spaceAttr = NVVM::SharedSpaceAttr::get(ctx, space);
    rewriter.replaceOpWithNewOp<NVVM::FenceProxyOp>(op, kind, spaceAttr);
    return success();
  }
};

struct FenceMBarrierInitReleaseClusterOpConversion
    : public ConvertOpToLLVMPattern<
          triton::nvidia_gpu::FenceMBarrierInitReleaseClusterOp> {
  using ConvertOpToLLVMPattern<
      triton::nvidia_gpu::FenceMBarrierInitReleaseClusterOp>::
      ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::FenceMBarrierInitReleaseClusterOp op,
                  OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // The fence only orders initializations issued by the same thread.
    Value pred = LLVM::NVIDIA::createElectPredicateWarp0(loc, rewriter);

    NVIDIA::createFenceMBarrierInitReleaseCluster(rewriter, loc, pred);

    rewriter.eraseOp(op);
    return success();
  }
};

struct InitBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::InitBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  const NVIDIA::TargetInfo *targetInfo;
  InitBarrierOpConversion(LLVMTypeConverter &typeConverter,
                          PatternBenefit benefit,
                          NVIDIA::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::InitBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);

    // We use an elect predicate to tell ptxas that the operation is uniform,
    // which results in better codegen.
    Value pred = getElectWarp0OrThread0(*targetInfo, b);

    if (auto leaderPred =
            LLVM::NVIDIA::getLeaderCTAPredicate(loc, rewriter, barrierTy))
      pred = b.and_(pred, *leaderPred);

    auto numCTAs = triton::gpu::lookupNumCTAs(op);
    // The lead barrier accounts for all arrives from CTAs that broadcast into
    // the same barrier.
    auto countScale = numCTAs / barrierTy.getNumElements();
    auto broadcastMask = LLVM::NVIDIA::getCGABroadcastMask(barrierTy);
    Value count = getBarrierCount(loc, rewriter, op.getCount() * countScale,
                                  op.getCount() << (broadcastMask & 1));
    NVIDIA::createMBarrierInit(rewriter, loc, pred, smemObj.getBase(), count);
    rewriter.eraseOp(op);
    return success();
  }
};

struct InvalBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::InvalBarrierOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  const NVIDIA::TargetInfo *targetInfo;
  InvalBarrierOpConversion(LLVMTypeConverter &typeConverter,
                           PatternBenefit benefit,
                           NVIDIA::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::InvalBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);

    // We use an elect predicate to tell ptxas that the operation is uniform,
    // which results in better codegen.
    Value pred = getElectWarp0OrThread0(*targetInfo, b);
    if (auto leaderPred =
            LLVM::NVIDIA::getLeaderCTAPredicate(loc, rewriter, barrierTy))
      pred = b.and_(pred, *leaderPred);
    Value barrierPtr = LLVM::NVIDIA::getLeaderAddress(
        loc, rewriter, smemObj.getBase(), barrierTy);
    ::mlir::triton::PTXBuilder ptxBuilder;
    const std::string ptx = "@$0 mbarrier.inval.shared::cta.b64 [$1];";
    auto &barSyncOp = *ptxBuilder.create(ptx);
    barSyncOp({ptxBuilder.newOperand(pred, "b"),
               ptxBuilder.newOperand(barrierPtr, "r")},
              /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(op->getContext());
    ptxBuilder.launch(rewriter, loc, voidTy);
    rewriter.eraseOp(op);
    return success();
  }
};

struct BarrierExpectConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::BarrierExpectOp> {
  bool supportsMBarrierMulticast;
  BarrierExpectConversion(LLVMTypeConverter &typeConverter,
                          PatternBenefit benefit,
                          bool supportsMBarrierMulticast)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        supportsMBarrierMulticast(supportsMBarrierMulticast) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::BarrierExpectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);
    unsigned size = op.getSize();
    if (op.getPerWarp())
      size /= ttg::lookupNumWarps(op);
    bool isCrossClusterBarrier =
        LLVM::NVIDIA::getCGABroadcastMask(barrierTy) != 0;
    Value barrierPtr = LLVM::NVIDIA::getLeaderAddress(
        loc, rewriter, smemObj.getBase(), barrierTy);
    Value multicastMask;
    // Each expectation registers its bytes before consuming its arrival, so
    // pending arrivals keep the phase open even when TMA copies complete first.
    Value id =
        op.getPerWarp() ? getLaneId(rewriter, loc) : getThreadId(rewriter, loc);
    Value pred = b.icmp_eq(id, b.i32_val(0));
    if (std::optional<uint32_t> fromCTA = op.getFromCTA()) {
      FromCTALowering lowering =
          getFromCTALowering(loc, rewriter, smemObj.getBase(), id, *fromCTA,
                             supportsMBarrierMulticast);
      pred = lowering.pred;
      barrierPtr = lowering.barrierPtr;
      multicastMask = lowering.multicastMask;
      isCrossClusterBarrier = true;
    }
    pred = b.and_(pred, adaptor.getPred());

    ::mlir::triton::PTXBuilder expectPtxBuilder;
    const std::string expectPtx =
        "@$0 mbarrier.arrive.expect_tx." +
        std::string(isCrossClusterBarrier ? "shared::cluster" : "shared::cta") +
        std::string(multicastMask ? ".multicast::cluster::32b" : "") +
        ".b64 _, [$1], " + std::to_string(size) +
        std::string(multicastMask ? ", $2" : "") + ";";
    auto &expectOp = *expectPtxBuilder.create(expectPtx);
    SmallVector<PTXBuilder::Operand *, 3> operands = {
        expectPtxBuilder.newOperand(pred, "b"),
        expectPtxBuilder.newOperand(barrierPtr, "r")};
    if (multicastMask)
      operands.push_back(expectPtxBuilder.newOperand(multicastMask, "r"));
    expectOp(operands, /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(op->getContext());
    expectPtxBuilder.launch(rewriter, loc, voidTy);

    rewriter.eraseOp(op);
    return success();
  }
};

struct WaitBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::WaitBarrierOp> {
  const NVIDIA::TargetInfo *targetInfo;
  WaitBarrierOpConversion(LLVMTypeConverter &typeConverter,
                          PatternBenefit benefit,
                          NVIDIA::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::WaitBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        op.getLoc(), adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);
    auto ctx = op.getContext();
    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto pred = adaptor.getPred();
    if (auto leaderPred =
            LLVM::NVIDIA::getLeaderCTAPredicate(loc, rewriter, barrierTy))
      pred = pred ? b.and_(pred, *leaderPred) : *leaderPred;

    bool predicated = pred && !matchPattern(pred, m_NonZero());
    std::string ptx;
    if (targetInfo->getComputeCapability() < 90) {
      if (!predicated) {
        ptx = R"(
{
	.reg .pred complete;
	waitLoop:
	mbarrier.test_wait.parity.shared::cta.b64 complete, [$0], $1;
	@!complete nanosleep.u32 20;
	@!complete bra.uni waitLoop;
}
)";
      } else {
        ptx = R"(
{
	@!$2 bra.uni skipWait;
	.reg .pred complete;
	waitLoop:
	mbarrier.test_wait.parity.shared::cta.b64 complete, [$0], $1;
	@!complete nanosleep.u32 20;
	@!complete bra.uni waitLoop;
	skipWait:
}
)";
      }
    } else {
      if (!predicated) {
        ptx = R"(
{
	.reg .pred complete;
	waitLoop:
	mbarrier.try_wait.parity.shared::cta.b64 complete, [$0], $1;
	@!complete bra.uni waitLoop;
}
)";
      } else {
        ptx = R"(
{
	@!$2 bra.uni skipWait;
	.reg .pred complete;
	waitLoop:
	mbarrier.try_wait.parity.shared::cta.b64 complete, [$0], $1;
	@!complete bra.uni waitLoop;
	skipWait:
}
)";
      }
    }
    ::mlir::triton::PTXBuilder ptxBuilder;
    auto &waitLoop = *ptxBuilder.create(ptx);
    SmallVector<::mlir::triton::PTXBuilder::Operand *, 3> operands = {
        ptxBuilder.newOperand(smemObj.getBase(), "r"),
        ptxBuilder.newOperand(adaptor.getPhase(), "r")};
    if (predicated)
      operands.push_back(ptxBuilder.newOperand(pred, "b"));

    waitLoop(operands, /*onlyAttachMLIRArgs=*/true);
    ptxBuilder.launch(rewriter, loc, void_ty(ctx));
    rewriter.eraseOp(op);
    return success();
  }
};

struct ArriveBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::ArriveBarrierOp> {
  bool supportsMBarrierMulticast;
  ArriveBarrierOpConversion(LLVMTypeConverter &typeConverter,
                            PatternBenefit benefit,
                            bool supportsMBarrierMulticast)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        supportsMBarrierMulticast(supportsMBarrierMulticast) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::ArriveBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    unsigned count = op.getCount();
    if (op.getPerWarp()) {
      unsigned numWarps = ttg::lookupNumWarps(op);
      if (count % numWarps != 0)
        return op.emitOpError("per_warp count must be divisible by the warp "
                              "count before lowering");
      count /= numWarps;
    }

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto barrierTy = op.getAlloc().getType();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getAlloc(),
        typeConverter->convertType(barrierTy.getElementType()), rewriter);

    bool isCrossClusterBarrier =
        op.isMulticast() || LLVM::NVIDIA::getCGABroadcastMask(barrierTy) != 0;
    Value barrierPtr = LLVM::NVIDIA::getLeaderAddress(
        loc, rewriter, smemObj.getBase(), barrierTy);
    Value multicastMask;
    Value pred;
    // Warp-aligned partition offsets preserve the lane ID.
    Value id =
        op.getPerWarp() ? getLaneId(rewriter, loc) : getThreadId(rewriter, loc);
    if (std::optional<uint32_t> fromCTA = op.getFromCTA()) {
      // Routing may use several lane IDs to address peer CTAs.
      FromCTALowering lowering =
          getFromCTALowering(loc, rewriter, smemObj.getBase(), id, *fromCTA,
                             supportsMBarrierMulticast && !op.isMulticast());
      pred = lowering.pred;
      barrierPtr = lowering.barrierPtr;
      multicastMask = lowering.multicastMask;
      isCrossClusterBarrier = true;
    } else {
      pred = b.icmp_eq(id, b.i32_val(0));
    }
    if (op.getPred())
      pred = b.and_(pred, adaptor.getPred());
    if (op.isMulticast())
      multicastMask = LLVM::NVIDIA::createMulticastMask(
          loc, rewriter, static_cast<uint16_t>(op.getMulticastCTA()));
    // TODO: Add phase result as needed.
    std::stringstream ptxAsm;
    ptxAsm << "@$0 mbarrier.arrive."
           << (isCrossClusterBarrier ? "shared::cluster" : "shared::cta");
    if (multicastMask)
      ptxAsm << ".multicast::cluster::32b";
    ptxAsm << ".b64 _, [$1]";
    if (count > 1) {
      ptxAsm << ", " << count;
    }
    if (multicastMask)
      ptxAsm << ", $2";
    ptxAsm << ";";

    PTXBuilder ptxBuilder;
    SmallVector<PTXBuilder::Operand *, 3> operands = {
        ptxBuilder.newOperand(pred, "b"),
        ptxBuilder.newOperand(barrierPtr, "r")};
    if (multicastMask)
      operands.push_back(ptxBuilder.newOperand(multicastMask, "r"));

    auto arriveOp = *ptxBuilder.create(ptxAsm.str());
    arriveOp(operands, /*onlyAttachMLIRArgs=*/true);
    auto voidTy = void_ty(getContext());
    ptxBuilder.launch(rewriter, loc, voidTy);

    rewriter.eraseOp(op);
    return success();
  }
};

// CLC (Cluster Launch Control) Ops - Blackwell SM100+
struct CLCTryCancelOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::CLCTryCancelOp> {
  const NVIDIA::TargetInfo *targetInfo;
  CLCTryCancelOpConversion(LLVMTypeConverter &typeConverter,
                           PatternBenefit benefit,
                           NVIDIA::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::CLCTryCancelOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (targetInfo->getComputeCapability() < 100) {
      return op.emitError("CLC operations require SM100+ (Blackwell)");
    }

    auto loc = op.getLoc();

    // Use elect predicate - only one thread should issue CLC
    Value pred = LLVM::NVIDIA::createElectPredicateWarp0(loc, rewriter);

    auto numCTAs = ttg::lookupNumCTAs(op);
    if (numCTAs > 1) {
      TritonLLVMOpBuilder b(loc, rewriter);
      Value clusterCtaId = triton::nvgpu::ClusterCTAIdOp::create(rewriter, loc);
      pred = b.and_(pred, b.icmp_eq(clusterCtaId, b.i32_val(0)));
    }

    std::string ptxAsm = "@$2 clusterlaunchcontrol.try_cancel.async.shared::cta"
                         ".mbarrier::complete_tx::bytes";
    if (numCTAs > 1)
      ptxAsm += ".multicast::cluster::all";
    ptxAsm += ".b128 [$0], [$1];";

    PTXBuilder ptxBuilder;
    auto &clcOp = *ptxBuilder.create(ptxAsm);
    auto *resultOp = ptxBuilder.newOperand(adaptor.getResult(), "r");
    auto *mbarOp = ptxBuilder.newOperand(adaptor.getMbarrier(), "r");
    auto *predOp = ptxBuilder.newOperand(pred, "b");
    clcOp({resultOp, mbarOp, predOp}, /*onlyAttachMLIRArgs=*/true);

    auto voidTy = void_ty(getContext());
    ptxBuilder.launch(rewriter, loc, voidTy);

    rewriter.eraseOp(op);
    return success();
  }
};

struct CLCLoadResultOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::CLCLoadResultOp> {
  const NVIDIA::TargetInfo *targetInfo;
  CLCLoadResultOpConversion(LLVMTypeConverter &typeConverter,
                            PatternBenefit benefit,
                            NVIDIA::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::CLCLoadResultOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (targetInfo->getComputeCapability() < 100) {
      return op.emitError("CLC operations require SM100+ (Blackwell)");
    }

    auto loc = op.getLoc();
    auto smemObj = LLVM::getSharedMemoryObjectFromStruct(
        loc, adaptor.getSrc(),
        typeConverter->convertType(op.getSrc().getType().getElementType()),
        rewriter);
    TritonLLVMOpBuilder b(loc, rewriter);
    auto i128Ty = rewriter.getIntegerType(128);
    auto res = b.load(i128Ty, smemObj.getBase());
    rewriter.replaceOp(op, res);
    return success();
  }
};

struct CLCIsCanceledOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::CLCIsCanceledOp> {
  const NVIDIA::TargetInfo *targetInfo;
  CLCIsCanceledOpConversion(LLVMTypeConverter &typeConverter,
                            PatternBenefit benefit,
                            NVIDIA::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::CLCIsCanceledOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (targetInfo->getComputeCapability() < 100) {
      return op.emitError("CLC operations require SM100+ (Blackwell)");
    }

    rewriter.replaceOpWithNewOp<NVVM::ClusterLaunchControlQueryCancelOp>(
        op, NVVM::ClusterLaunchControlQueryType::IS_CANCELED,
        adaptor.getClcResult());

    return success();
  }
};

struct CLCGetProgramIdOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::CLCGetProgramIdOp> {
  const NVIDIA::TargetInfo *targetInfo;
  CLCGetProgramIdOpConversion(LLVMTypeConverter &typeConverter,
                              PatternBenefit benefit,
                              NVIDIA::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit),
        targetInfo(&targetInfo) {}

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::CLCGetProgramIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (targetInfo->getComputeCapability() < 100) {
      return op.emitError("CLC operations require SM100+ (Blackwell)");
    }

    auto loc = op.getLoc();

    using namespace llvm::Intrinsic;
    constexpr std::pair<ID, int> queries[] = {
        {nvvm_clusterlaunchcontrol_query_cancel_get_first_ctaid_x,
         kMaxGriddimx},
        {nvvm_clusterlaunchcontrol_query_cancel_get_first_ctaid_y,
         kMaxGriddimy},
        {nvvm_clusterlaunchcontrol_query_cancel_get_first_ctaid_z,
         kMaxGriddimz}};
    auto [intrinsic, maxGridDim] = queries[static_cast<unsigned>(op.getDim())];
    auto call = LLVM::createLLVMIntrinsicCallOp(
        rewriter, loc, llvm::Intrinsic::getName(intrinsic), op.getType(),
        adaptor.getClcResult());
    // A successful cancellation returns a raw CTA coordinate in [0,
    // maxGridDim).
    auto range =
        LLVM::ConstantRangeAttr::get(rewriter.getContext(), 32, 0, maxGridDim);
    auto resultAttrs = rewriter.getDictionaryAttr(
        rewriter.getNamedAttr(LLVM::LLVMDialect::getRangeAttrName(), range));
    call.setResAttrsAttr(rewriter.getArrayAttr(resultAttrs));
    Value result = call.getResult(0);

    // Cluster CTAs are distributed along X.
    if (op.getDim() == ProgramIDDim::X) {
      auto numCTAs = ttg::lookupNumCTAs(op);
      if (numCTAs > 1) {
        TritonLLVMOpBuilder b(loc, rewriter);
        result = b.sdiv(result, b.i32_val(numCTAs));
      }
    }

    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

void mlir::triton::NVIDIA::populateBarrierOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit, NVIDIA::TargetInfo &targetInfo) {
  bool supportsMBarrierMulticast = targetInfo.getComputeCapability() == 107;
  patterns.add<FenceAsyncGlobalOpConversion, FenceAsyncSharedOpConversion>(
      typeConverter, benefit);
  patterns.add<
      GridDependencyOpConversion<triton::GridDependencyWaitOp>,
      GridDependencyOpConversion<triton::GridDependencyLaunchDependentsOp>>(
      typeConverter, benefit);
  patterns.add<FenceMBarrierInitReleaseClusterOpConversion>(typeConverter,
                                                            benefit);
  patterns.add<InitBarrierOpConversion, InvalBarrierOpConversion>(
      typeConverter, benefit, targetInfo);
  patterns.add<WaitBarrierOpConversion>(typeConverter, benefit, targetInfo);
  patterns.add<BarrierExpectConversion>(typeConverter, benefit,
                                        supportsMBarrierMulticast);
  patterns.add<ArriveBarrierOpConversion>(typeConverter, benefit,
                                          supportsMBarrierMulticast);
  patterns.add<CLCTryCancelOpConversion>(typeConverter, benefit, targetInfo);
  patterns.add<CLCLoadResultOpConversion>(typeConverter, benefit, targetInfo);
  patterns.add<CLCIsCanceledOpConversion>(typeConverter, benefit, targetInfo);
  patterns.add<CLCGetProgramIdOpConversion>(typeConverter, benefit, targetInfo);
}

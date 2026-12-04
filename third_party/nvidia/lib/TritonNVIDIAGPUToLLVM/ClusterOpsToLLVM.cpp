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
#include "TritonNVIDIAGPUToLLVM/PTXAsmFormat.h"
#include "TritonNVIDIAGPUToLLVM/Passes.h"
#include "Utility.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/ClusterBarrierMbarAllocator.h"

namespace mlir::triton {
#define GEN_PASS_DEF_INITIALIZEWSCLUSTERBARRIERS
#include "TritonNVIDIAGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;
using namespace mlir::triton;

namespace {
static void createClusterArrive(OpBuilder &b, Location loc, bool relaxed) {
  auto unitAttr = UnitAttr::get(b.getContext());
  if (relaxed)
    NVVM::ClusterArriveRelaxedOp::create(b, loc, unitAttr);
  else
    NVVM::ClusterArriveOp::create(b, loc, unitAttr);
}

static void createClusterWait(OpBuilder &b, Location loc) {
  NVVM::ClusterWaitOp::create(b, loc, UnitAttr::get(b.getContext()));
}

static Value getClusterPeerCount(OpBuilder &rewriter, Operation *op) {
  auto b = TritonLLVMOpBuilder(op->getLoc(), rewriter);
  auto mod = op->getParentOfType<ModuleOp>();
  if (!triton::nvidia_gpu::getModuleClusterFallback(mod))
    return b.i32_val(triton::gpu::lookupNumCTAs(mod) - 1);
  Value physicalNumCTAs = NVVM::ClusterDimBlocksXOp::create(
      rewriter, op->getLoc(), rewriter.getI32Type());
  return b.sub(physicalNumCTAs, b.i32_val(1));
}

static void createMBarrierArrive(OpBuilder &b, Location loc, Value pred,
                                 Value barrierPtr, bool relaxed,
                                 Value multicastMask = {}) {
  PTXBuilder ptxBuilder;
  std::string ptx = "@$0 mbarrier.arrive." +
                    std::string(relaxed ? "relaxed" : "release") +
                    ".cluster.shared::cluster";
  if (multicastMask)
    ptx += ".multicast::cluster::32b";
  ptx += ".b64 _, [$1]";
  if (multicastMask)
    ptx += ", $2";
  ptx += ";";

  SmallVector<PTXBuilder::Operand *> operands = {
      ptxBuilder.newOperand(pred, "b"), ptxBuilder.newOperand(barrierPtr, "r")};
  if (multicastMask)
    operands.push_back(ptxBuilder.newOperand(multicastMask, "r"));
  auto &arrive = *ptxBuilder.create(ptx);
  arrive(operands, /*onlyAttachMLIRArgs=*/true);
  ptxBuilder.launch(b, loc, void_ty(b.getContext()));
}

static void createMBarrierWait(OpBuilder &b, Location loc, Value barrierPtr,
                               Value parity) {
  PTXBuilder ptxBuilder;
  auto &wait =
      *ptxBuilder.create("{\n"
                         "\t.reg .pred complete;\n"
                         "waitLoop:\n"
                         "\tmbarrier.try_wait.parity.acquire.cluster.shared::"
                         "cta.b64 complete, [$0], $1;\n"
                         "\t@!complete bra.uni waitLoop;\n"
                         "}\n");
  wait({ptxBuilder.newOperand(barrierPtr, "r"),
        ptxBuilder.newOperand(parity, "r")},
       /*onlyAttachMLIRArgs=*/true);
  ptxBuilder.launch(b, loc, void_ty(b.getContext()));
}

static Value getClusterBarrierMbarPtr(Location loc, RewriterBase &rewriter,
                                      FunctionOpInterface func, int64_t offset,
                                      const NVIDIA::TargetInfo &targetInfo) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext(),
                                          targetInfo.getSharedAddressSpace());
  Value base = LLVM::AddressOfOp::create(rewriter, loc, ptrTy, "global_smem");
  Value ptr = b.gep(ptrTy, i8_ty, base, b.i32_val(offset));
  if (!triton::isKernel(func)) {
    // Map channel 0 to slot 0 and worker channels 2, 3, ... to slots 1, 2, ...
    Value id = triton::nvgpu::WarpGroupBarrierIdOp::create(rewriter, loc);
    Value role = LLVM::USubSat::create(
        rewriter, loc, id,
        b.i32_val(LLVM::NVIDIA::kWarpSpecializeCTABarrierId));
    auto slotTy = LLVM::LLVMArrayType::get(
        i8_ty, triton::nvidia_gpu::kClusterBarrierMbarAllocationSize);
    ptr = b.gep(ptrTy, slotTy, ptr, role);
  }
  return ptr;
}

struct ClusterBarrierOpConversion
    : public ConvertOpToLLVMPattern<triton::nvidia_gpu::ClusterBarrierOp> {
  ClusterBarrierOpConversion(LLVMTypeConverter &typeConverter,
                             PatternBenefit benefit,
                             const NVIDIA::TargetInfo &targetInfo)
      : ConvertOpToLLVMPattern(typeConverter, benefit), targetInfo(targetInfo) {
  }

  LogicalResult
  matchAndRewrite(triton::nvidia_gpu::ClusterBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto mbarOffset = op->getAttrOfType<IntegerAttr>(
        triton::nvidia_gpu::kClusterBarrierMbarOffsetAttrName);
    if (!mbarOffset) {
      rewriter.setInsertionPoint(op);
      emitClusterSyncForAllWarps(rewriter, op.getLoc(), op, [&](OpBuilder &b) {
        createClusterArrive(b, op.getLoc(), op.getRelaxed());
        createClusterWait(b, op.getLoc());
      });
      rewriter.eraseOp(op);
      return success();
    }

    auto loc = op.getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto func = op->getParentOfType<FunctionOpInterface>();
    Value barrierPtr0 = getClusterBarrierMbarPtr(
        loc, rewriter, func, mbarOffset.getInt(), targetInfo);
    auto ptrTy = cast<LLVM::LLVMPointerType>(barrierPtr0.getType());
    Value counterPtr = b.gep(ptrTy, i8_ty, barrierPtr0, LLVM::GEPArg(8));

    // The WS entry or previous tail barrier publishes the current counter.
    // Wait for every local thread to read it before the leader can advance it.
    Value counter = b.load(i32_ty, counterPtr);
    NVVM::BarrierOp::create(rewriter, loc);
    // A delayed CTA can miss a phase if a peer reuses one mbarrier twice
    // before it starts waiting. Alternate two slots so each slot is reused
    // only after an intervening rendezvous. The low counter bit selects the
    // slot and the high bit is that slot's parity.
    Value barrierIdx = b.and_(counter, b.i32_val(1));
    Value parity = b.lshr(counter, b.i32_val(1));
    auto barrierSlotTy = LLVM::LLVMArrayType::get(
        i8_ty, triton::nvidia_gpu::kClusterBarrierMbarSlotSize);
    Value barrierPtr = b.gep(ptrTy, barrierSlotTy, barrierPtr0, barrierIdx);
    Value threadId = getThreadId(rewriter, loc);
    Value pred = b.icmp_eq(threadId, b.i32_val(0));
    bool relaxed = op.getRelaxed() && targetInfo.getPtxVersion() >= 86;
    if (targetInfo.getTargetFeatures().supportsMbarMulticast()) {
      Value ctaId = NVVM::ClusterId::create(rewriter, loc, i32_ty);
      // Each slot expects one arrival from every other physical CTA.
      Value allCTAsMask = LLVM::NVIDIA::createMulticastMask(
          loc, rewriter, triton::gpu::lookupNumCTAs(op) - 1, ctaId);
      Value selfMask = b.shl(b.i32_val(1), ctaId);
      Value peerMask = b.xor_(allCTAsMask, selfMask);
      createMBarrierArrive(rewriter, loc, pred, barrierPtr, relaxed, peerMask);
    } else {
      Value barrierInt = b.ptrtoint(i32_ty, barrierPtr);
      Value peerId = b.add(threadId, b.i32_val(1));
      Value peerBarrierInt = b.xor_(barrierInt, b.shl(peerId, b.i32_val(24)));
      Value peerBarrierPtr = b.inttoptr(barrierPtr.getType(), peerBarrierInt);
      Value peerCount = getClusterPeerCount(rewriter, op);
      Value arrivePred = b.icmp_ult(threadId, peerCount);
      createMBarrierArrive(rewriter, loc, arrivePred, peerBarrierPtr, relaxed);
    }
    createMBarrierWait(rewriter, loc, barrierPtr, parity);
    Value nextCounter = b.and_(b.add(counter, b.i32_val(1)), b.i32_val(3));
    targetInfo.storeShared(rewriter, loc, counterPtr, nextCounter, pred);
    NVVM::BarrierOp::create(rewriter, loc);
    rewriter.eraseOp(op);
    return success();
  }

private:
  const NVIDIA::TargetInfo &targetInfo;
};

struct InitializeWSClusterBarriers
    : public mlir::triton::impl::InitializeWSClusterBarriersBase<
          InitializeWSClusterBarriers> {
  using InitializeWSClusterBarriersBase::InitializeWSClusterBarriersBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    auto countAttr = mod->getAttrOfType<IntegerAttr>(
        triton::nvidia_gpu::kWSClusterBarrierCountAttrName);
    if (!countAttr || countAttr.getInt() == 0)
      return;

    auto funcs = mod.getOps<LLVM::LLVMFuncOp>();
    auto kernelIt = llvm::find_if(funcs, [](LLVM::LLVMFuncOp func) {
      return func->hasAttr(NVVM::NVVMDialect::getKernelFuncAttrName());
    });
    if (kernelIt == funcs.end())
      return;
    LLVM::LLVMFuncOp kernel = *kernelIt;

    NVIDIA::TargetInfo targetInfo(computeCapability, ptxVersion);
    Location loc = kernel.getLoc();
    TritonLLVMIRRewriter rewriter(loc, mod.getContext());
    rewriter.setInsertionPointToStart(&kernel.getBody().front());
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    Value tid = NVVM::ThreadIdXOp::create(rewriter, loc, i32_ty);
    Value initPred = b.icmp_eq(tid, b.i32_val(0));
    auto sharedAttr = mod->getAttrOfType<IntegerAttr>("ttg.shared");
    int64_t shared = sharedAttr ? sharedAttr.getInt() : 0;
    int64_t count = countAttr.getInt();
    int64_t offset =
        shared - count * triton::nvidia_gpu::kClusterBarrierMbarAllocationSize;
    Value peerCount = getClusterPeerCount(rewriter, kernel);
    for (int64_t i = 0; i < count;
         ++i, offset += triton::nvidia_gpu::kClusterBarrierMbarAllocationSize) {
      Value barrierPtr0 =
          getClusterBarrierMbarPtr(loc, rewriter, kernel, offset, targetInfo);
      for (int64_t slot = 0;
           slot < triton::nvidia_gpu::kClusterBarrierMbarBufferCount; ++slot) {
        Value barrierPtr = barrierPtr0;
        if (slot != 0)
          barrierPtr = getClusterBarrierMbarPtr(
              loc, rewriter, kernel,
              offset + slot * triton::nvidia_gpu::kClusterBarrierMbarSlotSize,
              targetInfo);
        NVIDIA::createMBarrierInit(rewriter, loc, initPred, barrierPtr,
                                   peerCount);
      }
      auto ptrTy = cast<LLVM::LLVMPointerType>(barrierPtr0.getType());
      Value counterPtr = b.gep(ptrTy, i8_ty, barrierPtr0, LLVM::GEPArg(8));
      targetInfo.storeShared(rewriter, loc, counterPtr, b.i32_val(0), initPred);
    }

    NVIDIA::createFenceMBarrierInitReleaseCluster(rewriter, loc, initPred);
    emitClusterSyncForAllWarps(rewriter, loc, kernel, [&](OpBuilder &b) {
      createClusterArrive(b, loc, /*relaxed=*/true);
      createClusterWait(b, loc);
    });
  }
};
} // namespace

void mlir::triton::NVIDIA::populateClusterOpsToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit, const NVIDIA::TargetInfo &targetInfo) {
  patterns.add<ClusterBarrierOpConversion>(typeConverter, benefit, targetInfo);
}

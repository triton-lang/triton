#include "triton/Conversion/TritonInstrumentToLLVM/GSanTargetHooks.h"
#include "Dialect/NVGPU/IR/Dialect.h"
#include "PatternTritonGPUOpToLLVM.h"
#include "TritonNVIDIAGPUToLLVM/AtomicPTXBuilder.h"
#include "Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

namespace mlir::triton::NVIDIA {
namespace {

class NVIDIAGSanTargetHooks : public GSanTargetHooks {
public:
  explicit NVIDIAGSanTargetHooks(const TargetInfo &targetInfo)
      : targetInfo(targetInfo) {}

  void emitInitCall(ConversionPatternRewriter &rewriter, Location loc,
                    LLVM::LLVMFuncOp func, ValueRange launchArgs,
                    ValueRange trailingArgs, int numThreads) const override {
    emitCooperativeCall(rewriter, loc, func, launchArgs, trailingArgs,
                        numThreads);
  }

  void emitStreamClockCall(ConversionPatternRewriter &rewriter, Location loc,
                           LLVM::LLVMFuncOp func, ValueRange launchArgs,
                           ValueRange trailingArgs,
                           int numThreads) const override {
    emitCooperativeCall(rewriter, loc, func, launchArgs, trailingArgs,
                        numThreads);
  }

  Value emitUserAtomicRMW(ConversionPatternRewriter &rewriter, Location loc,
                          Type valueElemTy, Value ptr, Value val, RMWOp rmwOp,
                          MemSemantic sem, MemSyncScope scope,
                          Value pred) const override {
    SmallVector<Value> rmwVals{val};
    FailureOr<Value> old =
        emitAtomicRMW(rewriter, loc, valueElemTy, ptr, rmwVals, rmwOp, sem,
                      scope, pred, targetInfo);
    // emitAtomicRMW fails only for RMW kinds and semantics that do not exist.
    assert(succeeded(old) && "unexpected atomic RMW kind or semantic");
    return *old;
  }

  Value emitUserAtomicCAS(ConversionPatternRewriter &rewriter, Location loc,
                          Type valueElemTy, Value ptr, Value cmp, Value val,
                          MemSemantic sem, MemSyncScope scope,
                          Value pred) const override {
    return emitAtomicCAS(rewriter, loc, valueElemTy, ptr, cmp, val, sem, scope,
                         pred, targetInfo);
  }

  Value emitElectWarp0Predicate(ConversionPatternRewriter &rewriter,
                                Location loc) const override {
    return LLVM::NVIDIA::createElectPredicateWarp0(loc, rewriter);
  }

  std::optional<Value>
  getLeaderCTAPredicate(ConversionPatternRewriter &rewriter, Location loc,
                        gpu::MemDescType barrierTy) const override {
    return LLVM::NVIDIA::getLeaderCTAPredicate(loc, rewriter, barrierTy);
  }

  uint32_t getCGABroadcastMask(gpu::MemDescType barrierTy) const override {
    return LLVM::NVIDIA::getCGABroadcastMask(barrierTy);
  }

  Value createMulticastMask(ConversionPatternRewriter &rewriter, Location loc,
                            uint16_t broadcastBits,
                            Value ctaRank) const override {
    return LLVM::NVIDIA::createMulticastMask(loc, rewriter, broadcastBits,
                                             ctaRank);
  }

private:
  // Every thread calls the runtime, which synchronizes the calling threads
  // with a named barrier.
  static void emitCooperativeCall(ConversionPatternRewriter &rewriter,
                                  Location loc, LLVM::LLVMFuncOp func,
                                  ValueRange launchArgs,
                                  ValueRange trailingArgs, int numThreads) {
    TritonLLVMOpBuilder b(loc, rewriter);
    SmallVector<Value> args(launchArgs);
    args.append({getThreadId(rewriter, loc), b.i32_val(numThreads),
                 nvgpu::WarpGroupBarrierIdOp::create(rewriter, loc)});
    args.append(trailingArgs.begin(), trailingArgs.end());
    b.call(func, args);
  }

  const TargetInfo &targetInfo;
};

} // namespace

std::unique_ptr<GSanTargetHooks>
createGSanTargetHooks(const TargetInfo &targetInfo) {
  return std::make_unique<NVIDIAGSanTargetHooks>(targetInfo);
}

} // namespace mlir::triton::NVIDIA

#ifndef TRITON_CONVERSION_TRITONINSTRUMENTTOLLVM_GSANTARGETHOOKS_H
#define TRITON_CONVERSION_TRITONINSTRUMENTTOLLVM_GSANTARGETHOOKS_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include <optional>
#include <utility>

namespace mlir::triton {

// The part of a tensor descriptor access that one CTA checks.
struct GSanDescriptorCTASlice {
  // Added to the access coordinates. Empty when the CTA checks the block at
  // the access coordinates.
  SmallVector<Value> coordOffsets;
  SmallVector<int64_t> blockShape;
};

// Target-specific pieces of the shared GSan lowering to LLVM. Each backend
// passes its implementation to populateGSanToLLVMPatterns, whose patterns
// refer to it until the conversion is applied.
class GSanTargetHooks {
public:
  virtual ~GSanTargetHooks() = default;

  // Allocate a stack buffer of type `ty` for runtime arguments and return a
  // generic pointer to it.
  virtual Value createArgBuffer(ConversionPatternRewriter &rewriter,
                                Location loc, Type ty) const = 0;

  // Block-level runtime entry points take (globalState, launchTable,
  // launchIndex, threadIdx, numThreads, barrierId, trailingArgs...). The hook
  // supplies the thread arguments and decides which threads call `func`.
  //
  // Emit the kernel-entry call that initializes the block's clock. The caller
  // emits a block barrier afterwards.
  virtual void emitInitCall(ConversionPatternRewriter &rewriter, Location loc,
                            LLVM::LLVMFuncOp func, ValueRange launchArgs,
                            ValueRange trailingArgs, int numThreads) const = 0;

  // Emit a call that publishes or acquires the block's stream clock (kernel
  // exit, grid-dependency wait), or another block-wide clock update such as
  // the async-proxy fence. All of the block's work has joined the calling
  // threads when it runs.
  virtual void emitStreamClockCall(ConversionPatternRewriter &rewriter,
                                   Location loc, LLVM::LLVMFuncOp func,
                                   ValueRange launchArgs,
                                   ValueRange trailingArgs,
                                   int numThreads) const = 0;

  // Emit `body` for the lanes with `pred` set, where the runtime may take
  // per-lane spin locks between atomic_begin and atomic_end, and return its
  // results. Results are unspecified in lanes without `pred`; callers must
  // broadcast results from lanes that ran the body before treating them as
  // block-uniform.
  virtual SmallVector<Value>
  emitLockedLaneRegion(ConversionPatternRewriter &rewriter, Location loc,
                       Value pred, TypeRange resultTys,
                       llvm::function_ref<SmallVector<Value>()> body) const = 0;

  // Whether emitUserAtomicRMW can lower this RMW kind and semantic. Patterns
  // check this before creating any IR.
  virtual bool supportsUserAtomicRMW(RMWOp rmwOp, MemSemantic sem) const = 0;

  // Emit the user's atomic RMW on one element, predicated on `pred`, and
  // return the old value. Only called if supportsUserAtomicRMW holds.
  virtual Value emitUserAtomicRMW(ConversionPatternRewriter &rewriter,
                                  Location loc, Type valueElemTy, Value ptr,
                                  Value val, RMWOp rmwOp, MemSemantic sem,
                                  MemSyncScope scope, Value pred) const = 0;

  // Emit the user's atomic CAS on one element, predicated on `pred`, and
  // return the old value.
  virtual Value emitUserAtomicCAS(ConversionPatternRewriter &rewriter,
                                  Location loc, Type valueElemTy, Value ptr,
                                  Value cmp, Value val, MemSemantic sem,
                                  MemSyncScope scope, Value pred) const = 0;

  // Return a generic pointer to the runtime's view of the lowered tensor
  // descriptor `desc` at the access site.
  virtual Value materializeDescriptorArg(ConversionPatternRewriter &rewriter,
                                         Location loc, Value desc) const = 0;

  // Whether gathers and scatters through a descriptor with this block shape
  // can be checked. Each index selects one row of the 2-D block.
  virtual bool
  isSupportedIndexedDescriptorBlock(ArrayRef<int64_t> blockShape) const = 0;

  // The slice of a descriptor block access that the current CTA checks.
  virtual GSanDescriptorCTASlice
  getDescriptorCTASlice(ConversionPatternRewriter &rewriter, Location loc,
                        TensorDescType descTy, int numCTAs) const = 0;

  // The calling warp's index and the number of warps that split the runtime
  // checks of one descriptor access.
  virtual std::pair<Value, int>
  getDescriptorCheckWarp(ConversionPatternRewriter &rewriter, Location loc,
                         int numWarps, int numCTAs) const = 0;

  // Whether loads whose layout replicates them across the CTAs of a multi-CTA
  // kernel are checked in every reading CTA, rather than only in the
  // representative CTA that the layout's redundancy suppression selects.
  virtual bool checksReplicatedLoadsPerCTA() const = 0;

  // Helpers for cluster-barrier and mbarrier instrumentation, which
  // GlobalSanitizer only emits for targets that model cluster
  // synchronization. Targets that never see those ops keep the defaults.

  // Predicate selecting one thread of warp 0.
  virtual Value emitElectWarp0Predicate(ConversionPatternRewriter &rewriter,
                                        Location loc) const {
    llvm::report_fatal_error("GSan mbarrier lowering is not supported");
  }
  // Predicate selecting the CTA that owns `barrierTy` when the barrier is
  // lowered at cluster scope, or std::nullopt for CTA-local barriers.
  virtual std::optional<Value>
  getLeaderCTAPredicate(ConversionPatternRewriter &rewriter, Location loc,
                        gpu::MemDescType barrierTy) const {
    llvm::report_fatal_error("GSan mbarrier lowering is not supported");
  }
  // CTA-rank bits over which `barrierTy` is broadcast.
  virtual uint32_t getCGABroadcastMask(gpu::MemDescType barrierTy) const {
    llvm::report_fatal_error("GSan mbarrier lowering is not supported");
  }
  // Mask of the CTAs in `ctaRank`'s multicast group for `broadcastBits`.
  virtual Value createMulticastMask(ConversionPatternRewriter &rewriter,
                                    Location loc, uint16_t broadcastBits,
                                    Value ctaRank) const {
    llvm::report_fatal_error("GSan mbarrier lowering is not supported");
  }
};

} // namespace mlir::triton

#endif // TRITON_CONVERSION_TRITONINSTRUMENTTOLLVM_GSANTARGETHOOKS_H

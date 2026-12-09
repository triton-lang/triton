#ifndef TRITON_LIB_DIALECT_TRITONINSTRUMENT_TRANSFORMS_FPSANNATIVEMMA_H
#define TRITON_LIB_DIALECT_TRITONINSTRUMENT_TRANSFORMS_FPSANNATIVEMMA_H

#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

namespace mlir::triton::instrument {

// Given a private accumulator initialized before a loop and read once after
// it, try to implement the payload dot exactly on tensor cores. Return the
// new TMEM allocations to exclude from software emulation, or none on failure.
SmallVector<Value> tryLowerNativeMma(PatternRewriter &rewriter, Operation *mma,
                                     nvidia_gpu::TMEMStoreOp init,
                                     nvidia_gpu::TMEMLoadOp load);

Value loadScaledPayload(PatternRewriter &rw, nvidia_gpu::TCGen5MMAScaledOp mma,
                        bool lhs, Value desc, Value offset, Value group,
                        RankedTensorType logical, Value scale);

// Scaled operations must have exactly one proven unit scale.
bool supportsPartitionProducts(nvidia_gpu::MMAv5OpInterface mma, bool lhsUnit);

// Load a payload at (side, outer offset, K group, logical type) and
// publish an integer tile at (row, column), optionally adding the old D.
SmallVector<Value> emitPartitionProducts(
    PatternRewriter &rw, nvidia_gpu::MMAv5OpInterface mma,
    bool delayPublication,
    function_ref<Value(bool, Value, Value, RankedTensorType)> load,
    function_ref<void(Value, Value, Value, Value)> store);

} // namespace mlir::triton::instrument

#endif

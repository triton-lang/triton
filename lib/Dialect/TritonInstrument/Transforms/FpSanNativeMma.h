#ifndef TRITON_LIB_DIALECT_TRITONINSTRUMENT_TRANSFORMS_FPSANNATIVEMMA_H
#define TRITON_LIB_DIALECT_TRITONINSTRUMENT_TRANSFORMS_FPSANNATIVEMMA_H

#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"

namespace mlir::triton::instrument {

// On success return the new TMEM allocations whose arithmetic is already
// exact. The ordinary emulation patterns must leave these buffers intact.
SmallVector<Value> tryLowerNativeMma(PatternRewriter &rw,
                                     nvidia_gpu::TCGen5MMAOp mma,
                                     nvidia_gpu::TMEMStoreOp init,
                                     nvidia_gpu::TMEMLoadOp load);

} // namespace mlir::triton::instrument

#endif

// Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#ifndef TRITONNVIDIAGPU_PASSES
#define TRITONNVIDIAGPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonNvidiaGPUAssignCGALayoutsPass : Pass<"triton-nvidia-gpu-assign-cga-layouts", "mlir::ModuleOp"> {
  let summary = "Assign CGA layouts";

  let description = [{
    This pass computes and assigns optimized CGA layouts to anchor ops such as DotOp and ReduceOp
    operations.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUToCLCPass : Pass<"triton-nvidia-gpu-to-clc", "mlir::ModuleOp"> {
  let summary = "convert a Triton tile kernel to use Cluster Launch Control";

  let description = [{
    Wraps the root function of a kernel in the abstract Triton CLC scheduling
    protocol and replaces logical program-ID reads with CLC generated values.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPULowerCLCPass : Pass<"triton-nvidia-gpu-lower-clc", "mlir::ModuleOp"> {
  let summary = "materialize abstract Triton CLC operations";

  let description = [{
    Lowers the abstract Cluster Launch Control response and its local-allocation
    staging marker to the NVIDIA shared-memory response, mbarrier, and physical
    CLC operations. The pass also threads the mbarrier phase through the
    enclosing scf.while and retargets the existing raw response load.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUOptimizeCTALocalityPass : Pass<"triton-nvidia-gpu-optimize-cta-locality", "mlir::ModuleOp"> {
  let summary = "Optimize CTA locality";

  let description = [{
    This pass removes cross-CTA layout conversions by making their source and destination the same CGA layout.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonGPUProxyFenceInsertion : Pass<"triton-nvidia-gpu-proxy-fence-insertion", "mlir::ModuleOp"> {
  let summary = "Insert fences across generic and async proxy";

  let description = [{
    Insert shared-memory fences between generic and asynchronous proxy
    operations using fine-grained physical buffer-region alias analysis and
    CFG placement. Run convert-scf-to-cf before this pass.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
  ];
}

def TritonNvidiaGPUHoistMBarrierLifecyclePass : Pass<"triton-nvidia-gpu-hoist-mbarrier-lifecycle", "mlir::ModuleOp"> {
  let summary = "Hoist cross-CTA mbarrier lifecycles to function scope";

  let description = [{
    This pass moves cross-CTA mbarrier initialization to the beginning of the
    function and invalidation to function exits so cluster-visible mbarrier init
    fences can be inserted outside loops.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
  ];
}

def TritonNvidiaGPUTMemBarrierInsertionPass : Pass<"triton-nvidia-gpu-tmem-barrier-insertion", "mlir::ModuleOp"> {
  let summary = "Insert barriers to order tensor-memory reuse";

  let description = [{
    This pass inserts CTA barriers between tensor-memory accesses that reuse
    aliasing physical tensor-memory storage and require ordering across logical
    allocation lifetimes.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUInsertRemoteSharedStoreBarriersPass : Pass<"triton-nvidia-gpu-insert-remote-shared-store-barriers", "mlir::ModuleOp"> {
  let summary = "Synchronize Triton-generated stores to peer shared memory";

  let description = [{
    In Triton kernels, synchronize `ttg.local_store` and initialized
    `ttg.local_alloc` that write to a peer CTA. Inside `ttg.warp_specialize`,
    the barrier synchronizes the warps executing that region across all CTAs
    in the cluster. Gluon uses explicit cluster synchronization.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];

  let options = [
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"90",
           "device compute capability">
  ];
}

def TritonNvidiaGPUClusterBarrierMbarAllocatorPass : Pass<"triton-nvidia-gpu-cluster-barrier-mbar-allocator", "mlir::ModuleOp"> {
  let summary = "Allocate mbarriers for warp-specialized cluster barriers";

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUFuseTMEMLoadReducePass : Pass<"triton-nvidia-tmem-load-reduce", "mlir::ModuleOp"> {
  let summary = "Fuse tmem_load and reduce";

  let description = [{
    Fuse ttng.tmem_load followed by a row reduction into ttng.tmem_load with a
    reduction op, to generate tcgen05.ld.red.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonNvidiaGPUTMALoweringPass : Pass<"triton-nvidia-tma-lowering", "mlir::ModuleOp"> {
  let summary = "lower to TMA load/store operations";

  let description = [{
    Lower Triton descriptor operations to TMA loads and stores. Run proxy fence
    insertion after allocation to order writes to shared memory before TMA
    stores read it.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonTensorMemoryAllocationPass : Pass<"triton-tensor-memory-allocation", "mlir::ModuleOp"> {
  let summary = "Assign tensor memory allocation";

  let description = [{
    Decide on tensor memory allocation and assign attributes to each allocation.
    Also reserve a shared memory slot after all other buffers for the tensor
    memory base address written by tcgen05.alloc, and record its offset in
    `ttg.tensor_memory_base_smem_offset`.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUMMALoweringPass : Pass<"triton-nvidia-mma-lowering", "mlir::ModuleOp"> {
  let summary = "lower mma operations if needed";

  let description = [{
    Lower MMA ops to prepare for conversion to LLVM.
  }];

  let dependentDialects = [
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"
  ];
}

def TritonNvidiaGPUPromoteLHSToTMemPass : Pass<"tritongpu-promote-lhs-to-tmem", "mlir::ModuleOp"> {
  let summary = "Promote LHS operand of MMAv5 op to Tensor Memory";

  let description = [{
    Promote LHS operand of MMAv5 op to Tensor Memory.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonNvidiaGPUOptimizeDescriptorEncodingPass : Pass<"triton-nvidia-optimize-descriptor-encoding", "mlir::ModuleOp"> {
  let summary = "Set encodings on tensor descriptor types";

  let description = [{
    Set shared memory encoding on tensor descriptors, which decides the swizzling mode and message size of the tma descriptor.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonNvidiaGPUOptimizeTMemLayoutsPass : Pass<"triton-nvidia-optimize-tmem-layouts", "mlir::ModuleOp"> {
  let summary = "Optimize TMEM layouts.";

  let description = [{
    Optimize TMEM layouts by selecting a layouts to enable better subtiling,
    reduction performance, etc.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonNvidiaGPUInterleaveTMemPass : Pass<"triton-nvidia-interleave-tmem", "mlir::ModuleOp"> {
  let summary = "Interleave TMEM loads/stores.";

  let description = [{
    The `triton-nvidia-interleave-tmem` pass attempts to sink TMEM loads and
    hoist TMEM stores, and potentially interleave them, to reduce register
    pressure.
  }];
}

def TritonNvidiaGPURemoveTMEMTokensPass : Pass<"triton-nvidia-gpu-remove-tmem-tokens", "mlir::ModuleOp"> {
  let summary = "remove TMEM tokens";

  let description = [{
    The `triton-nvidia-gpu-remove-tmem-tokens` pass removes TMEM memory
    dependency tokens from the IR, after they are no longer needed.
  }];
}

def TritonNvidiaGPUResolveTMAStoreTokensPass : Pass<"triton-nvidia-gpu-resolve-tma-store-tokens", "mlir::ModuleOp"> {
  let summary = "Resolve token-based TMA store waits to explicit pending counts";

  let description = [{
    Replace token-based `async_tma_store_wait` ops with pending-count-based
    equivalents by computing the minimum number of intervening TMA store ops
    across all CFG paths from the producer to the wait. The wait's
    dependencies are preserved. This cross-operation reasoning lives here
    rather than in the LLVM lowering, which only inspects the wait itself.
  }];
}

def TritonNvidiaGPUCheckMatmulTwoCTAPass : Pass<"triton-nvidia-check-matmul-two-cta", "mlir::ModuleOp"> {
  let summary = "Verify consistent two_ctas usage across matmuls";

  let description = [{
    Inspect all matmul operations and ensure they agree on the `two_ctas`
    setting. Propagate the chosen value to the module so later lowering steps
    can access it. Compilation fails if mixed configurations are detected.
  }];
}

#endif

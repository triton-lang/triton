#ifndef TRITONAMDGPU_PASSES
#define TRITONAMDGPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonAMDGPUScheduleLoops : Pass<"tritonamdgpu-schedule-loops", "mlir::ModuleOp"> {
  let summary = "Generate schedule for loops";

  let description = [{
    Create a schedule for loops that will be handed over to the pipeline expander to
    implement software pipelining
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options = [
    Option<"numStages", "num_stages",
           "int32_t", /*default*/"2",
           "Number of Pipeline stages">
  ];
}

def TritonAMDGPUPipeline : Pass<"tritonamdgpu-pipeline", "mlir::ModuleOp"> {
  let summary = "pipeline";
  let description = [{
    Allocate LDS buffer, convert some loads to async loads, and expand loops
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options = [
    Option<"useAsyncCopy", "use_async_copy",
           "bool", /*default*/"false",
           "Use AsyncCopyGlobalToLocal to directly load to shared memory">,
    Option<"usePingpong", "use_pingpong",
           "bool", /*default*/"false",
           "Use schedules to enable block ping-pong">
  ];
}

def TritonAMDGPUAccelerateMatmul : Pass<"tritonamdgpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., AMD matrix cores)
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::math::MathDialect"];

  let options = [
    Option<"gfxArch", "gfx-arch",
           "std::string", /*default=*/"std::string{}",
           "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">,
    Option<"matrixInstructionSize", "matrix-instruction-size",
           "int32_t", /*default*/"0",
           "enforce matrix instruction MN size">,
    Option<"kPack", "kPack",
           "int32_t", /*default*/"1",
           "KWidth / kBase">
  ];
}

def TritonAMDGPUOptimizeEpilogue : Pass<"tritonamdgpu-optimize-epilogue", "mlir::ModuleOp"> {
  let summary = "Store MMA accumulators directly, avoiding shared memory";

  let description = [{
    For a tt.store whose value is converted from an MFMA/WMMA layout to a
    blocked layout, optionally followed by single-operand elementwise ops, this
    pass moves the layout conversion to the pointer and mask operands so that
    the value is stored directly from the MMA layout. This avoids the shared
    memory round trip of the layout conversion. When possible, the store layout
    is further adjusted to enable wide 128-bit global stores.
  }];

  let dependentDialects = [];
}

def TritonAMDGPUHoistLayoutConversions : Pass<"tritonamdgpu-hoist-layout-conversions", "mlir::triton::FuncOp"> {
  let summary = "Hoist layout conversions out of the loop";

  let description = [{
  This pass tries to hoist a convert_layout op out of the loop if 1) its dst is a tensor
  of dotOperand layout, and 2) its src is defined out of the loop.
  The rationale is as follows:
  1. When the defining op of the src is out of the loop, it means the src is loop-invariant.
     Then we can potentially hoist this convert_layout op, since it's also loop-invariant.
  2. The drawback of this LICM is higher register pressure. However, on AMD GPUs, we have
     a larger register file but smaller shared memory. It's beneficial to keep loop-invariant
     variables in registers rather than loading them from shared memory in the loop.
  }];

}

def TritonAMDGPUSinkLayoutConversions
    : Pass<"tritonamdgpu-sink-layout-conversions", "mlir::triton::FuncOp"> {
  let summary = "Sink layout conversions to reduce shared memory allocation";

  let description = [{
    This pass sinks layout conversions after the last dealloc but before the first use in their block.
    This helps to avoid unnecessary shared memory allocation.
  }];

  let dependentDialects = [];
}

def TritonAMDGPUPrepareIfCombining
    : Pass<"tritonamdgpu-prepare-if-combining", "mlir::triton::FuncOp"> {
  let summary = "Move ops between scf.if pairs to enable combining";

  let description = [{
    Moves operations out from between scf.if pairs that share the same
    condition, enabling canonicalization to combine them.
  }];

  let dependentDialects = [];
}

def TritonAMDGPUCanonicalizePointers : Pass<"tritonamdgpu-canonicalize-pointers", "mlir::triton::FuncOp"> {
  let summary = "Canonicalize pointers: rewrite pointers passed to load/store operation as a `<basePtr, offset>` pair.";

  let description = [{
  This pass pushes all the constant pointer arithmetic on a scalar basePtr, while all the vector
  pointer arithmetic to a vector offset. I.e., if we consider the following IR:
  ```
    %v_ptr = tt.splat %s_ptr
    %c_offset = tt.splat %s_offset
    %v_offset0 = tt.make_range
    %v_offset1 = tt.make_range
    %v_ptr0 = tt.addptr %v_ptr, %c_offset
    %v_ptr1 = tt.addptr %v_ptr0, %v_offset0
    %v_ptr2 = tt.addptr %v_ptr0, %v_offset1
    %data = tt.load(%v_ptr2)
  ```
  We transform this into:
  ```
    %s_ptr0 = tt.addptr %s_ptr, %s_offset
    %v_offset = %zero
    %v_offset = arith.addi %v_offset, %v_offset0
    %v_offset = arith.addi %v_offset, %v_offset1
    %c_ptr = tt.splat %s_ptr0
    %v_ptr = tt.addptr %c_ptr, %v_offset
    %data = tt.load(%v_ptr)
  ```
  In the above IR:
  -  `v_` means "variable vector across the program"
  -  `c_` means "constant vector across the program"
  -  `s_` means "scalar"
  So we transform the IR such that the constant updates become scalar updates, and the variable updates happen on the offset. Note that
  when we have to load the data, we splat the scalar pointer, add the "variable" offset and then issue the load.
  }];

  let dependentDialects = [];

  let options = [
    Option<"enableLargeTensorPtrCanon", "enable-large-tensor-ptr-canon",
           "bool", /*default=*/"false",
           "Whether to enable canonicalization for pointers pointing to large-tensors (a specialization for tensors over 2GB)">
  ];
}

def TritonAMDGPUConvertToBufferOps : Pass<"tritonamdgpu-convert-buffer-ops", "mlir::ModuleOp"> {
  let summary = "Convert memory operations to buffer operations";

  let description = [{
    This pass converts memory and atomic operations (e.g., tt.load/tt.store/
    tt.atomic_rmw) to amdgpu buffer operations, if possible.
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options = [
    Option<"gfxArch", "gfx-arch",
           "std::string", /*default=*/"std::string{}",
           "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">,
    Option<"allowBufferAtomics", "allow-buffer-atomics",
           "bool", /*default*/"true",
           "Allow buffer atomic operations when the hardware supports it.">,
    Option<"analyzeSmallTensorOfst", "analyze-small-tensor-ofst",
          "bool", /*default=*/"false",
           "Whether to still analyze index range for tensors whose base has "
           "tt.pointer_range = 32 specialization. If false load/store from "
           "such tensors will go down buffer ops without analyzing index "
           "range.">
  ];
}

def TritonAMDGPUOptimizeBufferOpPtr : Pass<"tritonamdgpu-optimize-buffer-op-ptr", "mlir::triton::FuncOp"> {
  let summary = "Optimize address operands of buffer operations";

  let description = "This pass optimizes address computation for buffer operations";

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonAMDGPUBlockPingpong: Pass<"tritonamdgpu-block-pingpong", "mlir::ModuleOp"> {
  let summary = "Interleaving instructions from two warps on the same SIMD to better utilize matrix core";

  let description = [{
    This pass reorders instructions to interleave instructions from two warps
    on the same SIMD unit. We call this a ping-pong scheduling pattern, where
    two warps run concurrently in the synchronized fashion.
    This block ping-pong pattern could be beneficial under few conditions including
    occupancy and number of warps.
  }];

  let dependentDialects = ["mlir::ROCDL::ROCDLDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options = [
    Option<"numStages", "num-stages",
        "int32_t", /*default*/"2",
        "Number of Pipeline stages">,
    ];
}

def TritonAMDGPUInThreadTranspose: Pass<"tritonamdgpu-in-thread-transpose", "mlir::triton::FuncOp"> {
  let summary = "Extend global load sizePerThread to 2D shape and perform transpose within registers per thread before writing to shared memory";

  let description = [{
    Pass looks for inefficient load->local_store->local_load chains.
    In particular, this pass optimizes dot operand loading from shared memory
    in cases when operand is stored in global memory in non-K-contiguous way.

    ```
      #blocked = #ttg.blocked<{sizePerThread = [1, 8], ..., order = [1, 0]}>
      #shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
      #mma = #ttg.amd_mfma<{...}>

      // pass consider global loads are coalesced at this point
      %loaded_data = tt.load ... : tensor<#blocked>
      %local_data = ttg.local_alloc %loaded_data : (tensor<#blocked>) -> !ttg.memdesc<#shared>
      // following local_load is not vectorized because of different mma dot register order and memory order of shared layout
      %dot_operand = ttg.local_load %local_data : !ttg.memdesc<#shared> -> tensor<#ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    ```

    transforms it into code with vectorized local_loads and local_store with specialized shared layout to minimize bank conflicts:

    ```
      #blocked = #ttg.blocked<{sizePerThread = [1, 8], ..., order = [1, 0]}>
      #transposable_layout = #ttg.blocked<{sizePerThread = [4, 8], ..., order = [1, 0]}>
      // layout identical to #transposable_layout, but with transposed register values
      // transposition makes it possible to do vectorized shared memory stores
      #linear = #ttg.linear<{register = [[1, 0], [2, 0], [0, 1], [0, 2], [0, 4] ... }>
      // shared layout with order compatible with mma layout, so shared loads are vectorized
      #shared = #ttg.amd_rotating_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>

      %loaded_data = tt.load ... : tensor<#transposable_layout>
      %tmp1 = ttg.convert_layout %loaded_data : tensor<#transposable_layout> -> tensor<#blocked>
      %tmp2 = ttg.convert_layout %tmp1 : tensor<#blocked> -> tensor<#transposable_layout>
      %transposed = amdg.in_thread_transpose %tmp2 : tensor<#transposable_layout> -> tensor<#linear>
      %local_data = ttg.local_alloc %transposed : tensor<#linear> -> !ttg.memdesc<#shared>
      %dot_operand = ttg.local_load %local_data : !ttg.memdesc<#shared> -> tensor<#ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    ```

    After transformation tt.load stays coalesced, because optimization do not change anything across fastest dimension.
    local_alloc is vectorized and uses swizzled memory, number of bank
    conflicts reduced.
    local_load is vectorized, because shared memory order matches destination layout register order.

    This pass introduces two ttg.convert_layouts to properly cover cases when between ttg.load and ttg.local_alloc/ttg.local_store
    exist more operations like scf or ttg.memdesc_index. These convert_layouts ops are optimized out by later passes.
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect", "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonAMDGPUCoalesceAsyncCopy: Pass<"tritonamdgpu-coalesce-async-copy", "mlir::ModuleOp"> {
  let summary = "Improve coalescing for async global to local copies";

  let description = [{
    GFX9:
      For AsyncCopyGlobalToLocal ops where the blocked encoding's sizePerThread is larger than the contiguity of the
      source or the supported load vector size we clip it to the largest supported size. This ensures we get coalesced writes to
      shared memory as required by the hardware. Does only work for non swizzled shared memory layouts
  }];

  let dependentDialects = [];

  let options = [
    Option<"gfxArch", "gfx-arch",
           "std::string", /*default=*/"std::string{}",
           "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">,
  ];
}

def TritonAMDGPUUpdateAsyncWaitCount: Pass<"tritonamdgpu-update-async-wait-count", "mlir::ModuleOp"> {
  let summary = "Lower async wait counts and infer completion scope";

  let description = [{
    Lower ordinary and TDM async waits to hardware instruction counts using
    token dependencies or outstanding operation counts. On asyncmark targets,
    preserve ordinary commit-group counts for LLVM lowering.

    Set may_complete_global_writes on each wait for Membar. On targets with
    async stores, track pending global writes separately for ordinary and TDM
    queues through control flow. Full waits clear their queue's state after
    classification. Partial waits retain it. Unknown producers and unsupported
    control flow may have pending global writes.
  }];

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let options = [
    Option<"gfxArch", "gfx-arch",
           "std::string", /*default=*/"std::string{}",
           "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">,
  ];
}

def TritonAMDFoldTrueCmpI: Pass<"tritonamdgpu-fold-true-cmpi", "mlir::ModuleOp"> {
  let summary = "Fold true arith.cmpi to %true";

  let description = [{
    Fold true arith.cmpi to %true. Useful for removing unnecessary predicated loads.
  }];
}

def TritonAMDGPUOptimizeTransposedLocalLoad
    : Pass<"tritonamdgpu-optimize-transposed-local-load", "mlir::ModuleOp"> {
  let summary = "Use transposing LDS loads for local_load + trans with non-dot consumers";

  let description = [{
    A local_load followed by tt.trans moves a transpose through registers.
    When the transposed value is stored (to shared memory, or to global
    memory after element-wise ops) along the dimension that is not contiguous
    in the source buffer, the default layouts make either the load or the
    store access memory one element at a time. On targets with a transposing
    LDS load (ds_read_tr / ds_load_tr), this pass gives the local_load a
    layout that the instruction produces directly and whose transpose holds a
    128-bit vector per thread along the stores' contiguous dimension. The
    element-wise ops in between and global loads feeding them take the
    transposed layout too. Pointer, mask and constant operands are converted
    to it, for RemoveLayoutConversions to recompute in the new layout.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonAMDGPUOptimizeDotOperands : Pass<"tritonamdgpu-optimize-dot-operands", "mlir::ModuleOp"> {
  let summary = "Optimize shared memory use for dot operands";

  let description = [{
    Perform transformations to promote shared memory reuse between matrix multiplication operands.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::TritonDialect"];
  let options = [
    Option<"gfxArch", "gfx-arch",
           "std::string", /*default=*/"std::string{}",
           "Specify the GFX architecture name, e.g., gfx942, gfx950, etc.">
  ];
}

def TritonAMDGPUOptimizeDescriptorEncoding
    : Pass<"tritonamdgpu-optimize-descriptor-encoding", "mlir::ModuleOp"> {
  let summary = "Set encodings on tensor descriptor types";

  let description = [{
    Set shared memory encoding on tensor descriptors which determines the shared
    memory encodings for descriptor ops (e.g, load, store).
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonAMDGPUExpandTDMReduce : Pass<"tritonamdgpu-expand-tdm-reduce", "mlir::ModuleOp"> {
  let constructor = "mlir::createTritonAMDGPUExpandTDMReduce()";
  let summary = "Expand CDNA5 descriptor reductions into global reductions";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonAMDGPULowerGlobalReduce : Pass<"tritonamdgpu-lower-global-reduce", "mlir::ModuleOp"> {
  let constructor = "mlir::createTritonAMDGPULowerGlobalReduce()";
  let summary = "Lower global reductions to ordered atomics";
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonAMDGPUConvertToTensorOps : Pass<"tritonamdgpu-convert-tensor-ops", "mlir::ModuleOp"> {
  let summary = "Lower descriptor load/store to TDM load/stores";

  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];

  let description = [{
    This pass converts descriptor load/store into TDM load/stores; it also allocates LDS space;
    descriptor-load is converted to TDM-load into LDS, and descriptor-store is converted to
    TDM-store from LDS.
  }];
}

def TritonAMDGPUWarpPipeline: Pass<"tritonamdgpu-warp-pipeline", "mlir::ModuleOp"> {
  let summary = "Partition loops into warp-pipeline stages";

  let description = [{
    This pass groups the operations between warp-pipeline border markers into
    pipeline stage clusters, each materialized as an scf.execute_region. The
    clusters are later lowered by the convert-warp-pipeline pass, which staggers
    warps across the stages with conditional barriers.
  }];

  let dependentDialects = ["mlir::ROCDL::ROCDLDialect",
                           "mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonAMDGPUFpSanitizer : Pass<"tritonamdgpu-fp-sanitizer", "mlir::ModuleOp"> {
  let summary = "AMD-specific FP sanitizer patterns";
  let description = [{
    Extends the main FP sanitizer with patterns for AMD-specific ops.
  }];
  let dependentDialects = ["mlir::triton::amdgpu::TritonAMDGPUDialect"];
}

def TritonAMDGPUGSanInstrument : Pass<"tritonamdgpu-gsan-instrument", "mlir::ModuleOp"> {
  let summary = "Instrument AMD memory operations for the global sanitizer (GSan)";
  let description = [{
    First rejects operations that GSan cannot check, then instruments AMD
    buffer ops and direct async copies.
    If any operation is rejected, nothing is instrumented.

    Rejection: GSan instruments `tt.load`, `tt.store`, the `tt.atomic_*`
    operations (in the shared GSan pass), and the AMD operations below.
    Any other operation that reads or writes global memory (such as TDM
    copies or `tt.descriptor_load`) would silently escape race checking, so
    it is an error.
    Warp specialization, explicit warp pipelining, and local named,
    completion, conditional, and cluster barriers are not supported yet, so
    they are errors too.
    Operations with unspecified memory effects (non-pure inline assembly or
    external calls) get a warning, since their accesses are not checked.

    Buffer ops (`amdg.buffer_load`, `amdg.buffer_store`, and
    `amdg.buffer_atomic_*`) are checked on the addresses of the in-bounds,
    unmasked elements they access (see GSanInstrument.cpp).
    Loads and stores keep the original op and get a GSan check before it;
    atomics are replaced by GSan atomics, which perform the user atomic.
    A descriptor must come from an `amdg.make_buffer_desc` in the same
    function; otherwise its base and bound are unknown and this pass fails.

    Other copies: `amdg.async_copy_local_to_global` gets a global write check.
    Pointer global-to-local copies are checked by the shared GSan pass.

    The ops created here get the GSan function arguments when lowered, so
    this pass may run before the shared GSan pass, which ignores them.
    Like NVIDIA async instrumentation, copies are checked with the issue epoch;
    the interval through completion and synchronization at waits are not
    modeled.
  }];
  let dependentDialects = ["mlir::triton::instrument::TritonInstrumentDialect",
                           "mlir::arith::ArithDialect"];
}

#endif

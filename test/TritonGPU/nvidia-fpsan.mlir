// RUN: split-file %s %t
// RUN: triton-opt %t/success.mlir -split-input-file -allow-unregistered-dialect -symbol-dce -tritoninstrument-fp-sanitizer -triton-nvidia-check-matmul-two-cta | FileCheck %t/success.mlir
// RUN: triton-opt %t/preserve-calls.mlir -tritoninstrument-fp-sanitizer | FileCheck %t/preserve-calls.mlir
// RUN: triton-opt %t/required-calls.mlir -split-input-file -tritoninstrument-fp-sanitizer -verify-diagnostics
// RUN: triton-opt %t/blocked-call.mlir -inline -tritoninstrument-fp-sanitizer -verify-diagnostics
// RUN: triton-opt %t/staging.mlir -tritoninstrument-fp-sanitizer | FileCheck %t/staging.mlir --check-prefix=STAGE
// RUN: triton-opt %t/staging.mlir -tritoninstrument-fp-sanitizer=extra-mma-storage=false | FileCheck %t/staging.mlir --check-prefix=FALLBACK

//--- success.mlir

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @empty_kernel
  tt.func public @empty_kernel() {
    // CHECK: tt.return
    tt.return
  }
  // The dead helper must disappear before FPSan resolves its TMEM argument.
  // CHECK-NOT: @unused_tmem
  // CHECK-NOT: ttng.tmem_load
  tt.func private @unused_tmem(%memory: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> tensor<128x128xf32, #blocked> {
    %value = ttng.tmem_load %memory : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @call_local_tmem
  tt.func public @call_local_tmem() -> tensor<128x128xf32, #blocked> {
    // CHECK: tt.call @local_tmem
    %result = tt.call @local_tmem() : () -> tensor<128x128xf32, #blocked>
    tt.return %result : tensor<128x128xf32, #blocked>
  }
  // A helper with its own allocation does not hide TMEM provenance.
  // CHECK-LABEL: tt.func private @local_tmem
  // CHECK-SAME: noinline = true
  tt.func private @local_tmem() -> tensor<128x128xf32, #blocked> attributes {noinline = true} {
    // CHECK: ttg.global_scratch_alloc
    // CHECK: tt.load
    // CHECK-NOT: ttng.tmem_load
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %memory = ttng.tmem_alloc %zero : (tensor<128x128xf32, #blocked>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %value = ttng.tmem_load %memory : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked_reduce = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#red = #ttg.slice<{dim = 1, parent = #blocked_reduce}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tmem_pipeline_stage_subslice_index
  // CHECK-DAG: arith.constant 16384 : i32
  // CHECK-DAG: arith.constant 32768 : i32
  // CHECK: ttg.global_scratch_alloc
  // CHECK: tt.addptr
  // CHECK: tt.addptr
  // CHECK-NOT: ttng.tmem_subslice
  // CHECK-NOT: ttg.memdesc_index
  tt.func public @tmem_pipeline_stage_subslice_index() {
    %true = arith.constant true
    %one = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %buf = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<5x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %stages = ttng.tmem_subslice %buf {offset = 2 : i32, dim = 0 : i32} : !ttg.memdesc<5x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128>
    %view = ttg.memdesc_index %stages[%one] : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable, 5x128x128> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %zero, %view, %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_load %view : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @tmem_load_store
  tt.func public @tmem_load_store() {
    // CHECK: ttg.global_scratch_alloc
    // CHECK: tt.store
    // CHECK-NEXT: ttg.barrier global_read|global_write
    // CHECK: tt.load
    // CHECK-NOT: ttng.tmem_load
    // CHECK-NOT: ttng.tmem_store
    %true = arith.constant true
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %buf = ttng.tmem_alloc %zero {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<128x128xf32, #blocked>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %val = ttng.tmem_load %buf : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    ttng.tmem_store %val, %buf, %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }

  // CHECK-LABEL: @tmem_store_predicate(
  // CHECK-SAME: %[[PRED_ARG:.*]]: i1
  tt.func public @tmem_store_predicate(%pred: i1) {
    // CHECK: %[[OLD:.*]] = tt.load
    // CHECK: %[[PRED:.*]] = tt.splat %[[PRED_ARG]]
    // CHECK: %[[SELECTED:.*]] = arith.select %[[PRED]], %{{.*}}, %[[OLD]]
    // CHECK: tt.store {{.*}}, %[[SELECTED]]
    // CHECK-NOT: ttng.tmem_store
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %one = arith.constant dense<1.0> : tensor<128x128xf32, #blocked>
    %buf = ttng.tmem_alloc %zero {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<128x128xf32, #blocked>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %one, %buf, %pred : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }

  // CHECK-LABEL: @tmem_load_reduce
  tt.func public @tmem_load_reduce() -> tensor<128xf32, #red> {
    // CHECK: %[[MASK:.*]] = arith.constant dense<2147483647>
    // CHECK: %[[LOADED:.*]] = tt.load
    // CHECK: %[[ABS:.*]] = math.absi %[[LOADED]]
    // CHECK: %[[PAYLOAD:.*]] = arith.andi %[[ABS]], %[[MASK]]
    // CHECK: %[[REDUCED:.*]] = "tt.reduce"(%[[PAYLOAD]]) <{axis = 1 : i32}>
    // CHECK: arith.maxsi
    // CHECK: tt.reduce.return
    // CHECK: %[[RED_VALUE:.*]] = tti.experimental_fpsan_unembed %[[REDUCED]]
    // CHECK: tt.return %[[RED_VALUE]]
    // CHECK-NOT: ttng.tmem_load
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked_reduce>
    %buf = ttng.tmem_alloc %zero {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (tensor<128x128xf32, #blocked_reduce>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %result, %red = ttng.tmem_load %buf {redOp = #ttng.redOp<max>, abs = true, NaN = true} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked_reduce>, tensor<128xf32, #red>
    tt.return %red : tensor<128xf32, #red>
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tmem_copy_subslice
  tt.func public @tmem_copy_subslice() {
    // CHECK: ttg.global_scratch_alloc
    // CHECK-NOT: ttng.tmem_copy
    // CHECK-NOT: ttng.tmem_subslice
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %dst = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %sub = ttng.tmem_subslice %dst {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_copy %src, %sub : !ttg.memdesc<128x128xf32, #shared, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tmem_subslice_load_store
  tt.func public @tmem_subslice_load_store() {
    // CHECK: ttg.global_scratch_alloc
    // CHECK-NOT: ttng.tmem_subslice
    // CHECK-NOT: ttng.tmem_load
    // CHECK-NOT: ttng.tmem_store
    %true = arith.constant true
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %buf = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %sub = ttng.tmem_subslice %buf {offset = 128 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable, 128x256>
    ttng.tmem_store %zero, %sub, %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable, 128x256>
    %val = ttng.tmem_load %sub : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x128xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem64 = #ttng.tensor_memory_encoding<blockM = 64, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tcgen05_mma
  tt.func public @tcgen05_mma() {
    // CHECK: ttg.global_scratch_alloc
    // CHECK: ttg.barrier global_read|global_write
    // CHECK-NEXT: scf.for
    // CHECK: tti.experimental_local_load_tile
    // CHECK: tti.experimental_local_load_tile
    // One low, two cross, and one high byte product per K iteration.
    // CHECK-COUNT-4: tti.dot_i8
    // CHECK-NOT: tti.dot_i8
    // CHECK: scf.yield {{.*}} : tensor<64x64xi32, {{.*}}>, tensor<64x64xi32, {{.*}}>, tensor<64x64xi32,
    // CHECK: arith.shli
    // CHECK: arith.shli
    // CHECK: tt.store
    // CHECK: ttg.barrier global_read|global_write
    // CHECK: ttng.arrive_barrier
    // CHECK-NOT: ttng.tc_gen5_mma
    %true = arith.constant true
    %a = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %b = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %d = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %true, %true, %bar[%true] {is_async} : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
  // With two K groups and no reuse across M tiles, avoid three live
  // accumulators while encoding raw operands.
  // CHECK-LABEL: @tcgen05_short_k
  // CHECK: tti.dot_i16
  // CHECK-NOT: tti.dot_i8
  // CHECK: tt.return
  tt.func public @tcgen05_short_k() {
    %true = arith.constant true
    %false = arith.constant false
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %d = ttng.tmem_alloc : () -> !ttg.memdesc<64x64xf32, #tmem64, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %false, %true : !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf32, #tmem64, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem_a = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1>
#tmem_d = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tcgen05_mma_tmem_a_shared_b
  tt.func public @tcgen05_mma_tmem_a_shared_b() {
    // CHECK: %[[A_SCRATCH:.*]] = ttg.global_scratch_alloc
    // CHECK: %[[D_SCRATCH:.*]] = ttg.global_scratch_alloc
    // CHECK-NOT: ttg.global_scratch_alloc
    // CHECK: ttg.barrier global_read|global_write
    // CHECK: tt.load
    // B fits in one tile, so load the descriptor directly.
    // CHECK: ttg.local_load {{.*}} -> tensor<32x64xf16, #ttg.dot_op
    // CHECK: tti.dot_i16
    // CHECK-NOT: ttng.tc_gen5_mma
    %true = arith.constant true
    %a = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #tmem_a, #ttng.tensor_memory, mutable>
    %b = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %d = ttng.tmem_alloc {tensor_memory_col_offset = 128 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x64xf32, #tmem_d, #ttng.tensor_memory, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %true, %true, %bar[%true] {is_async} : !ttg.memdesc<128x32xf16, #tmem_a, #ttng.tensor_memory, mutable>, !ttg.memdesc<32x64xf16, #shared, #smem, mutable>, !ttg.memdesc<128x64xf32, #tmem_d, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tcgen05_mma_pred
  tt.func public @tcgen05_mma_pred() {
    // CHECK: ttg.global_scratch_alloc
    // CHECK: ttg.barrier global_read|global_write
    // CHECK-NEXT: scf.for
    // CHECK: tt.store
    // CHECK: ttg.barrier global_read|global_write
    // CHECK: ttng.arrive_barrier
    // CHECK-NOT: ttng.tc_gen5_mma
    %false = arith.constant false
    %a = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %b = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %d = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %false, %false, %bar[%false] {is_async} : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8}>
#sharedT = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 8}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tcgen05_mma_scaled
  tt.func public @tcgen05_mma_scaled() {
    // CHECK-COUNT-3: ttg.global_scratch_alloc
    // CHECK-NOT: ttg.global_scratch_alloc
    // CHECK: ttg.barrier global_read|global_write
    // CHECK-NEXT: scf.for
    // CHECK: tti.experimental_local_load_tile {{.*}}#ttg.dot_op<{{.*}}opIdx = 0{{.*}}kWidth = 2
    // CHECK: tti.experimental_local_load_tile {{.*}}#ttg.dot_op<{{.*}}opIdx = 1{{.*}}kWidth = 2
    // CHECK: tti.dot_i16
    // CHECK-NOT: tti.dot_i16
    // CHECK: ttg.barrier global_read|global_write
    // CHECK: tt.store
    // CHECK: ttg.barrier global_read|global_write
    // CHECK: ttng.arrive_barrier
    // CHECK-NOT: ttng.tc_gen5_mma_scaled
    %true = arith.constant true
    %a = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x256xi8, #shared, #ttg.shared_memory, mutable>
    %b = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<256x64xi8, #sharedT, #ttg.shared_memory, mutable>
    %d = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %a_scale = ttng.tmem_alloc : () -> !ttg.memdesc<128x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory, mutable>
    %b_scale = ttng.tmem_alloc : () -> !ttg.memdesc<64x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared2, #ttg.shared_memory, mutable>
    ttng.tc_gen5_mma_scaled %a, %b, %d, %a_scale, %b_scale, %true, %true lhs = e2m1 rhs = e2m1, %bar[%true] {is_async} : !ttg.memdesc<128x256xi8, #shared, #ttg.shared_memory, mutable>, !ttg.memdesc<256x64xi8, #sharedT, #ttg.shared_memory, mutable>, !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory, mutable>, !ttg.memdesc<64x8xf8E4M3FN, #tmem_scales, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared2, #ttg.shared_memory, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tmem_memdesc_index
  tt.func public @tmem_memdesc_index() {
    // CHECK: ttg.global_scratch_alloc
    // CHECK-NOT: ttng.tmem_load
    // CHECK-NOT: ttng.tmem_store
    // CHECK-NOT: ttg.memdesc_index
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %buf = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %view = ttg.memdesc_index %buf[%c0_i32] : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %zero, %view, %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %val = ttng.tmem_load %view : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tmem_memdesc_index_nonzero
  tt.func public @tmem_memdesc_index_nonzero() {
    // CHECK: ttg.global_scratch_alloc
    // CHECK-NOT: ttng.tmem_load
    // CHECK-NOT: ttng.tmem_store
    %true = arith.constant true
    %c1_i32 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %buf = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %view = ttg.memdesc_index %buf[%c1_i32] : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %zero, %view, %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %val = ttng.tmem_load %view : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tmem_reinterpret
  tt.func public @tmem_reinterpret() {
    // CHECK: ttg.global_scratch_alloc
    // CHECK-NOT: ttng.tmem_load
    // CHECK-NOT: ttng.tmem_store
    %true = arith.constant true
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %buf = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %zero, %view, %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %val = ttng.tmem_load %view : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @ws_partition_tmem_load
  tt.func public @ws_partition_tmem_load() {
    // CHECK: %[[SCRATCH:.*]] = ttg.global_scratch_alloc
    // CHECK: ttg.warp_specialize(%{{.*}}, %{{.*}}, %{{.*}}, %[[SCRATCH]])
    // CHECK: partition0(%{{.*}}: !ttg.memdesc<1xi64, #{{[^,>]+}}, #smem, mutable>, %{{.*}}: !ttg.memdesc<128x128xf32, #{{[^,>]+}}, #smem, mutable>, %{{.*}}: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %[[SCRATCH_ARG:.*]]: !tt.ptr<i32>) num_warps(4)
    // CHECK: %[[PTRS:.*]] = tt.splat %[[SCRATCH_ARG]] : !tt.ptr<i32> -> tensor<128x128x!tt.ptr<i32>, #blocked>
    // CHECK: tt.load
    // CHECK: ttg.local_store
    // CHECK-NOT: ttng.tmem_load
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %smem = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %buf = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttg.warp_specialize(%bar, %smem, %buf) attributes {actualRegisters = array<i32: 32, 32>, allocation.offset = 512 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !ttg.memdesc<1xi64, #shared1, #smem, mutable>, %arg1: !ttg.memdesc<128x128xf32, #shared, #smem, mutable>, %arg2: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) num_warps(4) {
      %val = ttng.tmem_load %arg2 : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
      ttg.local_store %val, %arg1 : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<1xi64, #shared1, #smem, mutable>, !ttg.memdesc<128x128xf32, #shared, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> ()
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 1, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Each view must finish its shadow pointer before capturing it in the worker.
  // CHECK-LABEL: @ws_partition_tmem_views(
  // CHECK-SAME: %[[INDEX:[^:]+]]: i32
  tt.func public @ws_partition_tmem_views(%index: i32) {
    // CHECK-DAG: %[[STRIDE:.*]] = arith.constant 128 : i32
    // CHECK: %[[INDEX_SCRATCH:.*]] = ttg.global_scratch_alloc
    // CHECK: %[[CONST_VIEW:.*]] = tt.addptr %[[INDEX_SCRATCH]], %[[STRIDE]]
    // CHECK: %[[OFFSET:.*]] = arith.muli %[[INDEX]], %[[STRIDE]]
    // CHECK: %[[DYNAMIC_VIEW:.*]] = tt.addptr %[[INDEX_SCRATCH]], %[[OFFSET]]
    // CHECK: %[[SUBSLICE_SCRATCH:.*]] = ttg.global_scratch_alloc
    // CHECK: %[[SUBSLICE_VIEW:.*]] = tt.addptr %[[SUBSLICE_SCRATCH]], %[[STRIDE]]
    // CHECK: %[[REINTERPRET_SCRATCH:.*]] = ttg.global_scratch_alloc {{.*}} : !tt.ptr<i16>
    // CHECK: %[[REINTERPRET_VIEW:.*]] = tt.bitcast %[[REINTERPRET_SCRATCH]] : !tt.ptr<i16> -> !tt.ptr<i32>
    // CHECK: ttg.warp_specialize(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[REINTERPRET_VIEW]], %[[SUBSLICE_VIEW]], %[[DYNAMIC_VIEW]], %[[CONST_VIEW]])
    // CHECK: partition0(%{{.*}}: !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>, %{{.*}}: !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>, %{{.*}}: !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable, 128x2>, %{{.*}}: !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>, %[[REINTERPRET_ARG:.*]]: !tt.ptr<i32>, %[[SUBSLICE_ARG:.*]]: !tt.ptr<i32>, %[[DYNAMIC_ARG:.*]]: !tt.ptr<i32>, %[[CONST_ARG:.*]]: !tt.ptr<i32>) num_warps(4)
    // CHECK: tt.splat %[[CONST_ARG]] : !tt.ptr<i32>
    // CHECK: tt.store
    // CHECK: tt.splat %[[DYNAMIC_ARG]] : !tt.ptr<i32>
    // CHECK: tt.store
    // CHECK: tt.splat %[[SUBSLICE_ARG]] : !tt.ptr<i32>
    // CHECK: tt.store
    // CHECK: tt.splat %[[REINTERPRET_ARG]] : !tt.ptr<i32>
    // CHECK: tt.store
    // CHECK: ttg.warp_return
    %one = arith.constant 1 : i32
    %buffers = ttng.tmem_alloc : () -> !ttg.memdesc<2x128x1xf32, #tmem, #ttng.tensor_memory, mutable>
    %constant_view = ttg.memdesc_index %buffers[%one] : !ttg.memdesc<2x128x1xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>
    %dynamic_view = ttg.memdesc_index %buffers[%index] : !ttg.memdesc<2x128x1xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>
    %wide = ttng.tmem_alloc : () -> !ttg.memdesc<128x2xf32, #tmem, #ttng.tensor_memory, mutable>
    %subslice = ttng.tmem_subslice %wide {offset = 1 : i32, dim = 1 : i32} : !ttg.memdesc<128x2xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable, 128x2>
    %half = ttng.tmem_alloc : () -> !ttg.memdesc<128x2xf16, #tmem, #ttng.tensor_memory, mutable>
    %reinterpret = ttg.memdesc_reinterpret %half : !ttg.memdesc<128x2xf16, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>
    ttg.warp_specialize(%constant_view, %dynamic_view, %subslice, %reinterpret)
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>, %arg1: !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>, %arg2: !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable, 128x2>, %arg3: !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>) num_warps(4) {
      %true = arith.constant true
      %value = arith.constant dense<1.0> : tensor<128x1xf32, #blocked>
      ttng.tmem_store %value, %arg0, %true : tensor<128x1xf32, #blocked> -> !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>
      ttng.tmem_store %value, %arg1, %true : tensor<128x1xf32, #blocked> -> !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>
      ttng.tmem_store %value, %arg2, %true : tensor<128x1xf32, #blocked> -> !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable, 128x2>
      ttng.tmem_store %value, %arg3, %true : tensor<128x1xf32, #blocked> -> !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable, 128x2>, !ttg.memdesc<128x1xf32, #tmem, #ttng.tensor_memory, mutable>) -> ()
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem_small_tile = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
// Redistribute lanes after vectorizing the compact scale shadow, rather than
// replicating each row across 16 lanes.
// CHECK: #{{[a-zA-Z0-9_]+}} = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Both the first physical alias and a further reinterpret retain the compact
  // scale shadow and reconstruct its physical layout inside the worker.
  // CHECK-LABEL: @ws_partition_tmem_scale_aliases
  tt.func public @ws_partition_tmem_scale_aliases() {
    // CHECK: %[[SCALE_SCRATCH:.*]] = ttg.global_scratch_alloc {{.*}}nbytes = 4096{{.*}} : !tt.ptr<i8>
    // CHECK: ttg.warp_specialize(%{{.*}}, %{{.*}}, %{{.*}}, %[[SCALE_SCRATCH]])
    // CHECK: partition0(%{{.*}}, %[[SCALE_ARG:.*]]: !tt.ptr<i8>) num_warps(4)
    // CHECK: tt.splat %[[SCALE_ARG]] : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>,
    // CHECK: tt.load
    // CHECK: tt.trans
    // CHECK: tt.broadcast
    // CHECK: ttg.local_store
    // CHECK: tt.splat %[[SCALE_ARG]] : !tt.ptr<i8> -> tensor<128x32x!tt.ptr<i8>,
    // CHECK: tt.load
    // CHECK: tt.trans
    // CHECK: tt.broadcast
    // CHECK: ttg.local_store
    // CHECK: ttg.warp_return
    %scales = ttng.tmem_alloc : () -> !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    %physical = ttg.memdesc_reinterpret %scales : !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xi8, #tmem, #ttng.tensor_memory, mutable>
    %retiled = ttg.memdesc_reinterpret %physical : !ttg.memdesc<128x128xi8, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xi8, #tmem_small_tile, #ttng.tensor_memory, mutable>
    %output = ttg.local_alloc : () -> !ttg.memdesc<128x128xi8, #shared, #smem, mutable>
    ttg.warp_specialize(%physical, %retiled, %output)
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !ttg.memdesc<128x128xi8, #tmem, #ttng.tensor_memory, mutable>, %arg1: !ttg.memdesc<128x128xi8, #tmem_small_tile, #ttng.tensor_memory, mutable>, %arg2: !ttg.memdesc<128x128xi8, #shared, #smem, mutable>) num_warps(4) {
      %value = ttng.tmem_load %arg0 : !ttg.memdesc<128x128xi8, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xi8, #blocked>
      ttg.local_store %value, %arg2 : tensor<128x128xi8, #blocked> -> !ttg.memdesc<128x128xi8, #shared, #smem, mutable>
      %retiled_value = ttng.tmem_load %arg1 : !ttg.memdesc<128x128xi8, #tmem_small_tile, #ttng.tensor_memory, mutable> -> tensor<128x128xi8, #blocked>
      ttg.local_store %retiled_value, %arg2 : tensor<128x128xi8, #blocked> -> !ttg.memdesc<128x128xi8, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<128x128xi8, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x128xi8, #tmem_small_tile, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x128xi8, #shared, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
// CHECK: module attributes {{.*}}"ttng.two-ctas" = true
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
    // CHECK-LABEL: @tcgen05_mma_two_ctas
  tt.func public @tcgen05_mma_two_ctas() {
    // CHECK: ttg.global_scratch_alloc {{.*}}shared_cluster_state
    // CHECK: ttng.cluster_barrier
    // CHECK-NEXT: scf.for
    // CHECK: tti.experimental_local_load_tile
    // CHECK: tti.experimental_local_load_tile
    // CHECK: tti.dot_i16
    // CHECK: tt.store
    // CHECK: ttg.barrier global_read|global_write
    // CHECK-NEXT: ttng.cluster_barrier
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NOT: ttng.tc_gen5_mma
    %true = arith.constant true
    %a = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<256x128xf16, #shared_a, #smem, mutable>
    %b = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<128x128xf16, #shared_b, #smem, mutable>
    %d = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %true, %true, %bar[%true] {is_async, two_ctas} : !ttg.memdesc<256x128xf16, #shared_a, #smem, mutable>, !ttg.memdesc<128x128xf16, #shared_b, #smem, mutable>, !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#shared_copy = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4], [0, 8], [0, 16]], block = [[0, 0]]}, alignment = 16>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
#blocked_multibuffer = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#blocked_copy = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 0]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#tmem_copy_alias = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
#tmem_scales = #ttng.tensor_memory_scales_encoding<CGALayout = [[0, 0]]>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  tt.func public @enable_two_ctas() {
    %true = arith.constant true
    %a = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<256x128xf16, #shared_a, #smem, mutable>
    %b = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<128x128xf16, #shared_b, #smem, mutable>
    %d = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %b, %d, %true, %true {two_ctas} : !ttg.memdesc<256x128xf16, #shared_a, #smem, mutable>, !ttg.memdesc<128x128xf16, #shared_b, #smem, mutable>, !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }

  // CHECK-LABEL: @tmem_multibuffer_two_ctas
  tt.func public @tmem_multibuffer_two_ctas(%idx: i32) {
    // CHECK: ttg.global_scratch_alloc {{.*}}shared_cluster_state
    // CHECK: tt.store {{.*}} {ignore_cta} : tensor<256x128x!tt.ptr<i32>
    // CHECK-NOT: ttng.tmem_load
    // CHECK-NOT: ttng.tmem_store
    // CHECK-NOT: ttg.memdesc_index
    %true = arith.constant true
    %zero = arith.constant dense<0.0> : tensor<256x128xf32, #blocked_multibuffer>
    %buf = ttng.tmem_alloc : () -> !ttg.memdesc<2x256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %view = ttg.memdesc_index %buf[%idx] : !ttg.memdesc<2x256x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %zero, %view, %true : tensor<256x128xf32, #blocked_multibuffer> -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %val = ttng.tmem_load %view : !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<256x128xf32, #blocked_multibuffer>
    tt.return
  }

  // CHECK-LABEL: @tmem_copy_commit_two_ctas
  tt.func public @tmem_copy_commit_two_ctas() -> tensor<128x128xi8, #blocked_copy> {
    // CHECK: ttg.global_scratch_alloc {{.*}}nbytes = 4096{{.*}}shared_cluster_state
    // CHECK-NOT: ttng.tmem_copy
    // CHECK: ttng.cluster_barrier
    // CHECK-NEXT: {{.*}} = ttg.local_load
    // CHECK: tt.store
    // CHECK: ttg.barrier global_read|global_write
    // CHECK-NEXT: ttng.cluster_barrier
    // CHECK: ttg.barrier global_read|global_write
    // CHECK-NEXT: ttng.cluster_barrier
    // CHECK: ttng.arrive_barrier
    // CHECK: tt.load
    // CHECK: tt.trans
    // CHECK: tt.broadcast
    // CHECK: ttg.convert_layout
    // CHECK-NOT: ttng.tmem_load
    // CHECK-NOT: ttng.tc_gen5_commit
    // CHECK-NOT: ttg.global_scratch_alloc
    // CHECK-NOT: tt.store
    %true = arith.constant true
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xi8, #shared_copy, #smem, mutable>
    %dst = ttng.tmem_alloc : () -> !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %alias = ttg.memdesc_reinterpret %dst : !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xi8, #tmem_copy_alias, #ttng.tensor_memory, mutable>
    ttng.tmem_copy %src, %dst : !ttg.memdesc<128x32xi8, #shared_copy, #smem, mutable>, !ttg.memdesc<128x32xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_commit %bar, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %val = ttng.tmem_load %alias : !ttg.memdesc<128x128xi8, #tmem_copy_alias, #ttng.tensor_memory, mutable> -> tensor<128x128xi8, #blocked_copy>
    tt.return %val : tensor<128x128xi8, #blocked_copy>
  }
}

// -----

#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8, CGALayout = [[1, 0]]}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 8, CGALayout = [[0, 1]]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#tmem_scale_a = #ttng.tensor_memory_scales_encoding<CGALayout = [[1, 0]]>
#tmem_scale_b = #ttng.tensor_memory_scales_encoding<CGALayout = [[0, 0]]>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.tensor_memory_size = 0 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @tcgen05_mma_scaled_two_ctas
  tt.func public @tcgen05_mma_scaled_two_ctas() {
    // CHECK-COUNT-3: ttg.global_scratch_alloc {{.*}}shared_cluster_state
    // CHECK-NOT: ttg.global_scratch_alloc
    // CHECK: ttng.cluster_barrier
    // CHECK-NEXT: scf.for
    // CHECK: tti.experimental_local_load_tile {{.*}}#ttg.dot_op<{{.*}}opIdx = 0{{.*}}kWidth = 2
    // CHECK: tti.experimental_local_load_tile {{.*}}#ttg.dot_op<{{.*}}opIdx = 1{{.*}}kWidth = 2
    // CHECK: tt.broadcast {{.*}}#ttg.dot_op
    // CHECK: tti.dot_i16
    // CHECK: tt.store
    // CHECK: ttg.barrier global_read|global_write
    // CHECK-NEXT: ttng.cluster_barrier
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NOT: ttng.tc_gen5_mma_scaled
    %true = arith.constant true
    %a = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<256x256xi8, #shared_a, #smem, mutable>
    %b = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<256x128xi8, #shared_b, #smem, mutable>
    %d = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %a_scale = ttng.tmem_alloc : () -> !ttg.memdesc<256x8xf8E4M3FN, #tmem_scale_a, #ttng.tensor_memory, mutable>
    %b_scale = ttng.tmem_alloc : () -> !ttg.memdesc<128x8xf8E4M3FN, #tmem_scale_b, #ttng.tensor_memory, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.tc_gen5_mma_scaled %a, %b, %d, %a_scale, %b_scale, %true, %true lhs = e2m1 rhs = e2m1, %bar[%true] {is_async, two_ctas} : !ttg.memdesc<256x256xi8, #shared_a, #smem, mutable>, !ttg.memdesc<256x128xi8, #shared_b, #smem, mutable>, !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<256x8xf8E4M3FN, #tmem_scale_a, #ttng.tensor_memory, mutable>, !ttg.memdesc<128x8xf8E4M3FN, #tmem_scale_b, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!tile = !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory, mutable>
!barrier = !ttg.memdesc<1xi64, #bar, #ttg.shared_memory, mutable>
!acc = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
!desc = !tt.tensordesc<128x128xf16, #shared>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @embed_after_tma_completion
  tt.func public @embed_after_tma_completion(%src: !desc) {
    %true = arith.constant true
    %false = arith.constant false
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !tile
    %b = ttg.local_alloc : () -> !tile
    %d = ttng.tmem_alloc : () -> !acc
    %bar = ttg.local_alloc : () -> !barrier
    ttng.init_barrier %bar, 1 : !barrier
    ttng.barrier_expect %bar, 32768, %true : !barrier
    ttng.async_tma_copy_global_to_local %src[%zero, %zero] %a, %bar, %true : !desc, !barrier -> !tile
    ttng.wait_barrier %bar, %zero : !barrier
    // CHECK: ttng.wait_barrier
    // CHECK: ttg.local_load
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: ttg.local_store
    ttng.inval_barrier %bar : !barrier

    // The first wait after the second copy only observes the previous phase.
    // Reading or overwriting B there would race the pending transfer.
    %reused = ttg.local_alloc : () -> !barrier
    ttng.init_barrier %reused, 2 : !barrier
    ttng.arrive_barrier %reused, 2, %true : !barrier
    ttng.wait_barrier %reused, %zero : !barrier
    ttng.barrier_expect %reused, 32768, %true : !barrier
    ttng.async_tma_copy_global_to_local %src[%zero, %zero] %b, %reused, %true : !desc, !barrier -> !tile
    // CHECK: ttng.async_tma_copy_global_to_local
    // CHECK-NEXT: ttng.wait_barrier
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: ttng.wait_barrier
    ttng.wait_barrier %reused, %zero : !barrier
    // Keep phase one open until the wait on phase zero has finished.
    ttng.arrive_barrier %reused, 1, %true : !barrier
    ttng.wait_barrier %reused, %one : !barrier
    ttng.inval_barrier %reused : !barrier
    ttng.tc_gen5_mma %a, %b, %d, %false, %true : !tile, !tile, !acc
    tt.return
  }
}

// -----

// Unit scales can skip the scratch round trip. A possible overwrite or
// a predicated copy must still take the ordinary path.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4], [0, 8], [0, 16]]}, alignment = 16>
#scales = #ttng.tensor_memory_scales_encoding<>
!tile = tensor<128x32xi8, #blocked>
!src = !ttg.memdesc<128x32xi8, #shared, #ttg.shared_memory, mutable>
!dst = !ttg.memdesc<128x32xi8, #scales, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @copied_unit_scale
  tt.func public @copied_unit_scale() {
    // CHECK-NOT: ttg.global_scratch_alloc
    // CHECK-NOT: ttng.tmem_copy
    // CHECK: ttg.barrier global_read|global_write
    %one = arith.constant dense<127> : !tile
    %src = ttg.local_alloc : () -> !src
    ttg.local_store %one, %src : !tile -> !src
    %dst = ttng.tmem_alloc : () -> !dst
    ttng.tmem_copy %src, %dst : !src, !dst
    tt.return
  }

  // CHECK-LABEL: @overwritten_unit_scale
  tt.func public @overwritten_unit_scale(%value: !tile) {
    // CHECK: ttg.global_scratch_alloc
    // CHECK: tt.store
    %one = arith.constant dense<127> : !tile
    %src = ttg.local_alloc : () -> !src
    ttg.local_store %one, %src : !tile -> !src
    ttg.local_store %value, %src : !tile -> !src
    %dst = ttng.tmem_alloc : () -> !dst
    ttng.tmem_copy %src, %dst : !src, !dst
    tt.return
  }

  // CHECK-LABEL: @conditional_unit_scale
  tt.func public @conditional_unit_scale(%pred: i1) {
    // CHECK: ttg.global_scratch_alloc
    // CHECK: scf.if
    // CHECK: tt.store
    %one = arith.constant dense<127> : !tile
    %src = ttg.local_alloc : () -> !src
    ttg.local_store %one, %src : !tile -> !src
    %dst = ttng.tmem_alloc : () -> !dst
    ttng.tmem_copy %src, %dst, %pred : !src, !dst
    tt.return
  }
}

//--- preserve-calls.mlir

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!acc = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
!src = !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @preserve_calls
  tt.func public @preserve_calls() -> tensor<128x128xf32, #blocked> {
    %memory = ttng.tmem_alloc : () -> !acc
    // CHECK-NOT: ttng.tmem_alloc
    // CHECK: %[[SHARED:.*]] = ttg.local_alloc
    %shared = ttg.local_alloc : () -> !src
    // CHECK: tt.call @shared_load(%[[SHARED]]) {arg_attrs = [{test.tag = "shared"}]}
    %value = tt.call @shared_load(%memory, %shared) {arg_attrs = [{test.tag = "unused"}, {test.tag = "shared"}]} : (!acc, !src) -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
  // CHECK-LABEL: tt.func private @shared_load(
  // CHECK-SAME: %{{[^:]+}}: !ttg.memdesc<128x128xf32, #shared,
  // CHECK-SAME: noinline = true
  tt.func private @shared_load(%unused: !acc, %memory: !src) -> tensor<128x128xf32, #blocked> attributes {noinline = true} {
    %value = ttg.local_load %memory : !src -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
}

//--- required-calls.mlir

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @call_tmem() -> tensor<128x128xf32, #blocked> {
    %memory = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-error @below {{must be inlined before FPSan}}
    %value = tt.call @read_tmem(%memory) : (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
  tt.func private @read_tmem(%memory: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> tensor<128x128xf32, #blocked> attributes {noinline = true} {
    // expected-note @below {{FPSan needs the allocation behind this tensor memory argument}}
    %value = ttng.tmem_load %memory : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @call_tmem_result() -> tensor<128x128xf32, #blocked> {
    %memory = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // A producer can hide provenance without doing any TMEM arithmetic itself.
    // expected-error @below {{must be inlined before FPSan}}
    %alias = tt.call @identity(%memory) : (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    // expected-note @below {{FPSan needs the allocation behind this tensor memory call result}}
    %value = ttng.tmem_load %alias : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
  tt.func private @identity(%memory: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> attributes {noinline = true} {
    tt.return %memory : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @call_forwarder() -> tensor<128x128xf32, #blocked> {
    %memory = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %value = tt.call @forward(%memory) : (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
  tt.func private @forward(%memory: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> tensor<128x128xf32, #blocked> attributes {noinline = true} {
    // expected-error @below {{must be inlined before FPSan}}
    %value = tt.call @read_tmem(%memory) : (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
  tt.func private @read_tmem(%memory: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>) -> tensor<128x128xf32, #blocked> attributes {noinline = true} {
    // expected-note @below {{FPSan needs the allocation behind this tensor memory argument}}
    %value = ttng.tmem_load %memory : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @call_warp_specialized_helper() {
    // expected-error @below {{must be inlined before FPSan}}
    tt.call @warp_specialized_helper() : () -> ()
    tt.return
  }
  tt.func private @warp_specialized_helper() attributes {noinline = true} {
    // expected-note @below {{warp specialization requires kernel context}}
    ttg.warp_specialize()
    default {
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

#shared_a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#shared_b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @call_commit_from_partition() {
    %true = arith.constant true
    %a = ttg.local_alloc : () -> !ttg.memdesc<256x128xf16, #shared_a, #ttg.shared_memory, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared_b, #ttg.shared_memory, mutable>
    %d = ttng.tmem_alloc : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>
    ttg.warp_specialize(%bar)
    default {
      ttng.tc_gen5_mma %a, %b, %d, %true, %true {two_ctas} : !ttg.memdesc<256x128xf16, #shared_a, #ttg.shared_memory, mutable>, !ttg.memdesc<128x128xf16, #shared_b, #ttg.shared_memory, mutable>, !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
      ttg.warp_yield
    }
    partition0(%part_bar: !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>) num_warps(4) {
      // expected-error @below {{must be inlined before FPSan}}
      tt.call @commit(%part_bar) : (!ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>) -> ()
      ttg.warp_return
    } : (!ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>) -> ()
    tt.return
  }
  tt.func private @commit(%bar: !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>) attributes {noinline = true} {
    %true = arith.constant true
    // expected-note @below {{FPSan cluster scratch and barriers require kernel context}}
    ttng.tc_gen5_commit %bar, %true : !ttg.memdesc<1xi64, #barrier, #ttg.shared_memory, mutable>
    tt.return
  }
}

//--- blocked-call.mlir

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func public @call_in_if(%pred: i1) -> tensor<128x128xf32, #blocked> {
    %memory = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %result = scf.if %pred -> tensor<128x128xf32, #blocked> {
      // A multi-block callee cannot be inlined into a single-block SCF region,
      // even without noinline. FPSan must diagnose the remaining call.
      // expected-error @below {{must be inlined before FPSan}}
      %value = tt.call @early_return(%memory, %pred) : (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, i1) -> tensor<128x128xf32, #blocked>
      scf.yield %value : tensor<128x128xf32, #blocked>
    } else {
      %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
      scf.yield %zero : tensor<128x128xf32, #blocked>
    }
    tt.return %result : tensor<128x128xf32, #blocked>
  }
  tt.func private @early_return(%memory: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %pred: i1) -> tensor<128x128xf32, #blocked> attributes {noinline = false} {
    cf.cond_br %pred, ^load, ^zero
  ^load:
    // expected-note @below {{FPSan needs the allocation behind this tensor memory argument}}
    %value = ttng.tmem_load %memory : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.return %value : tensor<128x128xf32, #blocked>
  ^zero:
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    tt.return %zero : tensor<128x128xf32, #blocked>
  }
}

//--- staging.mlir

// The backend can retry without staging the register LHS in shared memory
// when the pipeline leaves too little space for the extra buffer.
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
!a = !ttg.memdesc<128x64xf16, #tmem, #ttng.tensor_memory>
!b = !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
!stages = !ttg.memdesc<16x64x64xf16, #shared, #ttg.shared_memory, mutable>
!d = !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
!acc = tensor<128x64xf32, #linear>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:103", "ttg.threads-per-warp" = 32 : i32} {
  // STAGE-LABEL: @large_shared_pipeline
  // STAGE-NOT: ttg.global_scratch_alloc
  // STAGE: tti.dot_i16
  // FALLBACK-LABEL: @large_shared_pipeline
  // FALLBACK: ttg.global_scratch_alloc
  // FALLBACK: tti.dot_i16
  tt.func public @large_shared_pipeline(%x: tensor<128x64xf16, #linear>, %y: tensor<64x64xf16, #blocked>, %init: !acc, %n: i32) -> !acc {
    %true = arith.constant true
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %stages = ttg.local_alloc : () -> !stages
    %b = ttg.memdesc_index %stages[%zero] : !stages -> !b
    ttg.local_store %y, %b : tensor<64x64xf16, #blocked> -> !b
    %d = ttng.tmem_alloc : () -> !d
    ttng.tmem_store %init, %d, %true : !acc -> !d
    scf.for %i = %zero to %n step %one : i32 {
      %a = ttng.tmem_alloc %x : (tensor<128x64xf16, #linear>) -> !a
      ttng.tc_gen5_mma %a, %b, %d, %true, %true : !a, !b, !d
    }
    %result = ttng.tmem_load %d : !d -> !acc
    tt.return %result : !acc
  }
}

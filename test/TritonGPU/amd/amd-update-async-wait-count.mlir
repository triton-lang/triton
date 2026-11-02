// The instruction counts in the comments describe CHECK, the knob-off path:
// UpdateAsyncWaitCount counts ordinary async instructions and rewrites
// ttg.async_wait to amdg.async_wait. STAGED preserves every ttg.async_wait
// commit-group count for LLVM's staged asyncmark lowering, while TDM waits
// lower to the same intrinsic counts in both modes. SCOPE and STAGED_SCOPE
// run the same Membar pipeline in each mode.
// RUN: env TRITON_HIP_USE_STAGED_ASYNC_MARKS=0 triton-opt %s -split-input-file --tritonamdgpu-update-async-wait-count=gfx-arch=gfx1250 | FileCheck %s
// RUN: env TRITON_HIP_USE_STAGED_ASYNC_MARKS=1 triton-opt %s -split-input-file --tritonamdgpu-update-async-wait-count=gfx-arch=gfx1250 | FileCheck %s --check-prefix=STAGED
// RUN: env TRITON_HIP_USE_STAGED_ASYNC_MARKS=0 triton-opt %s -split-input-file --tritonamdgpu-update-async-wait-count=gfx-arch=gfx1250 --convert-scf-to-cf --allocate-shared-memory --triton-amdgpu-membar=gfx-arch=gfx1250 | FileCheck %s --check-prefix=SCOPE
// RUN: env TRITON_HIP_USE_STAGED_ASYNC_MARKS=1 triton-opt %s -split-input-file --tritonamdgpu-update-async-wait-count=gfx-arch=gfx1250 --convert-scf-to-cf --allocate-shared-memory --triton-amdgpu-membar=gfx-arch=gfx1250 | FileCheck %s --check-prefix=STAGED_SCOPE

// Simple case without any branching

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.padded_shared<[4:+4] {order = [1, 0], shape=[16, 256]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: simple_waitcnt
  // STAGED-LABEL: simple_waitcnt
  // SCOPE-LABEL: @simple_waitcnt(
  // STAGED_SCOPE-LABEL: @simple_waitcnt(
  tt.func public @simple_waitcnt(%arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %arg4: tensor<16x256x!tt.ptr<f16>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) -> tensor<128x16xf16, #blocked> {
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 4 direct to lds instructions (padding interval limits vec to 4)
    %2 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2

    // Wait on token %1: 4 instructions outstanding (second async_copy emits 4)
    // CHECK: amdg.async_wait {{.*}} {may_complete_global_writes = false, num_inst = 4 : i32
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %9 = ttg.async_wait %1 {num = 0 : i32}
    // Wait on token %3: 0 instructions outstanding
    // CHECK: amdg.async_wait {{.*}} {may_complete_global_writes = false, num_inst = 0 : i32
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %10 = ttg.async_wait %3 {num = 0 : i32}
    // SCOPE: amdg.async_wait
    // SCOPE: amdg.async_wait
    // SCOPE-SAME: may_complete_global_writes = false
    // SCOPE-NEXT: {{.*}} = tt.load
    // A staged load-only wait also needs no rendezvous before the load.
    // STAGED_SCOPE: ttg.async_wait
    // STAGED_SCOPE: ttg.async_wait {{.*}} {num = 0 : i32}
    // STAGED_SCOPE-NEXT: {{.*}} = tt.load
    %observed = tt.load %arg3 : tensor<128x16x!tt.ptr<f16>, #blocked>
    tt.return %observed : tensor<128x16xf16, #blocked>
  }
}

// -----

// Padding inside each partition limits copies to two f32s per instruction.
// Eight elements per thread therefore take four instructions.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#inner = #ttg.padded_shared<[2:+2] {order = [1, 0], shape = [8, 32]}>
#shared = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: waitcnt_partitioned_with_padded_inner_layout
  // STAGED-LABEL: waitcnt_partitioned_with_padded_inner_layout
  tt.func public @waitcnt_partitioned_with_padded_inner_layout(
      %ptr: tensor<32x32x!tt.ptr<f32>, #blocked> {tt.divisibility = dense<16> : tensor<2xi32>, tt.contiguity = dense<[1, 4]> : tensor<2xi32>},
      %dst: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>) {
    %copy = ttg.async_copy_global_to_local %ptr, %dst : tensor<32x32x!tt.ptr<f32>, #blocked> -> <32x32xf32, #shared, #smem, mutable>
    %group = ttg.async_commit_group
    // CHECK: amdg.async_wait {{.*}}num_inst = 4 : i32
    // STAGED: ttg.async_wait {num = 1 : i32}
    %wait = ttg.async_wait {num = 1 : i32}
    tt.return
  }
}

// -----

// Simple case with amdg.buffer_load_to_local

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.padded_shared<[16:+4] {order = [1, 0], shape = [16, 256]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: simple_buffer_load_to_local_waitcnt
  // STAGED-LABEL: simple_buffer_load_to_local_waitcnt
  tt.func public @simple_buffer_load_to_local_waitcnt(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %arg1: tensor<128x16xi32, #blocked> {tt.contiguity = dense<16> : tensor<2xi32>, tt.divisibility = dense<16> : tensor<2xi32>}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %arg3: tensor<16x256xi32, #blocked1> {tt.contiguity = dense<16> : tensor<2xi32>, tt.divisibility = dense<16> : tensor<2xi32>}, %arg4: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg5: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>) {
    // Emits 1 direct to lds instruction
    %0 = amdg.buffer_load_to_local %arg0[%arg1] into %arg4 : !tt.ptr<f16>[tensor<128x16xi32, #blocked>]  -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 direct to lds instructions
    %2 = amdg.buffer_load_to_local %arg2[%arg3] into %arg5 : !tt.ptr<f16>[tensor<16x256xi32, #blocked1>]  -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2
    // Wait on token %1: 2 instructions outstanding (second buffer_load emits 2)
    // CHECK: amdg.async_wait {{.*}} {may_complete_global_writes = false, num_inst = 2 : i32
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %4 = ttg.async_wait %1 {num = 0 : i32}
    // Wait on token %3: 0 instructions outstanding
    // CHECK: amdg.async_wait {{.*}} {may_complete_global_writes = false, num_inst = 0 : i32
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %5 = ttg.async_wait %3 {num = 0 : i32}
    tt.return
  }
}

// -----

// Same as simple_waitcnt but swapped async_waits

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: simple_waitcnt_reversed
  // STAGED-LABEL: simple_waitcnt_reversed
  tt.func public @simple_waitcnt_reversed(%arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %arg4: tensor<16x256x!tt.ptr<f16>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 direct to lds instructions
    %2 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2

    // Wait on token %3: 0 instructions outstanding (nothing after %3)
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %9 = ttg.async_wait %3 {num = 0 : i32}
    // Wait on token %1: 2 instructions outstanding (second async_copy emits 2)
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 2
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %10 = ttg.async_wait %1 {num = 0 : i32}
    tt.return
  }
}

// -----

// We should ignore tt.loads when counting

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: simple_waitcnt_with_tt_load
  // STAGED-LABEL: simple_waitcnt_with_tt_load
  tt.func public @simple_waitcnt_with_tt_load(%arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %arg4: tensor<16x256x!tt.ptr<f16>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 direct to lds instructions
    %2 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2

    %4 = tt.load %arg3 : tensor<128x16x!tt.ptr<f16>, #blocked>

    // Wait on token %1: 2 instructions outstanding (tt.load ignored, second async_copy emits 2)
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 2
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %9 = ttg.async_wait %1 {num = 0 : i32}
    // Wait on token %3: 0 instructions outstanding
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %10 = ttg.async_wait %3 {num = 0 : i32}
    tt.return
  }
}

// -----

// Simple loop without any interleaving loads so we expect waitcnt 0

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL wait_in_for_loop
  // STAGED-LABEL wait_in_for_loop
  tt.func public @wait_in_for_loop(%arg0: i32, %arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %arg4: tensor<16x256x!tt.ptr<f16>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 direct to lds instructions
    %2 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2
    %8:2 = scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 iter_args(%arg15 = %1, %arg16 = %3) -> (!ttg.async.token, !ttg.async.token)  : i32 {
      // min over tokens: %arg16 has 0 outstanding → overall 0
      // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 0
      // STAGED: ttg.async_wait {{.*}} {num = 2 : i32}
      %10 = ttg.async_wait %arg15, %arg16 {num = 2 : i32}
      %11 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      %12 = ttg.async_commit_group tokens %11
      %13 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
      %14 = ttg.async_commit_group tokens %13
      scf.yield %12, %14: !ttg.async.token, !ttg.async.token
    }
    // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %9 = ttg.async_wait %8#0, %8#1 {num = 0 : i32}
    tt.return
  }
}

// -----

// Double buffering for 2 loads where the first one will emit 2 instructions and the second 1 instruction so we expect waitcnt 3 inside the loop and 0 in the epilogue

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL double_buffering
  // STAGED-LABEL double_buffering
  tt.func public @double_buffering(%arg0: i32, %arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %arg4: tensor<16x256x!tt.ptr<f16>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 direct to lds instructions
    %2 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2
    %4 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %5 = ttg.async_commit_group tokens %4
    %6 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %7 = ttg.async_commit_group tokens %6
    %8:4 = scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 iter_args(%arg15 = %1, %arg16 = %5, %arg17 = %3, %arg18 = %7) -> (!ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      // 2 loads per buffer: first emits 1, second emits 2 → 3 per iteration
      // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 3
      // STAGED: ttg.async_wait {{.*}} {num = 2 : i32}
      %10 = ttg.async_wait %arg15, %arg17 {num = 2 : i32}
      %11 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      %12 = ttg.async_commit_group tokens %11
      %13 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
      %14 = ttg.async_commit_group tokens %13
      scf.yield %arg16, %12, %arg18, %14 : !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %9 = ttg.async_wait %8#0, %8#1, %8#2, %8#3 {num = 0 : i32}
    tt.return
  }
}
// -----

// Double buffering with async_wait inside scf.if

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: double_buffering_wait_in_if
  // STAGED-LABEL: double_buffering_wait_in_if
  tt.func public @double_buffering_wait_in_if(%cond: i1, %arg0: i32, %arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %arg4: tensor<16x256x!tt.ptr<f16>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 direct to lds instructions
    %2 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2
    %4 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %5 = ttg.async_commit_group tokens %4
    %6 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %7 = ttg.async_commit_group tokens %6
    %8:4 = scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 iter_args(%arg15 = %1, %arg16 = %5, %arg17 = %3, %arg18 = %7) -> (!ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token) : i32 {
      %103 = scf.if %cond -> (!ttg.async.token) {
        // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 3
        // STAGED: ttg.async_wait {{.*}} {num = 2 : i32}
        %token1 = ttg.async_wait %arg15, %arg17 {num = 2 : i32}
        scf.yield %token1 : !ttg.async.token
      } else {
        // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 5
        // STAGED: ttg.async_wait {{.*}} {num = 1 : i32}
        %token2 = ttg.async_wait %arg15 {num = 1 : i32}
        scf.yield %token2 : !ttg.async.token
      }
      %11 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      %12 = ttg.async_commit_group tokens %11
      %13 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
      %14 = ttg.async_commit_group tokens %13
      scf.yield %arg16, %12, %arg18, %14 : !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %9 = ttg.async_wait %8#0, %8#1, %8#2, %8#3 {num = 0 : i32}
    tt.return
  }
}

// -----

// Double buffering with async_wait and additional async_loads inside the scf.if

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: doube_buffering_wait_loads_in_if
  // STAGED-LABEL: doube_buffering_wait_loads_in_if
  tt.func public @doube_buffering_wait_loads_in_if(%cond: i1, %arg0: i32, %arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %arg4: tensor<16x256x!tt.ptr<f16>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 direct to lds instructions
    %2 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2
    %4 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %5 = ttg.async_commit_group tokens %4
    %6 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %7 = ttg.async_commit_group tokens %6
    %8:4 = scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 iter_args(%arg15 = %1, %arg16 = %5, %arg17 = %3, %arg18 = %7) -> (!ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      %103 = scf.if %cond -> (!ttg.async.token) {
        %cond_load = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
        %cond_load_commit = ttg.async_commit_group tokens %cond_load
        // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 5
        // STAGED: ttg.async_wait {{.*}} {num = 2 : i32}
        %token1 = ttg.async_wait %arg15, %arg17 {num = 2 : i32}
        scf.yield %token1 : !ttg.async.token
      } else {
        scf.yield %arg15 : !ttg.async.token
      }
      %11 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      %12 = ttg.async_commit_group tokens %11
      %13 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
      %14 = ttg.async_commit_group tokens %13
      scf.yield %arg16, %12, %arg18, %14 : !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %9 = ttg.async_wait %8#0, %8#1, %8#2, %8#3 {num = 0 : i32}
    tt.return
  }
}

// -----

// Double buffering with different number of async_copies inside scf.if then and else block. Check that we take the lower number from both blocks

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: double_buffering_uneven_then_else
  // STAGED-LABEL: double_buffering_uneven_then_else
  tt.func public @double_buffering_uneven_then_else(%cond: i1, %arg0: i32, %arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<16x256xf16, #shared1, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %arg4: tensor<16x256x!tt.ptr<f16>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 direct to lds instructions
    %2 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %3 = ttg.async_commit_group tokens %2
    %4 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %5 = ttg.async_commit_group tokens %4
    %6 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
    %7 = ttg.async_commit_group tokens %6
    %8:4 = scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 iter_args(%arg15 = %1, %arg16 = %5, %arg17 = %3, %arg18 = %7) -> (!ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token)  : i32 {
      // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 3
      // STAGED: ttg.async_wait {{.*}} {num = 2 : i32}
      %token1 = ttg.async_wait %arg15, %arg17 {num = 2 : i32}

      %103 = scf.if %cond -> (!ttg.async.token) {
        %11 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
        %110 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
        %12 = ttg.async_commit_group tokens %11, %110
        scf.yield %12 : !ttg.async.token
      } else {
        %11 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
        %12 = ttg.async_commit_group tokens %11
        scf.yield %12 : !ttg.async.token
      }
      %13 = ttg.async_copy_global_to_local %arg4, %arg2 : tensor<16x256x!tt.ptr<f16>, #blocked1> -> <16x256xf16, #shared1, #smem, mutable>
      %14 = ttg.async_commit_group tokens %13
      scf.yield %arg16, %103, %arg18, %14 : !ttg.async.token, !ttg.async.token, !ttg.async.token, !ttg.async.token
    }
    // CHECK: amdg.async_wait {{.*}}, {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %9 = ttg.async_wait %8#0, %8#1, %8#2, %8#3 {num = 0 : i32}
    tt.return
  }
}

// -----

// Test for dynamic loop in def chain

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: dynamic_loop_in_def_chain
  // STAGED-LABEL: dynamic_loop_in_def_chain
  tt.func public @dynamic_loop_in_def_chain(%arg0: i32, %arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 1 direct to lds instruction
    %6 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %7 = ttg.async_commit_group tokens %6
    // Dynamic iteration count
    %30 = scf.for %arg21 = %c0_i32 to %arg0 step %c1_i32 iter_args(%arg30 = %6) -> (!ttg.async.token) : i32 {
      // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 0
      // STAGED: ttg.async_wait {{.*}} {num = 1 : i32}
      %31 = ttg.async_wait %arg30 {num = 1 : i32}
      // Emits 1 direct to lds instruction
      %32 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      %33 = ttg.async_commit_group tokens %32
      scf.yield %33 : !ttg.async.token
    }
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {{.*}} {num = 1 : i32}
    %10 = ttg.async_wait %1 {num = 1 : i32}
    tt.return
  }
}

// -----

// Test loop in def chain with constant iteration count

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: constant_loop_in_def_chain
  // STAGED-LABEL: constant_loop_in_def_chain
  tt.func public @constant_loop_in_def_chain(%arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 1 direct to lds instruction
    %6 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %7 = ttg.async_commit_group tokens %6
    %30 = scf.for %arg21 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg30 = %6) -> (!ttg.async.token) : i32 {
      // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 0
      // STAGED: ttg.async_wait {{.*}} {num = 1 : i32}
      %31 = ttg.async_wait %arg30 {num = 1 : i32}
      // Emits 1 direct to lds instruction
      %32 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      %33 = ttg.async_commit_group tokens %32
      scf.yield %33 : !ttg.async.token
    }
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 5
    // STAGED: ttg.async_wait {{.*}} {num = 1 : i32}
    %10 = ttg.async_wait %1 {num = 1 : i32}
    tt.return
  }
}

// -----

// Simple case with TDM

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: simple_tdm_waitcnt
  // STAGED-LABEL: simple_tdm_waitcnt
  tt.func public @simple_tdm_waitcnt(%memDesc: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %tensorDesc: !tt.tensordesc<128x16xf16>, %mask: i32
  ) {
    %c0_i32 = arith.constant 0 : i32

    // Each async_tdm_copy only emits a single instruction (-> counts 1)
    %1 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %2 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>

    // Do not wait on the second tdm => waitcnt 1
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 1 : i32, may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 1 : i32, may_complete_global_writes = false
    %w1 = amdg.async_tdm_wait %1 {num = 0 : i32}
    // No async_copies in between => waitcnt 0
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 0 : i32, may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 0 : i32, may_complete_global_writes = false
    %w2 = amdg.async_tdm_wait %2 {num = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: contiguity_hint_waitcnt
  // STAGED-LABEL: contiguity_hint_waitcnt
  tt.func public @contiguity_hint_waitcnt(%arg1: !ttg.memdesc<64x32xf16, #shared, #smem, mutable>, %arg2: tensor<64x32x!tt.ptr<f16>, #blocked>) {
    // Dummy commit group to wait on both loads
    %0 = ttg.async_commit_group

    // 16 loads since vec=1 and no hints
    %1 = ttg.async_copy_global_to_local %arg2, %arg1 : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared, #smem, mutable>
    %2 = ttg.async_commit_group tokens %1

    // Contig hint bumps contig to 8 -> 2 loads
    %3 = ttg.async_copy_global_to_local %arg2, %arg1 {contiguity = 8 : i32} : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared, #smem, mutable>
    %4 = ttg.async_commit_group tokens %3

    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 2
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %5 = ttg.async_wait %2 {num = 0 : i32}
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 18
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %6 = ttg.async_wait %0 {num = 0 : i32}

    tt.return
  }
}

// -----

// Test async_copy_local_to_global on CDNA5

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: simple_local_to_global_waitcnt
  // STAGED-LABEL: simple_local_to_global_waitcnt
  // SCOPE-LABEL: @simple_local_to_global_waitcnt(
  // STAGED_SCOPE-LABEL: @simple_local_to_global_waitcnt(
  tt.func public @simple_local_to_global_waitcnt(%arg1: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, %arg2: tensor<32x32x!tt.ptr<f32>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) -> tensor<32x32xf32, #blocked> {
    // Emits 2 async store instructions (256 bits per thread, split into 2x128-bit stores)
    %0 = amdg.async_copy_local_to_global %arg1, %arg2 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 async store instructions
    %2 = amdg.async_copy_local_to_global %arg1, %arg2 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %3 = ttg.async_commit_group tokens %2

    // Wait on token %1: 2 store instructions outstanding
    // CHECK: amdg.async_wait {{.*}} {num_inst = 2 : i32
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    %9 = ttg.async_wait %1 {num = 0 : i32}
    // Wait on token %3: 0 outstanding
    // CHECK: amdg.async_wait {{.*}} {num_inst = 0 : i32
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    %10 = ttg.async_wait %3 {num = 0 : i32}
    // SCOPE: amdg.async_wait
    // SCOPE: amdg.async_wait
    // SCOPE-SAME: {num_inst = 0 : i32
    // SCOPE-NEXT: ttg.barrier local
    // SCOPE-NEXT: {{.*}} = tt.load
    // Membar sees the staged wait's global-write scope the same way.
    // STAGED_SCOPE: ttg.async_wait
    // STAGED_SCOPE: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    // STAGED_SCOPE-NEXT: ttg.barrier local
    // STAGED_SCOPE-NEXT: {{.*}} = tt.load
    %observed = tt.load %arg2 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return %observed : tensor<32x32xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: bf16_local_to_global_split_waitcnt
  // STAGED-LABEL: bf16_local_to_global_split_waitcnt
  tt.func public @bf16_local_to_global_split_waitcnt(%arg1: !ttg.memdesc<4x32xbf16, #shared, #smem, mutable>, %arg2: tensor<4x32x!tt.ptr<bf16>, #blocked>) {
    // Emits 2 async store intrinsics (16-bit store split into two 8-bit stores)
    %0 = amdg.async_copy_local_to_global %arg1, %arg2 : !ttg.memdesc<4x32xbf16, #shared, #smem, mutable> -> tensor<4x32x!tt.ptr<bf16>, #blocked>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 async store intrinsics
    %2 = amdg.async_copy_local_to_global %arg1, %arg2 : !ttg.memdesc<4x32xbf16, #shared, #smem, mutable> -> tensor<4x32x!tt.ptr<bf16>, #blocked>
    %3 = ttg.async_commit_group tokens %2

    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 2
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    %9 = ttg.async_wait %1 {num = 0 : i32}
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    %10 = ttg.async_wait %3 {num = 0 : i32}
    tt.return
  }
}

// -----

// Test mixing async_copy_global_to_local and async_copy_local_to_global on CDNA5

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: mix_global_to_local_and_local_to_global
  // STAGED-LABEL: mix_global_to_local_and_local_to_global
  tt.func public @mix_global_to_local_and_local_to_global(%arg1: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, %arg2: tensor<32x32x!tt.ptr<f32>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    // Emits 2 async load instructions
    %0 = ttg.async_copy_global_to_local %arg2, %arg1 : tensor<32x32x!tt.ptr<f32>, #blocked> -> <32x32xf32, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0
    // Emits 2 async store instructions
    %2 = amdg.async_copy_local_to_global %arg1, %arg2 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %3 = ttg.async_commit_group tokens %2

    // Wait on token %1: 2 store instructions outstanding
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 2
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    %9 = ttg.async_wait %1 {num = 0 : i32}
    // Wait on token %3: 0 outstanding
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    %10 = ttg.async_wait %3 {num = 0 : i32}
    tt.return
  }
}

// -----

// Test mixing async_copy and async_tdm_copy

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: mix_async_copy_and_async_tdm_copy
  // STAGED-LABEL: mix_async_copy_and_async_tdm_copy
  tt.func public @mix_async_copy_and_async_tdm_copy(%memDesc: !ttg.memdesc<128x8xf16, #shared, #smem, mutable>, %tensorDesc: !tt.tensordesc<128x8xf16>, %mask: i32, %ptr: tensor<128x8x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}
  ) {
    %c0_i32 = arith.constant 0 : i32

    // Each async_tdm_copy only emits a single instruction (-> counts 1)
    %1 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x8xf16> -> !ttg.memdesc<128x8xf16, #shared, #smem, mutable>

    %2 = ttg.async_copy_global_to_local %ptr, %memDesc : tensor<128x8x!tt.ptr<f16>, #blocked> -> <128x8xf16, #shared, #smem, mutable>
    %21 = ttg.async_commit_group tokens %2

    %3 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x8xf16> -> !ttg.memdesc<128x8xf16, #shared, #smem, mutable>

    %4 = ttg.async_copy_global_to_local %ptr, %memDesc : tensor<128x8x!tt.ptr<f16>, #blocked> -> <128x8xf16, #shared, #smem, mutable>
    %5 = ttg.async_copy_global_to_local %ptr, %memDesc : tensor<128x8x!tt.ptr<f16>, #blocked> -> <128x8xf16, #shared, #smem, mutable>
    %51 = ttg.async_commit_group tokens %4, %5

    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 1 : i32, may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 1 : i32, may_complete_global_writes = false
    %tw1 = amdg.async_tdm_wait %1 {num = 0 : i32}

    // Wait on token %21: 2 async_copy instructions outstanding
    // CHECK: amdg.async_wait {{.*}} {may_complete_global_writes = false, num_inst = 2 : i32
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %cw1 = ttg.async_wait %21 {num = 0 : i32}

    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 0 : i32, may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 0 : i32, may_complete_global_writes = false
    %w2 = amdg.async_tdm_wait %3 {num = 0 : i32}

    // CHECK: amdg.async_wait {{.*}} {may_complete_global_writes = false, num_inst = 0 : i32
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %cw2 = ttg.async_wait %51 {num = 0 : i32}
    tt.return
  }
}

// -----

// Test scf.if without else region in def chain

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 8, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: scf_if_without_else
  // STAGED-LABEL: scf_if_without_else
  tt.func public @scf_if_without_else(%arg1: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %arg3: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}, %cond: i1) {
    // Emits 1 direct to lds instruction
    %0 = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    %1 = ttg.async_commit_group tokens %0

    // For scf.if without else region, the else path contributes 0 instructions;
    // so the minimum across both paths is 0.
    scf.if %cond {
      // Emits 1 direct to lds instruction inside the if
      %inner = ttg.async_copy_global_to_local %arg3, %arg1 : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      %inner_commit = ttg.async_commit_group tokens %inner
    }

    // Wait on token %1: if path contributes 1, else (skip) contributes 0 → min = 0
    // CHECK: amdg.async_wait {{.*}} {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    %10 = ttg.async_wait %1 {num = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#idx_i32_parent = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#idx_i16_parent = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_scatter_multiple_instructions
  // STAGED-LABEL: tdm_gather_scatter_multiple_instructions
  tt.func public @tdm_gather_scatter_multiple_instructions(
    %memDesc: !ttg.memdesc<256x128xf16, #shared, #smem, mutable>,
    %tensorDesc: !tt.tensordesc<64x128xf16>,
    %row_indices_i32: tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_i32_parent}>>,
    %row_indices_i16: tensor<256xi16, #ttg.slice<{dim = 0, parent = #idx_i16_parent}>>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32

    %memDesc_i32 = ttg.memdesc_subslice %memDesc [0, 0] : !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128>

    // Gather with i32 indices: sizePerThread=16, 4 warps, maxPerInstr=8 => 2 instructions
    %token1 = amdg.async_tdm_gather %tensorDesc[%row_indices_i32] to %memDesc_i32 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_i32_parent}>>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128> -> !tt.tensordesc<64x128xf16>
    // Scatter with i32 indices: 2 instructions
    %token2 = amdg.async_tdm_scatter %tensorDesc[%row_indices_i32] from %memDesc_i32 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_i32_parent}>>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128> -> !tt.tensordesc<64x128xf16>
    // Gather with i16 indices: sizePerThread=64, 4 warps, maxPerInstr=16 => 4 instructions
    %token3 = amdg.async_tdm_gather %tensorDesc[%row_indices_i16] to %memDesc : tensor<256xi16, #ttg.slice<{dim = 0, parent = #idx_i16_parent}>>, !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // Scatter with i16 indices: 4 instructions
    %token4 = amdg.async_tdm_scatter %tensorDesc[%row_indices_i16] from %memDesc : tensor<256xi16, #ttg.slice<{dim = 0, parent = #idx_i16_parent}>>, !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>

    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 0 : i32, ttg.num_tdm_ops
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 0 : i32, ttg.num_tdm_ops
    %w1 = amdg.async_tdm_wait %token4 {num = 0 : i32}
    // The full wait above retired all stores, including these older tokens.
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 4 : i32, may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 4 : i32, may_complete_global_writes = false
    %w2 = amdg.async_tdm_wait %token3 {num = 0 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 8 : i32, may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 8 : i32, may_complete_global_writes = false
    %w3 = amdg.async_tdm_wait %token2 {num = 0 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 10 : i32, may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 10 : i32, may_complete_global_writes = false
    %w4 = amdg.async_tdm_wait %token1 {num = 0 : i32}

    tt.return
  }
}

// -----

// A gather/scatter on a row-partitioned layout caps an instruction at one row piece.
#shared_inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#part_rows = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #shared_inner}>
#smem = #ttg.shared_memory
#idx_parent = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_partitioned_instruction_count
  // STAGED-LABEL: tdm_gather_partitioned_instruction_count
  tt.func public @tdm_gather_partitioned_instruction_count(
    %rowsBuf: !ttg.memdesc<32x128xf16, #part_rows, #smem, mutable>,
    %tensorDesc: !tt.tensordesc<32x128xf16>,
    %row_indices: tensor<32xi16, #ttg.slice<{dim = 0, parent = #idx_parent}>>
  ) {
    // 32 i16 indices fit 2 chunks of 16, but a piece holds 32 / 4 = 8 rows => 4 instructions
    %token1 = amdg.async_tdm_gather %tensorDesc[%row_indices] to %rowsBuf : tensor<32xi16, #ttg.slice<{dim = 0, parent = #idx_parent}>>, !ttg.memdesc<32x128xf16, #part_rows, #smem, mutable> -> !tt.tensordesc<32x128xf16>
    %token2 = amdg.async_tdm_scatter %tensorDesc[%row_indices] from %rowsBuf : tensor<32xi16, #ttg.slice<{dim = 0, parent = #idx_parent}>>, !ttg.memdesc<32x128xf16, #part_rows, #smem, mutable> -> !tt.tensordesc<32x128xf16>

    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 0
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 0
    %w1 = amdg.async_tdm_wait %token2 {num = 0 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 4
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 4
    %w2 = amdg.async_tdm_wait %token1 {num = 0 : i32}

    tt.return
  }
}

// -----

// With warp = [[0], [0]] the warp dimension has free variables. The redundant
// thread predicate is warp-uniform and the load has no `other` values, so the
// lowering masks the redundant warps through an out-of-range LDS address. Every
// warp still issues the load, which counts as 1 instruction.

#linear_warp_free = #ttg.linear<{register = [[0]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[0], [0]], block = []}>
#shared_simple = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: warp_free_variable_lds_address_mask
  // STAGED-LABEL: warp_free_variable_lds_address_mask
  tt.func public @warp_free_variable_lds_address_mask(
      %ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32},
      %offsets: tensor<64xi32, #linear_warp_free>,
      %dest: !ttg.memdesc<64xi32, #shared_simple, #smem, mutable>) {
    %0 = amdg.buffer_load_to_local %ptr[%offsets] into %dest : !tt.ptr<i32>[tensor<64xi32, #linear_warp_free>]  -> <64xi32, #shared_simple, #smem, mutable>
    %1 = ttg.async_commit_group

    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 1 : i32}
    %2 = ttg.async_wait {num = 1 : i32}
    tt.return
  }
}

// -----

// With `other` values the lowering branches around the load for the redundant
// warps, which then issue nothing, so only a zero count is safe.

#linear_warp_free = #ttg.linear<{register = [[0]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[0], [0]], block = []}>
#shared_simple = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: warp_free_variable_branch_returns_zero
  // STAGED-LABEL: warp_free_variable_branch_returns_zero
  tt.func public @warp_free_variable_branch_returns_zero(
      %ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32},
      %offsets: tensor<64xi32, #linear_warp_free>,
      %mask: tensor<64xi1, #linear_warp_free>,
      %other: tensor<64xi32, #linear_warp_free>,
      %dest: !ttg.memdesc<64xi32, #shared_simple, #smem, mutable>) {
    %0 = amdg.buffer_load_to_local %ptr[%offsets] mask = %mask other = %other into %dest : !tt.ptr<i32>[tensor<64xi32, #linear_warp_free>] tensor<64xi32, #linear_warp_free> -> <64xi32, #shared_simple, #smem, mutable>
    %1 = ttg.async_commit_group

    // CHECK: amdg.async_wait {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {num = 1 : i32}
    %2 = ttg.async_wait {num = 1 : i32}
    tt.return
  }
}

// -----

// A 128x16 i8 tile over 8 warps leaves warps 4-7 redundant. gfx1250 masks
// global loads into LDS per lane through the LDS address, so all 8 warps issue
// one b128 load per group and waiting for one outstanding group allows 1.

#blocked_redundant_warps = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared_scales = #ttg.padded_shared<[256:+16] {order = [1, 0], shape = [128, 16]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: global_copy_redundant_warps_gfx1250
  // STAGED-LABEL: global_copy_redundant_warps_gfx1250
  tt.func public @global_copy_redundant_warps_gfx1250(
      %ptrs: tensor<128x16x!tt.ptr<i8>, #blocked_redundant_warps> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 16]> : tensor<2xi32>},
      %dest0: !ttg.memdesc<128x16xi8, #shared_scales, #smem, mutable>,
      %dest1: !ttg.memdesc<128x16xi8, #shared_scales, #smem, mutable>) {
    %0 = ttg.async_copy_global_to_local %ptrs, %dest0 : tensor<128x16x!tt.ptr<i8>, #blocked_redundant_warps> -> <128x16xi8, #shared_scales, #smem, mutable>
    %1 = ttg.async_commit_group
    %2 = ttg.async_copy_global_to_local %ptrs, %dest1 : tensor<128x16x!tt.ptr<i8>, #blocked_redundant_warps> -> <128x16xi8, #shared_scales, #smem, mutable>
    %3 = ttg.async_commit_group

    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 1 : i32}
    %4 = ttg.async_wait {num = 1 : i32}
    tt.return
  }
}

// -----

// Test bug fix: register zero bases should not inflate instruction count.

#linear_reg_zero = #ttg.linear<{register = [[0]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[64], [128]], block = []}>
#shared_simple2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: register_zero_bases_not_inflated
  // STAGED-LABEL: register_zero_bases_not_inflated
  tt.func public @register_zero_bases_not_inflated(
      %ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32},
      %offsets: tensor<256xi32, #linear_reg_zero>,
      %dest: !ttg.memdesc<256xi32, #shared_simple2, #smem, mutable>) {
    %0 = amdg.buffer_load_to_local %ptr[%offsets] into %dest : !tt.ptr<i32>[tensor<256xi32, #linear_reg_zero>]  -> <256xi32, #shared_simple2, #smem, mutable>
    %1 = ttg.async_commit_group
    // Register zero bases should not inflate count: 1 instruction
    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 1 : i32}
    %2 = ttg.async_wait {num = 1 : i32}
    tt.return
  }
}

// -----

// Test TDM with partitioned shared encoding where each copy emits multiple instructions

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared_inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 4, partitionDim = 0, partitionLayout = #shared_inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_partitioned_shared_waitcnt
  // STAGED-LABEL: tdm_partitioned_shared_waitcnt
  tt.func public @tdm_partitioned_shared_waitcnt(
    %memDesc: !ttg.memdesc<128x16xf16, #partitioned, #smem, mutable>,
    %tensorDesc: !tt.tensordesc<128x16xf16>,
    %mask: i32
  ) {
    %c0_i32 = arith.constant 0 : i32

    // numLogicalPieces = numPartitions * numGroups = 2 * 4 = 8
    // warpsAlongPartition = gcd(numWarps=4, numLogicalPieces=8) = 4
    // Each async_tdm_copy emits divideCeil(8, 4) = 2 instructions
    %1 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #partitioned, #smem, mutable>
    %2 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #partitioned, #smem, mutable>

    // Skip second copy (2 instructions) => count = 2
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {{.*}}count = 2
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {{.*}}count = 2
    %w1 = amdg.async_tdm_wait %1 {num = 0 : i32}
    // Nothing in between => count = 0
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {{.*}}count = 0
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {{.*}}count = 0
    %w2 = amdg.async_tdm_wait %2 {num = 0 : i32}
    tt.return
  }
}

// -----

#copy = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#idx = #ttg.slice<{dim = 0, parent = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @completion_scope_gather_only(
  // STAGED-LABEL: @completion_scope_gather_only(
  // SCOPE-LABEL: @completion_scope_gather_only(
  // STAGED_SCOPE-LABEL: @completion_scope_gather_only(
  tt.func @completion_scope_gather_only(%mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>, %desc: !tt.tensordesc<64x128xf16>, %indices: tensor<64xi32, #idx>, %ptr: tensor<64x128x!tt.ptr<f16>, #copy>) -> tensor<64x128xf16, #copy> {
    %g = amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // CHECK: amdg.async_tdm_intrinsic_wait
    // STAGED: amdg.async_tdm_intrinsic_wait
    // CHECK-SAME: may_complete_global_writes = false
    // STAGED-SAME: may_complete_global_writes = false
    %w = amdg.async_tdm_wait %g {num = 0 : i32}
    // SCOPE: amdg.async_tdm_intrinsic_wait
    // SCOPE-SAME: may_complete_global_writes = false
    // SCOPE-NEXT: {{.*}} = tt.load
    // STAGED_SCOPE: amdg.async_tdm_intrinsic_wait
    // STAGED_SCOPE-SAME: may_complete_global_writes = false
    // STAGED_SCOPE-NEXT: {{.*}} = tt.load
    %observed = tt.load %ptr : tensor<64x128x!tt.ptr<f16>, #copy>
    tt.return %observed : tensor<64x128xf16, #copy>
  }

  // CHECK-LABEL: @completion_scope_load_loop_store(
  // STAGED-LABEL: @completion_scope_load_loop_store(
  tt.func @completion_scope_load_loop_store(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // Partial waits in a load-only phase do not require global ordering.
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 1 : i32, may_complete_global_writes = false}
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 1 : i32, may_complete_global_writes = false}
    amdg.async_tdm_intrinsic_wait {count = 1 : i32}
    scf.for %i = %c0 to %n step %c1 : i32 {
      amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
      // CHECK: amdg.async_tdm_intrinsic_wait {count = 1 : i32, may_complete_global_writes = false}
      // STAGED: amdg.async_tdm_intrinsic_wait {count = 1 : i32, may_complete_global_writes = false}
      amdg.async_tdm_intrinsic_wait {count = 1 : i32}
    }
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}may_complete_global_writes = false
    amdg.async_tdm_wait {num = 0 : i32}
    amdg.async_tdm_scatter %desc[%indices] from %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // Stores require All scope until a full wait completes them.
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    amdg.async_tdm_wait {num = 0 : i32}
    // The retired store no longer affects scope, even without a new load.
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 1 : i32, may_complete_global_writes = false}
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 1 : i32, may_complete_global_writes = false}
    amdg.async_tdm_intrinsic_wait {count = 1 : i32}
    tt.return
  }

  // CHECK-LABEL: @completion_scope_partial_mixed(
  // STAGED-LABEL: @completion_scope_partial_mixed(
  tt.func @completion_scope_partial_mixed(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>) {
    amdg.async_tdm_scatter %desc[%indices] from %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // A partial wait may leave a store pending, even after later loads.
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 1 : i32}
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 1 : i32}
    amdg.async_tdm_intrinsic_wait {count = 1 : i32}
    %load = amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // Waiting on the load also completes earlier stores in the same queue.
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}} {count = 0 : i32, ttg.num_tdm_ops
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}} {count = 0 : i32, ttg.num_tdm_ops
    amdg.async_tdm_wait %load {num = 0 : i32}
    amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32, may_complete_global_writes = false}
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32, may_complete_global_writes = false}
    amdg.async_tdm_intrinsic_wait {count = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @completion_scope_independent_drains(
  // STAGED-LABEL: @completion_scope_independent_drains(
  tt.func @completion_scope_independent_drains(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>,
      %ptr: tensor<64x128x!tt.ptr<f16>, #copy>) {
    %store = amdg.async_copy_local_to_global %mem, %ptr : !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> tensor<64x128x!tt.ptr<f16>, #copy>
    %storeGroup = ttg.async_commit_group tokens %store
    amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // A TDM wait neither inherits nor clears ordinary pending stores.
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}may_complete_global_writes = false
    amdg.async_tdm_wait {num = 0 : i32}
    // CHECK: amdg.async_wait {{.*}} {num_inst = 0 : i32
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    ttg.async_wait %storeGroup {num = 0 : i32}

    amdg.async_tdm_scatter %desc[%indices] from %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    %copy = ttg.async_copy_global_to_local %ptr, %mem : tensor<64x128x!tt.ptr<f16>, #copy> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable>
    %group = ttg.async_commit_group tokens %copy
    // The same independence holds with the queues reversed, across a barrier,
    // for CHECK: its full hardware wait above drained the ordinary store. A
    // staged ttg.async_wait cannot clear that bit, since it may leave
    // uncommitted copies and unnamed stages outstanding, so STAGED keeps the
    // conservative global-write scope here.
    ttg.barrier local
    // CHECK: amdg.async_wait {{.*}}may_complete_global_writes = false
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    ttg.async_wait %group {num = 0 : i32}
    // Draining ordinary copies must not discard the TDM store.
    amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    amdg.async_tdm_wait {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @completion_scope_branch_join(
  // STAGED-LABEL: @completion_scope_branch_join(
  tt.func @completion_scope_branch_join(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>,
      %cond: i1) {
    scf.if %cond {
      amdg.async_tdm_scatter %desc[%indices] from %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    } else {
      amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    }
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    amdg.async_tdm_wait {num = 0 : i32}
    amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}may_complete_global_writes = false
    amdg.async_tdm_wait {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @completion_scope_for_backedge(
  // STAGED-LABEL: @completion_scope_for_backedge(
  tt.func @completion_scope_for_backedge(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>,
      %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    scf.for %i = %c0 to %n step %c1 : i32 {
      amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
      // The previous iteration's scatter reaches this wait.
      // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
      // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
      amdg.async_tdm_wait {num = 0 : i32}
      amdg.async_tdm_scatter %desc[%indices] from %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    }
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    amdg.async_tdm_wait {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @completion_scope_unsupported_region(
  // STAGED-LABEL: @completion_scope_unsupported_region(
  tt.func @completion_scope_unsupported_region(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>) {
    amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // Warp-specialized regions may run concurrently; retain the fallback.
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4>}
    default {
      // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32}
      // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32}
      amdg.async_tdm_intrinsic_wait {count = 0 : i32}
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32}
      // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32}
      amdg.async_tdm_intrinsic_wait {count = 0 : i32}
      ttg.warp_return
    } : () -> ()
    amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    amdg.async_tdm_wait {num = 0 : i32}
    tt.return
  }
}

// -----

#copy = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#idx = #ttg.slice<{dim = 0, parent = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @completion_scope_callee(
  // STAGED-LABEL: @completion_scope_callee(
  tt.func private @completion_scope_callee(%mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>, %desc: !tt.tensordesc<64x128xf16>, %indices: tensor<64xi32, #idx>, %ptr: tensor<64x128x!tt.ptr<f16>, #copy>) {
    %g = amdg.async_tdm_gather %desc[%indices] to %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // CHECK: amdg.async_tdm_intrinsic_wait
    // STAGED: amdg.async_tdm_intrinsic_wait
    // CHECK-SAME: {count = 0 : i32, ttg.num_tdm_ops
    // STAGED-SAME: {count = 0 : i32, ttg.num_tdm_ops
    %tw = amdg.async_tdm_wait %g {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @completion_scope_caller(
  // STAGED-LABEL: @completion_scope_caller(
  tt.func @completion_scope_caller(%mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>, %desc: !tt.tensordesc<64x128xf16>, %indices: tensor<64xi32, #idx>, %ptr: tensor<64x128x!tt.ptr<f16>, #copy>) {
    tt.call @completion_scope_callee(%mem, %desc, %indices, %ptr) : (!ttg.memdesc<64x128xf16, #shared, #smem, mutable>, !tt.tensordesc<64x128xf16>, tensor<64xi32, #idx>, tensor<64x128x!tt.ptr<f16>, #copy>) -> ()
    %c = ttg.async_copy_global_to_local %ptr, %mem : tensor<64x128x!tt.ptr<f16>, #copy> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable>
    %group = ttg.async_commit_group tokens %c
    // CHECK: amdg.async_wait
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    // CHECK-SAME: {num_inst = 0 : i32
    %cw = ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

// An op with a region that issues no async ops (here tt.map_elementwise) does
// not change the outstanding count: the walk continues past it instead of
// falling back to a conservative count of 0.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_waitcnt_across_region_without_async_ops
  // STAGED-LABEL: tdm_waitcnt_across_region_without_async_ops
  tt.func public @tdm_waitcnt_across_region_without_async_ops(%memDesc: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %tensorDesc: !tt.tensordesc<128x16xf16>, %x: tensor<128xf32, #blocked>) -> tensor<128xf32, #blocked> {
    %1 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %2 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %y = "tt.map_elementwise"(%x) <{pack = 1 : i32}> ({
    ^bb0(%a: f32):
      %sq = arith.mulf %a, %a : f32
      tt.map_elementwise.return %sq : f32
    }) : (tensor<128xf32, #blocked>) -> tensor<128xf32, #blocked>
    // Wait without a token, as Gluon emits it: one TDM op may stay outstanding
    // => waitcnt 1
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 1
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 1
    %w = amdg.async_tdm_wait {num = 1 : i32}
    tt.return %y : tensor<128xf32, #blocked>
  }
}

// -----

// A TDM wait counts only TDM ops, so an async commit group nested in a region
// op the walk does not analyze (here scf.index_switch) does not change the
// outstanding count: the walk continues past it instead of falling back to a
// conservative count of 0.

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_waitcnt_across_region_with_commit_group
  // STAGED-LABEL: tdm_waitcnt_across_region_with_commit_group
  tt.func public @tdm_waitcnt_across_region_with_commit_group(%memDesc: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>, %tensorDesc: !tt.tensordesc<128x16xf16>, %idx: index) {
    %1 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    %2 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #shared, #smem, mutable>
    scf.index_switch %idx
    case 0 {
      %c = ttg.async_commit_group
      scf.yield
    }
    default {
      scf.yield
    }
    // One TDM op may stay outstanding => waitcnt 1
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 1
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 1
    %w = amdg.async_tdm_wait {num = 1 : i32}
    tt.return
  }
}

// -----

// TDM loads into one piece of a partitioned buffer are counted like their lowering: one instruction each (descriptor
// shape and plain layout), not the partitioned destination's distribution.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #shared}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_waitcnt_one_piece_of_partitioned
  // STAGED-LABEL: tdm_waitcnt_one_piece_of_partitioned
  tt.func public @tdm_waitcnt_one_piece_of_partitioned(%desc: !tt.tensordesc<1x64x256xui8, #shared>, %desc2: !tt.tensordesc<2x64x256xui8, #shared>) {
    %lds = ttg.local_alloc : () -> !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable>
    %p0 = ttg.memdesc_subslice %lds[0, 0, 0] : !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    %p1 = ttg.memdesc_subslice %lds[1, 0, 0] : !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    %0 = amdg.async_tdm_copy_global_to_local %desc into %p0 : !tt.tensordesc<1x64x256xui8, #shared> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    %1 = amdg.async_tdm_copy_global_to_local %desc into %p1 : !tt.tensordesc<1x64x256xui8, #shared> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 1
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 1
    %w0 = amdg.async_tdm_wait %0 {num = 0 : i32}

    // A two-row piece of a four-row buffer: still one instruction per load.
    %big = ttg.local_alloc : () -> !ttg.memdesc<4x64x256xi8, #partitioned, #smem, mutable>
    %q0 = ttg.memdesc_subslice %big[0, 0, 0] : !ttg.memdesc<4x64x256xi8, #partitioned, #smem, mutable> -> !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable, 4x64x256>
    %q1 = ttg.memdesc_subslice %big[2, 0, 0] : !ttg.memdesc<4x64x256xi8, #partitioned, #smem, mutable> -> !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable, 4x64x256>
    %2 = amdg.async_tdm_copy_global_to_local %desc2 into %q0 : !tt.tensordesc<2x64x256xui8, #shared> -> !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable, 4x64x256>
    %3 = amdg.async_tdm_copy_global_to_local %desc2 into %q1 : !tt.tensordesc<2x64x256xui8, #shared> -> !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable, 4x64x256>
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 1
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 1
    %w1 = amdg.async_tdm_wait %2 {num = 0 : i32}
    tt.return
  }
}

// -----

// A staged wait can name the tensor stage, or every stage, so its completion
// scope is not limited to ordinary copies. Knob-off waits count only ordinary
// instructions and cannot complete a TDM write at all.
#copy = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#idx = #ttg.slice<{dim = 0, parent = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @completion_scope_staged_tensor_token(
  // STAGED-LABEL: @completion_scope_staged_tensor_token(
  tt.func @completion_scope_staged_tensor_token(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>) {
    %store = amdg.async_tdm_scatter %desc[%indices] from %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    %group = ttg.async_commit_group tokens %store
    // The staged wait names the tensor stage, so it may complete the scatter.
    // CHECK: amdg.async_wait {{.*}}may_complete_global_writes = false
    // STAGED: ttg.async_wait {{.*}} {may_complete_global_writes = true, num = 0 : i32}
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @completion_scope_staged_all_stages(
  // STAGED-LABEL: @completion_scope_staged_all_stages(
  tt.func @completion_scope_staged_all_stages(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>) {
    amdg.async_tdm_scatter %desc[%indices] from %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // Without tokens the staged wait names every stage, tensor included.
    // CHECK: amdg.async_wait {{.*}}may_complete_global_writes = false
    // STAGED: ttg.async_wait {may_complete_global_writes = true, num = 0 : i32}
    ttg.async_wait {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @completion_scope_staged_copy_independent(
  // STAGED-LABEL: @completion_scope_staged_copy_independent(
  tt.func @completion_scope_staged_copy_independent(
      %mem: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
      %desc: !tt.tensordesc<64x128xf16>,
      %indices: tensor<64xi32, #idx>,
      %ptr: tensor<64x128x!tt.ptr<f16>, #copy>) {
    amdg.async_tdm_scatter %desc[%indices] from %mem : tensor<64xi32, #idx>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    %copy = ttg.async_copy_global_to_local %ptr, %mem : tensor<64x128x!tt.ptr<f16>, #copy> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable>
    %group = ttg.async_commit_group tokens %copy
    // A wait provably naming only ordinary load stages does not inherit the
    // pending TDM scatter.
    // CHECK: amdg.async_wait {{.*}}may_complete_global_writes = false
    // STAGED: ttg.async_wait {{.*}} {num = 0 : i32}
    ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// RUN: triton-opt %s -split-input-file -tritonamdgpu-optimize-descriptor-encoding  -tritonamdgpu-schedule-loops="num_stages=2" -tritonamdgpu-pipeline="use_async_copy=1" -canonicalize | FileCheck %s

// Re-run with num_stages=3 to exercise the LDS-prefetch schedule (only enabled
// on the TDM path when numStages >= 3).
// RUN: triton-opt %s -split-input-file -tritonamdgpu-optimize-descriptor-encoding  -tritonamdgpu-schedule-loops="num_stages=3" -tritonamdgpu-pipeline="use_async_copy=1" -canonicalize | FileCheck %s --check-prefix=LDS_PREFETCH

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @matmul_kernel_make_tensor_descriptor(%a_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
    %b_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %c_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
    %M: i32 {tt.divisibility = 16 : i32}, %N: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) {
    %c512_i32 = arith.constant 512 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c1_i32 = arith.constant 1 : i32
    %c31_i32 = arith.constant 31 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<512x64xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %0, %c512_i32 : i32
    %3 = arith.muli %1, %c64_i32 : i32
    %4 = arith.extsi %K : i32 to i64
    %5 = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%4, %c1_i64] : <f16>, <512x32xf16>
    %6 = arith.extsi %N : i32 to i64
    %7 = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%6, %c1_i64] : <f16>, <32x64xf16>
    %8 = tt.make_tensor_descriptor %c_ptr, [%M, %N], [%6, %c1_i64] : <f16>, <512x64xf16>
    %9 = arith.addi %K, %c31_i32 : i32
    %10 = arith.divsi %9, %c32_i32 : i32
    %accumulator:2 = scf.for %accumulator_0 = %c0_i32 to %10 step %c1_i32 iter_args(%arg7 = %c0_i32, %arg8 = %cst) -> (i32, tensor<512x64xf32, #mma>)  : i32 {
      %13 = tt.descriptor_load %5[%2, %arg7] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %14 = tt.descriptor_load %7[%arg7, %3] : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #blocked1>
      %15 = ttg.convert_layout %13 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
      %16 = ttg.convert_layout %14 : tensor<32x64xf16, #blocked1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
      %17 = tt.dot %15, %16, %arg8 : tensor<512x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<512x64xf32, #mma>
      %18 = arith.addi %arg7, %c32_i32 : i32
      scf.yield %18, %17 : i32, tensor<512x64xf32, #mma>
    }
    %11 = arith.truncf %accumulator#1 : tensor<512x64xf32, #mma> to tensor<512x64xf16, #mma>
    %12 = ttg.convert_layout %11 : tensor<512x64xf16, #mma> -> tensor<512x64xf16, #blocked1>
    tt.descriptor_store %8[%2, %3], %12 : !tt.tensordesc<512x64xf16>, tensor<512x64xf16, #blocked1>
    tt.return
  }
}

// Operand A (opIdx=0, order=[1,0]): loadTransposed = (1 != 1) = false → non-transposed
//   padAmount = min(kWidth=8, 128/16) = min(8, 8) = 8
//   innerDimLength = shape[order[0]] = shape[1] = 32 (K dim)
//   → padded_shared<[32:+8]>
//
// Operand B (opIdx=1, order=[1,0]): loadTransposed = (1 != 0) = true → transposed
//   queryLDSTransLoadParams(16) → instBitWidth=128, padAmount = 2*128/16 = 16
//   innerDimLength = shape[order[0]] = shape[1] = 64 (N dim)
//   → padded_shared<[64:+16]>
//
// tt.desciptor_store -> padded_shared<[64:+8]>
// CHECK: #[[$PADDED_A:.*]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [512, 32]}>
// CHECK: #[[$PADDED_B:.*]] = #ttg.padded_shared<[128:+16] {order = [1, 0], shape = [32, 64]}>
// CHECK: #[[$PADDED_C:.*]] = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [512, 64]}>
// CHECK-NOT: #ttg.padded_shared

// The loop body and epilogue each emit two adjacent amdg.async_tdm_wait ops
// (one per descriptor_load) which combineRedundantWaitOps folds into a single
// wait taking both tokens; the matched two-operand wait below proves the fold.
// At num_stages=2 the TDM reorder leads the body with both next-tile copies,
// then the single wait, then the ttg.local_loads and the tt.dot.
// CHECK-LABEL: tt.func @matmul_kernel_make_tensor_descriptor
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<512x32xf16, #[[$PADDED_A]]> -> !ttg.memdesc<512x32xf16, #[[$PADDED_A]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<32x64xf16, #[[$PADDED_B]]> -> !ttg.memdesc<32x64xf16, #[[$PADDED_B]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: scf.for
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<512x32xf16, #[[$PADDED_A]]> -> !ttg.memdesc<512x32xf16, #[[$PADDED_A]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<32x64xf16, #[[$PADDED_B]]> -> !ttg.memdesc<32x64xf16, #[[$PADDED_B]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: amdg.async_tdm_wait %{{[^,]+}}, %{{[^,]+}} {num = 0 : i32}
// CHECK-NOT: amdg.async_tdm_wait
// CHECK: tt.dot
// CHECK: }
// CHECK: amdg.async_tdm_wait %{{[^,]+}}, %{{[^,]+}} {num = 0 : i32}
// CHECK-NOT: amdg.async_tdm_wait
// CHECK: tt.descriptor_store {{.*}} : !tt.tensordesc<512x64xf16, #[[$PADDED_C]]>

// With num_stages=3 the TDM path uses the LDS-prefetch schedule: ttg.local_load
// is hoisted one stage ahead of the tt.dot so the dot consumes operands that
// were prefetched into registers the previous iteration. The loop body leads
// with the dot, followed by the next-tile TDM copies, the async_wait, and the
// local_loads that feed the next iteration (carried as iter_args). The copies
// are issued before the wait so they are already in flight across the stall.
// LDS_PREFETCH-LABEL: tt.func @matmul_kernel_make_tensor_descriptor
// Prologue: dot operands for the first iteration are pre-loaded from LDS.
// LDS_PREFETCH: %[[PRO_A:.+]] = ttg.local_load {{.*}} -> tensor<512x32xf16, #ttg.dot_op<{opIdx = 0, parent = {{.*}}, kWidth = 8}>>
// LDS_PREFETCH: %[[PRO_B:.+]] = ttg.local_load {{.*}} -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = {{.*}}, kWidth = 8}>>
// LDS_PREFETCH: scf.for
// LDS_PREFETCH-SAME: %[[OP_A:[^ ]+]] = %[[PRO_A]]
// LDS_PREFETCH-SAME: %[[OP_B:[^ ]+]] = %[[PRO_B]]
// LDS_PREFETCH: tt.dot %[[OP_A]], %[[OP_B]]
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<512x32xf16
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<32x64xf16
// LDS_PREFETCH: amdg.async_tdm_wait {{.*}} {num = 0 : i32}
// LDS_PREFETCH: %[[NXT_A:.+]] = ttg.local_load {{.*}} -> tensor<512x32xf16, #ttg.dot_op<{opIdx = 0, parent = {{.*}}, kWidth = 8}>>
// LDS_PREFETCH: %[[NXT_B:.+]] = ttg.local_load {{.*}} -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = {{.*}}, kWidth = 8}>>
// LDS_PREFETCH: scf.yield {{.*}}, %[[NXT_A]], %[[NXT_B]]

// -----

// Test TDM padding for fp8 (f8E5M2) matmul on CDNA5.
//
// Operand A (opIdx=0, order=[1,0]): loadTransposed = (1 != 1) = false → non-transposed
//   padAmount = 128/8 = 16 (sub-dword: no min with vecWidth, full 4-dword
//   stride separation needed for ds_load_2addr_b64 cross-address conflicts)
//   innerDimLength = shape[1] = 64 (K dim)
//   → padded_shared<[64:+16]>
//
// Operand B (opIdx=1, order=[1,0]): loadTransposed = (1 != 0) = true → transposed
//   queryLDSTransLoadParams(8) → instBitWidth=64, padAmount = 2*64/8 = 16
//   innerDimLength = shape[1] = 64 (N dim)
//   → padded_shared<[64:+16]>
//
// tt.descriptor_store -> padded_shared<[64:+8]>
// CHECK: #[[$PADDED_A:.*]] = #ttg.padded_shared<[256:+16] {order = [1, 0], shape = [256, 64]}>
// CHECK: #[[$PADDED_B:.*]] = #ttg.padded_shared<[256:+16] {order = [1, 0], shape = [64, 64]}>
// CHECK: #[[$PADDED_C:.*]] = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [256, 64]}>
// CHECK-NOT: #ttg.padded_shared

#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_padding_fp8(%a_ptr: !tt.ptr<f8E5M2> {tt.divisibility = 16 : i32},
    %b_ptr: !tt.ptr<f8E5M2> {tt.divisibility = 16 : i32}, %c_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
    %M: i32 {tt.divisibility = 16 : i32}, %N: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c1_i32 = arith.constant 1 : i32
    %c63_i32 = arith.constant 63 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<256x64xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %0, %c256_i32 : i32
    %3 = arith.muli %1, %c64_i32 : i32
    %4 = arith.extsi %K : i32 to i64
    %5 = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%4, %c1_i64] : <f8E5M2>, <256x64xf8E5M2>
    %6 = arith.extsi %N : i32 to i64
    %7 = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%6, %c1_i64] : <f8E5M2>, <64x64xf8E5M2>
    %8 = tt.make_tensor_descriptor %c_ptr, [%M, %N], [%6, %c1_i64] : <f16>, <256x64xf16>
    %9 = arith.addi %K, %c63_i32 : i32
    %10 = arith.divsi %9, %c64_i32 : i32
    %accumulator:2 = scf.for %iv = %c0_i32 to %10 step %c1_i32 iter_args(%k_off = %c0_i32, %acc = %cst) -> (i32, tensor<256x64xf32, #mma>)  : i32 {
      %a = tt.descriptor_load %5[%2, %k_off] : !tt.tensordesc<256x64xf8E5M2> -> tensor<256x64xf8E5M2, #blocked>
      %b = tt.descriptor_load %7[%k_off, %3] : !tt.tensordesc<64x64xf8E5M2> -> tensor<64x64xf8E5M2, #blocked1>
      %a_dot = ttg.convert_layout %a : tensor<256x64xf8E5M2, #blocked> -> tensor<256x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
      %b_dot = ttg.convert_layout %b : tensor<64x64xf8E5M2, #blocked1> -> tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
      %d = tt.dot %a_dot, %b_dot, %acc : tensor<256x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<256x64xf32, #mma>
      %next_k = arith.addi %k_off, %c64_i32 : i32
      scf.yield %next_k, %d : i32, tensor<256x64xf32, #mma>
    }
    %out = arith.truncf %accumulator#1 : tensor<256x64xf32, #mma> to tensor<256x64xf16, #mma>
    %out_blocked = ttg.convert_layout %out : tensor<256x64xf16, #mma> -> tensor<256x64xf16, #blocked1>
    tt.descriptor_store %8[%2, %3], %out_blocked : !tt.tensordesc<256x64xf16>, tensor<256x64xf16, #blocked1>
    tt.return
  }
}

// CHECK-LABEL: tt.func @tdm_padding_fp8
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<256x64xf8E5M2, #[[$PADDED_A]]> -> !ttg.memdesc<256x64xf8E5M2, #[[$PADDED_A]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<64x64xf8E5M2, #[[$PADDED_B]]> -> !ttg.memdesc<64x64xf8E5M2, #[[$PADDED_B]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: scf.for
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<256x64xf8E5M2, #[[$PADDED_A]]> -> !ttg.memdesc<256x64xf8E5M2, #[[$PADDED_A]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<64x64xf8E5M2, #[[$PADDED_B]]> -> !ttg.memdesc<64x64xf8E5M2, #[[$PADDED_B]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: }
// CHECK: tt.descriptor_store {{.*}} : !tt.tensordesc<256x64xf16, #[[$PADDED_C]]>

// The LDS-prefetch schedule applies to any non-scaled dot on the TDM path, so
// fp8 operands feeding a plain tt.dot get the prefetch schedule too.
// LDS_PREFETCH-LABEL: tt.func @tdm_padding_fp8
// LDS_PREFETCH: %[[PRO_A:.+]] = ttg.local_load {{.*}} -> tensor<256x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = {{.*}}, kWidth = 8}>>
// LDS_PREFETCH: %[[PRO_B:.+]] = ttg.local_load {{.*}} -> tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = {{.*}}, kWidth = 8}>>
// LDS_PREFETCH: scf.for
// LDS_PREFETCH-SAME: %[[OP_A:[^ ]+]] = %[[PRO_A]]
// LDS_PREFETCH-SAME: %[[OP_B:[^ ]+]] = %[[PRO_B]]
// LDS_PREFETCH: tt.dot %[[OP_A]], %[[OP_B]]
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<256x64xf8E5M2
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<64x64xf8E5M2
// LDS_PREFETCH: amdg.async_tdm_wait {{.*}} {num = 0 : i32}
// LDS_PREFETCH: %[[NXT_A:.+]] = ttg.local_load {{.*}} -> tensor<256x64xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = {{.*}}, kWidth = 8}>>
// LDS_PREFETCH: %[[NXT_B:.+]] = ttg.local_load {{.*}} -> tensor<64x64xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = {{.*}}, kWidth = 8}>>
// LDS_PREFETCH: scf.yield {{.*}}, %[[NXT_A]], %[[NXT_B]]

// -----

// Test TDM padding for f32 matmul on CDNA5.
//
// Operand A (opIdx=0, order=[1,0]): loadTransposed = (1 != 1) = false → non-transposed
//   padAmount = min(kWidth=8, 128/32) = min(8, 4) = 4
//   innerDimLength = shape[1] = 16 (K dim)
//   → padded_shared<[16:+4]>
//
// Operand B (opIdx=1, order=[1,0]): loadTransposed = (1 != 0) = true → transposed
//   queryLDSTransLoadParams(32) → empty, falls back to padAmount = 128/32 = 4
//   innerDimLength = shape[1] = 64 (N dim)
//   → padded_shared<[64:+4]>
//
// tt.desciptor_store -> padded_shared<[64:+4]>
// CHECK: #[[$PADDED_A:.*]] = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [256, 16]}>
// CHECK: #[[$PADDED_B:.*]] = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [16, 64]}>
// CHECK: #[[$PADDED_C:.*]] = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [256, 64]}>
// CHECK-NOT: #ttg.padded_shared

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 4]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_padding_f32(%a_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %b_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %c_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %M: i32 {tt.divisibility = 16 : i32}, %N: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i32 = arith.constant 16 : i32
    %c1_i32 = arith.constant 1 : i32
    %c15_i32 = arith.constant 15 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<256x64xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %0, %c256_i32 : i32
    %3 = arith.muli %1, %c64_i32 : i32
    %4 = arith.extsi %K : i32 to i64
    %5 = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%4, %c1_i64] : <f32>, <256x16xf32>
    %6 = arith.extsi %N : i32 to i64
    %7 = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%6, %c1_i64] : <f32>, <16x64xf32>
    %8 = tt.make_tensor_descriptor %c_ptr, [%M, %N], [%6, %c1_i64] : <f32>, <256x64xf32>
    %9 = arith.addi %K, %c15_i32 : i32
    %10 = arith.divsi %9, %c16_i32 : i32
    %accumulator:2 = scf.for %iv = %c0_i32 to %10 step %c1_i32 iter_args(%k_off = %c0_i32, %acc = %cst) -> (i32, tensor<256x64xf32, #mma>)  : i32 {
      %a = tt.descriptor_load %5[%2, %k_off] : !tt.tensordesc<256x16xf32> -> tensor<256x16xf32, #blocked>
      %b = tt.descriptor_load %7[%k_off, %3] : !tt.tensordesc<16x64xf32> -> tensor<16x64xf32, #blocked1>
      %a_dot = ttg.convert_layout %a : tensor<256x16xf32, #blocked> -> tensor<256x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
      %b_dot = ttg.convert_layout %b : tensor<16x64xf32, #blocked1> -> tensor<16x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
      %d = tt.dot %a_dot, %b_dot, %acc, inputPrecision = tf32 : tensor<256x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<16x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<256x64xf32, #mma>
      %next_k = arith.addi %k_off, %c16_i32 : i32
      scf.yield %next_k, %d : i32, tensor<256x64xf32, #mma>
    }
    %out_blocked = ttg.convert_layout %accumulator#1 : tensor<256x64xf32, #mma> -> tensor<256x64xf32, #blocked1>
    tt.descriptor_store %8[%2, %3], %out_blocked : !tt.tensordesc<256x64xf32>, tensor<256x64xf32, #blocked1>
    tt.return
  }
}

// CHECK-LABEL: tt.func @tdm_padding_f32
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<256x16xf32, #[[$PADDED_A]]> -> !ttg.memdesc<256x16xf32, #[[$PADDED_A]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<16x64xf32, #[[$PADDED_B]]> -> !ttg.memdesc<16x64xf32, #[[$PADDED_B]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: scf.for
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<256x16xf32, #[[$PADDED_A]]> -> !ttg.memdesc<256x16xf32, #[[$PADDED_A]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: async_tdm_copy_global_to_local {{.*}} : !tt.tensordesc<16x64xf32, #[[$PADDED_B]]> -> !ttg.memdesc<16x64xf32, #[[$PADDED_B]], #smem, mutable>
// CHECK-NOT: ttg.async_commit_group
// CHECK: }
// CHECK: tt.descriptor_store {{.*}} : !tt.tensordesc<256x64xf32, #[[$PADDED_C]]>

// -----

// Test TDM pipeline for gather + dot on CDNA5.
// Two gathers (A and B) inside a loop feed into a dot. The pipeline pass
// should convert them to async_tdm_gather ops and software-pipeline the loop.

#blocked_ga = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked_gb = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma_g = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 32]}>
#padded_ga = #ttg.padded_shared<[32:+8] {order = [1, 0], shape = [1, 32]}>
#padded_gb = #ttg.padded_shared<[16:+16] {order = [1, 0], shape = [1, 16]}>
#padded_gc = #ttg.padded_shared<[16:+8] {order = [1, 0], shape = [16, 16]}>
#idx_enc = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 8], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @gather_dot_pipeline(
      %a_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %b_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %c_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %K: i32 {tt.divisibility = 16 : i32}) {
    %c16_i32 = arith.constant 16 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c32_i32 = arith.constant 32 : i32
    %c1_i32 = arith.constant 1 : i32
    %c31_i32 = arith.constant 31 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma_g>
    %4 = arith.extsi %K : i32 to i64
    %a_desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%4, %c1_i64] : <f16>, <1x32xf16, #padded_ga>
    %6 = arith.extsi %N : i32 to i64
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%6, %c1_i64] : <f16>, <1x16xf16, #padded_gb>
    %c_desc = tt.make_tensor_descriptor %c_ptr, [%M, %N], [%6, %c1_i64] : <f16>, <16x16xf16, #padded_gc>
    %a_indices = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #idx_enc}>>
    %b_indices = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #idx_enc}>>
    %9 = arith.addi %K, %c31_i32 : i32
    %10 = arith.divsi %9, %c32_i32 : i32
    %accumulator:2 = scf.for %iv = %c0_i32 to %10 step %c1_i32 iter_args(%k_off = %c0_i32, %acc = %cst) -> (i32, tensor<16x16xf32, #mma_g>)  : i32 {
      %a = tt.descriptor_gather %a_desc[%a_indices, %k_off] : (!tt.tensordesc<1x32xf16, #padded_ga>, tensor<16xi32, #ttg.slice<{dim = 0, parent = #idx_enc}>>, i32) -> tensor<16x32xf16, #blocked_ga>
      %b = tt.descriptor_gather %b_desc[%b_indices, %c0_i32] : (!tt.tensordesc<1x16xf16, #padded_gb>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #idx_enc}>>, i32) -> tensor<32x16xf16, #blocked_gb>
      %a_dot = ttg.convert_layout %a : tensor<16x32xf16, #blocked_ga> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_g, kWidth = 8}>>
      %b_dot = ttg.convert_layout %b : tensor<32x16xf16, #blocked_gb> -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_g, kWidth = 8}>>
      %d = tt.dot %a_dot, %b_dot, %acc : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_g, kWidth = 8}>> * tensor<32x16xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_g, kWidth = 8}>> -> tensor<16x16xf32, #mma_g>
      %next_k = arith.addi %k_off, %c32_i32 : i32
      scf.yield %next_k, %d : i32, tensor<16x16xf32, #mma_g>
    }
    %out = arith.truncf %accumulator#1 : tensor<16x16xf32, #mma_g> to tensor<16x16xf16, #mma_g>
    %out_blocked = ttg.convert_layout %out : tensor<16x16xf16, #mma_g> -> tensor<16x16xf16, #blocked_gb>
    tt.descriptor_store %c_desc[%c0_i32, %c0_i32], %out_blocked : !tt.tensordesc<16x16xf16, #padded_gc>, tensor<16x16xf16, #blocked_gb>
    tt.return
  }
}

// CHECK-LABEL: tt.func @gather_dot_pipeline
// Prologue: two async_tdm_gather ops before the loop
// CHECK: amdg.async_tdm_gather
// CHECK-NOT: ttg.async_commit_group
// CHECK: amdg.async_tdm_gather
// CHECK-NOT: ttg.async_commit_group
// Loop body: two more async_tdm_gather ops (pipelined next iteration)
// CHECK: scf.for
// CHECK: amdg.async_tdm_gather
// CHECK-NOT: ttg.async_commit_group
// CHECK: amdg.async_tdm_gather
// CHECK-NOT: ttg.async_commit_group
// CHECK: }

// -----

// A/B descriptor loads are converted to TDM copies, but a descriptor load used
// as the dot accumulator operand remains a raw tt.descriptor_load. Dynamic loop
// predication must guard that raw load directly.

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 4]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @descriptor_load_accumulator_predicated(
      %a_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %b_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %acc_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %c_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %K: i32 {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c16_i32 = arith.constant 16 : i32
    %c1_i32 = arith.constant 1 : i32
    %c15_i32 = arith.constant 15 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<256x64xf32, #mma>
    %pid_m = tt.get_program_id x : i32
    %pid_n = tt.get_program_id y : i32
    %m = arith.muli %pid_m, %c256_i32 : i32
    %n = arith.muli %pid_n, %c64_i32 : i32
    %k_stride = arith.extsi %K : i32 to i64
    %a_desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%k_stride, %c1_i64] : <f32>, <256x16xf32>
    %n_stride = arith.extsi %N : i32 to i64
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%n_stride, %c1_i64] : <f32>, <16x64xf32>
    %acc_desc = tt.make_tensor_descriptor %acc_ptr, [%M, %N], [%n_stride, %c1_i64] : <f32>, <256x64xf32>
    %c_desc = tt.make_tensor_descriptor %c_ptr, [%M, %N], [%n_stride, %c1_i64] : <f32>, <256x64xf32>
    %k_plus = arith.addi %K, %c15_i32 : i32
    %num_k = arith.divsi %k_plus, %c16_i32 : i32
    %accumulator:2 = scf.for %iv = %c0_i32 to %num_k step %c1_i32 iter_args(%k_off = %c0_i32, %acc = %zero) -> (i32, tensor<256x64xf32, #mma>)  : i32 {
      %a = tt.descriptor_load %a_desc[%m, %k_off] : !tt.tensordesc<256x16xf32> -> tensor<256x16xf32, #blocked>
      %b = tt.descriptor_load %b_desc[%k_off, %n] : !tt.tensordesc<16x64xf32> -> tensor<16x64xf32, #blocked1>
      %acc_load = tt.descriptor_load %acc_desc[%m, %n] : !tt.tensordesc<256x64xf32> -> tensor<256x64xf32, #mma>
      %a_dot = ttg.convert_layout %a : tensor<256x16xf32, #blocked> -> tensor<256x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
      %b_dot = ttg.convert_layout %b : tensor<16x64xf32, #blocked1> -> tensor<16x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
      %d = tt.dot %a_dot, %b_dot, %acc_load, inputPrecision = tf32 : tensor<256x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<16x64xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<256x64xf32, #mma>
      %next_k = arith.addi %k_off, %c16_i32 : i32
      scf.yield %next_k, %d : i32, tensor<256x64xf32, #mma>
    }
    %out = ttg.convert_layout %accumulator#1 : tensor<256x64xf32, #mma> -> tensor<256x64xf32, #blocked1>
    tt.descriptor_store %c_desc[%m, %n], %out : !tt.tensordesc<256x64xf32>, tensor<256x64xf32, #blocked1>
    tt.return
  }
}

// CHECK-LABEL: tt.func @descriptor_load_accumulator_predicated
// CHECK: scf.if {{.*}} -> (tensor<256x64xf32
// CHECK-NEXT: tt.descriptor_load
// CHECK-NEXT: tt.dot
// CHECK-NEXT: scf.yield
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield

// -----

#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 2], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked6 = #ttg.blocked<{sizePerThread = [1, 1, 1, 1], threadsPerWarp = [1, 1, 1, 32], warpsPerCTA = [1, 2, 4, 1], order = [3, 2, 1, 0]}>
#blocked8 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked11 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @descriptor_store_predicate(%arg0: !tt.tensordesc<32x16xbf16>, %arg1: !tt.tensordesc<1x16x4x32xbf16>, %arg2: tensor<16x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked8}>>, %ub: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #blocked8>
    %0 = scf.for %iv = %c0_i32 to %ub step %c32_i32 iter_args(%idx = %c0_i32) -> (i32) : i32 {
      %load = tt.descriptor_load %arg0[%idx, %c0_i32] : !tt.tensordesc<32x16xbf16> -> tensor<32x16xbf16, #blocked3>
      %lhs = ttg.convert_layout %load : tensor<32x16xbf16, #blocked3> -> tensor<32x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked8}>>
      %dot = tt.dot %lhs, %arg2, %cst : tensor<32x16xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked8}>> * tensor<16x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked8}>> -> tensor<32x64xf32, #blocked8>
      %dot_blocked = ttg.convert_layout %dot : tensor<32x64xf32, #blocked8> -> tensor<32x64xf32, #blocked1>
      %trans = tt.trans %dot_blocked {order = array<i32: 1, 0>} : tensor<32x64xf32, #blocked1> -> tensor<64x32xf32, #blocked11>
      %store_layout = ttg.convert_layout %trans : tensor<64x32xf32, #blocked11> -> tensor<64x32xf32, #blocked5>
      %reshaped = tt.reshape %store_layout : tensor<64x32xf32, #blocked5> -> tensor<1x16x4x32xf32, #blocked6>
      %out = arith.truncf %reshaped : tensor<1x16x4x32xf32, #blocked6> to tensor<1x16x4x32xbf16, #blocked6>
      tt.descriptor_store %arg1[%c0_i32, %c0_i32, %c0_i32, %idx], %out : !tt.tensordesc<1x16x4x32xbf16>, tensor<1x16x4x32xbf16, #blocked6>
      %next = arith.addi %idx, %c32_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// CHECK-LABEL: tt.func @descriptor_store_predicate
// CHECK-NOT: ttg.mask
// CHECK: scf.if %{{[0-9]+}} {
// CHECK-NEXT: tt.descriptor_store
// CHECK-NEXT: }

// -----

// Two descriptor stores in the same loop iteration with identical source
// shape/type share a single LDS allocation. The pipeliner must serialize
// them so that the second `local_store` does not overwrite the buffer while
// the first TDM store is still consuming it.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_two_same_shape_stores_share_alloc(
      %x_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %y_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %src: tensor<32x64xf16, #blocked>,
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %ub: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1_i64 = arith.constant 1 : i64
    %n_stride = arith.extsi %N : i32 to i64
    %x_desc = tt.make_tensor_descriptor %x_ptr, [%M, %N], [%n_stride, %c1_i64] : <f16>, <32x64xf16>
    %y_desc = tt.make_tensor_descriptor %y_ptr, [%M, %N], [%n_stride, %c1_i64] : <f16>, <32x64xf16>
    scf.for %iv = %c0_i32 to %ub step %c1_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
      tt.descriptor_store %x_desc[%off, %c0_i32], %src : !tt.tensordesc<32x64xf16>, tensor<32x64xf16, #blocked>
      tt.descriptor_store %y_desc[%off, %c0_i32], %src : !tt.tensordesc<32x64xf16>, tensor<32x64xf16, #blocked>
      %next = arith.addi %off, %c32_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// CHECK-LABEL: tt.func @tdm_two_same_shape_stores_share_alloc
// One shared LDS allocation hoisted out of the loop.
// CHECK: %[[ALLOC:.+]] = ttg.local_alloc :
// CHECK-NOT: ttg.local_alloc
// One seed wait before the loop.
// CHECK: %[[SEED:.+]] = amdg.async_tdm_wait  {num = 0 : i32}
// CHECK-NOT: amdg.async_tdm_wait{{.*}}{num = 0
// Loop carries one async token iter_arg.
// CHECK: scf.for {{.*}} iter_args({{.*}}, %[[ITER_TOK:[^ )]+]] = %[[SEED]])
// CHECK-SAME: -> (i32, !ttg.async.token)
// First store: wait on previous iteration's tail token, then write LDS.
// CHECK: amdg.async_tdm_wait %[[ITER_TOK]] {num = 0 : i32}
// CHECK: ttg.local_store {{.*}}, %[[ALLOC]]
// CHECK: %[[TOK1:.+]] = amdg.async_tdm_copy_local_to_global {{.*}} from %[[ALLOC]]
// Second store: wait on first store's token to prevent overwriting LDS while the first TDM store is still consuming it.
// CHECK: amdg.async_tdm_wait %[[TOK1]] {num = 0 : i32}
// CHECK: ttg.local_store {{.*}}, %[[ALLOC]]
// CHECK: %[[TOK2:.+]] = amdg.async_tdm_copy_local_to_global {{.*}} from %[[ALLOC]]
// Yield the second store's token
// CHECK: scf.yield {{.*}}, %[[TOK2]] : i32, !ttg.async.token
// CHECK: }
// Drain the in-flight TDM store and deallocate the shared buffer
// CHECK: amdg.async_tdm_wait %{{[^,]+}} {num = 0 : i32}
// CHECK: ttg.local_dealloc %[[ALLOC]]
// CHECK-NOT: ttg.local_dealloc

// -----

// Two descriptor stores with different source element types have to use separate allocations.
#blocked_mix = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_two_stores_diff_elem_type(
      %x_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %y_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %src_a: tensor<32x64xf16, #blocked_mix>,
      %src_b: tensor<32x64xbf16, #blocked_mix>,
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %ub: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1_i64 = arith.constant 1 : i64
    %n_stride = arith.extsi %N : i32 to i64
    %x_desc = tt.make_tensor_descriptor %x_ptr, [%M, %N], [%n_stride, %c1_i64] : <f16>, <32x64xf16>
    %y_desc = tt.make_tensor_descriptor %y_ptr, [%M, %N], [%n_stride, %c1_i64] : <bf16>, <32x64xbf16>
    scf.for %iv = %c0_i32 to %ub step %c1_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
      tt.descriptor_store %x_desc[%off, %c0_i32], %src_a : !tt.tensordesc<32x64xf16>, tensor<32x64xf16, #blocked_mix>
      tt.descriptor_store %y_desc[%off, %c0_i32], %src_b : !tt.tensordesc<32x64xbf16>, tensor<32x64xbf16, #blocked_mix>
      %next = arith.addi %off, %c32_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// CHECK-LABEL: tt.func @tdm_two_stores_diff_elem_type
// CHECK-DAG: %[[AF16:.+]] = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, {{.+}}, #smem, mutable>
// CHECK-DAG: %[[ABF16:.+]] = ttg.local_alloc : () -> !ttg.memdesc<32x64xbf16, {{.+}}, #smem, mutable>
// CHECK-NOT: ttg.local_alloc
// CHECK: scf.for
// CHECK-SAME: -> (i32, !ttg.async.token, !ttg.async.token)
// CHECK: ttg.local_store {{.*}}, %[[AF16]]
// CHECK: amdg.async_tdm_copy_local_to_global {{.*}} from %[[AF16]]
// CHECK: ttg.local_store {{.*}}, %[[ABF16]]
// CHECK: amdg.async_tdm_copy_local_to_global {{.*}} from %[[ABF16]]
// CHECK: ttg.local_dealloc %[[AF16]]
// CHECK: ttg.local_dealloc %[[ABF16]]

// -----

// Same element type but different tile size
#blocked_mix2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_two_stores_diff_tensor_shape(
      %x_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %y_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %src_a: tensor<32x64xf16, #blocked_mix2>,
      %src_b: tensor<32x32xf16, #blocked_mix2>,
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %ub: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1_i64 = arith.constant 1 : i64
    %n_stride = arith.extsi %N : i32 to i64
    %x_desc = tt.make_tensor_descriptor %x_ptr, [%M, %N], [%n_stride, %c1_i64] : <f16>, <32x64xf16>
    %y_desc = tt.make_tensor_descriptor %y_ptr, [%M, %c32_i32], [%n_stride, %c1_i64] : <f16>, <32x32xf16>
    scf.for %iv = %c0_i32 to %ub step %c1_i32 iter_args(%off = %c0_i32) -> (i32) : i32 {
      tt.descriptor_store %x_desc[%off, %c0_i32], %src_a : !tt.tensordesc<32x64xf16>, tensor<32x64xf16, #blocked_mix2>
      tt.descriptor_store %y_desc[%off, %c0_i32], %src_b : !tt.tensordesc<32x32xf16>, tensor<32x32xf16, #blocked_mix2>
      %next = arith.addi %off, %c32_i32 : i32
      scf.yield %next : i32
    }
    tt.return
  }
}

// CHECK-LABEL: tt.func @tdm_two_stores_diff_tensor_shape
// CHECK-DAG: %[[A64:.+]] = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, {{.+}}, #smem, mutable>
// CHECK-DAG: %[[A32:.+]] = ttg.local_alloc : () -> !ttg.memdesc<32x32xf16, {{.+}}, #smem, mutable>
// CHECK-NOT: ttg.local_alloc
// CHECK: scf.for
// CHECK-SAME: -> (i32, !ttg.async.token, !ttg.async.token)
// CHECK: ttg.local_store {{.*}}, %[[A64]]
// CHECK: amdg.async_tdm_copy_local_to_global {{.*}} from %[[A64]]
// CHECK: ttg.local_store {{.*}}, %[[A32]]
// CHECK: amdg.async_tdm_copy_local_to_global {{.*}} from %[[A32]]
// CHECK: ttg.local_dealloc %[[A64]]
// CHECK: ttg.local_dealloc %[[A32]]

// -----

// TDM load + tt.dot_scaled (mxfp4 x mxfp4) pipeline on CDNA5.
#blocked_sd   = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked_sd_b = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma_sd = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_scaled_dot_reorder(
      %a_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %b_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %c_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %scale_a: tensor<128x4xi8, #blocked_sd>,
      %scale_b: tensor<128x4xi8, #blocked_sd>,
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %K: i32 {tt.divisibility = 16 : i32}) {
    %c128_i32 = arith.constant 128 : i32
    %c64_i32  = arith.constant 64  : i32
    %c0_i32   = arith.constant 0   : i32
    %c1_i64   = arith.constant 1   : i64
    %c1_i32   = arith.constant 1   : i32
    %c63_i32  = arith.constant 63  : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma_sd>
    %pid_m = tt.get_program_id x : i32
    %pid_n = tt.get_program_id y : i32
    %m = arith.muli %pid_m, %c128_i32 : i32
    %n = arith.muli %pid_n, %c128_i32 : i32
    %k_stride = arith.extsi %K : i32 to i64
    %a_desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%k_stride, %c1_i64] : <i8>, <128x64xi8>
    %n_stride = arith.extsi %N : i32 to i64
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%n_stride, %c1_i64] : <i8>, <64x128xi8>
    %k_ceil = arith.addi %K, %c63_i32 : i32
    %num_k   = arith.divsi %k_ceil, %c64_i32 : i32
    %result:2 = scf.for %iv = %c0_i32 to %num_k step %c1_i32
        iter_args(%k_off = %c0_i32, %acc = %cst) -> (i32, tensor<128x128xf32, #mma_sd>) : i32 {
      %a = tt.descriptor_load %a_desc[%m, %k_off] : !tt.tensordesc<128x64xi8> -> tensor<128x64xi8, #blocked_sd>
      %b = tt.descriptor_load %b_desc[%k_off, %n] : !tt.tensordesc<64x128xi8>  -> tensor<64x128xi8, #blocked_sd_b>
      %a_dot = ttg.convert_layout %a : tensor<128x64xi8, #blocked_sd>   -> tensor<128x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma_sd, kWidth = 16}>>
      %b_dot = ttg.convert_layout %b : tensor<64x128xi8, #blocked_sd_b> -> tensor<64x128xi8, #ttg.dot_op<{opIdx = 1, parent = #mma_sd, kWidth = 16}>>
      %d = tt.dot_scaled %a_dot scale %scale_a, %b_dot scale %scale_b, %acc lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<128x64xi8, #ttg.dot_op<{opIdx = 0, parent = #mma_sd, kWidth = 16}>>, tensor<128x4xi8, #blocked_sd> * tensor<64x128xi8, #ttg.dot_op<{opIdx = 1, parent = #mma_sd, kWidth = 16}>>, tensor<128x4xi8, #blocked_sd> -> tensor<128x128xf32, #mma_sd>
      %next_k = arith.addi %k_off, %c64_i32 : i32
      scf.yield %next_k, %d : i32, tensor<128x128xf32, #mma_sd>
    }
    tt.return
  }
}

// At num_stages=2 there is no room for LDS prefetch, so TDM copy reordering
// applies: all TDM copies precede the single async_tdm_wait, which precedes
// the local_loads and dot_scaled.
// CHECK-LABEL: tt.func @tdm_scaled_dot_reorder
// CHECK: scf.for
// CHECK: async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x64xi8
// CHECK: async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<64x128xi8
// CHECK: amdg.async_tdm_wait %{{[^,]+}}, %{{[^,]+}} {num = 0 : i32}
// CHECK-NOT: async_tdm_copy_global_to_local
// CHECK: ttg.local_load
// CHECK: ttg.local_load
// CHECK: tt.dot_scaled

// At num_stages=3 LDS prefetch takes over from the reorder schedule for
// tt.dot_scaled too: the operand ttg.local_loads are hoisted one stage ahead
// and carried as iter_args, so the body leads with the dot_scaled, then the
// next-tile TDM copies, the async_wait, and the local_loads for the next
// iteration. The scale operands are loop-invariant here and stay put.
// LDS_PREFETCH-LABEL: tt.func @tdm_scaled_dot_reorder
// Prologue: dot operands for the first iteration are pre-loaded from LDS.
// LDS_PREFETCH: %[[PRO_A:.+]] = ttg.local_load {{.*}} -> tensor<128x64xi8, #ttg.dot_op<{opIdx = 0, parent = {{.*}}, kWidth = 16}>>
// LDS_PREFETCH: %[[PRO_B:.+]] = ttg.local_load {{.*}} -> tensor<64x128xi8, #ttg.dot_op<{opIdx = 1, parent = {{.*}}, kWidth = 16}>>
// LDS_PREFETCH: scf.for
// LDS_PREFETCH-SAME: %[[OP_A:[^ ]+]] = %[[PRO_A]]
// LDS_PREFETCH-SAME: %[[OP_B:[^ ]+]] = %[[PRO_B]]
// LDS_PREFETCH: tt.dot_scaled %[[OP_A]] scale %{{[^,]+}}, %[[OP_B]] scale
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x64xi8
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<64x128xi8
// LDS_PREFETCH: amdg.async_tdm_wait %{{[^,]+}}, %{{[^,]+}} {num = 0 : i32}
// LDS_PREFETCH: %[[NXT_A:.+]] = ttg.local_load {{.*}} -> tensor<128x64xi8, #ttg.dot_op<{opIdx = 0, parent = {{.*}}, kWidth = 16}>>
// LDS_PREFETCH: %[[NXT_B:.+]] = ttg.local_load {{.*}} -> tensor<64x128xi8, #ttg.dot_op<{opIdx = 1, parent = {{.*}}, kWidth = 16}>>
// LDS_PREFETCH: scf.yield {{.*}}, %[[NXT_A]], %[[NXT_B]]

// -----

// As above, but the scales are streamed through TDM inside the loop
// rather than passed in loop-invariant, so their ttg.local_loads are
// prefetch candidates too.
#blocked_ps   = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked_ps_b = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma_ps = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 128]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_scaled_dot_prefetch(
      %a_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %b_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %sa_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %sb_ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32},
      %M: i32 {tt.divisibility = 16 : i32},
      %N: i32 {tt.divisibility = 16 : i32},
      %K: i32 {tt.divisibility = 16 : i32}) {
    %c128_i32 = arith.constant 128 : i32
    %c16_i32  = arith.constant 16  : i32
    %c8_i32   = arith.constant 8   : i32
    %c0_i32   = arith.constant 0   : i32
    %c1_i64   = arith.constant 1   : i64
    %c1_i32   = arith.constant 1   : i32
    %c63_i32  = arith.constant 63  : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma_ps>
    %pid_m = tt.get_program_id x : i32
    %pid_n = tt.get_program_id y : i32
    %m = arith.muli %pid_m, %c128_i32 : i32
    %n = arith.muli %pid_n, %c128_i32 : i32
    %k_stride = arith.extsi %K : i32 to i64
    %a_desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%k_stride, %c1_i64] : <i8>, <128x128xi8>
    %n_stride = arith.extsi %N : i32 to i64
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%n_stride, %c1_i64] : <i8>, <128x128xi8>
    %ks = arith.divsi %K, %c16_i32 : i32
    %ks_stride = arith.extsi %ks : i32 to i64
    %sa_desc = tt.make_tensor_descriptor %sa_ptr, [%M, %ks], [%ks_stride, %c1_i64] : <i8>, <128x8xi8>
    %sb_desc = tt.make_tensor_descriptor %sb_ptr, [%N, %ks], [%ks_stride, %c1_i64] : <i8>, <128x8xi8>
    %k_ceil = arith.addi %K, %c63_i32 : i32
    %num_k  = arith.divsi %k_ceil, %c128_i32 : i32
    %result:3 = scf.for %iv = %c0_i32 to %num_k step %c1_i32
        iter_args(%k_off = %c0_i32, %sk_off = %c0_i32, %acc = %cst) -> (i32, i32, tensor<128x128xf32, #mma_ps>) : i32 {
      %a  = tt.descriptor_load %a_desc[%m, %k_off]    : !tt.tensordesc<128x128xi8> -> tensor<128x128xi8, #blocked_ps>
      %b  = tt.descriptor_load %b_desc[%k_off, %n]    : !tt.tensordesc<128x128xi8> -> tensor<128x128xi8, #blocked_ps_b>
      %sa = tt.descriptor_load %sa_desc[%m, %sk_off]  : !tt.tensordesc<128x8xi8>   -> tensor<128x8xi8, #blocked_ps>
      %sb = tt.descriptor_load %sb_desc[%n, %sk_off]  : !tt.tensordesc<128x8xi8>   -> tensor<128x8xi8, #blocked_ps>
      %a_dot = ttg.convert_layout %a : tensor<128x128xi8, #blocked_ps>   -> tensor<128x128xi8, #ttg.dot_op<{opIdx = 0, parent = #mma_ps, kWidth = 16}>>
      %b_dot = ttg.convert_layout %b : tensor<128x128xi8, #blocked_ps_b> -> tensor<128x128xi8, #ttg.dot_op<{opIdx = 1, parent = #mma_ps, kWidth = 16}>>
      %d = tt.dot_scaled %a_dot scale %sa, %b_dot scale %sb, %acc lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<128x128xi8, #ttg.dot_op<{opIdx = 0, parent = #mma_ps, kWidth = 16}>>, tensor<128x8xi8, #blocked_ps> * tensor<128x128xi8, #ttg.dot_op<{opIdx = 1, parent = #mma_ps, kWidth = 16}>>, tensor<128x8xi8, #blocked_ps> -> tensor<128x128xf32, #mma_ps>
      %next_k  = arith.addi %k_off, %c128_i32 : i32
      %next_sk = arith.addi %sk_off, %c8_i32 : i32
      scf.yield %next_k, %next_sk, %d : i32, i32, tensor<128x128xf32, #mma_ps>
    }
    tt.return
  }
}

// num_stages=2: nothing hoisted. Four copies, wait, four local_loads, dot.
// CHECK-LABEL: tt.func @tdm_scaled_dot_prefetch
// CHECK: scf.for
// CHECK: async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x128xi8
// CHECK: async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x128xi8
// CHECK: async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x8xi8
// CHECK: async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x8xi8
// CHECK: amdg.async_tdm_wait {{.*}} {num = 0 : i32}
// CHECK-NOT: async_tdm_copy_global_to_local
// CHECK: ttg.local_load {{.*}} -> tensor<128x128xi8
// CHECK: ttg.local_load {{.*}} -> tensor<128x128xi8
// CHECK: ttg.local_load {{.*}} -> tensor<128x8xi8
// CHECK: ttg.local_load {{.*}} -> tensor<128x8xi8
// CHECK: tt.dot_scaled

// num_stages=3: LDS prefetch hoists all four local_loads.
// LDS_PREFETCH-LABEL: tt.func @tdm_scaled_dot_prefetch
// Prologue: A, B and both scales pre-loaded from LDS.
// LDS_PREFETCH: %[[PRO_A:.+]] = ttg.local_load {{.*}} -> tensor<128x128xi8, #ttg.dot_op<{opIdx = 0, parent = {{.*}}, kWidth = 16}>>
// LDS_PREFETCH: %[[PRO_B:.+]] = ttg.local_load {{.*}} -> tensor<128x128xi8, #ttg.dot_op<{opIdx = 1, parent = {{.*}}, kWidth = 16}>>
// LDS_PREFETCH: %[[PRO_SA:.+]] = ttg.local_load {{.*}} -> tensor<128x8xi8
// LDS_PREFETCH: %[[PRO_SB:.+]] = ttg.local_load {{.*}} -> tensor<128x8xi8
// LDS_PREFETCH-NOT: ttg.local_load
// Carried as iter_args.
// LDS_PREFETCH: scf.for
// LDS_PREFETCH-SAME: %[[OP_A:[^ ]+]] = %[[PRO_A]]
// LDS_PREFETCH-SAME: %[[OP_B:[^ ]+]] = %[[PRO_B]]
// LDS_PREFETCH-SAME: %[[OP_SA:[^ ]+]] = %[[PRO_SA]]
// LDS_PREFETCH-SAME: %[[OP_SB:[^ ]+]] = %[[PRO_SB]]
// dot_scaled consumes the prefetched scales, not fresh local_loads.
// LDS_PREFETCH: tt.dot_scaled %[[OP_A]] scale %[[OP_SA]], %[[OP_B]] scale %[[OP_SB]]
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x128xi8
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x128xi8
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x8xi8
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x8xi8
// LDS_PREFETCH: amdg.async_tdm_wait {{.*}} {num = 0 : i32}
// Next iteration's operands, scales included.
// LDS_PREFETCH: %[[NXT_A:.+]] = ttg.local_load {{.*}} -> tensor<128x128xi8, #ttg.dot_op<{opIdx = 0, parent = {{.*}}, kWidth = 16}>>
// LDS_PREFETCH: %[[NXT_B:.+]] = ttg.local_load {{.*}} -> tensor<128x128xi8, #ttg.dot_op<{opIdx = 1, parent = {{.*}}, kWidth = 16}>>
// LDS_PREFETCH: %[[NXT_SA:.+]] = ttg.local_load {{.*}} -> tensor<128x8xi8
// LDS_PREFETCH: %[[NXT_SB:.+]] = ttg.local_load {{.*}} -> tensor<128x8xi8
// LDS_PREFETCH: scf.yield {{.*}}, %[[NXT_A]], %[[NXT_B]], %[[NXT_SA]], %[[NXT_SB]]

// -----

// A 2x2 M/N-sliced GEMM with the dots in diagonal order: d0 = A0*B0,
// d1 = A1*B1, d2 = A0*B1, d3 = A1*B0. The d0 operands are prefetched in the
// last two groups and A1 is read in group 0, so B1, which d1 consumes, has no
// free group before d1 and shares group 0 with A1: their wait and reads come
// right after d0.
// LDS_PREFETCH-LABEL: tt.func @sliced_diagonal_dots
// LDS_PREFETCH: scf.for
// LDS_PREFETCH: tt.dot
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: %[[WAIT:.+]] = amdg.async_tdm_wait
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: %[[A1:.+]] = ttg.local_load %{{.+}} token %[[WAIT]]
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: %[[B1:.+]] = ttg.local_load %{{.+}} token %[[WAIT]]
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: tt.dot %[[A1]], %[[B1]]

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot_op_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_op_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @sliced_diagonal_dots(%a_desc: !tt.tensordesc<64x64xf16>, %b_desc: !tt.tensordesc<64x64xf16>,
      %m0: i32, %m1: i32, %n0: i32, %n1: i32, %K: i32)
      -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>) {
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %acc:4 = scf.for %k = %c0_i32 to %K step %c64_i32 iter_args(%acc00 = %cst, %acc11 = %cst, %acc01 = %cst, %acc10 = %cst)
        -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>) : i32 {
      %a0 = tt.descriptor_load %a_desc[%m0, %k] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a1 = tt.descriptor_load %a_desc[%m1, %k] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b0 = tt.descriptor_load %b_desc[%k, %n0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b1 = tt.descriptor_load %b_desc[%k, %n1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a0_op = ttg.convert_layout %a0 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %a1_op = ttg.convert_layout %a1 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %b0_op = ttg.convert_layout %b0 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %b1_op = ttg.convert_layout %b1 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %d00 = tt.dot %a0_op, %b0_op, %acc00 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d11 = tt.dot %a1_op, %b1_op, %acc11 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d01 = tt.dot %a0_op, %b1_op, %acc01 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d10 = tt.dot %a1_op, %b0_op, %acc10 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      scf.yield %d00, %d11, %d01, %d10 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>
    }
    tt.return %acc#0, %acc#1, %acc#2, %acc#3 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>
  }
}

// -----

// A 2x2 M/N-sliced GEMM whose K offset is carried across iterations, as in
// `offs_k += BK`: d0 = A0*B0, d1 = A0*B1, d2 = A1*B0, d3 = A1*B1. The reads of
// A0, A1, B0 and B1 land in groups 3, 1, 2 and 0, and each copy goes half the
// groups after the read that frees its slot: groups 1, 3, 0 and 2. Every copy
// reads the offset, so its update has to run before the earliest copy, B0's
// right after d0, not before the A0 copy that comes first in program order;
// otherwise the loop cannot be pipelined.
// LDS_PREFETCH-LABEL: tt.func @sliced_carried_k_offset
// LDS_PREFETCH-COUNT-8: amdg.async_tdm_copy_global_to_local
// LDS_PREFETCH: scf.for
// LDS_PREFETCH: tt.dot
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: arith.addi %{{.+}}, %c64_i32
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: amdg.update_tensor_descriptor %arg1 add_offsets = [%{{.+}}, %arg4]
// LDS_PREFETCH: tt.dot
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: amdg.update_tensor_descriptor %arg0 add_offsets = [%arg2,
// LDS_PREFETCH: tt.dot
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: amdg.update_tensor_descriptor %arg1 add_offsets = [%{{.+}}, %arg5]
// LDS_PREFETCH: tt.dot
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: amdg.update_tensor_descriptor %arg0 add_offsets = [%arg3,
// LDS_PREFETCH: scf.yield

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot_op_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_op_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @sliced_carried_k_offset(%a_desc: !tt.tensordesc<64x64xf16>, %b_desc: !tt.tensordesc<64x64xf16>,
      %m0: i32, %m1: i32, %n0: i32, %n1: i32, %K: i32)
      -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>) {
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %acc:5 = scf.for %iv = %c0_i32 to %K step %c64_i32 iter_args(%k = %c0_i32, %acc00 = %cst, %acc01 = %cst, %acc10 = %cst, %acc11 = %cst)
        -> (i32, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>) : i32 {
      %a0 = tt.descriptor_load %a_desc[%m0, %k] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a1 = tt.descriptor_load %a_desc[%m1, %k] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b0 = tt.descriptor_load %b_desc[%k, %n0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b1 = tt.descriptor_load %b_desc[%k, %n1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a0_op = ttg.convert_layout %a0 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %a1_op = ttg.convert_layout %a1 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %b0_op = ttg.convert_layout %b0 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %b1_op = ttg.convert_layout %b1 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %d00 = tt.dot %a0_op, %b0_op, %acc00 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d01 = tt.dot %a0_op, %b1_op, %acc01 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d10 = tt.dot %a1_op, %b0_op, %acc10 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d11 = tt.dot %a1_op, %b1_op, %acc11 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %k_next = arith.addi %k, %c64_i32 : i32
      scf.yield %k_next, %d00, %d01, %d10, %d11 : i32, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>
    }
    tt.return %acc#1, %acc#2, %acc#3, %acc#4 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>
  }
}

// -----

// A 2x2 M/N-sliced GEMM with K split in two: four A and four B quarter loads
// feed eight dots, two per output quadrant chained through the accumulator.
// Those chains do not block interleaving, so each quarter is read from LDS
// next to the dot that first uses it. Every dot keeps its program-order place,
// including d3, whose operands were both first read by earlier dots.
// LDS_PREFETCH-LABEL: tt.func @sliced_mn_split_k
// LDS_PREFETCH-COUNT-8: ttg.local_alloc : () -> !ttg.memdesc<2x64x64xf16
// LDS_PREFETCH: scf.for
// LDS_PREFETCH: %[[A10:.+]] = ttg.local_load
// LDS_PREFETCH: tt.dot %[[A10]]
// LDS_PREFETCH: %[[B01:.+]] = ttg.local_load
// LDS_PREFETCH: tt.dot %{{.+}}, %[[B01]]
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: tt.dot %[[A10]], %[[B01]]
// LDS_PREFETCH: scf.yield

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot_op_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_op_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @sliced_mn_split_k(%a_desc: !tt.tensordesc<64x64xf16>, %b_desc: !tt.tensordesc<64x64xf16>,
      %m0: i32, %m1: i32, %n0: i32, %n1: i32, %K: i32)
      -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>) {
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %acc:4 = scf.for %k0 = %c0_i32 to %K step %c128_i32 iter_args(%acc00 = %cst, %acc10 = %cst, %acc01 = %cst, %acc11 = %cst)
        -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>) : i32 {
      %k1 = arith.addi %k0, %c64_i32 : i32
      %a00 = tt.descriptor_load %a_desc[%m0, %k0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a01 = tt.descriptor_load %a_desc[%m0, %k1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a10 = tt.descriptor_load %a_desc[%m1, %k0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a11 = tt.descriptor_load %a_desc[%m1, %k1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b00 = tt.descriptor_load %b_desc[%k0, %n0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b01 = tt.descriptor_load %b_desc[%k0, %n1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b10 = tt.descriptor_load %b_desc[%k1, %n0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b11 = tt.descriptor_load %b_desc[%k1, %n1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a00_op = ttg.convert_layout %a00 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %a01_op = ttg.convert_layout %a01 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %a10_op = ttg.convert_layout %a10 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %a11_op = ttg.convert_layout %a11 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %b00_op = ttg.convert_layout %b00 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %b01_op = ttg.convert_layout %b01 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %b10_op = ttg.convert_layout %b10 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %b11_op = ttg.convert_layout %b11 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %d0 = tt.dot %a00_op, %b00_op, %acc00 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d1 = tt.dot %a10_op, %b00_op, %acc10 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d2 = tt.dot %a00_op, %b01_op, %acc01 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d3 = tt.dot %a10_op, %b01_op, %acc11 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d4 = tt.dot %a01_op, %b10_op, %d0 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d5 = tt.dot %a11_op, %b10_op, %d1 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d6 = tt.dot %a01_op, %b11_op, %d2 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d7 = tt.dot %a11_op, %b11_op, %d3 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      scf.yield %d4, %d5, %d6, %d7 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>
    }
    tt.return %acc#0, %acc#1, %acc#2, %acc#3 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>
  }
}

// -----

// A 2x2 M/N-sliced GEMM with K split in two, as above, but with the
// descriptors built in the kernel and M1 = M0 + 64, N1 = N0 + 64, so the four
// quarter loads of each operand tile one 128x128 tile. They share one
// whole-tile TDM copy per operand, padded once per 128-element row of the whole
// tile, and each quarter is read from a subslice of it. Both copies are issued
// before the one wait for the next K's tiles, so they stay in flight across it.
// LDS_PREFETCH: [[SHARED_A:#[a-z0-9]+]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 128]}>
// LDS_PREFETCH: tt.func @sliced_mn_split_k_fused
// LDS_PREFETCH: ttg.local_alloc : () -> !ttg.memdesc<2x128x128xf16, [[SHARED_A]]
// LDS_PREFETCH: ttg.local_alloc : () -> !ttg.memdesc<2x128x128xf16
// LDS_PREFETCH-NOT: ttg.local_alloc
// LDS_PREFETCH: scf.for
// LDS_PREFETCH: ttg.memdesc_subslice %{{.+}}[64, 0]
// LDS_PREFETCH: %[[A10:.+]] = ttg.local_load
// LDS_PREFETCH: tt.dot %[[A10]]
// LDS_PREFETCH: ttg.memdesc_subslice %{{.+}}[0, 64]
// LDS_PREFETCH: %[[B01:.+]] = ttg.local_load
// LDS_PREFETCH: tt.dot %{{.+}}, %[[B01]]
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: tt.dot %[[A10]], %[[B01]]
// LDS_PREFETCH-NOT: amdg.async_tdm_wait
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x128xf16
// LDS_PREFETCH: amdg.async_tdm_copy_global_to_local {{.*}} -> !ttg.memdesc<128x128xf16
// LDS_PREFETCH: %[[WAIT:.+]] = amdg.async_tdm_wait %{{[^,]+}}, %{{[^,]+}} {num = 0 : i32}
// LDS_PREFETCH: ttg.local_load %{{.+}} token %[[WAIT]]
// LDS_PREFETCH: scf.yield

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot_op_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_op_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @sliced_mn_split_k_fused(%a_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %b_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %m0: i32, %n0: i32, %M: i32 {tt.divisibility = 16 : i32}, %N: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32})
      -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>) {
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %c128_i32 = arith.constant 128 : i32
    %c1_i64 = arith.constant 1 : i64
    %m1 = arith.addi %m0, %c64_i32 : i32
    %n1 = arith.addi %n0, %c64_i32 : i32
    %stride_a = arith.extsi %K : i32 to i64
    %stride_b = arith.extsi %N : i32 to i64
    %a_desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%stride_a, %c1_i64] : <f16>, <64x64xf16>
    %b_desc = tt.make_tensor_descriptor %b_ptr, [%K, %N], [%stride_b, %c1_i64] : <f16>, <64x64xf16>
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %acc:4 = scf.for %k0 = %c0_i32 to %K step %c128_i32 iter_args(%acc00 = %cst, %acc10 = %cst, %acc01 = %cst, %acc11 = %cst)
        -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>) : i32 {
      %k1 = arith.addi %k0, %c64_i32 : i32
      %a00 = tt.descriptor_load %a_desc[%m0, %k0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a01 = tt.descriptor_load %a_desc[%m0, %k1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a10 = tt.descriptor_load %a_desc[%m1, %k0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a11 = tt.descriptor_load %a_desc[%m1, %k1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b00 = tt.descriptor_load %b_desc[%k0, %n0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b01 = tt.descriptor_load %b_desc[%k0, %n1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b10 = tt.descriptor_load %b_desc[%k1, %n0] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %b11 = tt.descriptor_load %b_desc[%k1, %n1] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16, #blocked>
      %a00_op = ttg.convert_layout %a00 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %a01_op = ttg.convert_layout %a01 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %a10_op = ttg.convert_layout %a10 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %a11_op = ttg.convert_layout %a11 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_a>
      %b00_op = ttg.convert_layout %b00 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %b01_op = ttg.convert_layout %b01 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %b10_op = ttg.convert_layout %b10 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %b11_op = ttg.convert_layout %b11 : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #dot_op_b>
      %d0 = tt.dot %a00_op, %b00_op, %acc00 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d1 = tt.dot %a10_op, %b00_op, %acc10 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d2 = tt.dot %a00_op, %b01_op, %acc01 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d3 = tt.dot %a10_op, %b01_op, %acc11 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d4 = tt.dot %a01_op, %b10_op, %d0 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d5 = tt.dot %a11_op, %b10_op, %d1 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d6 = tt.dot %a01_op, %b11_op, %d2 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      %d7 = tt.dot %a11_op, %b11_op, %d3 : tensor<64x64xf16, #dot_op_a> * tensor<64x64xf16, #dot_op_b> -> tensor<64x64xf32, #mma>
      scf.yield %d4, %d5, %d6, %d7 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>
    }
    tt.return %acc#0, %acc#1, %acc#2, %acc#3 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>
  }
}

// -----

// Four dots share a loop-invariant B: d0 = X0*B, d1 = X1*B, d2 = Y0*B and
// d3 = Y1*B, where X0/X1 and Y0/Y1 each tile one fused 1024x32 parent. Y is
// read only at the current K, in the groups before d2 and d3, so its wait
// comes before Y0's read, right after d1.
// LDS_PREFETCH-LABEL: tt.func @sliced_m_two_operands
// LDS_PREFETCH-COUNT-2: ttg.local_alloc : () -> !ttg.memdesc<2x1024x32xf16
// LDS_PREFETCH: scf.for
// LDS_PREFETCH: tt.dot
// LDS_PREFETCH: tt.dot
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: %[[WAIT:.+]] = amdg.async_tdm_wait
// LDS_PREFETCH-NOT: tt.dot
// LDS_PREFETCH: %[[Y0:.+]] = ttg.local_load %{{.+}} token %[[WAIT]]
// LDS_PREFETCH: tt.dot %[[Y0]], %arg2

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 32]}>
#dot_op_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_op_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @sliced_m_two_operands(%x_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %y_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
      %B: tensor<32x64xf16, #dot_op_b>, %m0: i32, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32})
      -> (tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>) {
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c512_i32 = arith.constant 512 : i32
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<512x64xf32, #mma>
    %m1 = arith.addi %m0, %c512_i32 : i32
    %stride = arith.extsi %K : i32 to i64
    %x_desc = tt.make_tensor_descriptor %x_ptr, [%M, %K], [%stride, %c1_i64] : <f16>, <512x32xf16>
    %y_desc = tt.make_tensor_descriptor %y_ptr, [%M, %K], [%stride, %c1_i64] : <f16>, <512x32xf16>
    %acc:4 = scf.for %k = %c0_i32 to %K step %c32_i32 iter_args(%acc0 = %cst, %acc1 = %cst, %acc2 = %cst, %acc3 = %cst)
        -> (tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>) : i32 {
      %x0 = tt.descriptor_load %x_desc[%m0, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %x1 = tt.descriptor_load %x_desc[%m1, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %y0 = tt.descriptor_load %y_desc[%m0, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %y1 = tt.descriptor_load %y_desc[%m1, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %x0_op = ttg.convert_layout %x0 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %x1_op = ttg.convert_layout %x1 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %y0_op = ttg.convert_layout %y0 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %y1_op = ttg.convert_layout %y1 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %d0 = tt.dot %x0_op, %B, %acc0 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      %d1 = tt.dot %x1_op, %B, %acc1 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      %d2 = tt.dot %y0_op, %B, %acc2 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      %d3 = tt.dot %y1_op, %B, %acc3 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      scf.yield %d0, %d1, %d2, %d3 : tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>
    }
    tt.return %acc#0, %acc#1, %acc#2, %acc#3 : tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>
  }
}

// -----

// Three M-slices would tile a 1536-row parent, which is not a power of two, so
// each slice keeps its own TDM copy and buffer.
// CHECK-LABEL: tt.func @sliced_m_three_slices
// CHECK-COUNT-3: ttg.local_alloc : () -> !ttg.memdesc<2x512x32xf16
// CHECK-NOT: ttg.memdesc_subslice
// CHECK: tt.return

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 32]}>
#dot_op_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_op_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @sliced_m_three_slices(%a_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %B: tensor<32x64xf16, #dot_op_b>,
      %m0: i32, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32})
      -> (tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>) {
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c512_i32 = arith.constant 512 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<512x64xf32, #mma>
    %m1 = arith.addi %m0, %c512_i32 : i32
    %m2 = arith.addi %m0, %c1024_i32 : i32
    %stride = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%stride, %c1_i64] : <f16>, <512x32xf16>
    %acc:3 = scf.for %k = %c0_i32 to %K step %c32_i32 iter_args(%acc0 = %cst, %acc1 = %cst, %acc2 = %cst)
        -> (tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>) : i32 {
      %a0 = tt.descriptor_load %desc[%m0, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %a1 = tt.descriptor_load %desc[%m1, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %a2 = tt.descriptor_load %desc[%m2, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %a0_op = ttg.convert_layout %a0 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %a1_op = ttg.convert_layout %a1 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %a2_op = ttg.convert_layout %a2 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %d0 = tt.dot %a0_op, %B, %acc0 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      %d1 = tt.dot %a1_op, %B, %acc1 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      %d2 = tt.dot %a2_op, %B, %acc2 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      scf.yield %d0, %d1, %d2 : tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>
    }
    tt.return %acc#0, %acc#1, %acc#2 : tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>
  }
}

// -----

// Rank-reducing loads drop the unit batch dimension of a 1x512x32 block, but
// their indices still address all three descriptor dimensions. Two loads from
// batches 512 apart must not be taken for adjacent 512-row M-slices.
// CHECK-LABEL: tt.func @rank_reducing_loads_not_fused
// CHECK-COUNT-2: ttg.local_alloc : () -> !ttg.memdesc<2x512x32xf16
// CHECK-NOT: ttg.memdesc_subslice
// CHECK: tt.return

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, instrShape = [16, 16, 32]}>
#dot_op_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_op_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @rank_reducing_loads_not_fused(%a_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %B: tensor<32x64xf16, #dot_op_b>,
      %b0: i32, %m0: i32, %NB: i32 {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32})
      -> (tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>) {
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c512_i32 = arith.constant 512 : i32
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<512x64xf32, #mma>
    %b1 = arith.addi %b0, %c512_i32 : i32
    %stride_m = arith.extsi %K : i32 to i64
    %M_i64 = arith.extsi %M : i32 to i64
    %stride_b = arith.muli %M_i64, %stride_m : i64
    %desc = tt.make_tensor_descriptor %a_ptr, [%NB, %M, %K], [%stride_b, %stride_m, %c1_i64] : <f16>, <1x512x32xf16>
    %acc:2 = scf.for %k = %c0_i32 to %K step %c32_i32 iter_args(%acc0 = %cst, %acc1 = %cst)
        -> (tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>) : i32 {
      %a0 = tt.descriptor_load %desc[%b0, %m0, %k] : !tt.tensordesc<1x512x32xf16> -> tensor<512x32xf16, #blocked>
      %a1 = tt.descriptor_load %desc[%b1, %m0, %k] : !tt.tensordesc<1x512x32xf16> -> tensor<512x32xf16, #blocked>
      %a0_op = ttg.convert_layout %a0 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %a1_op = ttg.convert_layout %a1 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %d0 = tt.dot %a0_op, %B, %acc0 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      %d1 = tt.dot %a1_op, %B, %acc1 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      scf.yield %d0, %d1 : tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>
    }
    tt.return %acc#0, %acc#1 : tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>
  }
}

// -----

// Each 512x32 M-slice is split across two CTAs. A 1024x32 parent with the
// same CGA layout would hold all of A0 in CTA0 and all of A1 in CTA1, so each
// slice keeps its own TDM copy and buffer.
// CHECK-LABEL: tt.func @cta_split_slices_not_fused
// CHECK-COUNT-2: ttg.local_alloc : () -> !ttg.memdesc<2x512x32xf16
// CHECK-NOT: ttg.memdesc_subslice
// CHECK: tt.return

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0], CGALayout = [[1, 0]]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[1, 0], [2, 0], [4, 0]]}, CGALayout = [[1, 0]], instrShape = [16, 16, 32]}>
#dot_op_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_op_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @cta_split_slices_not_fused(%a_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %B: tensor<32x64xf16, #dot_op_b>,
      %m0: i32, %M: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32})
      -> (tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>) {
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c512_i32 = arith.constant 512 : i32
    %c1_i64 = arith.constant 1 : i64
    %cst = arith.constant dense<0.000000e+00> : tensor<512x64xf32, #mma>
    %m1 = arith.addi %m0, %c512_i32 : i32
    %stride = arith.extsi %K : i32 to i64
    %desc = tt.make_tensor_descriptor %a_ptr, [%M, %K], [%stride, %c1_i64] : <f16>, <512x32xf16>
    %acc:2 = scf.for %k = %c0_i32 to %K step %c32_i32 iter_args(%acc0 = %cst, %acc1 = %cst)
        -> (tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>) : i32 {
      %a0 = tt.descriptor_load %desc[%m0, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %a1 = tt.descriptor_load %desc[%m1, %k] : !tt.tensordesc<512x32xf16> -> tensor<512x32xf16, #blocked>
      %a0_op = ttg.convert_layout %a0 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %a1_op = ttg.convert_layout %a1 : tensor<512x32xf16, #blocked> -> tensor<512x32xf16, #dot_op_a>
      %d0 = tt.dot %a0_op, %B, %acc0 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      %d1 = tt.dot %a1_op, %B, %acc1 : tensor<512x32xf16, #dot_op_a> * tensor<32x64xf16, #dot_op_b> -> tensor<512x64xf32, #mma>
      scf.yield %d0, %d1 : tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>
    }
    tt.return %acc#0, %acc#1 : tensor<512x64xf32, #mma>, tensor<512x64xf32, #mma>
  }
}

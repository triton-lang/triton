// RUN: triton-opt %s -tritongpu-assign-latencies -tritongpu-schedule-loops -tritongpu-pipeline -tritongpu-coalesce-async-copy | FileCheck %s

// The SMEM buffer of a load converted to a dot-operand-like linear layout
// keeps the memory order of the load, so that the copy stays coalesced.
// CHECK: #[[$B_SHARED:.+]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [1, 0]}>
// CHECK-LABEL: @register_lhs_memory_order
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<2x64x128xf32, #[[$B_SHARED]], #smem, mutable>
// CHECK: scf.for
// CHECK: ttg.async_copy_global_to_local {{.*}} {contiguity = 4 : i32} : tensor<64x128x!tt.ptr<f32>, #{{.+}}> -> <64x128xf32, #[[$B_SHARED]], #smem, mutable>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 8], [4, 0], [8, 0], [16, 0], [32, 0], [0, 64]], lane = [[1, 0], [2, 0], [0, 1], [0, 2], [0, 4]], warp = [[0, 16], [0, 32]], block = []}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 8]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @register_lhs_memory_order(
      %a_ptrs_init: tensor<128x64x!tt.ptr<f32>, #blocked>,
      %b_ptrs_init: tensor<64x128x!tt.ptr<f32>, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 4]> : tensor<2xi32>},
      %a_inc: tensor<128x64xi32, #blocked>,
      %b_inc: tensor<64x128xi32, #blocked1> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.constancy = dense<[1, 128]> : tensor<2xi32>},
      %n: i32) -> tensor<128x128xf32, #mma> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %res:3 = scf.for %k = %c0_i32 to %n step %c1_i32 iter_args(%acc = %zero, %a_ptrs = %a_ptrs_init, %b_ptrs = %b_ptrs_init) -> (tensor<128x128xf32, #mma>, tensor<128x64x!tt.ptr<f32>, #blocked>, tensor<64x128x!tt.ptr<f32>, #blocked1>) : i32 {
      %a = tt.load %a_ptrs : tensor<128x64x!tt.ptr<f32>, #blocked>
      %b = tt.load %b_ptrs : tensor<64x128x!tt.ptr<f32>, #blocked1>
      %b_cvt = ttg.convert_layout %b : tensor<64x128xf32, #blocked1> -> tensor<64x128xf32, #linear>
      %a_smem = ttg.local_alloc %a : (tensor<128x64xf32, #blocked>) -> !ttg.memdesc<128x64xf32, #shared, #smem>
      %a_trans = ttg.memdesc_trans %a_smem {order = array<i32: 1, 0>} : !ttg.memdesc<128x64xf32, #shared, #smem> -> !ttg.memdesc<64x128xf32, #shared1, #smem>
      %b_trans = tt.trans %b_cvt {order = array<i32: 1, 0>} : tensor<64x128xf32, #linear> -> tensor<128x64xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %dot = ttng.warp_group_dot %b_trans, %a_trans, %acc {inputPrecision = 0 : i32} : tensor<128x64xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * !ttg.memdesc<64x128xf32, #shared1, #smem> -> tensor<128x128xf32, #mma>
      %a_next = tt.addptr %a_ptrs, %a_inc : tensor<128x64x!tt.ptr<f32>, #blocked>, tensor<128x64xi32, #blocked>
      %b_next = tt.addptr %b_ptrs, %b_inc : tensor<64x128x!tt.ptr<f32>, #blocked1>, tensor<64x128xi32, #blocked1>
      scf.yield %dot, %a_next, %b_next : tensor<128x128xf32, #mma>, tensor<128x64x!tt.ptr<f32>, #blocked>, tensor<64x128x!tt.ptr<f32>, #blocked1>
    }
    tt.return %res#0 : tensor<128x128xf32, #mma>
  }
}

// RUN: triton-opt %s -split-input-file -tritonamdgpu-schedule-loops="num_stages=2" -tritonamdgpu-pipeline="use_async_copy=1" -canonicalize | FileCheck %s

#blocked1 = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: #shared = {{.*}}vec = 1, {{.*}} order = [1, 0]
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [16, 16, 4], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: async_copy_shared_vec2_clamp_to_vec1
  tt.func @async_copy_shared_vec2_clamp_to_vec1(%arg0: tensor<16x32x!tt.ptr<f32>, #blocked1> {tt.contiguity = dense<[1, 2]> : tensor<2xi32>, tt.divisibility = dense<16> : tensor<2xi32>},
                %arg1: tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>,
                %lb: i32, %ub: i32, %step: i32) -> tensor<16x32xf32, #mma> {
    // CHECK: ttg.async_copy_global_to_local {{.*}} -> <16x32xf32, #shared, #smem, mutable>
    %cst = arith.constant dense<32> : tensor<16x32xi32, #blocked1>
    %cst_acc = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #mma>
    %result = scf.for %iv = %lb to %ub step %step iter_args(%acc = %cst_acc) -> (tensor<16x32xf32, #mma>) : i32 {
      %a = tt.load %arg0 : tensor<16x32x!tt.ptr<f32>, #blocked1>
      %a_dot = ttg.convert_layout %a : tensor<16x32xf32, #blocked1> -> tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %c = tt.dot %a_dot, %arg1, %acc : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<16x32xf32, #mma>
      scf.yield %c : tensor<16x32xf32, #mma>
    }
    tt.return %result : tensor<16x32xf32, #mma>
  }
}

// -----

// Test with #blocked layout (sizePerThread = [1, 1]) for the 32x32 load
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
// CHECK: #shared = {{.*}} order = [1, 0]
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [16, 16, 4], isTransposed = false}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: async_copy_shared_layout_vec1_order
  tt.func @async_copy_shared_layout_vec1_order(%arg0: tensor<32x32x!tt.ptr<f32>, #blocked> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<16> : tensor<2xi32>},
                %arg1: tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>,
                %lb: i32, %ub: i32, %step: i32) -> tensor<16x32xf32, #mma> {
    // CHECK: ttg.async_copy_global_to_local {{.*}} -> <32x32xf32, #shared, #smem, mutable>
    %cst_acc = arith.constant dense<0.000000e+00> : tensor<16x32xf32, #mma>
    %result = scf.for %iv = %lb to %ub step %step iter_args(%acc = %cst_acc) -> (tensor<16x32xf32, #mma>) : i32 {
      %b = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
      %b_dot = ttg.convert_layout %b : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
      %c = tt.dot %arg1, %b_dot, %acc : tensor<16x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<16x32xf32, #mma>
      scf.yield %c : tensor<16x32xf32, #mma>
    }
    tt.return %result : tensor<16x32xf32, #mma>
  }
}

// -----

// The CTA tile is large enough for one 32-bit write per lane even though the
// initial layout broadcasts lanes along dim0. CoalesceAsyncCopy can rewrite the
// source layout later, so the pipeliner should still select async copy.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 4], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: async_copy_large_cta_tile_with_lane_broadcast
  tt.func @async_copy_large_cta_tile_with_lane_broadcast(
              %arg0: tensor<32x16x!tt.ptr<f32>, #blocked> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<16> : tensor<2xi32>},
              %arg1: tensor<16x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>,
              %lb: i32, %ub: i32, %step: i32) -> tensor<32x16xf32, #mma> {
    // CHECK: ttg.async_copy_global_to_local {{.*}} -> <32x16xf32
    %cst_acc = arith.constant dense<0.000000e+00> : tensor<32x16xf32, #mma>
    %result = scf.for %iv = %lb to %ub step %step iter_args(%acc = %cst_acc) -> (tensor<32x16xf32, #mma>) : i32 {
      %a = tt.load %arg0 : tensor<32x16x!tt.ptr<f32>, #blocked>
      %a_dot = ttg.convert_layout %a : tensor<32x16xf32, #blocked> -> tensor<32x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %c = tt.dot %a_dot, %arg1, %acc : tensor<32x16xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<16x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x16xf32, #mma>
      scf.yield %c : tensor<32x16xf32, #mma>
    }
    tt.return %result : tensor<32x16xf32, #mma>
  }
}

// -----

// For sizePerThrad=[1, 1] threadsPerWarp=[1, 64] order=[1, 0] and dim1=64 the registers will be contigious along dim0 which is the *non* contig dimension.
// Check that we correctly follow the memory order which will be the lane order instead of the register order.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [1, 1], order = [1, 0]}>
// CHECK: #shared = {{.*}} order = [1, 0]
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 4], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: async_copy_lanes_cover_contig_dim
  tt.func @async_copy_lanes_cover_contig_dim(
              %arg0: tensor<16x64x!tt.ptr<f32>, #blocked> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<16> : tensor<2xi32>},
              %arg1: tensor<64x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>,
              %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    // CHECK: ttg.async_copy_global_to_local {{.*}} -> <16x64xf32, #shared, #smem, mutable>
    %cst_acc = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>
    %result = scf.for %iv = %lb to %ub step %step iter_args(%acc = %cst_acc) -> (tensor<16x16xf32, #mma>) : i32 {
      %a = tt.load %arg0 : tensor<16x64x!tt.ptr<f32>, #blocked>
      %a_dot = ttg.convert_layout %a : tensor<16x64xf32, #blocked> -> tensor<16x64xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %c = tt.dot %a_dot, %arg1, %acc : tensor<16x64xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<64x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<16x16xf32, #mma>
      scf.yield %c : tensor<16x16xf32, #mma>
    } {tt.scheduled_max_stage = 1 : i32}
    tt.return %result : tensor<16x16xf32, #mma>
  }
}

// -----

// If sizePerThread is > 1 in the non contig dim we still need to choose the actual memory order.
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [1, 64], warpsPerCTA = [1, 1], order = [1, 0]}>
// CHECK: #shared = {{.*}} order = [1, 0]
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 4], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: async_copy_sizeperthread_in_noncontig_dim_not_vectorized
  tt.func @async_copy_sizeperthread_in_noncontig_dim_not_vectorized(
              %arg0: tensor<16x64x!tt.ptr<f32>, #blocked> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<16> : tensor<2xi32>},
              %arg1: tensor<64x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>,
              %lb: i32, %ub: i32, %step: i32) -> tensor<16x16xf32, #mma> {
    // CHECK: ttg.async_copy_global_to_local {{.*}} -> <16x64xf32, #shared, #smem, mutable>
    %cst_acc = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>
    %result = scf.for %iv = %lb to %ub step %step iter_args(%acc = %cst_acc) -> (tensor<16x16xf32, #mma>) : i32 {
      %a = tt.load %arg0 : tensor<16x64x!tt.ptr<f32>, #blocked>
      %a_dot = ttg.convert_layout %a : tensor<16x64xf32, #blocked> -> tensor<16x64xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %c = tt.dot %a_dot, %arg1, %acc : tensor<16x64xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<64x16xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<16x16xf32, #mma>
      scf.yield %c : tensor<16x16xf32, #mma>
    } {tt.scheduled_max_stage = 1 : i32}
    tt.return %result : tensor<16x16xf32, #mma>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [16, 0], [32, 0], [0, 64]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [8, 0]], warp = [[0, 0], [0, 32]], block = []}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 16], isTransposed = true}>
// CHECK{LITERAL}: #shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: async_copy_shared_encoding_through_trans
  tt.func public @async_copy_shared_encoding_through_trans(
    %A: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
    %B: tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>,
    %C: tensor<128x128x!tt.ptr<f32>, #mma>,
    %M: i32 {tt.divisibility = 16 : i32}
  ) {
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<2x64x128xbf16, #shared, #smem, mutable>
    // CHECK: ttg.async_copy_global_to_local {{.*}} : tensor<64x128x!tt.ptr<bf16>, #blocked> -> <64x128xbf16, #shared, #smem, mutable>
    // CHECK: scf.for
    // CHECK: %[[LL:.+]] = ttg.local_load {{.*}} : !ttg.memdesc<64x128xbf16, #shared, #smem, mutable> -> tensor<64x128xbf16, #linear>
    // CHECK: %[[TRANS:.+]] = tt.trans %[[LL]] {order = array<i32: 1, 0>} : tensor<64x128xbf16, #linear> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
    // CHECK: tt.dot %[[TRANS]]
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst = arith.constant dense<1536> : tensor<64x1xi32, #blocked>
    %acc_init = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %rn = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %rm = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %a_base = tt.splat %A : !tt.ptr<bf16> -> tensor<64x1x!tt.ptr<bf16>, #blocked>
    %rn_2d = tt.expand_dims %rn {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
    %a_cols = tt.broadcast %rn_2d : tensor<1x128xi32, #blocked> -> tensor<64x128xi32, #blocked>
    %acc = scf.for %m0 = %c0_i32 to %M step %c64_i32 iter_args(%acc_arg = %acc_init) -> (tensor<128x128xf32, #mma>) : i32 {
      %rm_off = tt.splat %m0 : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %rm_iter = arith.addi %rm_off, %rm : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %rm_2d = tt.expand_dims %rm_iter {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
      %a_rows = arith.muli %rm_2d, %cst : tensor<64x1xi32, #blocked>
      %a_row_ptrs = tt.addptr %a_base, %a_rows : tensor<64x1x!tt.ptr<bf16>, #blocked>, tensor<64x1xi32, #blocked>
      %a_row_ptrs_bc = tt.broadcast %a_row_ptrs : tensor<64x1x!tt.ptr<bf16>, #blocked> -> tensor<64x128x!tt.ptr<bf16>, #blocked>
      %a_ptrs = tt.addptr %a_row_ptrs_bc, %a_cols : tensor<64x128x!tt.ptr<bf16>, #blocked>, tensor<64x128xi32, #blocked>
      %a = tt.load %a_ptrs : tensor<64x128x!tt.ptr<bf16>, #blocked>
      %a_cvt = ttg.convert_layout %a : tensor<64x128xbf16, #blocked> -> tensor<64x128xbf16, #linear>
      %a_t = tt.trans %a_cvt {order = array<i32: 1, 0>} : tensor<64x128xbf16, #linear> -> tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
      %acc_next = tt.dot %a_t, %B, %acc_arg : tensor<128x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<64x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<128x128xf32, #mma>
      scf.yield %acc_next : tensor<128x128xf32, #mma>
    } {tt.num_stages = 2 : i32}
    tt.store %C, %acc : tensor<128x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}

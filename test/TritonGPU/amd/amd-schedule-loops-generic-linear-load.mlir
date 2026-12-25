// RUN: triton-opt %s -tritonamdgpu-schedule-loops="num_stages=2" | FileCheck %s

// The memory order of a generic linear layout cannot always be queried, even
// when the layout it is converted to looks like a dot operand.

#src = #ttg.generic_linear<{register = [], lane = [[0, 3], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0]], warp = [[16, 0], [32, 0]], block = []}>
#dst = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @generic_linear_load
  // CHECK: scf.for
  // CHECK: tt.load
  // CHECK: ttg.convert_layout
  // CHECK: tt.store
  tt.func public @generic_linear_load(
      %src_ptrs: tensor<64x4x!tt.ptr<f32>, #src>,
      %dst_ptrs: tensor<64x4x!tt.ptr<f32>, #dst>,
      %n: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
      %x = tt.load %src_ptrs : tensor<64x4x!tt.ptr<f32>, #src>
      %y = ttg.convert_layout %x : tensor<64x4xf32, #src> -> tensor<64x4xf32, #dst>
      tt.store %dst_ptrs, %y : tensor<64x4x!tt.ptr<f32>, #dst>
    } {tt.num_stages = 2 : i32}
    tt.return
  }

  // CHECK-LABEL: @load_without_encoding
  // CHECK: scf.for
  // CHECK: tt.load
  // CHECK: ttg.convert_layout
  tt.func public @load_without_encoding(
      %src_ptrs: tensor<64x4x!tt.ptr<f32>>,
      %dst_ptrs: tensor<64x4x!tt.ptr<f32>, #dst>,
      %n: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
      %x = tt.load %src_ptrs : tensor<64x4x!tt.ptr<f32>>
      %y = ttg.convert_layout %x : tensor<64x4xf32> -> tensor<64x4xf32, #dst>
      tt.store %dst_ptrs, %y : tensor<64x4x!tt.ptr<f32>, #dst>
    } {tt.num_stages = 2 : i32}
    tt.return
  }
}

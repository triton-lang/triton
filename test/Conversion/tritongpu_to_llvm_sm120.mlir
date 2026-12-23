// RUN: triton-opt %s -split-input-file --tritongpu-accelerate-matmul --allocate-shared-memory-nv='compute-capability=120' --convert-triton-gpu-to-llvm='compute-capability=120' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_k = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>

module attributes {"ttg.target" = "cuda:120", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: declare {{.*}} @llvm.nvvm.mma.block.scale.{{.*}} #[[$MMA_ATTRS:[0-9]+]]
  // CHECK-LABEL: @sm120_mmav2_dot_scaled
  // CHECK: call { float, float, float, float } @llvm.nvvm.mma.block.scale.m16n8k32.row.col.mxf8f6f4.scale.1x.f32.e5m2.e5m2.f32.ue8m0(
  tt.func public @sm120_mmav2_dot_scaled(
    %a: tensor<128x32xf8E5M2, #blocked_k>,
    %sa: tensor<128x1xi8, #blocked>,
    %b: tensor<32x128xf8E5M2, #blocked>,
    %sb: tensor<128x1xi8, #blocked>,
    %out: !tt.ptr<f32>
  ){
    %c = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %a_d = ttg.convert_layout %a : tensor<128x32xf8E5M2, #blocked_k> -> tensor<128x32xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %b_d = ttg.convert_layout %b : tensor<32x128xf8E5M2, #blocked> -> tensor<32x128xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %d = tt.dot_scaled %a_d scale %sa, %b_d scale %sb, %c lhs = e5m2 rhs = e5m2 {fastMath = false}
      : tensor<128x32xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, tensor<128x1xi8, #blocked>
        * tensor<32x128xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, tensor<128x1xi8, #blocked>
        -> tensor<128x128xf32, #blocked>
    %out_splat = tt.splat %out : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked>
    %out_ptrs = tt.broadcast %out_splat : tensor<128x1x!tt.ptr<f32>, #blocked> -> tensor<128x128x!tt.ptr<f32>, #blocked>
    %zero = arith.constant dense<0> : tensor<128x128xi1, #blocked>
    tt.store %out_ptrs, %d, %zero : tensor<128x128x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // K=64 requires two mixed m16n8k32 instructions for a single output tile.
  // CHECK-LABEL: @sm120_fp8_fp4
  // CHECK: [[BYTES:%.*]] = call i32 @llvm.nvvm.prmt(i32 {{.*}}, i32 0, i32 16704)
  // CHECK-DAG: [[LO:%.*]] = shl i32 [[BYTES]], 2
  // CHECK-DAG: [[HI:%.*]] = shl i32 [[BYTES]], 6
  // CHECK: [[BOTH:%.*]] = or i32 [[LO]], [[HI]]
  // CHECK: and i32 [[BOTH]], 1010580540
  // CHECK-COUNT-2: call {{.*}} @llvm.nvvm.mma.block.scale.m16n8k32.row.col.mxf8f6f4.scale.1x.f32.e4m3.e2m1.f32.ue8m0(
  tt.func private @sm120_fp8_fp4(
    %a: tensor<16x64xf8E4M3FN, #blocked>, %sa: tensor<16x2xf8E8M0FNU, #blocked>,
    %b: tensor<32x8xi8, #blocked_k>, %sb: tensor<8x2xf8E8M0FNU, #blocked>
  ) -> tensor<16x8xf32, #blocked> {
    %c = arith.constant dense<0.0> : tensor<16x8xf32, #blocked>
    %d = tt.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e4m3 rhs = e2m1 {fastMath = false}
      : tensor<16x64xf8E4M3FN, #blocked>, tensor<16x2xf8E8M0FNU, #blocked>
        * tensor<32x8xi8, #blocked_k>, tensor<8x2xf8E8M0FNU, #blocked>
        -> tensor<16x8xf32, #blocked>
    tt.return %d : tensor<16x8xf32, #blocked>
  }

  // CHECK-LABEL: @sm120_fp4_fp8
  // CHECK: call i32 @llvm.nvvm.prmt
  // CHECK-COUNT-2: call {{.*}} @llvm.nvvm.mma.block.scale.m16n8k32.row.col.mxf8f6f4.scale.1x.f32.e2m1.e4m3.f32.ue8m0(
  tt.func private @sm120_fp4_fp8(
    %a: tensor<16x32xi8, #blocked>, %sa: tensor<16x2xi8, #blocked>,
    %b: tensor<64x8xf8E4M3FN, #blocked_k>, %sb: tensor<8x2xi8, #blocked>
  ) -> tensor<16x8xf32, #blocked> {
    %c = arith.constant dense<0.0> : tensor<16x8xf32, #blocked>
    %d = tt.dot_scaled %a scale %sa, %b scale %sb, %c lhs = e2m1 rhs = e4m3 {fastMath = false}
      : tensor<16x32xi8, #blocked>, tensor<16x2xi8, #blocked>
        * tensor<64x8xf8E4M3FN, #blocked_k>, tensor<8x2xi8, #blocked>
        -> tensor<16x8xf32, #blocked>
    tt.return %d : tensor<16x8xf32, #blocked>
  }
}

// CHECK: attributes #[[$MMA_ATTRS]] = { convergent

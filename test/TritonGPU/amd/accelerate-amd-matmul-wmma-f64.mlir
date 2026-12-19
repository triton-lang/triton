// RUN: triton-opt %s -split-input-file --tritonamdgpu-accelerate-matmul="gfx-arch=gfx1251" | FileCheck %s --check-prefixes=GFX1251
// RUN: triton-opt %s -split-input-file --tritonamdgpu-accelerate-matmul="gfx-arch=gfx1250" | FileCheck %s --check-prefixes=NO-F64-WMMA
// RUN: triton-opt %s -split-input-file --tritonamdgpu-accelerate-matmul="gfx-arch=gfx1250-strict" | FileCheck %s --check-prefixes=NO-F64-WMMA

// f64 WMMA (v_wmma_f64_16x16x4_f64) is only available on gfx1251. Other CDNA5
// targets keep f64 dots on the FMA path.

#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0] }>
#op0 = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#op1 = #ttg.dot_op<{opIdx = 1, parent = #blocked}>

// GFX1251: #mma = #ttg.amd_wmma<{version = 3, {{.*}}instrShape = [16, 16, 4]}>
// GFX1251-LABEL: wmma_dot_f64_16x16x4
// GFX1251: tt.dot {{.*}} : tensor<{{.*}}xf64, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<{{.*}}xf64, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<{{.*}}xf64, #mma>
// NO-F64-WMMA-LABEL: wmma_dot_f64_16x16x4
// NO-F64-WMMA-NOT: #mma
// NO-F64-WMMA: tt.dot {{.*}} -> tensor<32x32xf64, #blocked>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1251", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @wmma_dot_f64_16x16x4(
      %arg0: tensor<32x8x!tt.ptr<f64>, #op0>,
      %arg1: tensor<8x32x!tt.ptr<f64>, #op1>,
      %arg2: tensor<32x32x!tt.ptr<f64>, #blocked>
      ) {
    %a = tt.load %arg0 : tensor<32x8x!tt.ptr<f64>, #op0>
    %b = tt.load %arg1 : tensor<8x32x!tt.ptr<f64>, #op1>
    %c = arith.constant dense<0.000000e+00> : tensor<32x32xf64, #blocked>
    %res = tt.dot %a, %b, %c : tensor<32x8xf64, #op0> * tensor<8x32xf64, #op1> -> tensor<32x32xf64, #blocked>
    tt.store %arg2, %res : tensor<32x32x!tt.ptr<f64>, #blocked>
    tt.return
  }
}

// -----

// f32 dots on gfx1251 must keep using the f32 instruction rather than being
// widened to f64.

#blocked = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0] }>
#op0 = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#op1 = #ttg.dot_op<{opIdx = 1, parent = #blocked}>

// GFX1251-LABEL: wmma_dot_f32_stays_f32
// GFX1251-NOT: f64
// GFX1251: tt.dot {{.*}} -> tensor<32x32xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1251", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @wmma_dot_f32_stays_f32(
      %arg0: tensor<32x8x!tt.ptr<f32>, #op0>,
      %arg1: tensor<8x32x!tt.ptr<f32>, #op1>,
      %arg2: tensor<32x32x!tt.ptr<f32>, #blocked>
      ) {
    %a = tt.load %arg0 : tensor<32x8x!tt.ptr<f32>, #op0>
    %b = tt.load %arg1 : tensor<8x32x!tt.ptr<f32>, #op1>
    %c = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %res = tt.dot %a, %b, %c : tensor<32x8xf32, #op0> * tensor<8x32xf32, #op1> -> tensor<32x32xf32, #blocked>
    tt.store %arg2, %res : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

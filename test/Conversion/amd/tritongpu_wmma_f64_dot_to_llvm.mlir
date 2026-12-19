// RUN: triton-opt %s --split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1251 --convert-builtin-func-to-llvm | FileCheck %s
// RUN: triton-opt %s --split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 --convert-builtin-func-to-llvm --verify-diagnostics

// f64 WMMA (v_wmma_f64_16x16x4_f64) lowers to the ModsAll form of the
// intrinsic on gfx1251 and is rejected on gfx1250, which lacks it.

#mma3_f64 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 4]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A and B are passed as <2 x double> (no i32 bitcast), and every modifier
  // and reuse flag is zero, so no operand is negated.
  // CHECK-LABEL: wmma3_dot_f64_k4
  tt.func @wmma3_dot_f64_k4(%arg0: tensor<16x4xf64, #ttg.dot_op<{opIdx = 0, parent = #mma3_f64, kWidth = 2}>>, %arg1: tensor<4x16xf64, #ttg.dot_op<{opIdx = 1, parent = #mma3_f64, kWidth = 2}>>, %arg2: tensor<16x16xf64, #mma3_f64>, %arg3: !tt.ptr<f64>) {
    // CHECK-DAG: %[[C_MOD:.*]] = llvm.mlir.constant(0 : i16) : i16
    // CHECK-DAG: %[[FALSE:.*]] = llvm.mlir.constant(false) : i1
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.wmma.f64.16x16x4.f64"(%[[FALSE]], %{{.*}}, %[[FALSE]], %{{.*}}, %[[C_MOD]], %{{.*}}, %[[FALSE]], %[[FALSE]]) : (i1, vector<2xf64>, i1, vector<2xf64>, i16, vector<8xf64>, i1, i1) -> vector<8xf64>
    // CHECK-NOT: wmma.f64.16x16x4.f64
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f64.16x16x4.f64, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x4xf64, #ttg.dot_op<{opIdx = 0, parent = #mma3_f64, kWidth = 2}>> * tensor<4x16xf64, #ttg.dot_op<{opIdx = 1, parent = #mma3_f64, kWidth = 2}>> -> tensor<16x16xf64, #mma3_f64>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f64> -> tensor<16x16x!tt.ptr<f64>, #mma3_f64>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f64>, #mma3_f64>
    tt.return
  }
}

// -----

#mma3_f64 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 4]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // K = 8 takes two instructions: the first uses elements 0-1 of each lane's
  // operands, the second uses elements 2-3 and accumulates onto the first.
  // CHECK-LABEL: wmma3_dot_f64_k8
  tt.func @wmma3_dot_f64_k8(%arg0: tensor<16x8xf64, #ttg.dot_op<{opIdx = 0, parent = #mma3_f64, kWidth = 2}>>, %arg1: tensor<8x16xf64, #ttg.dot_op<{opIdx = 1, parent = #mma3_f64, kWidth = 2}>>, %arg2: tensor<16x16xf64, #mma3_f64>, %arg3: !tt.ptr<f64>) {
    // CHECK: llvm.extractvalue %arg0[0] :
    // CHECK: llvm.extractvalue %arg0[1] :
    // CHECK: llvm.extractvalue %arg1[0] :
    // CHECK: llvm.extractvalue %arg1[1] :
    // CHECK: %[[ACC:.+]] = llvm.call_intrinsic "llvm.amdgcn.wmma.f64.16x16x4.f64"
    // CHECK: llvm.extractvalue %arg0[2] :
    // CHECK: llvm.extractvalue %arg0[3] :
    // CHECK: llvm.extractvalue %arg1[2] :
    // CHECK: llvm.extractvalue %arg1[3] :
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.wmma.f64.16x16x4.f64"({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[ACC]], {{[^,]+}}, {{[^,]+}})
    // CHECK-NOT: wmma.f64.16x16x4.f64
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f64.16x16x4.f64, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x8xf64, #ttg.dot_op<{opIdx = 0, parent = #mma3_f64, kWidth = 2}>> * tensor<8x16xf64, #ttg.dot_op<{opIdx = 1, parent = #mma3_f64, kWidth = 2}>> -> tensor<16x16xf64, #mma3_f64>
    %ptr0 = tt.splat %arg3 : !tt.ptr<f64> -> tensor<16x16x!tt.ptr<f64>, #mma3_f64>
    tt.store %ptr0, %0 : tensor<16x16x!tt.ptr<f64>, #mma3_f64>
    tt.return
  }
}

// -----

#wmma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 4]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #wmma, kWidth = 2}>
#b = #ttg.dot_op<{opIdx = 1, parent = #wmma, kWidth = 2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Match the transposed WMMA layout selected by tl.dot for f64 on gfx1251.
  // K=16 requires four K=4 steps, each accumulating the previous result.
  // CHECK-LABEL: @wmma3_dot_f64_k16_transposed
  // CHECK: %[[ZERO:.+]] = llvm.mlir.constant(0.000000e+00 : f64)
  // CHECK-COUNT-7: llvm.insertelement %[[ZERO]], {{.*}} : vector<8xf64>
  // CHECK: %[[INIT:.+]] = llvm.insertelement %[[ZERO]], {{.*}} : vector<8xf64>
  // Transposition puts B in the first matrix operand and A in the second.
  // CHECK: %[[A0:.+]] = llvm.extractvalue %arg0[0]
  // CHECK: %[[A1:.+]] = llvm.extractvalue %arg0[1]
  // CHECK: %[[ALO:.+]] = llvm.insertelement %[[A0]], {{.*}} : vector<2xf64>
  // CHECK: %[[AVEC:.+]] = llvm.insertelement %[[A1]], %[[ALO]][{{.*}}] : vector<2xf64>
  // CHECK: %[[B0:.+]] = llvm.extractvalue %arg1[0]
  // CHECK: %[[B1:.+]] = llvm.extractvalue %arg1[1]
  // CHECK: %[[BLO:.+]] = llvm.insertelement %[[B0]], {{.*}} : vector<2xf64>
  // CHECK: %[[BVEC:.+]] = llvm.insertelement %[[B1]], %[[BLO]][{{.*}}] : vector<2xf64>
  // CHECK: %[[ACC0:.+]] = llvm.call_intrinsic "llvm.amdgcn.wmma.f64.16x16x4.f64"({{[^,]+}}, %[[BVEC]], {{[^,]+}}, %[[AVEC]], {{[^,]+}}, %[[INIT]],
  // CHECK-NOT: wmma.f64.16x16x4.f64
  // CHECK: %[[ACC1:.+]] = llvm.call_intrinsic "llvm.amdgcn.wmma.f64.16x16x4.f64"({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[ACC0]],
  // CHECK-NOT: wmma.f64.16x16x4.f64
  // CHECK: %[[ACC2:.+]] = llvm.call_intrinsic "llvm.amdgcn.wmma.f64.16x16x4.f64"({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[ACC1]],
  // CHECK-NOT: wmma.f64.16x16x4.f64
  // CHECK: %[[ACC3:.+]] = llvm.call_intrinsic "llvm.amdgcn.wmma.f64.16x16x4.f64"({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[ACC2]],
  // CHECK-NOT: wmma.f64.16x16x4.f64
  // CHECK-COUNT-8: llvm.extractelement %[[ACC3]][{{.*}}] : vector<8xf64>
  // CHECK-NOT: wmma.f64.16x16x4.f64
  tt.func public @wmma3_dot_f64_k16_transposed(%a: tensor<32x16xf64, #a>, %b: tensor<16x32xf64, #b>, %out: tensor<32x32x!tt.ptr<f64>, #wmma>) {
    %acc = arith.constant dense<0.0> : tensor<32x32xf64, #wmma>
    // expected-error @+2 {{wmma layout chosen invokes intrinsic llvm.amdgcn.wmma.f64.16x16x4.f64, which is not supported on this architecture}}
    // expected-error @+1 {{failed to legalize operation}}
    %dot = tt.dot %a, %b, %acc : tensor<32x16xf64, #a> * tensor<16x32xf64, #b> -> tensor<32x32xf64, #wmma>
    tt.store %out, %dot : tensor<32x32x!tt.ptr<f64>, #wmma>
    tt.return
  }
}

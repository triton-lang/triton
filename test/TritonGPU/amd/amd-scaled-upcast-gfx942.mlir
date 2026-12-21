// RUN: triton-opt %s -split-input-file --allocate-amdgpu-shared-memory --convert-triton-amdgpu-to-llvm="gfx-arch=gfx942" --canonicalize --cse | FileCheck %s

// gfx942 has no scaled upcast instruction, so the fp8 upcast is emulated: the
// E4M3FN NaN (S.1111.111) stays NaN and the bf16 result is rounded to nearest
// even.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @scaled_upcast_e4m3_bf16
  tt.func public @scaled_upcast_e4m3_bf16(%output: tensor<8x8x!tt.ptr<bf16>, #blocked>, %x: tensor<8x8xf8E4M3FN, #blocked>, %scale: tensor<8x8xi8, #blocked>) {
    // CHECK-DAG: %[[BIAS:.+]] = llvm.mlir.constant(32767 : i32) : i32
    // CHECK-DAG: %[[ONE:.+]] = llvm.mlir.constant(1 : i32) : i32
    // CHECK-DAG: %[[C16:.+]] = llvm.mlir.constant(16 : i32) : i32
    // 2143289344 = 0x7FC00000 (f32 NaN), 133169152 = 0x7F << 20 (the NaN code
    // shifted into the f32 exponent and mantissa).
    // CHECK-DAG: %[[NAN:.+]] = llvm.mlir.constant(2143289344 : i32) : i32
    // CHECK-DAG: %[[NAN_CODE:.+]] = llvm.mlir.constant(133169152 : i32) : i32
    // CHECK-DAG: %[[C20:.+]] = llvm.mlir.constant(20 : i32) : i32
    // CHECK: %[[SHIFTED:.+]] = llvm.shl %{{.+}}, %[[C20]] : i32
    // CHECK: %[[IS_NAN:.+]] = llvm.icmp "eq" %[[SHIFTED]], %[[NAN_CODE]] : i32
    // CHECK: %[[VAL:.+]] = llvm.select %[[IS_NAN]], %[[NAN]], %[[SHIFTED]] : i1, i32
    // CHECK: %[[VAL_F32:.+]] = llvm.bitcast %[[VAL]] : i32 to f32
    // CHECK: llvm.fmul %[[VAL_F32]], %{{.+}} : f32
    // CHECK: %[[MUL:.+]] = llvm.fmul %{{.+}}, %{{.+}} : f32
    // CHECK: %[[BITS:.+]] = llvm.bitcast %[[MUL]] : f32 to i32
    // CHECK: %[[HI:.+]] = llvm.lshr %[[BITS]], %[[C16]] : i32
    // CHECK: %[[LSB:.+]] = llvm.and %[[HI]], %[[ONE]] : i32
    // CHECK: %[[BIASED:.+]] = llvm.add %[[BITS]], %[[BIAS]] : i32
    // CHECK: %[[RNE:.+]] = llvm.add %[[BIASED]], %[[LSB]] : i32
    // CHECK: llvm.lshr %[[RNE]], %[[C16]] : i32
    %up = amdg.scaled_upcast_fp8 %x scale %scale : tensor<8x8xf8E4M3FN, #blocked>, tensor<8x8xi8, #blocked> -> tensor<8x8xbf16, #blocked>
    tt.store %output, %up : tensor<8x8x!tt.ptr<bf16>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @scaled_upcast_e5m2_bf16
  tt.func public @scaled_upcast_e5m2_bf16(%output: tensor<8x8x!tt.ptr<bf16>, #blocked>, %x: tensor<8x8xf8E5M2, #blocked>, %scale: tensor<8x8xi8, #blocked>) {
    // E5M2 goes through f16, which already keeps NaN and Inf.
    // CHECK-DAG: %[[BIAS:.+]] = llvm.mlir.constant(32767 : i32) : i32
    // CHECK-NOT: llvm.select
    // CHECK: %[[F32:.+]] = llvm.fpext %{{.+}} : f16 to f32
    // CHECK: %[[MUL:.+]] = llvm.fmul %[[F32]], %{{.+}} : f32
    // CHECK: %[[BITS:.+]] = llvm.bitcast %[[MUL]] : f32 to i32
    // CHECK: %[[BIASED:.+]] = llvm.add %[[BITS]], %[[BIAS]] : i32
    // CHECK: llvm.add %[[BIASED]], %{{.+}} : i32
    %up = amdg.scaled_upcast_fp8 %x scale %scale : tensor<8x8xf8E5M2, #blocked>, tensor<8x8xi8, #blocked> -> tensor<8x8xbf16, #blocked>
    tt.store %output, %up : tensor<8x8x!tt.ptr<bf16>, #blocked>
    tt.return
  }
}

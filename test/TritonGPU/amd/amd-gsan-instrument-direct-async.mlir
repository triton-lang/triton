// RUN: triton-opt %s -split-input-file -tritonamdgpu-gsan-instrument | FileCheck %s

// AMD direct copies retain their async tokens and check only global memory at
// issue time.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "hip:gfx1250"} {
  // CHECK-LABEL: @amd_direct_store
  // CHECK-SAME: %[[DST:[a-zA-Z0-9_]+]]: tensor<64x!tt.ptr<f32>, #blocked>
  // CHECK-SAME: %[[MASK:[a-zA-Z0-9_]+]]: tensor<64xi1, #blocked>
  tt.func @amd_direct_store(%src: !ttg.memdesc<64xf32, #shared, #smem, mutable>, %dst: tensor<64x!tt.ptr<f32>, #blocked>, %mask: tensor<64xi1, #blocked>) {
    // CHECK: tti.experimental_gsan_tensor_access %[[DST]], true, %[[MASK]]
    // CHECK: %[[TOK:[a-zA-Z0-9_]+]] = amdg.async_copy_local_to_global {{.*}}, %[[DST]] mask %[[MASK]]
    %token = amdg.async_copy_local_to_global %src, %dst mask %mask : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> tensor<64x!tt.ptr<f32>, #blocked>
    // CHECK: ttg.async_wait %[[TOK]]
    ttg.async_wait %token {num = 0 : i32}
    tt.return
  }
}

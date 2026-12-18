// RUN: triton-opt %s -split-input-file -tritonamdgpu-gsan-instrument | FileCheck %s

// Positioned and loop-carried AMD descriptors must be checked as the current
// SSA value, preserving their bounds/predicate updates and both directions.
#shared = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: tt.func @instrumented_tdm_updates(
  // CHECK-SAME: [[DESC:%[a-zA-Z0-9_]+]]: !tt.tensordesc
  // CHECK-SAME: [[OFFSET:%[a-zA-Z0-9_]+]]: i32
  // CHECK-SAME: [[BOUND:%[a-zA-Z0-9_]+]]: i32
  // CHECK-SAME: [[PRED:%[a-zA-Z0-9_]+]]: i32
  tt.func @instrumented_tdm_updates(%desc: !tt.tensordesc<64x64xf16, #shared>, %offset: i32, %bound: i32, %pred: i32, %iters: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK: [[POSITIONED:%[a-zA-Z0-9_]+]] = amdg.update_tensor_descriptor [[DESC]] add_offsets = {{\[}}[[OFFSET]], %{{.*}}{{\]}} set_bounds = {{\[}}[[BOUND]], [[BOUND]]{{\]}} pred = [[PRED]]
    %positioned = amdg.update_tensor_descriptor %desc add_offsets=[%offset, %zero] set_bounds=[%bound, %bound] pred=%pred : !tt.tensordesc<64x64xf16, #shared>
    // CHECK: [[ZERO:%[a-zA-Z0-9_]+]] = arith.constant 0 : i32
    // CHECK: tti.experimental_gsan_tensordesc_access [[POSITIONED]]{{\[}}[[ZERO]], [[ZERO]]{{\]}}, false
    // CHECK-NEXT: {{.*}}amdg.async_tdm_copy_global_to_local [[POSITIONED]]
    %token = amdg.async_tdm_copy_global_to_local %positioned into %buf {warp_used_hint = 5 : i32} : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %loaded = amdg.async_tdm_wait %token {num = 0 : i32}
    ttg.barrier local
    // CHECK: scf.for {{.*}}iter_args([[CARRIED:%[a-zA-Z0-9_]+]] = [[POSITIONED]])
    %result = scf.for %i = %zero to %iters step %one iter_args(%carried = %positioned) -> (!tt.tensordesc<64x64xf16, #shared>) : i32 {
      // CHECK: tti.experimental_gsan_tensordesc_access [[CARRIED]]{{\[}}%{{.*}}, %{{.*}}{{\]}}, true
      // CHECK-NEXT: {{.*}}amdg.async_tdm_copy_local_to_global [[CARRIED]]
      %stored = amdg.async_tdm_copy_local_to_global %carried from %buf : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x64xf16, #shared>
      %completed = amdg.async_tdm_wait %stored {num = 0 : i32}
      %next = amdg.update_tensor_descriptor %carried add_offsets=[%one, %zero] {clamp_bounds} : !tt.tensordesc<64x64xf16, #shared>
      scf.yield %next : !tt.tensordesc<64x64xf16, #shared>
    }
    tt.return
  }
}

// -----

// Fused copies check each member descriptor, and gather/scatter copies check
// their indexed footprints.
#shared = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
#index_parent = #ttg.blocked<{sizePerThread = [64, 1], threadsPerWarp = [1, 64], warpsPerCTA = [1, 4], order = [1, 0]}>
#idx = #ttg.slice<{dim = 1, parent = #index_parent}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @tdm_advanced(%desc: !tt.tensordesc<64x64xf16, #shared>, %buf: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %indices: tensor<64xi32, #idx>) {
    // CHECK-LABEL: @tdm_advanced
    // CHECK: tti.experimental_gsan_tensordesc_access %arg0
    // CHECK: tti.experimental_gsan_tensordesc_access %arg0
    // CHECK: amdg.async_tdm_fused
    %fused = amdg.async_tdm_fused_copy_global_to_local %desc, %desc into %buf, %buf {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK: tti.experimental_gsan_indexed_tensordesc_access %arg0[%arg2
    // CHECK: amdg.async_tdm_gather
    %gather = amdg.async_tdm_gather %desc[%indices] to %buf : tensor<64xi32, #idx>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x64xf16, #shared>
    // CHECK: tti.experimental_gsan_indexed_tensordesc_access %arg0[%arg2
    // CHECK: amdg.async_tdm_scatter
    %scatter = amdg.async_tdm_scatter %desc[%indices] from %buf : tensor<64xi32, #idx>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x64xf16, #shared>
    tt.return
  }
}

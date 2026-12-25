// RUN: triton-opt %s -split-input-file --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx942' --convert-triton-amdgpu-to-llvm=gfx-arch=gfx942 --convert-builtin-func-to-llvm | FileCheck %s --enable-var-scope --check-prefixes=CHECK,GFX9,COMMON
// RUN: triton-opt %s -split-input-file --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx950' --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 | FileCheck %s --enable-var-scope --check-prefixes=GFX950,GFX9,COMMON
// RUN: triton-opt %s -split-input-file --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx1250' --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s --enable-var-scope --check-prefixes=GFX1250,COMMON
// RUN: triton-opt %s -split-input-file --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx1251' --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1251 | FileCheck %s --enable-var-scope --check-prefixes=GFX1250,COMMON

// COMMON-DAG: [[$LOCAL_MMRA_TAG:#[A-Za-z0-9_]+]] = #llvm.mmra_tag<"amdgpu-synchronize-as":"local">
// COMMON-DAG: [[$GLOBAL_MMRA_TAG:#[A-Za-z0-9_]+]] = #llvm.mmra_tag<"amdgpu-synchronize-as":"global">

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // COMMON-LABEL: lower_barrier
  tt.func @lower_barrier() {
    // COMMON: llvm.fence syncscope("workgroup") release {llvm.mmra = [[$LOCAL_MMRA_TAG]]}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON-NEXT: llvm.fence syncscope("workgroup") acquire {llvm.mmra = [[$LOCAL_MMRA_TAG]]}
    ttg.barrier local

    // COMMON: llvm.fence syncscope("workgroup") release {llvm.mmra = [[$GLOBAL_MMRA_TAG]]}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON-NEXT: llvm.fence syncscope("workgroup") acquire {llvm.mmra = [[$GLOBAL_MMRA_TAG]]}
    ttg.barrier global_read

    // COMMON: llvm.fence syncscope("workgroup") release {llvm.mmra = [[$GLOBAL_MMRA_TAG]]}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON-NEXT: llvm.fence syncscope("workgroup") acquire {llvm.mmra = [[$GLOBAL_MMRA_TAG]]}
    ttg.barrier global_write

    // COMMON: llvm.fence syncscope("workgroup") release{{$}}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON-NEXT: llvm.fence syncscope("workgroup") acquire{{$}}
    ttg.barrier local|global_read|global_write

    tt.return
  }
}

// -----

#shared = #ttg.amd_rotating_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @amd_pipeline_stage_subslice_index
  // COMMON-DAG: llvm.mlir.constant(256 : i32)
  // CHECK-DAG: llvm.getelementptr {{.*}}[768]
  // GFX950-DAG: llvm.mlir.constant(768 : i32)
  // GFX1250-DAG: llvm.mlir.constant(768 : i32)
  // COMMON: llvm.mul
  // COMMON: llvm.getelementptr
  tt.func @amd_pipeline_stage_subslice_index(%index: i32) {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<7x16x16xf16, #shared, #smem, mutable>
    %stages = ttg.memdesc_subslice %parent [3, 0, 0] : !ttg.memdesc<7x16x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<2x16x16xf16, #shared, #smem, mutable, 7x16x16>
    %view = ttg.memdesc_index %stages[%index] : !ttg.memdesc<2x16x16xf16, #shared, #smem, mutable, 7x16x16> -> !ttg.memdesc<16x16xf16, #shared, #smem, mutable>
    %zero = arith.constant dense<0.0> : tensor<16x16xf16, #blocked>
    ttg.local_store %zero, %view : tensor<16x16xf16, #blocked> -> !ttg.memdesc<16x16xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomic_add_f32_scalar
  // GFX1250-LABEL: atomic_add_f32_scalar
  tt.func @atomic_add_f32_scalar(%arg0 : !tt.ptr<f32>, %arg1 : i1, %arg2 : f32) {
    // CHECK: llvm.cond_br
    // GFX1250: llvm.cond_br
    // CHECK: llvm.atomicrmw
    // CHECK: llvm.store
    // CHECK: llvm.br
    // COMMON: llvm.fence syncscope("workgroup") release {llvm.mmra = [[$LOCAL_MMRA_TAG]]}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON-NEXT: llvm.fence syncscope("workgroup") acquire {llvm.mmra = [[$LOCAL_MMRA_TAG]]}
    // CHECK: llvm.load
    // CHECK: llvm.store
    %0 = tt.atomic_rmw fadd, relaxed, gpu, %arg0, %arg2, %arg1 : (!tt.ptr<f32>, f32, i1) -> f32
    tt.store %arg0, %0 : !tt.ptr<f32>
    tt.return
  }
}

// -----

// COMMON-DAG: [[$REL_LOCAL:#[A-Za-z0-9_]+]] = #llvm.mmra_tag<"amdgpu-synchronize-as":"local">
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @atomic_release_scalar_multi_wave
  tt.func @atomic_release_scalar_multi_wave(%ptr: !tt.ptr<i32>, %val: i32) {
    // GFX9: rocdl.s.waitcnt 3952
    // GFX1250: rocdl.s.wait.storecnt 0
    // COMMON-NEXT: llvm.fence syncscope("workgroup") release {llvm.mmra = [[$REL_LOCAL]]}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON: llvm.atomicrmw add {{.*}} syncscope("agent") release
    %0 = tt.atomic_rmw add, release, gpu, %ptr, %val : (!tt.ptr<i32>, i32) -> i32
    // GFX9: rocdl.s.waitcnt 3952
    // GFX1250: rocdl.s.wait.storecnt 0
    // COMMON-NEXT: llvm.fence syncscope("workgroup") release {llvm.mmra = [[$REL_LOCAL]]}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON: llvm.atomicrmw add {{.*}} syncscope("agent") acq_rel
    %1 = tt.atomic_rmw add, acq_rel, gpu, %ptr, %val : (!tt.ptr<i32>, i32) -> i32
    // GFX9: rocdl.s.waitcnt 3952
    // GFX1250: rocdl.s.wait.storecnt 0
    // COMMON-NEXT: llvm.fence syncscope("workgroup") release {llvm.mmra = [[$REL_LOCAL]]}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON: llvm.atomicrmw add {{.*}} release
    %2 = tt.atomic_rmw add, release, sys, %ptr, %val : (!tt.ptr<i32>, i32) -> i32
    // The CTA barrier already orders writes for a workgroup-scope release.
    // GFX9-NOT: rocdl.s.waitcnt
    // GFX1250-NOT: rocdl.s.wait.storecnt
    // COMMON: llvm.atomicrmw add {{.*}} syncscope("workgroup") release
    %3 = tt.atomic_rmw add, release, cta, %ptr, %val : (!tt.ptr<i32>, i32) -> i32
    // COMMON: llvm.return
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @atomic_release_scalar_single_wave
  tt.func @atomic_release_scalar_single_wave(%ptr: !tt.ptr<i32>, %val: i32) {
    // One wave's writes are covered by the atomic's own release.
    // GFX9-NOT: rocdl.s.waitcnt
    // GFX1250-NOT: rocdl.s.wait.storecnt
    // COMMON: llvm.atomicrmw add {{.*}} syncscope("agent") release
    %0 = tt.atomic_rmw add, release, gpu, %ptr, %val : (!tt.ptr<i32>, i32) -> i32
    // COMMON: llvm.return
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // COMMON-LABEL: atomic_max_f16_fallback
  tt.func @atomic_max_f16_fallback(%ptr : !tt.ptr<f16>, %mask : i1,
                                   %value : f16) {
    // COMMON: llvm.atomicrmw fmax
    %0 = tt.atomic_rmw max, relaxed, gpu, %ptr, %value, %mask : (!tt.ptr<f16>, f16, i1) -> f16
    tt.return
  }

  // COMMON-LABEL: atomic_min_bf16_fallback
  tt.func @atomic_min_bf16_fallback(%ptr : !tt.ptr<bf16>, %mask : i1,
                                    %value : bf16) {
    // COMMON: llvm.atomicrmw fmin
    %0 = tt.atomic_rmw min, relaxed, gpu, %ptr, %value, %mask : (!tt.ptr<bf16>, bf16, i1) -> bf16
    tt.return
  }

  // COMMON-LABEL: atomic_max_f32_fallback
  tt.func @atomic_max_f32_fallback(%ptr : !tt.ptr<f32>, %mask : i1,
                                   %value : f32) {
    // COMMON: llvm.atomicrmw fmax
    %0 = tt.atomic_rmw max, relaxed, gpu, %ptr, %value, %mask : (!tt.ptr<f32>, f32, i1) -> f32
    tt.return
  }

  // COMMON-LABEL: atomic_min_f64_fallback
  tt.func @atomic_min_f64_fallback(%ptr : !tt.ptr<f64>, %mask : i1,
                                   %value : f64) {
    // COMMON: llvm.atomicrmw fmin
    %0 = tt.atomic_rmw min, relaxed, gpu, %ptr, %value, %mask : (!tt.ptr<f64>, f64, i1) -> f64
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // COMMON-LABEL: atomic_rmw_acquire_staged_result
  tt.func @atomic_rmw_acquire_staged_result(%ptr : !tt.ptr<f32>,
                                             %out : !tt.ptr<f32>, %mask : i1,
                                             %val : f32) {
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.atomicrmw fadd {{.*}} acquire
    // COMMON: llvm.store {{.*}} : f32, !llvm.ptr<3>
    // COMMON: rocdl.s.barrier
    // COMMON: llvm.load {{.*}} : !llvm.ptr<3> -> f32
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.store
    // COMMON: llvm.return
    %old = tt.atomic_rmw fadd, acquire, gpu, %ptr, %val, %mask {allocation.offset = 0 : i32} : (!tt.ptr<f32>, f32, i1) -> f32
    tt.store %out, %old : !tt.ptr<f32>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @atomic_rmw_scalar_single_wave
  tt.func private @atomic_rmw_scalar_single_wave(%ptr: !tt.ptr<f32>, %val: f32, %mask: i1) -> f32 {
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.atomicrmw fadd
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: rocdl.ds_bpermute
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.return
    %old = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %val, %mask : (!tt.ptr<f32>, f32, i1) -> f32
    tt.return %old : f32
  }

  // COMMON-LABEL: @atomic_cas_i64_single_wave
  tt.func private @atomic_cas_i64_single_wave(%ptr: !tt.ptr<i64>, %cmp: i64, %val: i64) -> i64 {
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.cmpxchg
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON-COUNT-2: rocdl.ds_bpermute
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.return
    %old = tt.atomic_cas relaxed, gpu, %ptr, %cmp, %val : (!tt.ptr<i64>, i64, i64) -> i64
    tt.return %old : i64
  }

  // COMMON-LABEL: @atomic_acquire_scalar_single_wave
  tt.func private @atomic_acquire_scalar_single_wave(%ptr: !tt.ptr<i32>, %val: i32) -> i32 {
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.atomicrmw add {{.*}} acquire
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: rocdl.ds_bpermute
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON: rocdl.s.barrier
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.return
    %old = tt.atomic_rmw add, acquire, gpu, %ptr, %val : (!tt.ptr<i32>, i32) -> i32
    tt.return %old : i32
  }
}

// -----

#laneBroadcast = #ttg.linear<{register = [], lane = [[1], [2], [4], [0], [0], [0]], warp = [[8], [16]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @atomic_rmw_lane_broadcast
  tt.func private @atomic_rmw_lane_broadcast(%ptr: tensor<32x!tt.ptr<i32>, #laneBroadcast>, %val: tensor<32xi32, #laneBroadcast>) -> tensor<32xi32, #laneBroadcast> {
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.atomicrmw add
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: rocdl.ds_bpermute
    // COMMON-NOT: llvm.{{load|store}}
    // COMMON-NOT: rocdl.s.barrier
    // COMMON: llvm.return
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %val : (tensor<32x!tt.ptr<i32>, #laneBroadcast>, tensor<32xi32, #laneBroadcast>) -> tensor<32xi32, #laneBroadcast>
    tt.return %old : tensor<32xi32, #laneBroadcast>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomic_add_f32
  // GFX1250-LABEL: atomic_add_f32
  tt.func @atomic_add_f32(%arg0 : tensor<256x!tt.ptr<f32>, #blocked0>, %arg1 : tensor<256xi1, #blocked0>, %arg2 : tensor<256xf32, #blocked0>) {
    // GFX1250: llvm.cond_br
    // CHECK: llvm.cond_br
    // CHECK: llvm.atomicrmw
    // CHECK: llvm.atomicrmw
    // CHECK: llvm.store
    // CHECK: llvm.store
    %0 = tt.atomic_rmw fadd, relaxed, gpu, %arg0, %arg2, %arg1 : (tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xf32, #blocked0>, tensor<256xi1, #blocked0>) -> tensor<256xf32, #blocked0>
    tt.store %arg0, %0 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

// Smoke test to check that mfma 32 and dot operand layouts can work with small tensors, for example with shape 16x16
#mfma = #ttg.amd_mfma<{version = 2, warpsPerCTA = [2, 2], instrShape = [32, 32, 8], isTransposed = true}>
#dotop0 = #ttg.dot_op<{opIdx = 0, parent = #mfma, kWidth=4}>
#dotop1 = #ttg.dot_op<{opIdx = 1, parent = #mfma, kWidth=4}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: small_mfma_tensor_conversions
  tt.func public @small_mfma_tensor_conversions(%arg0: tensor<16x16xf16, #mfma>, %arg1: tensor<16x16x!tt.ptr<f32>, #mfma>) {
    // CHECK-NOT: ttg.convert_layout
    %0 = ttg.local_alloc %arg0 : (tensor<16x16xf16, #mfma>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    // CHECK-4: store {{.*}} vector<4xf16>
    %1 = ttg.local_load %0 : !ttg.memdesc<16x16xf16, #shared, #smem> -> tensor<16x16xf16, #dotop0>
    // CHECK-2: load {{.*}} vector<4xf16>
    %2 = ttg.local_load %0 : !ttg.memdesc<16x16xf16, #shared, #smem> -> tensor<16x16xf16, #dotop1>
    // CHECK-8: load {{.*}} vector<1xf16>
    %3 = ttg.local_load %0 : !ttg.memdesc<16x16xf16, #shared, #smem> -> tensor<16x16xf16, #mfma>
    // CHECK-4: load {{.*}} vector<4xf16>
    %4 = tt.fp_to_fp %3 : tensor<16x16xf16, #mfma> -> tensor<16x16xf32, #mfma>

    %5 = tt.dot %1, %2, %4 : tensor<16x16xf16, #dotop0> * tensor<16x16xf16, #dotop1> -> tensor<16x16xf32, #mfma>
    // Store result to prevent DCE from removing all conversion related code
    %6 = ttg.local_alloc %5 : (tensor<16x16xf32, #mfma>) -> !ttg.memdesc<16x16xf32, #shared, #smem>
    tt.return
  }
}

// -----

#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomic_add_f16x2
  tt.func @atomic_add_f16x2(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1 : tensor<256xi1, #blocked1> {tt.constancy = 2 : i32}, %arg2 : tensor<256xf16, #blocked1>) {
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked1>
    %base_ptr = tt.splat %arg0 : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked1>
    %ptr = tt.addptr %base_ptr, %range : tensor<256x!tt.ptr<f16>, #blocked1>, tensor<256xi32, #blocked1>
    // CHECK: llvm.cond_br
    // CHECK-NOT: rocdl.update.dpp
    // CHECK: llvm.atomicrmw fadd {{.*}} vector<2xf16>
    // CHECK-NOT: rocdl.update.dpp
    %0 =  tt.atomic_rmw fadd, relaxed, gpu, %ptr, %arg2, %arg1 : (tensor<256x!tt.ptr<f16>, #blocked1>, tensor<256xf16, #blocked1>, tensor<256xi1, #blocked1>) -> tensor<256xf16, #blocked1>
    tt.return
  }
}

// -----

#blocked2 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomic_add_bf16x2
  tt.func @atomic_add_bf16x2(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1 : tensor<256xi1, #blocked2> {tt.constancy = 2 : i32}, %arg2 : tensor<256xbf16, #blocked2>) {
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked2>
    %base_ptr = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked2>
    %ptr = tt.addptr %base_ptr, %range : tensor<256x!tt.ptr<bf16>, #blocked2>, tensor<256xi32, #blocked2>
    // CHECK: llvm.cond_br
    // CHECK-NOT: rocdl.update.dpp
    // CHECK: llvm.atomicrmw fadd {{.*}} vector<2xbf16>
    // CHECK-NOT: rocdl.update.dpp
    %0 =  tt.atomic_rmw fadd, relaxed, gpu, %ptr, %arg2, %arg1 : (tensor<256x!tt.ptr<bf16>, #blocked2>, tensor<256xbf16, #blocked2>, tensor<256xi1, #blocked2>) -> tensor<256xbf16, #blocked2>
    tt.return
  }
}

// -----

#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomic_add_f16_mask_not_aligned
  tt.func @atomic_add_f16_mask_not_aligned(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1 : tensor<256xi1, #blocked1>, %arg2 : tensor<256xf16, #blocked1>) {
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked1>
    %base_ptr = tt.splat %arg0 : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked1>
    %ptr = tt.addptr %base_ptr, %range : tensor<256x!tt.ptr<f16>, #blocked1>, tensor<256xi32, #blocked1>
    // CHECK: llvm.cond_br
    // CHECK: rocdl.update.dpp
    // CHECK: llvm.atomicrmw fadd {{.*}} vector<2xf16>
    // CHECK: rocdl.update.dpp
    %0 =  tt.atomic_rmw fadd, relaxed, gpu, %ptr, %arg2, %arg1 : (tensor<256x!tt.ptr<f16>, #blocked1>, tensor<256xf16, #blocked1>, tensor<256xi1, #blocked1>) -> tensor<256xf16, #blocked1>
    tt.return
  }
}

// -----

#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomic_add_bf16_mask_not_aligned
  tt.func @atomic_add_bf16_mask_not_aligned(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1 : tensor<256xi1, #blocked1>, %arg2 : tensor<256xbf16, #blocked1>) {
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked1>
    %base_ptr = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked1>
    %ptr = tt.addptr %base_ptr, %range : tensor<256x!tt.ptr<bf16>, #blocked1>, tensor<256xi32, #blocked1>
    // CHECK: llvm.cond_br
    // CHECK: rocdl.update.dpp
    // CHECK: llvm.atomicrmw fadd {{.*}} vector<2xbf16>
    // CHECK: rocdl.update.dpp
    %0 =  tt.atomic_rmw fadd, relaxed, gpu, %ptr, %arg2, %arg1 : (tensor<256x!tt.ptr<bf16>, #blocked1>, tensor<256xbf16, #blocked1>, tensor<256xi1, #blocked1>) -> tensor<256xbf16, #blocked1>
    tt.return
  }
}

// -----

#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomic_add_f16_dpp
  tt.func @atomic_add_f16_dpp(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1 : tensor<256xi1, #blocked1>, %arg2 : tensor<256xf16, #blocked1>) {
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked1>
    %base_ptr = tt.splat %arg0 : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked1>
    %ptr = tt.addptr %base_ptr, %range : tensor<256x!tt.ptr<f16>, #blocked1>, tensor<256xi32, #blocked1>
    // CHECK: llvm.cond_br
    // CHECK: rocdl.update.dpp
    // CHECK: llvm.atomicrmw fadd {{.*}} vector<2xf16>
    // CHECK: rocdl.update.dpp
    %0 =  tt.atomic_rmw fadd, relaxed, gpu, %ptr, %arg2, %arg1 : (tensor<256x!tt.ptr<f16>, #blocked1>, tensor<256xf16, #blocked1>, tensor<256xi1, #blocked1>) -> tensor<256xf16, #blocked1>
    tt.return
  }
}

// -----

#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomic_add_bf16_dpp
  tt.func @atomic_add_bf16_dpp(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1 : tensor<256xi1, #blocked2>, %arg2 : tensor<256xbf16, #blocked2>) {
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked2>
    %base_ptr = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked2>
    %ptr = tt.addptr %base_ptr, %range : tensor<256x!tt.ptr<bf16>, #blocked2>, tensor<256xi32, #blocked2>
    // CHECK: llvm.cond_br
    // CHECK: rocdl.update.dpp
    // CHECK: llvm.atomicrmw fadd {{.*}} vector<2xbf16>
    // CHECK: rocdl.update.dpp
    %0 =  tt.atomic_rmw fadd, relaxed, gpu, %ptr, %arg2, %arg1 : (tensor<256x!tt.ptr<bf16>, #blocked2>, tensor<256xbf16, #blocked2>, tensor<256xi1, #blocked2>) -> tensor<256xbf16, #blocked2>
    tt.return
  }
}

// -----

#blocked3 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: reduce_dpp_max
  tt.func @reduce_dpp_max(%arg0: tensor<64xf32, #blocked3>) {
    // CHECK: rocdl.update.dpp
    // CHECK-SAME: with 280, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 276, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 274, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 273, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 322, 10, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 323, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK: rocdl.readlane
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.maxnumf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<64xf32, #blocked3>) -> f32
    tt.return
  }
}

// -----
#blocked3 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: reduce_dpp_max_commuted
  tt.func @reduce_dpp_max_commuted(%arg0: tensor<64xf32, #blocked3>) {
    // CHECK: rocdl.update.dpp
    // CHECK-SAME: with 280, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 276, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 274, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 273, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 322, 10, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK-NEXT: rocdl.update.dpp
    // CHECK-SAME: with 323, 15, 15, true : f32
    // CHECK-NEXT: llvm.intr.maxnum

    // CHECK: rocdl.readlane
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.maxnumf %arg2, %arg1 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<64xf32, #blocked3>) -> f32
    tt.return
  }
}

// -----

#blocked4 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: reduce_xor_max
  tt.func @reduce_xor_max(%arg0: tensor<32xf32, #blocked4>) {
    // stride 16: CDNA fallback to bpermute
    // CHECK: rocdl.ds_bpermute

    // stride 8: ROW_ROR:8 (0x128 = 296)
    // CHECK: rocdl.update.dpp
    // CHECK-SAME: with 296, 15, 15, true : i32
    // CHECK: llvm.intr.maxnum

    // stride 4: ROW_HALF_MIRROR (0x141 = 321) + quad_perm xor 3 (27)
    // CHECK: rocdl.update.dpp
    // CHECK-SAME: with 321, 15, 15, true : i32
    // CHECK: rocdl.update.dpp
    // CHECK-SAME: with 27, 15, 15, true : i32
    // CHECK: llvm.intr.maxnum

    // stride 2: quad_perm xor 2 (78)
    // CHECK: rocdl.update.dpp
    // CHECK-SAME: with 78, 15, 15, true : i32
    // CHECK: llvm.intr.maxnum

    // stride 1: quad_perm xor 1 (177)
    // CHECK: rocdl.update.dpp
    // CHECK-SAME: with 177, 15, 15, true : i32
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.maxnumf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<32xf32, #blocked4>) -> f32
    tt.return
  }
}

// -----

#linear64 = #ttg.linear<{register = [[0, 1]], lane = [[1, 0], [0, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
#slice64 = #ttg.slice<{dim = 0, parent = #linear64}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // GFX950-LABEL: reduce_xor_permlane_swap
  tt.func @reduce_xor_permlane_swap(%arg0: tensor<32x2xf32, #linear64>) {
    // stride 32: CDNA4 permlane32.swap + select
    // GFX950-NOT: rocdl.ds_bpermute
    // GFX950: llvm.call_intrinsic "llvm.amdgcn.permlane32.swap"
    // GFX950: llvm.select

    // stride 16: CDNA4 permlane16.swap + select
    // GFX950: llvm.call_intrinsic "llvm.amdgcn.permlane16.swap"
    // GFX950: llvm.select
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.maxnumf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<32x2xf32, #linear64>) -> tensor<2xf32, #slice64>
    tt.return
  }
}

// -----

#linear = #ttg.linear<{register = [[0, 1]], lane = [[1, 0], [0, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>
#slice = #ttg.slice<{dim = 0, parent = #linear}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: reduce_xor_row_xmask
  tt.func @reduce_xor_row_xmask(%arg0: tensor<16x2xf32, #linear>) {
    // stride 16
    // GFX1250-NOT: rocdl.ds_bpermute
    // GFX1250: rocdl.permlanex16

    // stride 8: ROW_XMASK:8
    // GFX1250: rocdl.update.dpp
    // GFX1250-SAME: with 360, 15, 15, true

    // stride 4: ROW_XMASK:4
    // GFX1250: rocdl.update.dpp
    // GFX1250-SAME: with 356, 15, 15, true

    // stride 1: ROW_XMASK:1
    // GFX1250: rocdl.update.dpp
    // GFX1250-SAME: with 353, 15, 15, true
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %1 = arith.maxnumf %arg1, %arg2 : f32
      tt.reduce.return %1 : f32
    }) : (tensor<16x2xf32, #linear>) -> tensor<2xf32, #slice>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: atomicrmw_scope_memsemantics
  tt.func @atomicrmw_scope_memsemantics(%arg0 : tensor<128x!tt.ptr<f32>, #blocked0>, %arg1 : tensor<128xi1, #blocked0>, %arg2 : tensor<128xf32, #blocked0>) {
    // relaxed
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} monotonic
    %0 = tt.atomic_rmw fadd, relaxed, sys, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    %1 = tt.atomic_rmw fadd, relaxed, gpu, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"workgroup"}}) monotonic
    %2 = tt.atomic_rmw fadd, relaxed, cta, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>

    // acquire
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} acquire
    %3 = tt.atomic_rmw fadd, acquire, sys, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) acquire
    %4 = tt.atomic_rmw fadd, acquire, gpu, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"workgroup"}}) acquire
    %5 = tt.atomic_rmw fadd, acquire, cta, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>

    // release
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} release
    %6 = tt.atomic_rmw fadd, release, sys, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) release
    %7 = tt.atomic_rmw fadd, release, gpu, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"workgroup"}}) release
    %8 = tt.atomic_rmw fadd, release, cta, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>

    // acq_rel
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} acq_rel
    %9 = tt.atomic_rmw fadd, acq_rel, sys, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) acq_rel
    %10 = tt.atomic_rmw fadd, acq_rel, gpu, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"workgroup"}}) acq_rel
    %11 = tt.atomic_rmw fadd, acq_rel, cta, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>

    tt.return
  }
}

// -----

#blocked5 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: atomic_runtime_lds_reduction
  tt.func @atomic_runtime_lds_reduction(%arg0 : tensor<64x!tt.ptr<f32>, #blocked5>, %arg2 : tensor<64xf32, #blocked5>) {

    // compaction:
    // CHECK: rocdl.ballot
    // CHECK-NOT: rocdl.update.dpp
    // CHECK: rocdl.mbcnt.lo
    // CHECK: rocdl.mbcnt.hi
    // CHECK: llvm.bitcast
    // CHECK: llvm.amdgcn.ds.permute
    // CHECK: llvm.bitcast
    // CHECK: llvm.ptrtoint
    // CHECK: llvm.bitcast
    // CHECK-COUNT-2: llvm.amdgcn.ds.permute
    // CHECK: llvm.bitcast
    // CHECK: llvm.inttoptr
    // CHECK: llvm.intr.ctpop

    // neighbour check (wave_shl:1 on each address half):
    // CHECK: llvm.ptrtoint
    // CHECK-COUNT-2: rocdl.update.dpp {{.*}} with 304, 15, 15, false : i32
    // CHECK: rocdl.ballot
    // CHECK: llvm.intr.ctpop

    // loop body:
    // CHECK: llvm.bitcast
    // CHECK-COUNT-2: llvm.amdgcn.readfirstlane
    // CHECK: llvm.bitcast
    // CHECK: rocdl.ballot
    // CHECK: rocdl.mbcnt.lo
    // CHECK: rocdl.mbcnt.hi

    // share info:
    // 1. address
    // CHECK: llvm.bitcast
    // CHECK-COUNT-2: llvm.amdgcn.ds.permute
    // CHECK: llvm.bitcast
    // 2. value
    // CHECK: llvm.amdgcn.ds.permute
    // CHECK: llvm.bitcast
    // 3. packed methadata
    // CHECK: llvm.bitcast
    // CHECK: llvm.amdgcn.ds.permute
    // CHECK: llvm.bitcast

    // CHECK: rocdl.ballot

    // reduction:
    // CHECK-COUNT-6: llvm.amdgcn.ds.bpermute

    // CHECK: inttoptr
    // CHECK: llvm.atomicrmw
    %0 = tt.atomic_rmw fadd, relaxed, gpu, %arg0, %arg2 {allocation.offset = 0 : i32} : (tensor<64x!tt.ptr<f32>, #blocked5>, tensor<64xf32, #blocked5>) -> tensor<64xf32, #blocked5>
    tt.return
  }

  // CHECK-LABEL: atomic_runtime_lds_reduction_signed_max
  tt.func @atomic_runtime_lds_reduction_signed_max(%arg0 : tensor<64x!tt.ptr<i32>, #blocked5>, %arg2 : tensor<64xi32, #blocked5>) {
    // CHECK: llvm.intr.smax
    // CHECK: llvm.atomicrmw max
    %0 = tt.atomic_rmw max, relaxed, gpu, %arg0, %arg2 {allocation.offset = 0 : i32} : (tensor<64x!tt.ptr<i32>, #blocked5>, tensor<64xi32, #blocked5>) -> tensor<64xi32, #blocked5>
    tt.return
  }

  // CHECK-LABEL: atomic_runtime_lds_reduction_signed_min
  tt.func @atomic_runtime_lds_reduction_signed_min(%arg0 : tensor<64x!tt.ptr<i32>, #blocked5>, %arg2 : tensor<64xi32, #blocked5>) {
    // CHECK: llvm.intr.smin
    // CHECK: llvm.atomicrmw min
    %0 = tt.atomic_rmw min, relaxed, gpu, %arg0, %arg2 {allocation.offset = 0 : i32} : (tensor<64x!tt.ptr<i32>, #blocked5>, tensor<64xi32, #blocked5>) -> tensor<64xi32, #blocked5>
    tt.return
  }
}

// -----

// CHECK-LABEL: v_dot_i8
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @v_dot_i8(%arg0: tensor<16x16xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>, %arg1: tensor<16x16xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>, %arg2: tensor<16x16xi32, #blocked>) {
    // CHECK-COUNT-4: llvm.call_intrinsic "llvm.amdgcn.sdot4"
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xi8, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xi8, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x16xi32, #blocked>
    tt.return
  }
}

// -----

// CHECK-LABEL: v_dot_fp16
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @v_dot_fp16(%arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>, %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>, %arg2: tensor<16x16xf32, #blocked>) {
    // CHECK-COUNT-8: llvm.call_intrinsic "llvm.amdgcn.fdot2"
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x16xf32, #blocked>
    tt.return
  }
}

// -----

// CHECK-LABEL: v_dot_fp16_fp16
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @v_dot_fp16_fp16(%arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>, %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>, %arg2: tensor<16x16xf16, #blocked>) {
    // CHECK-COUNT-16: llvm.call_intrinsic "llvm.fmuladd.f16"
    %0 = tt.dot %arg0, %arg1, %arg2, inputPrecision = ieee : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<16x16xf16, #blocked>
    tt.return
  }
}

// -----

// CHECK-LABEL: amd_rotating_shared_layout
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
#shared = #ttg.amd_rotating_shared<{vec = 1, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @amd_rotating_shared_layout(%arg0: tensor<64x64xf16, #blocked>) {
    // CHECK-COUNT-16: llvm.store {{.*}} : vector<1xf16>, !llvm.ptr<3>
    %0 = ttg.local_alloc %arg0 : (tensor<64x64xf16, #blocked>) -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK-COUNT-16: llvm.load {{.*}} : !llvm.ptr<3> -> vector<1xf16>
    %1 = ttg.local_load %0 : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
    // CHECK-COUNT-16: llvm.store {{.*}} : vector<1xf16>, !llvm.ptr<3>
    ttg.local_store %1, %0 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// CHECK-LABEL: amd_rotating_subview_shared_layout
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
#shared = #ttg.amd_rotating_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @amd_rotating_subview_shared_layout(%arg0: tensor<64x64xf16, #blocked>) {
    %c0_i32 = arith.constant 0 : i32
    %c16_i32 = arith.constant 16 : i32
    // CHECK-COUNT-16: llvm.store {{.*}} : vector<1xf16>, !llvm.ptr<3>
    %0 = ttg.local_alloc %arg0 : (tensor<64x64xf16, #blocked>) -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %1 = ttg.memdesc_subslice %0 [0, 16]  : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x64>
    // CHECK-COUNT-4: llvm.load {{.*}} : !llvm.ptr<3> -> vector<1xf16>
    %2 = ttg.local_load %1 : !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x64> -> tensor<64x16xf16, #blocked>
    // CHECK-COUNT-4: llvm.store {{.*}} : vector<1xf16>, !llvm.ptr<3>
    ttg.local_store %2, %1 : tensor<64x16xf16, #blocked> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable, 64x64>
    tt.return
  }
}

// -----

// CHECK-LABEL: padded_shared_layout
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
#shared = #ttg.padded_shared<[128:+4, 256:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @padded_shared_layout(%arg0: tensor<64x64xf16, #blocked>) {
    // CHECK-DAG: %[[CST0:.+]] = llvm.mlir.constant(0 : i32)
    // CHECK-DAG: %[[CST3:.+]] = llvm.mlir.constant(3 : i32)
    // CHECK-DAG: %[[CST4:.+]] = llvm.mlir.constant(4 : i32)
    // CHECK-DAG: %[[CST8:.+]] = llvm.mlir.constant(8 : i32)
    // CHECK-DAG: %[[CST9:.+]] = llvm.mlir.constant(9 : i32)

    //      CHECK: %[[SHR0:.+]] = llvm.lshr %[[ADD:.+]], %[[CST8]] : i32
    // CHECK-NEXT: %[[SHL0:.+]] = llvm.shl %[[SHR0]], %[[CST3]] : i32
    // CHECK-NEXT: %[[ADD0:.+]] = llvm.add %[[SHL0]], %[[CST0]] : i32
    // CHECK-NEXT: %[[SHR1:.+]] = llvm.lshr %[[ADD]], %[[CST9]] : i32
    // CHECK-NEXT: %[[SHL1:.+]] = llvm.shl %[[SHR1]], %[[CST4]] : i32
    // CHECK-NEXT: %[[ADD1:.+]] = llvm.add %[[ADD0]], %[[SHL1]] : i32
    // CHECK-NEXT: %[[ADD2:.+]] = llvm.add %[[ADD]], %[[ADD1]] : i32
    // CHECK-NEXT: %[[ADD3:.+]] = llvm.add %[[ADD2]], %[[CST0]] : i32
    // CHECK: llvm.getelementptr inbounds %{{.+}}[%[[ADD3]]]

    // CHECK-COUNT-16: llvm.store {{.*}} : vector<1xf16>, !llvm.ptr<3>
    %0 = ttg.local_alloc %arg0 : (tensor<64x64xf16, #blocked>) -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// CHECK-LABEL: padded_shared_layout_with_linear_component
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
#shared = #ttg.padded_shared<[128:+4, 256:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @padded_shared_layout_with_linear_component(%arg0: tensor<64x64xf16, #blocked>) {
    // CHECK-COUNT-16: llvm.store {{.*}} : vector<1xf16>, !llvm.ptr<3>
    %0 = ttg.local_alloc %arg0 : (tensor<64x64xf16, #blocked>) -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK-COUNT-16: llvm.load {{.*}} : !llvm.ptr<3> -> vector<1xf16>
    %2 = ttg.local_load %0 : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
    // CHECK-COUNT-16: llvm.store {{.*}} : vector<1xf16>, !llvm.ptr<3>
    ttg.local_store %2, %0 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// GFX950-LABEL: padded_shared_layout_subview
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
#shared = #ttg.padded_shared<[128:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @padded_shared_layout_subview(%arg0: !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    // Skip three constants from the stride calculation
    // GFX950: llvm.mlir.constant
    // GFX950: llvm.mlir.constant
    // GFX950: llvm.mlir.constant(4096 : i32)

    // GFX950-DAG: %[[CST0:.+]] = llvm.mlir.constant(0 : i32)
    // GFX950-DAG: %[[CST7:.+]] = llvm.mlir.constant(7 : i32)
    // GFX950-DAG: %[[CST2:.+]] = llvm.mlir.constant(2 : i32)

    // GFX950-DAG: %[[SHR0:.+]] = llvm.lshr %[[ADD:.+]], %[[CST7]] : i32
    // GFX950-NEXT: %[[SHL0:.+]] = llvm.shl %[[SHR0]], %[[CST2]] : i32
    // GFX950-NEXT: %[[ADD1:.+]] = llvm.add %[[CST0]], %[[SHL0]] : i32
    // GFX950-NEXT: %[[ADD2:.+]] = llvm.add %[[ADD]], %[[ADD1]] : i32
    // GFX950: llvm.getelementptr %{{.+}}[%[[ADD2]]]

    %1 = ttg.memdesc_index %arg0[%c1_i32] : !ttg.memdesc<2x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// CHECK-LABEL: padded_shared_layout_vectorization
// CHECK-NOT: llvm.load
// CHECK: llvm.load {{.*}} !llvm.ptr<3> -> vector<8xf16>
// CHECK-NOT: llvm.load

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[128:+4] {order = [1, 0], shape = [16, 32]}>
#smem = #ttg.shared_memory
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 4], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @padded_shared_layout_vectorization(%arg0: tensor<16x32xf16, #blocked>) {
    %0 = ttg.local_alloc %arg0 : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable>
    %1 = ttg.local_load %0: !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 16x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
    ttg.local_store %1, %0 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[4:+4] {offset=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]], block=[]}>
#smem = #ttg.shared_memory
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 4], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: padded_shared_layout_vectorization_limited_by_min_interval
  tt.func @padded_shared_layout_vectorization_limited_by_min_interval(%arg0: tensor<16x32xf16, #blocked>) {
    // CHECK-NOT: llvm.store
    // CHECK: llvm.store {{.*}} : vector<4xf16>
    // CHECK: llvm.store {{.*}} : vector<4xf16>
    // CHECK-NOT: llvm.store
    %0 = ttg.local_alloc %arg0 : (tensor<16x32xf16, #blocked>) -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable>

    // CHECK-NOT: llvm.load
    // CHECK: llvm.load {{.*}} !llvm.ptr<3> -> vector<4xf16>
    // CHECK: llvm.load {{.*}} !llvm.ptr<3> -> vector<4xf16>
    // CHECK-NOT: llvm.load
    %1 = ttg.local_load %0: !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 16x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>

    // CHECK-NOT: llvm.store
    // CHECK: llvm.store {{.*}} : vector<4xf16>
    // CHECK: llvm.store {{.*}} : vector<4xf16>
    // CHECK-NOT: llvm.store
    ttg.local_store %1, %0 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// CHECK-LABEL: padded_shared_layout_subslice_load_store

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 4], warpsPerCTA = [2, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [32, 32]}>
#smem = #ttg.shared_memory
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @padded_shared_layout_subslice_load_store(%arg0: tensor<32x32xf16, #blocked>) {
    // CHECK: %[[SUBSLICE_CST16:.+]] = llvm.mlir.constant(16 : i32)
    // CHECK: %[[SUBSLICE_CST3:.+]] = llvm.mlir.constant(3 : i32)
    // CHECK: %[[SUBSLICE_CST2:.+]] = llvm.mlir.constant(2 : i32)
    // CHECK: %[[SUBSLICE_CST6:.+]] = llvm.mlir.constant(6 : i32)
    // CHECK: %[[SUBSLICE_CST0:.+]] = llvm.mlir.constant(0 : i32)
    // CHECK: llvm.store {{.*}} : vector<8xf16>, !llvm.ptr<3>
    // CHECK-NOT: llvm.store
    %0 = ttg.local_alloc %arg0 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %1 = ttg.memdesc_subslice %0 [16, 0]  : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32>
    // COMMON: llvm.fence syncscope("workgroup") release {llvm.mmra = [[$LOCAL_MMRA_TAG]]}
    // COMMON-NEXT: rocdl.s.barrier
    // COMMON-NEXT: llvm.fence syncscope("workgroup") acquire {llvm.mmra = [[$LOCAL_MMRA_TAG]]}
    // CHECK: %[[AFF_I8:.+]] = llvm.mul %{{.+}}, %[[SUBSLICE_CST2]] : i32
    // CHECK-NEXT: %[[AFF_SHR:.+]] = llvm.lshr %[[AFF_I8]], %[[SUBSLICE_CST6]] : i32
    // CHECK-NEXT: %[[AFF_SHL:.+]] = llvm.shl %[[AFF_SHR]], %[[SUBSLICE_CST3]] : i32
    // CHECK-NEXT: %[[AFF_PAD0:.+]] = llvm.add %[[AFF_SHL]], %[[SUBSLICE_CST0]] : i32
    // CHECK-NEXT: %[[PAD_AFF:.+]] = llvm.add %[[AFF_I8]], %[[AFF_PAD0]] : i32
    // CHECK: %[[DYN_BASE:.+]] = llvm.xor %{{.+}}, %[[SUBSLICE_CST0]] : i32
    // CHECK-NEXT: %[[DYN_SHR:.+]] = llvm.lshr %[[DYN_BASE]], %[[SUBSLICE_CST6]] : i32
    // CHECK-NEXT: %[[DYN_SHL:.+]] = llvm.shl %[[DYN_SHR]], %[[SUBSLICE_CST3]] : i32
    // CHECK-NEXT: %[[DYN_PAD0:.+]] = llvm.add %[[DYN_SHL]], %[[SUBSLICE_CST0]] : i32
    // CHECK-NEXT: %[[PAD_DYN:.+]] = llvm.add %[[DYN_BASE]], %[[DYN_PAD0]] : i32
    // CHECK-NEXT: %[[PADDED_OFF:.+]] = llvm.add %[[PAD_DYN]], %[[PAD_AFF]] : i32
    // CHECK-NEXT: %[[INNER_OFF0:.+]] = llvm.add %[[PADDED_OFF]], %[[SUBSLICE_CST0]] : i32
    // CHECK-NEXT: %[[LOAD_PTR0:.+]] = llvm.getelementptr inbounds %{{.+}}[%[[INNER_OFF0]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK-NEXT: llvm.load %[[LOAD_PTR0]] : !llvm.ptr<3> -> vector<4xf16>
    // CHECK: %[[INNER_OFF1:.+]] = llvm.add %[[PADDED_OFF]], %{{.+}} : i32
    // CHECK-NEXT: %[[LOAD_PTR1:.+]] = llvm.getelementptr inbounds %{{.+}}[%[[INNER_OFF1]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, i8
    // CHECK-NEXT: llvm.load %[[LOAD_PTR1]] : !llvm.ptr<3> -> vector<4xf16>
    // CHECK-NOT: llvm.load
    %2 = ttg.local_load %1: !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32> -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    // CHECK-COUNT-2: llvm.store {{.*}} : vector<4xf16>, !llvm.ptr<3>
    // CHECK-NOT: llvm.store
    ttg.local_store %2, %1 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> -> !ttg.memdesc<16x32xf16, #shared, #smem, mutable, 32x32>
    tt.return
  }
}

// -----

// GFX950-LABEL: reduce_32x32
// GFX950: llvm.call_intrinsic "llvm.amdgcn.permlane32.swap"
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @reduce_32x32(%arg0: tensor<64x32xf32, #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>>) {
%3101 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
^bb0(%arg24: f32, %arg25: f32):
  %3166 = "arith.maxnumf"(%arg24, %arg25) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
  "tt.reduce.return"(%3166) : (f32) -> ()
}) : (tensor<64x32xf32, #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [32, 32, 8], isTransposed = true}>}>>
  tt.return
  }
}

// -----

// GFX950-LABEL: reduce_16x16
// GFX950: llvm.call_intrinsic "llvm.amdgcn.permlane32.swap"
// GFX950: llvm.call_intrinsic "llvm.amdgcn.permlane16.swap"
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @reduce_16x16(%arg0: tensor<64x16xf32, #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>>){
%1 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
^bb0(%arg24: f32, %arg25: f32):
  %3166 = "arith.maxnumf"(%arg24, %arg25) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
  "tt.reduce.return"(%3166) : (f32) -> ()
}) : (tensor<64x16xf32, #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>}>>
  tt.return
  }
}

// -----

// GFX950-LABEL: reduce_16x16_commuted
// GFX950: llvm.call_intrinsic "llvm.amdgcn.permlane32.swap"
// GFX950: llvm.call_intrinsic "llvm.amdgcn.permlane16.swap"
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @reduce_16x16_commuted(%arg0: tensor<64x16xf32, #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>>){
%1 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
^bb0(%arg24: f32, %arg25: f32):
  %3166 = "arith.maxnumf"(%arg25, %arg24) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
  "tt.reduce.return"(%3166) : (f32) -> ()
}) : (tensor<64x16xf32, #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #ttg.amd_mfma<{versionMajor = 4, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>}>>
  tt.return
  }
}

// -----
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @atomic_kernel_bf16(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-LABEL: llvm.func @atomic_kernel_bf16
    // CHECK: llvm.fence syncscope("agent") release
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.fence syncscope("agent") acquire
    %cst = arith.constant dense<true> : tensor<1024xi1, #blocked>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<1024xbf16, #blocked>
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %3 = tt.addptr %arg0, %1 : !tt.ptr<bf16>, i32
    %4 = tt.splat %3 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>, #blocked>
    %5 = tt.addptr %4, %2 : tensor<1024x!tt.ptr<bf16>, #blocked>, tensor<1024xi32, #blocked>
    %6 = tt.atomic_rmw fadd, acq_rel, gpu, %5, %cst_0, %cst : (tensor<1024x!tt.ptr<bf16>, #blocked>, tensor<1024xbf16, #blocked>, tensor<1024xi1, #blocked>) -> tensor<1024xbf16, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @atomic_kernel_bf16(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // CHECK-LABEL: llvm.func @atomic_kernel_bf16
    // CHECK: llvm.fence syncscope("agent") release
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.fence syncscope("agent") acquire
    %cst = arith.constant dense<true> : tensor<1024xi1, #blocked>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<1024xbf16, #blocked>
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %3 = tt.addptr %arg0, %1 : !tt.ptr<bf16>, i32
    %4 = tt.splat %3 : !tt.ptr<bf16> -> tensor<1024x!tt.ptr<bf16>, #blocked>
    %5 = tt.addptr %4, %2 : tensor<1024x!tt.ptr<bf16>, #blocked>, tensor<1024xi32, #blocked>
    %6 = tt.atomic_rmw fadd, acq_rel, gpu, %5, %cst_0, %cst : (tensor<1024x!tt.ptr<bf16>, #blocked>, tensor<1024xbf16, #blocked>, tensor<1024xi1, #blocked>) -> tensor<1024xbf16, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @atomic_kernel_fp32(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    // CHECK-LABEL: llvm.func @atomic_kernel_fp32
    // CHECK: llvm.fence syncscope("agent") release
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.atomicrmw {{.*}}, {{.*}} syncscope({{"agent"}}) monotonic
    // CHECK: llvm.fence syncscope("agent") acquire
    %cst = arith.constant dense<true> : tensor<1024xi1, #blocked>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<1024xf32, #blocked>
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %3 = tt.splat %1 : i32 -> tensor<1024xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<1024xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %6 = tt.addptr %5, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %7 = tt.atomic_rmw fadd, acq_rel, gpu, %6, %cst_0, %cst : (tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xf32, #blocked>, tensor<1024xi1, #blocked>) -> tensor<1024xf32, #blocked>
    tt.return
  }

  // Multi-element non-relaxed atomics with dynamic masks hoist unconditional
  // release/acquire fences outside the per-element masked branches and lower
  // all elements as monotonic across gpu, cta, and system scopes.
  // CHECK-LABEL: llvm.func @atomic_kernel_fp32_release_masked
  // CHECK: llvm.fence syncscope("agent") release
  // CHECK-COUNT-8: llvm.atomicrmw fadd %{{.*}}, %{{.*}} syncscope("agent") monotonic
  // CHECK-NOT: llvm.atomicrmw
  // CHECK-NOT: llvm.fence {{.*}} acquire
  tt.func public @atomic_kernel_fp32_release_masked(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<1024xf32, #blocked>
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %n_splat = tt.splat %n : i32 -> tensor<1024xi32, #blocked>
    %mask = arith.cmpi slt, %2, %n_splat : tensor<1024xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %6 = tt.addptr %5, %2 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %7 = tt.atomic_rmw fadd, release, gpu, %6, %cst_0, %mask : (tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xf32, #blocked>, tensor<1024xi1, #blocked>) -> tensor<1024xf32, #blocked>
    tt.return
  }

  // CHECK-LABEL: llvm.func @atomic_kernel_fp32_acquire_masked
  // CHECK-NOT: llvm.fence {{.*}} release
  // CHECK-COUNT-8: llvm.atomicrmw fadd %{{.*}}, %{{.*}} syncscope("agent") monotonic
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: llvm.fence syncscope("agent") acquire
  tt.func public @atomic_kernel_fp32_acquire_masked(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<1024xf32, #blocked>
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %n_splat = tt.splat %n : i32 -> tensor<1024xi32, #blocked>
    %mask = arith.cmpi slt, %2, %n_splat : tensor<1024xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %6 = tt.addptr %5, %2 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %7 = tt.atomic_rmw fadd, acquire, gpu, %6, %cst_0, %mask : (tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xf32, #blocked>, tensor<1024xi1, #blocked>) -> tensor<1024xf32, #blocked>
    tt.return
  }

  // CHECK-LABEL: llvm.func @atomic_kernel_fp32_acq_rel_sys_masked
  // CHECK: llvm.fence release
  // CHECK-COUNT-8: llvm.atomicrmw fadd %{{.*}}, %{{.*}} monotonic
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: llvm.fence acquire
  tt.func public @atomic_kernel_fp32_acq_rel_sys_masked(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<1024xf32, #blocked>
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %n_splat = tt.splat %n : i32 -> tensor<1024xi32, #blocked>
    %mask = arith.cmpi slt, %2, %n_splat : tensor<1024xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %6 = tt.addptr %5, %2 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %7 = tt.atomic_rmw fadd, acq_rel, sys, %6, %cst_0, %mask : (tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xf32, #blocked>, tensor<1024xi1, #blocked>) -> tensor<1024xf32, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // Make sure there is no attribute attached to the function.
  // CHECK-LABEL: func_attr({{.*}}) {
  // CHECK-NEXT: llvm.return
  tt.func @func_attr() {
    tt.return
  }
}

// -----

#linear = #ttg.linear<{register=[[64]], lane=[[1], [2], [4], [8], [16], [32]], warp=[], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // COMMON-LABEL: clampf_f32
    tt.func public @clampf_f32(%x : tensor<128xf32, #linear>, %ptr : tensor<128x!tt.ptr<f32>, #linear>) {
        %min = arith.constant dense<-1.00000e+00> : tensor<128xf32, #linear>
        %max = arith.constant dense<1.000000e+00> : tensor<128xf32, #linear>
        // COMMON: rocdl.fmed3
        %0 = tt.clampf %x, %min, %max, propagateNan = none : tensor<128xf32, #linear>
        // COMMON-NOT: llvm.select
        tt.store %ptr, %0 : tensor<128x!tt.ptr<f32>, #linear>
        tt.return
    }

    // COMMON-LABEL: clampf_f16
    tt.func public @clampf_f16(%x : tensor<128xf16, #linear>, %ptr : tensor<128x!tt.ptr<f16>, #linear>) {
        %min = arith.constant dense<-1.00000e+00> : tensor<128xf16, #linear>
        %max = arith.constant dense<1.000000e+00> : tensor<128xf16, #linear>
        // COMMON: rocdl.fmed3
        %0 = tt.clampf %x, %min, %max, propagateNan = none : tensor<128xf16, #linear>
        // COMMON-NOT: llvm.select
        tt.store %ptr, %0 : tensor<128x!tt.ptr<f16>, #linear>
        tt.return
    }

    // COMMON-LABEL: clampf_f32_propagateNan
    tt.func public @clampf_f32_propagateNan(%x : tensor<128xf32, #linear>, %ptr : tensor<128x!tt.ptr<f32>, #linear>) {
        %min = arith.constant dense<-1.00000e+00> : tensor<128xf32, #linear>
        %max = arith.constant dense<1.000000e+00> : tensor<128xf32, #linear>
        // COMMON: [[MED:%.*]] = rocdl.fmed3 [[X:%.*]], %{{.*}}, %{{.*}} : f32
        %0 = tt.clampf %x, %min, %max, propagateNan = all : tensor<128xf32, #linear>
        // COMMON: [[ISNAN:%.*]] = llvm.fcmp "une" [[X]], [[X]] : f32
        // COMMON: llvm.select [[ISNAN]], [[X]], [[MED]] : i1, f32
        tt.store %ptr, %0 : tensor<128x!tt.ptr<f32>, #linear>
        tt.return
    }

    // COMMON-LABEL: clampf_bf16
    tt.func public @clampf_bf16(%x : tensor<128xbf16, #linear>, %ptr : tensor<128x!tt.ptr<bf16>, #linear>) {
        %min = arith.constant dense<-1.00000e+00> : tensor<128xbf16, #linear>
        %max = arith.constant dense<1.000000e+00> : tensor<128xbf16, #linear>
        // COMMON-NOT: rodcl.fmed3
        // COMMON: llvm.intr.maxnum
        // COMMON: llvm.intr.minnum
        %0 = tt.clampf %x, %min, %max, propagateNan = none : tensor<128xbf16, #linear>
        tt.store %ptr, %0 : tensor<128x!tt.ptr<bf16>, #linear>
        tt.return
    }
}

// -----

#blocked4_atomic = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @atomic_load_store
  // COMMON: llvm.load %{{.*}} atomic syncscope("agent") monotonic
  // COMMON-NOT: rocdl.s.barrier
  // COMMON: llvm.fence syncscope("agent") acquire
  // COMMON: rocdl.s.barrier
  // COMMON: llvm.load %{{.*}} : !llvm.ptr<3> -> i32
  // COMMON: llvm.fence syncscope("workgroup") release
  // COMMON: llvm.store %{{.*}}, %{{.*}} atomic syncscope("workgroup") monotonic
  tt.func public @atomic_load_store(%ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %mask: i1) {
    %loaded = tt.atomic_load acquire, gpu, %ptr, %mask : (!tt.ptr<i32>, i1) -> i32
    tt.atomic_store release, cta, %out, %loaded, %mask : !tt.ptr<i32>
    tt.return
  }

  // COMMON-LABEL: @sharded_atomic_load_acquire
  // COMMON-COUNT-4: llvm.load %{{.*}} atomic syncscope("agent") monotonic
  // COMMON-NOT: rocdl.s.barrier
  // COMMON: llvm.fence syncscope("agent") acquire
  // COMMON: rocdl.s.barrier
  // COMMON: llvm.return
  tt.func public @sharded_atomic_load_acquire(
      %ptrs: tensor<1024x!tt.ptr<i32>, #blocked4_atomic>,
      %mask: tensor<1024xi1, #blocked4_atomic>) {
    %loaded = tt.atomic_load acquire, gpu, %ptrs, %mask : (tensor<1024x!tt.ptr<i32>, #blocked4_atomic>, tensor<1024xi1, #blocked4_atomic>) -> tensor<1024xi32, #blocked4_atomic>
    tt.return
  }

  // COMMON-LABEL: @sharded_atomic_store_release
  // COMMON: llvm.fence syncscope("agent") release
  // COMMON-COUNT-4: llvm.store %{{.*}}, %{{.*}} atomic syncscope("agent") monotonic
  tt.func public @sharded_atomic_store_release(
      %ptrs: tensor<1024x!tt.ptr<i32>, #blocked4_atomic>,
      %values: tensor<1024xi32, #blocked4_atomic>,
      %mask: tensor<1024xi1, #blocked4_atomic>) {
    tt.atomic_store release, gpu, %ptrs, %values, %mask : tensor<1024x!tt.ptr<i32>, #blocked4_atomic>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // GFX1250-LABEL: @get_num_programs_multi_cta
  tt.func private @get_num_programs_multi_cta() -> (i32, i32, i32) {
    // GFX1250-DAG: [[NUM_CTAS:%.*]] = llvm.mlir.constant(2 : i32)
    // GFX1250-DAG: [[AXIS_X:%.*]] = llvm.mlir.constant(0 : i32)
    // GFX1250-DAG: [[GROUPS_X:%.*]] = llvm.call @__ockl_get_num_groups([[AXIS_X]])
    // GFX1250-DAG: [[GROUPS_X32:%.*]] = llvm.trunc [[GROUPS_X]] : i64 to i32
    // GFX1250-DAG: [[GRID_X:%.*]] = llvm.trunc [[GROUPS_X32]] : i32 to i32
    // GFX1250: [[X:%.*]] = llvm.udiv [[GRID_X]], [[NUM_CTAS]] : i32
    // GFX1250-NOT: llvm.udiv
    // GFX1250: llvm.insertvalue [[X]], %{{.*}}[0]
    // GFX1250-NOT: llvm.insertvalue [[X]],
    // GFX1250: llvm.return
    %x = tt.get_num_programs x : i32
    %y = tt.get_num_programs y : i32
    %z = tt.get_num_programs z : i32
    tt.return %x, %y, %z : i32, i32, i32
  }
}

// -----

// Make sure there is no rocdl.grid.dim.* generated when global_scratch_memory_size is 0.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.global_scratch_memory_size = 0 : i32, ttg.global_scratch_memory_alignment = 1 : i32} {
  // CHECK-LABEL: @test_call_zero_scratch_no_grid_ops
  // CHECK-NOT: rocdl.grid.dim
  // CHECK: llvm.call @callee_zero_scratch
  // CHECK: llvm.func internal @callee_zero_scratch
  // CHECK-SAME: ws_num_warps = 4 : i32
  // CHECK-SAME: passthrough = ["noinline", "convergent"]
  tt.func public @test_call_zero_scratch_no_grid_ops() attributes {noinline = false} {
    tt.call @callee_zero_scratch() : () -> ()
    tt.return
  }
  tt.func private @callee_zero_scratch() attributes {noinline = true} {
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @shared_memory_pointers
  tt.func @shared_memory_pointers(%ptrs: tensor<512x!tt.ptr<i32>, #blocked>, %out: tensor<512x!tt.ptr<i32>, #blocked>) {
    %offsets = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32, #blocked>
    %half = arith.constant dense<256> : tensor<512xi32, #blocked>
    %indices = arith.xori %offsets, %half : tensor<512xi32, #blocked>
    // COMMON: llvm.ptrtoint
    %alloc = ttg.local_alloc %ptrs : (tensor<512x!tt.ptr<i32>, #blocked>) -> !ttg.memdesc<512x!tt.ptr<i32>, #shared, #smem, mutable>
    // COMMON: llvm.store {{.*}} : vector<2xi64>, !llvm.ptr<3>
    // COMMON: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xi64>
    // COMMON: llvm.inttoptr {{.*}} : vector<2xi64> to vector<2x!llvm.ptr<1>>
    %loaded = ttg.local_load %alloc : !ttg.memdesc<512x!tt.ptr<i32>, #shared, #smem, mutable> -> tensor<512x!tt.ptr<i32>, #blocked>
    %values = tt.load %loaded : tensor<512x!tt.ptr<i32>, #blocked>
    ttg.local_store %loaded, %alloc : tensor<512x!tt.ptr<i32>, #blocked> -> !ttg.memdesc<512x!tt.ptr<i32>, #shared, #smem, mutable>
    // COMMON: llvm.store {{.*}} : vector<2xi64>, !llvm.ptr<3>
    // COMMON: llvm.load {{.*}} : !llvm.ptr<3> -> i64
    // COMMON: llvm.inttoptr {{.*}} : i64 to !llvm.ptr<1>
    %gathered = ttg.local_gather %alloc[%indices] {axis = 0 : i32} : !ttg.memdesc<512x!tt.ptr<i32>, #shared, #smem, mutable>, tensor<512xi32, #blocked> -> tensor<512x!tt.ptr<i32>, #blocked>
    %other = tt.load %gathered : tensor<512x!tt.ptr<i32>, #blocked>
    // COMMON: llvm.ptrtoint {{.*}} : !llvm.ptr<1> to i64
    // COMMON: llvm.store {{.*}} : i64, !llvm.ptr<3>
    ttg.local_scatter %alloc[%indices], %gathered {axis = 0 : i32} : !ttg.memdesc<512x!tt.ptr<i32>, #shared, #smem, mutable>, tensor<512xi32, #blocked>, tensor<512x!tt.ptr<i32>, #blocked>
    %sum = arith.addi %values, %other : tensor<512xi32, #blocked>
    tt.store %out, %sum : tensor<512x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----

#histInput = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @histogram_masked_two_warps
  tt.func private @histogram_masked_two_warps(%src: tensor<128xi32, #histInput>, %mask: tensor<128xi1, #histInput>) -> tensor<1xi32, #histInput> {
    // COMMON: %[[PRED:.*]] = llvm.and %{{.*}}, %{{.*}} : i1
    // COMMON: %[[BALLOT:.*]] = rocdl.ballot %[[PRED]]{{.*}}i64
    // COMMON: %[[POPCOUNT:.*]] = {{.*}}ctpop{{.*}}%[[BALLOT]]{{.*}}i64
    // COMMON: llvm.trunc %[[POPCOUNT]] : i64 to i32
    // COMMON-NOT: llvm.atomicrmw
    // COMMON: llvm.store {{.*}}!llvm.ptr<3>
    // COMMON: rocdl.s.barrier
    // COMMON-NOT: llvm.atomicrmw
    // COMMON: llvm.load {{.*}}!llvm.ptr<3>
    // COMMON: rocdl.update.dpp
    // COMMON: llvm.add
    // COMMON-NOT: llvm.atomicrmw
    // COMMON: llvm.return
    %hist = tt.histogram %src, %mask : tensor<128xi32, #histInput> -> tensor<1xi32, #histInput>
    tt.return %hist : tensor<1xi32, #histInput>
  }
}

// -----

#histInput = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#histResult = #ttg.linear<{register = [], lane = [[0], [0], [0], [0], [1], [0]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @histogram_one_warp_nondefault_result
  // COMMON-NOT: {{llvm.atomicrmw|rocdl.s.barrier|llvm.load|llvm.store}}
  // COMMON: rocdl.ballot {{.*}}i64
  // COMMON: ctpop
  // COMMON: llvm.trunc {{.*}} : i64 to i32
  // COMMON-NOT: {{llvm.atomicrmw|rocdl.s.barrier|llvm.load|llvm.store}}
  // COMMON: llvm.select
  // COMMON-NOT: {{llvm.atomicrmw|rocdl.s.barrier|llvm.load|llvm.store}}
  // COMMON: llvm.return
  tt.func private @histogram_one_warp_nondefault_result(%src: tensor<128xi32, #histInput>, %mask: tensor<128xi1, #histInput>) -> tensor<2xi32, #histResult> {
    %hist = tt.histogram %src, %mask : tensor<128xi32, #histInput> -> tensor<2xi32, #histResult>
    tt.return %hist : tensor<2xi32, #histResult>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @assert_tensor
  // Print in divergent control flow, then trap after a uniform barrier.
  // COMMON: llvm.cond_br %[[FAILED:.*]], ^[[PRINT:.*]], ^[[JOIN:.*]]
  // COMMON: ^[[PRINT]]:
  // COMMON-NOT: rocdl.s.barrier
  // COMMON-NOT: s_trap
  // COMMON: llvm.call @__triton_assert_fail
  // COMMON-NEXT: llvm.br ^[[JOIN]]
  // COMMON: ^[[JOIN]]:
  // COMMON-NEXT: rocdl.s.barrier
  // COMMON-NEXT: llvm.cond_br %[[FAILED]], ^[[TRAP:.*]], ^[[EXIT:.*]]
  // COMMON: ^[[TRAP]]:
  // COMMON-NEXT: llvm.inline_asm {{.*}} "s_trap 2"
  // COMMON-NEXT: llvm.br ^[[EXIT]]
  tt.func public @assert_tensor(%arg0: tensor<256xi1, #blocked>) {
    tt.assert %arg0, "assert text" : tensor<256xi1, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // COMMON-LABEL: @assert_scalar
  // Print in divergent control flow, then trap after a uniform barrier.
  // COMMON: llvm.cond_br %[[FAILED:.*]], ^[[PRINT:.*]], ^[[JOIN:.*]]
  // COMMON: ^[[PRINT]]:
  // COMMON-NOT: rocdl.s.barrier
  // COMMON-NOT: s_trap
  // COMMON: llvm.call @__triton_assert_fail
  // COMMON-NEXT: llvm.br ^[[JOIN]]
  // COMMON: ^[[JOIN]]:
  // COMMON-NEXT: rocdl.s.barrier
  // COMMON-NEXT: llvm.cond_br %[[FAILED]], ^[[TRAP:.*]], ^[[EXIT:.*]]
  // COMMON: ^[[TRAP]]:
  // COMMON-NEXT: llvm.inline_asm {{.*}} "s_trap 2"
  // COMMON-NEXT: llvm.br ^[[EXIT]]
  tt.func public @assert_scalar(%arg0: i1) {
    tt.assert %arg0, "assert text" : i1
    tt.return
  }
}

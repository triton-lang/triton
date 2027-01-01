// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory -test-print-membar | FileCheck %s --check-prefixes=CHECK,COMMON
// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory -test-print-membar -test-print-membar | FileCheck %s --check-prefixes=CHECK,COMMON
// RUN: triton-opt %s -split-input-file -test-tritonamdgpu-membar | FileCheck %s --check-prefixes=FLOW,FLOW-SCF,COMMON
// RUN: triton-opt %s -split-input-file --convert-scf-to-cf -test-tritonamdgpu-membar | FileCheck %s --check-prefixes=FLOW,FLOW-CF,COMMON

#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A_SHARED = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @async_store_wait
tt.func @async_store_wait(%arg: tensor<32x16xf16, #AL>) {
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<32x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: async_tma_store_wait
  ttng.async_tma_store_wait {pendings = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_store
  ttg.local_store %arg, %alloc : tensor<32x16xf16, #AL> -> !ttg.memdesc<32x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @warpgroup_wait_followed_by_cta_barrier
tt.func @warpgroup_wait_followed_by_cta_barrier(%acc: tensor<256xf32, #blocked>, %value: i32) {
  %c1 = arith.constant 1 : i32
  // CHECK: ttng.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK-NEXT: arith.addi
  // CHECK-NEXT: ttg.barrier local
  %wait = ttng.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<256xf32, #blocked>
  %next = arith.addi %value, %c1 : i32
  ttg.barrier local
  tt.return
}

// CHECK-LABEL: @warpgroup_wait_followed_by_barrier_expect
tt.func @warpgroup_wait_followed_by_barrier_expect(%acc: tensor<256xf32, #blocked>, %value: i32) {
  %true = arith.constant true
  %c1 = arith.constant 1 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
  // CHECK: ttng.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK-NEXT: arith.addi
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  %wait = ttng.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<256xf32, #blocked>
  %next = arith.addi %value, %c1 : i32
  ttng.barrier_expect %barrier, 8, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
  tt.return
}

// Independent global reads can overlap other warp groups finishing their shared reads.
// CHECK-LABEL: @warpgroup_wait_before_memory_effect
tt.func @warpgroup_wait_before_memory_effect(%acc: tensor<256xf32, #blocked>, %src: !tt.ptr<i32>) -> i32 {
  %allocation = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
  // CHECK: ttng.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK-NEXT: {{.*}} = tt.load
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_store
  %wait = ttng.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<256xf32, #blocked>
  %value = tt.load %src : !tt.ptr<i32>
  ttg.local_store %wait, %allocation : tensor<256xf32, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
  ttg.barrier local
  tt.return %value : i32
}

// CHECK-LABEL: @warpgroup_wait_before_barrier_invalidation
tt.func @warpgroup_wait_before_barrier_invalidation(%acc: tensor<256xf32, #blocked>) {
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
  // CHECK: ttng.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  %wait = ttng.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<256xf32, #blocked>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #shared, #smem, mutable>
  tt.return
}
}

// -----

#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#load = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#tma_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @wait_then_arrive_barrier
tt.func @wait_then_arrive_barrier(%phase: i32) {
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  ttng.wait_barrier %barrier, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// CHECK-LABEL: @arrive_then_wait_barrier
tt.func @arrive_then_wait_barrier() {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_commit
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %barrier, 0, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.tc_gen5_commit %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// A wait does not publish unrelated shared writes.
// CHECK-LABEL: @waits_preserve_shared_writes
tt.func @waits_preserve_shared_writes(%data: tensor<128xi32, #blocked>) -> tensor<128xi32, #load> {
  %c0 = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttg.local_alloc %{{.*}}
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_load
  %mem = ttg.local_alloc %data : (tensor<128xi32, #blocked>) -> !ttg.memdesc<128xi32, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %result = ttg.local_load %mem : !ttg.memdesc<128xi32, #barrier_shared, #smem, mutable> -> tensor<128xi32, #load>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return %result : tensor<128xi32, #load>
}

// The TMA issuer can differ from the thread that observed the signal.
// CHECK-LABEL: @sync_restrict_acquire_before_tma
tt.func private @sync_restrict_acquire_before_tma(%desc: !tt.tensordesc<16x64xf16, #tma_shared>, %mem: !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>) {
  %c0 = arith.constant 0 : i32
  // CHECK: ttng.fence_sync_restrict async_acquire
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_local_to_global
  ttng.fence_sync_restrict async_acquire
  %tma_token_1 = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %mem : !tt.tensordesc<16x64xf16, #tma_shared>, !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
  tt.return
}

// A read-only release leaves the earlier shared write pending.
// CHECK-LABEL: @sync_restrict_read_keeps_payload_hazard
tt.func @sync_restrict_read_keeps_payload_hazard(%data: tensor<128xi32, #blocked>) -> tensor<128xi32, #load> {
  // CHECK: ttg.local_alloc
  // CHECK-NEXT: ttng.fence_sync_restrict async_release_read
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: {{.*}} = ttg.local_load
  %mem = ttg.local_alloc %data : (tensor<128xi32, #blocked>) -> !ttg.memdesc<128xi32, #barrier_shared, #smem, mutable>
  ttng.fence_sync_restrict async_release_read
  %result = ttg.local_load %mem : !ttg.memdesc<128xi32, #barrier_shared, #smem, mutable> -> tensor<128xi32, #load>
  tt.return %result : tensor<128xi32, #load>
}

// CHECK-LABEL: @clc_then_wait
tt.func @clc_then_wait(%desc: !tt.tensordesc<16x64xf16, #tma_shared>) -> i128 {
  %c0 = arith.constant 0 : i32
  %true = arith.constant true
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %response = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable>
  %payload = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.init_barrier %barrier, 2 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %barrier, 2064, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.tc_gen5_commit
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.clc_try_cancel
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: {{.*}}ttng.clc_load_result
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  ttng.tc_gen5_commit %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %payload, %barrier, %true : !tt.tensordesc<16x64xf16, #tma_shared>, !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.clc_try_cancel %response, %barrier : !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable>, !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 deps %response, %payload : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>, !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable>, !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  %result = ttng.clc_load_result %response : !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable> -> i128
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return %result : i128
}

// CHECK-LABEL: @async_copy_arrive_then_wait_barrier
tt.func @async_copy_arrive_then_wait_barrier() {
  %phase = arith.constant 0 : i32
  %true = arith.constant true
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_copy_mbarrier_arrive
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  // Expect contributes one arrival, followed by one async arrival per thread.
  ttng.init_barrier %barrier, 129 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %barrier, 0, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.async_copy_mbarrier_arrive %barrier {noIncrement} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// CHECK-LABEL: @incrementing_arrive_before_tma
tt.func @incrementing_arrive_before_tma(%desc: !tt.tensordesc<16x64xf16, #tma_shared>) {
  %c0 = arith.constant 0 : i32
  %true = arith.constant true
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %payload = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %barrier, 2048, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // Register every thread before the TMA completion can finish this phase.
  // CHECK: ttng.async_copy_mbarrier_arrive
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  ttng.async_copy_mbarrier_arrive %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %payload, %barrier, %true : !tt.tensordesc<16x64xf16, #tma_shared>, !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 deps %payload : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>, !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// CHECK-LABEL: @incrementing_async_copy_arrive_then_wait_barrier
tt.func @incrementing_async_copy_arrive_then_wait_barrier() {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // Polling phase 0 may overlap phase-1 registration; completing phase 1 may not.
  // CHECK: ttng.async_copy_mbarrier_arrive
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  ttng.async_copy_mbarrier_arrive %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// Distinct descriptors of the same barrier need no extra rendezvous.
// CHECK-LABEL: @arrive_then_wait_barrier_alias
tt.func @arrive_then_wait_barrier_alias() {
  %phase = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %alias = ttg.memdesc_subslice %barrier [0] : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %alias, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// CHECK-LABEL: @arrive_then_wait_nested
tt.func @arrive_then_wait_nested(%pred: i1) {
  %phase = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: cf.cond_br {{.*}}, ^[[WAIT_ARM:bb[0-9]+]], ^[[WAIT_JOIN:bb[0-9]+]]
  // CHECK: ^[[WAIT_ARM]]:
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: cf.br ^[[WAIT_JOIN]]
  scf.if %pred {
    ttng.wait_barrier %barrier, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  }
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// Batched expects use thread zero; invalidation can use another elected lane.
// The second expect must preserve the first barrier's pending write.
// CHECK-LABEL: @batched_expect_preserves_earlier_barrier
tt.func @batched_expect_preserves_earlier_barrier() {
  %true = arith.constant true
  %a = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %b = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.init_barrier [[A:%.*]], 1
  // CHECK-NEXT: ttng.init_barrier [[B:%.*]], 1
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect [[A]], 0,
  // CHECK-NEXT: ttng.barrier_expect [[B]], 0,
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier [[A]]
  // CHECK-NEXT: ttng.inval_barrier [[B]]
  ttng.init_barrier %a, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %b, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %a, 0, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %b, 0, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %a : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %b : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 18944 : i32} {
// An async-proxy read of one stage does not conflict with a generic-proxy write
// to a disjoint stage. The store wait still synchronizes subsequent accesses.
// CHECK-LABEL: @tma_store_disjoint_footprints
tt.func @tma_store_disjoint_footprints(%desc: !tt.tensordesc<64x64xf16, #shared>, %input: tensor<64x64xf16, #blocked>) -> tensor<64x64xf16, #blocked> {
  %c0 = arith.constant 0 : i32
  %allocation = ttg.local_alloc : () -> !ttg.memdesc<3x64x64xf16, #shared, #ttg.shared_memory, mutable>
  %low = ttg.memdesc_index %allocation[%c0] : !ttg.memdesc<3x64x64xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  %prefix = ttg.memdesc_subslice %allocation [2, 0, 0] : !ttg.memdesc<3x64x64xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<1x64x64xf16, #shared, #ttg.shared_memory, mutable, 3x64x64>
  %high = ttg.memdesc_index %prefix[%c0] : !ttg.memdesc<1x64x64xf16, #shared, #ttg.shared_memory, mutable, 3x64x64> -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  ttg.local_store %input, %low : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  ttg.barrier local
  ttng.fence_async_shared {bCluster = false}
  // CHECK: ttng.async_tma_copy_local_to_global
  // CHECK-NEXT: ttg.local_store
  // CHECK-NEXT: ttng.async_tma_store_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: {{.*}} = ttg.local_load
  %tma_token_2 = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %low : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  ttg.local_store %input, %high : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.async_tma_store_wait {pendings = 0 : i32}
  %output = ttg.local_load %high : !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable> -> tensor<64x64xf16, #blocked>
  tt.return %output : tensor<64x64xf16, #blocked>
}

// CHECK-LABEL: tma_special_cases
tt.func @tma_special_cases(%arg1: !tt.tensordesc<256x64xf16, #shared>, %arg2: !tt.tensordesc<1x64xf16, #shared>) -> (tensor<256x64xf16, #blocked>){
  %true = arith.constant 1 : i1
  %cx = arith.constant dense<1> : tensor<32xi32>
  %c0 = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  %gather_alloc = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, #shared, #ttg.shared_memory, mutable>
  //      CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.init_barrier
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.async_tma_copy_global_to_local %arg1[%c0, %c0] %alloc, %barrier, %true : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.wait_barrier
  ttng.async_tma_copy_global_to_local %arg1[%c0, %c0] %alloc, %barrier, %true : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: ttg.local_load
  %t = ttg.local_load %alloc : !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable> -> tensor<256x64xf16, #blocked>

  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.async_tma_copy_global_to_local %arg1[%c0, %c0] %alloc, %barrier, %true : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: memdesc_subslice
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_tma_gather
  // CHECK-NEXT: ttng.wait_barrier
  %view = ttg.memdesc_subslice %gather_alloc [0, 0]  : !ttg.memdesc<32x64xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<32x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.async_tma_gather %arg2[%cx, %c0] %view, %barrier, %true : !tt.tensordesc<1x64xf16, #shared>, tensor<32xi32>, i32, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>, !ttg.memdesc<32x64xf16, #shared, #ttg.shared_memory, mutable>, i1
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  // CHECK-NEXT: ttng.inval_barrier
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  tt.return %t : tensor<256x64xf16, #blocked>
}
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 18944 : i32} {
// CHECK-LABEL: tma_special_cases_cf
tt.func @tma_special_cases_cf(%arg1: !tt.tensordesc<256x64xf16, #shared>, %i1 : i1, %arg2: tensor<256x64xf16, #blocked>) -> (tensor<256x64xf16, #blocked>){
  %true = arith.constant 1 : i1
  %c0 = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  // CHECK: cf.cond_br
  scf.if %i1 {
    //  CHECK-NOT: ttg.barrier local
    //      CHECK: ttng.async_tma_copy_global_to_local
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.barrier_expect
    // CHECK-NEXT: ttng.wait_barrier
    // CHECK-NEXT: cf.br
    ttng.async_tma_copy_global_to_local %arg1[%c0, %c0] %alloc, %barrier, %true : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
    ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
    ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  } else {
    //  CHECK-NOT: ttg.barrier
    //      CHECK: ttg.local_store
    // CHECK-NEXT: ttg.barrier warp local
    // CHECK-NEXT: cf.br
    ttg.local_store %arg2, %alloc : tensor<256x64xf16, #blocked> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  }
  //  CHECK-NOT: ttg.barrier
  //      CHECK: ttg.local_load
  %t = ttg.local_load %alloc : !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable> -> tensor<256x64xf16, #blocked>
  tt.return %t : tensor<256x64xf16, #blocked>
}
}

// -----

// CHECK-LABEL: tmem_copy_after_alloc
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
module attributes {"ttg.num-warps" = 4 : i32} {
  tt.func @tmem_copy_after_alloc(%arg0: tensor<128x16xf8E4M3FN, #blocked>) {
    %phase = arith.constant 0 : i32
    %done = ttg.local_alloc : () -> !barrier
    // CHECK: ttng.init_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.tc_gen5_commit
    ttng.init_barrier %done, 2 : !barrier
    ttng.tc_gen5_commit %done : !barrier
    // CHECK: local_alloc
    %0 = ttg.local_alloc %arg0 {allocation.offset = 53248 : i32} : (tensor<128x16xf8E4M3FN, #blocked>) -> !ttg.memdesc<128x16xf8E4M3FN, #shared, #smem>
    // CHECK: tmem_alloc
    %1 = ttng.tmem_alloc  {tensor_memory_col_offset = 256 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x16xf8E4M3FN, #tmem_scales, #ttng.tensor_memory, mutable>
    ttng.fence_async_shared {bCluster = false}
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttng.tmem_copy
    // CHECK-NEXT: ttng.tc_gen5_commit
    ttng.tmem_copy %0, %1 : !ttg.memdesc<128x16xf8E4M3FN, #shared, #smem>, !ttg.memdesc<128x16xf8E4M3FN, #tmem_scales, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_commit %done : !barrier
    ttng.wait_barrier %done, %phase deps %0, %1 : !barrier, !ttg.memdesc<128x16xf8E4M3FN, #shared, #smem>, !ttg.memdesc<128x16xf8E4M3FN, #tmem_scales, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
  // CHECK-LABEL: @unused_integer_atomic_adds
  tt.func @unused_integer_atomic_adds(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>,
      %mask: tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked> {
    %zero = arith.constant dense<0> : tensor<128xi32, #blocked>
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: ttg.local_store
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_load
    ttg.local_store %zero, %shared : tensor<128xi32, #blocked> -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    %first = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %second = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values, %mask {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked>
    %third = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %final = ttg.local_load %shared : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> tensor<128xi32, #blocked>
    tt.return %final : tensor<128xi32, #blocked>
  }

  // CHECK-LABEL: @first_atomic_result_used
  tt.func @first_atomic_result_used(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked> {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    %first = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %second = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return %first : tensor<128xi32, #blocked>
  }

  // CHECK-LABEL: @second_atomic_result_used
  tt.func @second_atomic_result_used(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked> {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    %first = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %second = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return %second : tensor<128xi32, #blocked>
  }

  // CHECK-LABEL: @unused_commutative_integer_atomics
  tt.func @unused_commutative_integer_atomics(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw and
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw and
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw or
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw or
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw xor
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw xor
    // CHECK-NEXT: ttg.barrier local
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw max
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw max
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw min
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw min
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw umax
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw umax
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw umin
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw umin
    %and0 = ttg.local_atomic_scatter_rmw and, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %and1 = ttg.local_atomic_scatter_rmw and, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %or0 = ttg.local_atomic_scatter_rmw or, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %or1 = ttg.local_atomic_scatter_rmw or, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %xor0 = ttg.local_atomic_scatter_rmw xor, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %xor1 = ttg.local_atomic_scatter_rmw xor, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %max0 = ttg.local_atomic_scatter_rmw max, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %max1 = ttg.local_atomic_scatter_rmw max, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %min0 = ttg.local_atomic_scatter_rmw min, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %min1 = ttg.local_atomic_scatter_rmw min, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %umax0 = ttg.local_atomic_scatter_rmw umax, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %umax1 = ttg.local_atomic_scatter_rmw umax, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %umin0 = ttg.local_atomic_scatter_rmw umin, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %umin1 = ttg.local_atomic_scatter_rmw umin, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @unused_mixed_integer_atomics
  tt.func @unused_mixed_integer_atomics(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw max
    %add = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %max = ttg.local_atomic_scatter_rmw max, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @unused_atomic_exchanges
  tt.func @unused_atomic_exchanges(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw exch
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw exch
    %first = ttg.local_atomic_scatter_rmw exch, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %second = ttg.local_atomic_scatter_rmw exch, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @unused_mixed_width_integer_atomic_adds
  tt.func @unused_mixed_width_integer_atomic_adds(
      %indices32: tensor<128xi32, #blocked>,
      %values32: tensor<128xi32, #blocked>,
      %indices64: tensor<64xi32, #blocked>,
      %values64: tensor<64xi64, #blocked>) {
    %shared32 = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    %shared64 = ttg.memdesc_reinterpret %shared32 : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> !ttg.memdesc<64xi64, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    %narrow = ttg.local_atomic_scatter_rmw add, %shared32[%indices32], %values32 {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %wide = ttg.local_atomic_scatter_rmw add, %shared64[%indices64], %values64 {axis = 0 : i32} : (!ttg.memdesc<64xi64, #shared, #smem, mutable>, tensor<64xi64, #blocked>, tensor<64xi32, #blocked>) -> tensor<64xi64, #blocked>
    tt.return
  }

  // CHECK-LABEL: @unused_floating_atomic_adds
  tt.func @unused_floating_atomic_adds(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xf32, #blocked>) {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw fadd
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw fadd
    %first = ttg.local_atomic_scatter_rmw fadd, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xf32, #shared, #smem, mutable>, tensor<128xf32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xf32, #blocked>
    %second = ttg.local_atomic_scatter_rmw fadd, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xf32, #shared, #smem, mutable>, tensor<128xf32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xf32, #blocked>
    tt.return
  }
}

// -----

#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#cols = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // The conversion reuses capture storage. The second launch rendezvous
  // completes capture reads before the conversion starts writing its scratch.
  // CHECK-LABEL: @capture_scratch_reused_in_default
  tt.func @capture_scratch_reused_in_default(%ptr: !tt.ptr<i32>, %input: tensor<16x16xf32, #rows>) -> tensor<16x16xf32, #cols> {
    // CHECK: ttg.warp_specialize{{.*}}allocation.offset = [[CAPTURE:[0-9]+]]
    %result = ttg.warp_specialize(%ptr)
    default {
      // CHECK-NEXT: default {
      // CHECK-NEXT: {{.*}} = ttg.convert_layout{{.*}}allocation.offset = [[CAPTURE]]
      %converted = ttg.convert_layout %input : tensor<16x16xf32, #rows> -> tensor<16x16xf32, #cols>
      ttg.warp_yield %converted : tensor<16x16xf32, #cols>
    }
    partition0(%address: !tt.ptr<i32>) num_warps(4) {
      %value = tt.load %address : !tt.ptr<i32>
      ttg.warp_return
    } : (!tt.ptr<i32>) -> tensor<16x16xf32, #cols>
    tt.return %result : tensor<16x16xf32, #cols>
  }
}

// -----

// Private functions model callable Gluon helpers. Their barrier arguments are
// initialized by callers; waits may complete groups issued by those callers.
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#cols = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
!barrier = !ttg.memdesc<1xi64, #bar, #ttg.shared_memory, mutable>
!ptrs = tensor<128x!tt.ptr<i32>, #blocked>
!values = tensor<128xi32, #blocked>
!slot = !ttg.memdesc<128xi32, #bar, #ttg.shared_memory, mutable>
!row_tile = tensor<16x16xf32, #rows>
!col_tile = tensor<16x16xf32, #cols>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @write_slot(%slot: !slot, %input: !values) attributes {noinline = true} {
    ttg.local_store %input, %slot : !values -> !slot
    tt.return
  }

  // The callee writes only the second slot in the caller's frame.
  // Its entry is disjoint from the first store. Its exit conflicts with the gather.
  // COMMON-LABEL: @caller_owned_slots
  // COMMON: ttg.local_store
  // COMMON-NEXT: tt.call @write_slot
  // COMMON-NEXT: ttg.barrier local
  // COMMON-NEXT: {{.*}} = ttg.local_gather
  tt.func @caller_owned_slots(%input: !values, %indices: !values) -> (!values, !values) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %slots = ttg.local_alloc : () -> !ttg.memdesc<2x128xi32, #bar, #ttg.shared_memory, mutable>
    %first = ttg.memdesc_index %slots[%c0] : !ttg.memdesc<2x128xi32, #bar, #ttg.shared_memory, mutable> -> !slot
    %second = ttg.memdesc_index %slots[%c1] : !ttg.memdesc<2x128xi32, #bar, #ttg.shared_memory, mutable> -> !slot
    ttg.local_store %input, %first : !values -> !slot
    tt.call @write_slot(%second, %input) : (!slot, !values) -> ()
    %gather = ttg.local_gather %second[%indices] {axis = 0 : i32} : !slot, !values -> !values
    %load = ttg.local_load %first : !slot -> !values
    tt.return %gather, %load : !values, !values
  }

  // Counter waits do not require known allocation origins.
  // CHECK-LABEL: @consecutive_waits_argument
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: tt.return
  tt.func private @consecutive_waits_argument(%barrier: !barrier, %phase: i32) {
    ttng.wait_barrier %barrier, %phase : !barrier
    ttng.wait_barrier %barrier, %phase : !barrier
    tt.return
  }

  // Same-thread publications share one rendezvous even with pure work and
  // runtime predicates between them. Each barrier starts with count one.
  // CHECK-LABEL: @same_thread_publications
  tt.func private @same_thread_publications(%ptr: !tt.ptr<i32>, %first: !barrier, %second: !barrier, %pred: i1) -> i32 {
    // CHECK: tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: arith.addi
    // CHECK-NEXT: ttng.barrier_expect
    %value = tt.load %ptr : !tt.ptr<i32>
    ttng.arrive_barrier %first, 1, %pred : !barrier
    %twice = arith.addi %value, %value : i32
    ttng.barrier_expect %second, 0, %pred : !barrier
    tt.return %twice : i32
  }

  // An ordinary call keeps the same lane issuing all three arrivals.
  // CHECK-LABEL: @callee_thread_publication
  tt.func private @callee_thread_publication(%done: !barrier) attributes {noinline = true} {
    // CHECK: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // CHECK-LABEL: @call_thread_publications
  tt.func private @call_thread_publications(%first: !barrier, %second: !barrier, %third: !barrier) {
    // CHECK: ttng.arrive_barrier
    // CHECK-NEXT: tt.call @callee_thread_publication
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttng.arrive_barrier %first, 1 : !barrier
    tt.call @callee_thread_publication(%second) : (!barrier) -> ()
    ttng.arrive_barrier %third, 1 : !barrier
    tt.return
  }

  // CFG cleanup can merge a warp-restricted tensor store with the same store
  // on a uniform path. That path must finish its wait before entering the body.
  // CHECK-LABEL: @guarded_and_uniform_store
  // CHECK: cf.cond_br {{.*}}, ^[[ORDINARY:bb[0-9]+]], ^[[SPLIT:bb[0-9]+]]
  // CHECK: ^[[ORDINARY]]:
  // CHECK-NEXT: ttg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: cf.br ^[[STORE:bb[0-9]+]](
  // CHECK: ^[[STORE]](%[[VALUE:.*]]: tensor<32xi32, {{.*}}>):
  // CHECK-NEXT: tt.store {{.*}}, %[[VALUE]]
  // CHECK: ^[[SPLIT]]:
  // CHECK: cf.cond_br {{.*}}, ^[[STORE]](
  tt.func @guarded_and_uniform_store(%cond: i1, %ptrs: tensor<32x!tt.ptr<i32>, #blocked>, %a: tensor<32xi32, #blocked>, %b: tensor<32xi32, #blocked>) {
    cf.cond_br %cond, ^ordinary, ^split
  ^ordinary:
    ttg.async_wait {num = 0 : i32}
    cf.br ^store(%b : tensor<32xi32, #blocked>)
  ^store(%value: tensor<32xi32, #blocked>):
    tt.store %ptrs, %value : tensor<32x!tt.ptr<i32>, #blocked>
    cf.br ^exit
  ^split:
    %warp = ttg.thread_predicate <3>
    cf.cond_br %warp, ^store(%a : tensor<32xi32, #blocked>), ^exit
  ^exit:
    tt.return
  }

  // Reads need completion before handing storage back, just as writes need
  // publication before handing their results to another partition.
  // CHECK-LABEL: @global_reads_and_writes
  tt.func private @global_reads_and_writes(%src: !ptrs, %dst: !ptrs, %read_done: !barrier, %write_done: !barrier) {
    // CHECK: tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.store
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    %value = tt.load %src : !ptrs
    ttng.arrive_barrier %read_done, 1 : !barrier
    tt.store %dst, %value : !ptrs
    ttng.arrive_barrier %write_done, 1 : !barrier
    tt.return
  }

  // A summary containing a general effect already includes global-read events.
  // Both waits share one rendezvous before the load.
  // FLOW-LABEL: @full_and_readonly_completions_in_loop
  // FLOW: ttg.barrier local
  // FLOW-NEXT: {{.*}} = tt.load
  // FLOW-NEXT: tt.store
  tt.func @full_and_readonly_completions_in_loop(%n: i32, %m: i32, %src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %wait_reads: i1) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    tt.store %dst, %zero : !tt.ptr<i32>
    scf.for %i = %zero to %n step %one : i32 {
      %wait = arith.cmpi slt, %i, %m : i32
      scf.if %wait {
        scf.for %j = %zero to %i step %one : i32 {
          ttng.async_tma_store_wait {pendings = 0 : i32}
        }
        scf.if %wait_reads {
          ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
        }
      }
      %v = tt.load %src : !tt.ptr<i32>
      tt.store %dst, %v : !tt.ptr<i32>
    }
    tt.return
  }

  // Every thread must finish the wait before lane zero of the guarded warp signals.
  // CHECK-LABEL: @wait_before_guarded_notification
  // FLOW-LABEL: @wait_before_guarded_notification
  // FLOW: ttng.wait_barrier
  // FLOW-NEXT: {{.*}} = ttg.thread_predicate
  // FLOW-NEXT: ttg.barrier local
  // FLOW-SCF-NEXT: scf.if
  // FLOW-CF-NEXT: cf.cond_br
  // FLOW-NOT: ttg.barrier
  // FLOW: tt.atomic_rmw exch, relaxed
  tt.func private @wait_before_guarded_notification(%ready: !barrier, %phase: i32, %flag: !tt.ptr<i32>) {
    %one = arith.constant 1 : i32
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: {{.*}} = ttg.thread_predicate
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.cond_br
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.atomic_rmw exch, relaxed
    ttng.wait_barrier %ready, %phase : !barrier
    %owner = ttg.thread_predicate <3>
    scf.if %owner {
      ttg.warp_scope {
        %old = tt.atomic_rmw exch, relaxed, cta, %flag, %one : (!tt.ptr<i32>, i32) -> i32
        ttg.warp_scope_yield
      }
    }
    tt.return
  }

  // Ordinary payload accesses leave the wait pending until the atomic notification.
  // CHECK-LABEL: @mbarrier_wait_before_global_notification
  tt.func private @mbarrier_wait_before_global_notification(%ready: !barrier, %phase: i32, %src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %flag: !tt.ptr<i32>) {
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NEXT: tt.store
    // CHECK-NEXT: {{.*}} = tt.atomic_load relaxed, cta
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.atomic_store relaxed, cta
    ttng.wait_barrier %ready, %phase : !barrier
    %value = tt.load %src : !tt.ptr<i32>
    tt.store %dst, %value : !tt.ptr<i32>
    %observed = tt.atomic_load relaxed, cta, %flag : (!tt.ptr<i32>) -> i32
    tt.atomic_store relaxed, cta, %flag, %value : !tt.ptr<i32>
    tt.return
  }

  // Publish the global descriptor acquire and the local initialization
  // together, before signaling the counter.
  // CHECK-LABEL: @acquire_before_local_init
  // CHECK: ttng.tensormap_fenceproxy_acquire
  // CHECK-NEXT: ttng.init_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  tt.func @acquire_before_local_init(%desc: !tt.ptr<i8>) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !barrier
    ttng.tensormap_fenceproxy_acquire %desc : !tt.ptr<i8>
    ttng.init_barrier %bar, 1 : !barrier
    ttng.arrive_barrier %bar, 1 : !barrier
    ttng.wait_barrier %bar, %phase : !barrier
    ttng.inval_barrier %bar : !barrier
    tt.return
  }

  // The conversion only touches shared scratch. Its internal rendezvous
  // publishes the descriptor acquire before the global load.
  // CHECK-LABEL: @acquire_before_scratch
  // CHECK: ttng.tensormap_fenceproxy_acquire
  // CHECK-NEXT: {{.*}} = ttg.convert_layout
  // CHECK-NEXT: {{.*}} = tt.load
  tt.func private @acquire_before_scratch(%desc: !tt.ptr<i8>, %src: !tt.ptr<i32>, %input: !row_tile) -> (!col_tile, i32) {
    ttng.tensormap_fenceproxy_acquire %desc : !tt.ptr<i8>
    %converted = ttg.convert_layout %input : !row_tile -> !col_tile
    %value = tt.load %src : !tt.ptr<i32>
    tt.return %converted, %value : !col_tile, i32
  }

  // Publish an external completion before entering the loop, so its first
  // load does not acquire a rendezvous on every iteration.
  // CHECK-LABEL: @completion_before_loop
  tt.func private @completion_before_loop(%desc: !tt.ptr<i8>, %src: !tt.ptr<i32>, %count: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    // CHECK: ttng.tensormap_fenceproxy_acquire
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.br
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.load
    // CHECK-NOT: ttg.barrier
    // CHECK: cf.br
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    ttng.tensormap_fenceproxy_acquire %desc : !tt.ptr<i8>
    %sum = scf.for %i = %zero to %count step %one iter_args(%sum = %zero) -> (i32) : i32 {
      %ptr = tt.addptr %src, %i : !tt.ptr<i32>, i32
      %value = tt.load %ptr : !tt.ptr<i32>
      %next = arith.addi %sum, %value : i32
      scf.yield %next : i32
    }
    tt.return %sum : i32
  }

  // A completion produced inside the loop still needs a rendezvous in each
  // iteration, after the acquire and before its following memory demand.
  // CHECK-LABEL: @completion_inside_loop
  tt.func private @completion_inside_loop(%desc: !tt.ptr<i8>, %src: !tt.ptr<i32>, %count: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    // CHECK: cf.br
    // CHECK-NOT: ttg.barrier
    // CHECK: ttng.tensormap_fenceproxy_acquire
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NOT: ttg.barrier
    // CHECK: cf.br
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    %sum = scf.for %i = %zero to %count step %one iter_args(%sum = %zero) -> (i32) : i32 {
      %ptr = tt.addptr %src, %i : !tt.ptr<i32>, i32
      ttng.tensormap_fenceproxy_acquire %desc : !tt.ptr<i8>
      %value = tt.load %ptr : !tt.ptr<i32>
      %next = arith.addi %sum, %value : i32
      scf.yield %next : i32
    }
    tt.return %sum : i32
  }

  // Shared-copy completion can overlap independent global reads in a loop.
  // Keep its rendezvous at the later publication.
  // CHECK-LABEL: @shared_completion_before_global_loop
  tt.func private @shared_completion_before_global_loop(%src: !tt.ptr<i32>, %count: i32, %done: !barrier) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    // CHECK: ttg.async_wait
    // CHECK-NEXT: cf.br
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.load
    // CHECK-NOT: ttg.barrier
    // CHECK: cf.br
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttg.async_wait {num = 0 : i32}
    %sum = scf.for %i = %zero to %count step %one iter_args(%sum = %zero) -> (i32) : i32 {
      %ptr = tt.addptr %src, %i : !tt.ptr<i32>, i32
      %value = tt.load %ptr : !tt.ptr<i32>
      %next = arith.addi %sum, %value : i32
      scf.yield %next : i32
    }
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return %sum : i32
  }

  // Read-only bulk waits complete shared-source reads; independent global
  // reads can overlap, but publication still waits for every thread.
  // CHECK-LABEL: @readonly_tma_wait_before_global_read
  tt.func private @readonly_tma_wait_before_global_read(%src: !tt.ptr<i32>, %done: !barrier) -> i32 {
    // CHECK: ttng.async_tma_store_wait
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    %value = tt.load %src : !tt.ptr<i32>
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return %value : i32
  }

  // A full bulk wait can publish global writes to a following global read.
  // CHECK-LABEL: @full_tma_wait_before_global_read
  tt.func private @full_tma_wait_before_global_read(%src: !tt.ptr<i32>) -> i32 {
    // CHECK: ttng.async_tma_store_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = tt.load
    ttng.async_tma_store_wait {pendings = 0 : i32}
    %value = tt.load %src : !tt.ptr<i32>
    tt.return %value : i32
  }

  // Each thread can fence its own completed copies before all threads
  // rendezvous for publication.
  // CHECK-LABEL: @async_wait_through_proxy_fence
  tt.func private @async_wait_through_proxy_fence(%done: !barrier) {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttg.async_wait {num = 0 : i32}
    ttng.fence_async_shared {bCluster = false}
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // The fence itself must finish on every thread before one thread publishes.
  // CHECK-LABEL: @proxy_fence_before_publication
  tt.func private @proxy_fence_before_publication(%done: !barrier) {
    // CHECK: ttng.fence_async_shared
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttng.fence_async_shared {bCluster = false}
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // The relaxed signal can be issued by a single thread. Gather the CTA's
  // shared accesses before that thread executes its release fence.
  // CHECK-LABEL: @sync_restrict_release_before_signal
  tt.func private @sync_restrict_release_before_signal(%mem: !slot, %data: !values, %flag: !tt.ptr<i32>, %one: i32) {
    // CHECK: ttg.local_store
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.fence_sync_restrict release
    // CHECK-NEXT: {{.*}} = tt.atomic_rmw add, relaxed
    ttg.local_store %data, %mem : !values -> !slot
    ttng.fence_sync_restrict release
    %old = tt.atomic_rmw add, relaxed, gpu, %flag, %one : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }

  // A wait completes each thread's copies. A cumulative release also
  // needs to observe the copies completed by the other threads.
  // CHECK-LABEL: @sync_restrict_release_after_wait
  tt.func private @sync_restrict_release_after_wait() {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.fence_sync_restrict async_release
    ttg.async_wait {num = 0 : i32}
    ttng.fence_sync_restrict async_release
    tt.return
  }

  // Scratch reads follow the layout conversion's internal barrier.
  // CHECK-LABEL: @sync_restrict_release_after_scratch
  tt.func private @sync_restrict_release_after_scratch(%input: !row_tile) -> !col_tile {
    // CHECK: ttg.convert_layout
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.fence_sync_restrict release
    %converted = ttg.convert_layout %input : !row_tile -> !col_tile
    ttng.fence_sync_restrict release
    tt.return %converted : !col_tile
  }

  // Order shared accesses across the call to the restricted release.
  // CHECK-LABEL: @release_helper
  tt.func private @release_helper() attributes {noinline = true} {
    ttng.fence_sync_restrict async_release
    tt.return
  }

  // CHECK-LABEL: @sync_restrict_release_in_callee
  tt.func private @sync_restrict_release_in_callee(%mem: !slot, %src: !tt.ptr<i32>) -> (!values, i32) {
    // CHECK: tt.load
    // CHECK-NEXT: tt.call @release_helper
    // CHECK-NEXT: {{.*}} = ttg.local_load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.call @release_helper
    %value = tt.load %src : !tt.ptr<i32>
    tt.call @release_helper() : () -> ()
    %data = ttg.local_load %mem : !slot -> !values
    tt.call @release_helper() : () -> ()
    tt.return %data, %value : !values, i32
  }

  // Independent global reads may overlap the acquire. The shared access
  // still needs the acquiring thread's observation.
  // CHECK-LABEL: @sync_restrict_acquire_before_payload
  tt.func private @sync_restrict_acquire_before_payload(%src: !tt.ptr<i32>, %mem: !slot) -> (!values, i32) {
    // CHECK: ttng.fence_sync_restrict acquire
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = ttg.local_load
    ttng.fence_sync_restrict acquire
    %value = tt.load %src : !tt.ptr<i32>
    %payload = ttg.local_load %mem : !slot -> !values
    tt.return %payload, %value : !values, i32
  }

  // Non-cumulative releases run on the reading threads. Defer their
  // rendezvous until the notification, even with a relaxed signal.
  // CHECK-LABEL: @sync_restrict_read_before_signal
  tt.func private @sync_restrict_read_before_signal(%mem: !slot, %flag: !tt.ptr<i32>, %one: i32) -> !values {
    // CHECK: ttg.local_load
    // CHECK-NEXT: ttng.fence_sync_restrict async_release_read
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = tt.atomic_rmw add, relaxed
    %data = ttg.local_load %mem : !slot -> !values
    ttng.fence_sync_restrict async_release_read
    %old = tt.atomic_rmw add, relaxed, gpu, %flag, %one : (!tt.ptr<i32>, i32) -> i32
    tt.return %data : !values
  }

  // The release must finish on every thread before one thread signals,
  // even when no payload is tracked here.
  // CHECK-LABEL: @sync_restrict_read_before_arrival
  tt.func private @sync_restrict_read_before_arrival(%done: !barrier) {
    // CHECK: ttng.fence_sync_restrict async_release_read
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttng.fence_sync_restrict async_release_read
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // Completion-only operations can publish together. The tensormap acquire
  // still requires a rendezvous at kernel return.
  // CHECK-LABEL: @completion_batch_at_return
  tt.func public @completion_batch_at_return(%desc: !tt.ptr<i8>) {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttng.tensormap_fenceproxy_acquire
    // CHECK-NEXT: ttng.async_tma_store_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.return
    ttg.async_wait {num = 0 : i32}
    ttng.tensormap_fenceproxy_acquire %desc : !tt.ptr<i8>
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    tt.return
  }

  // Liveness dependencies and global reads do not consume a shared completion.
  // Keep it pending through the acquire and global load until the payload read.
  // CHECK-LABEL: @completion_before_wait_dependencies
  tt.func private @completion_before_wait_dependencies(%ready: !barrier, %payload: !ttg.memdesc<128xi32, #bar, #ttg.shared_memory, mutable>, %phase: i32, %ptr: !tt.ptr<i32>) -> (i32, !values) {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttng.wait_barrier {{.*}} deps
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.local_load
    ttg.async_wait {num = 0 : i32}
    ttng.wait_barrier %ready, %phase deps %payload : !barrier, !ttg.memdesc<128xi32, #bar, #ttg.shared_memory, mutable>
    %value = tt.load %ptr : !tt.ptr<i32>
    %data = ttg.local_load %payload : !ttg.memdesc<128xi32, #bar, #ttg.shared_memory, mutable> -> !values
    tt.return %value, %data : i32, !values
  }

  // The conversion's interior barrier follows its initial scratch writes.
  // Its final scratch reads also need ordering before the subsequent arrive.
  // CHECK-LABEL: @completion_before_scratch
  tt.func private @completion_before_scratch(%input: !row_tile, %done: !barrier) -> !col_tile {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.convert_layout
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttg.async_wait {num = 0 : i32}
    %converted = ttg.convert_layout %input : !row_tile -> !col_tile
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return %converted : !col_tile
  }

  // Only the path with a pending completion needs to rendezvous.
  // CHECK-LABEL: @completion_through_cfg_join
  tt.func private @completion_through_cfg_join(%pred: i1, %dst: !ptrs, %value: !values) {
    cf.cond_br %pred, ^wait, ^skip
  ^wait:
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.br
    ttg.async_wait {num = 0 : i32}
    cf.br ^join
  ^skip:
    cf.br ^join
  ^join:
    // CHECK-NOT: ttg.barrier local
    // CHECK: tt.store
    tt.store %dst, %value : !ptrs
    tt.return
  }

  // Each barrier starts with count one.
  // CHECK-LABEL: @same_issuer_through_cfg_join
  tt.func private @same_issuer_through_cfg_join(%pred: i1, %first: !barrier, %second: !barrier, %done: !barrier) {
    cf.cond_br %pred, ^first, ^second
  ^first:
    ttng.arrive_barrier %first, 1 : !barrier
    cf.br ^join
  ^second:
    ttng.arrive_barrier %second, 1 : !barrier
    cf.br ^join
  ^join:
    // CHECK: cf.br ^[[JOIN:bb[0-9]+]]
    // CHECK: ^[[JOIN]]:
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // Only the load needs ordering before the common fixed-thread publication.
  // CHECK-LABEL: @mixed_issuers_through_cfg_join
  tt.func private @mixed_issuers_through_cfg_join(%pred: i1, %src: !tt.ptr<i32>, %first: !barrier, %done: !barrier) {
    cf.cond_br %pred, ^read, ^publish
  ^read:
    // CHECK: tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.br
    %value = tt.load %src : !tt.ptr<i32>
    cf.br ^join
  ^publish:
    // CHECK: ttng.arrive_barrier
    // CHECK-NEXT: cf.br
    ttng.arrive_barrier %first, 1 : !barrier
    cf.br ^join
  ^join:
    // CHECK-NOT: ttg.barrier local
    // CHECK: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // The preheader is synchronized, but iteration two follows a global store.
  // The caller initializes the barrier with count two for this two-trip loop.
  // CHECK-LABEL: @release_after_backedge
  tt.func private @release_after_backedge(%done: !barrier, %dst: !ptrs, %value: !values) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    ttg.barrier local
    // CHECK: cf.br ^[[LOOP:bb[0-9]+]]
    cf.br ^loop(%zero : i32)
    // CHECK: ^[[LOOP]](
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
  ^loop(%iteration: i32):
    ttng.arrive_barrier %done, 1 : !barrier
    // CHECK-NEXT: tt.store
    // CHECK-NOT: ttg.barrier
    // CHECK: cf.cond_br
    tt.store %dst, %value : !ptrs
    %next = arith.addi %iteration, %one : i32
    %again = arith.cmpi slt, %next, %two : i32
    cf.cond_br %again, ^loop(%next : i32), ^exit
  ^exit:
    tt.return
  }

  // Capture writes must follow completion, and each partition has its own
  // completion/publication state. The two destination pointers are disjoint.
  // CHECK-LABEL: @partition_scopes
  tt.func @partition_scopes(%default_ptr: !tt.ptr<i32>, %worker_ptr: !tt.ptr<i32>) {
    %one = arith.constant 1 : i32
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.warp_specialize
    ttg.async_wait {num = 0 : i32}
    ttg.warp_specialize(%worker_ptr)
    default {
      // CHECK: default {
      // CHECK-NEXT: ttg.async_wait
      // CHECK-NEXT: ttg.async_wait
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: tt.store
      ttg.async_wait {num = 0 : i32}
      ttg.async_wait {num = 0 : i32}
      tt.store %default_ptr, %one : !tt.ptr<i32>
      ttg.warp_yield
    }
    partition0(%ptr: !tt.ptr<i32>) num_warps(4) {
      %two = arith.constant 2 : i32
      // CHECK: partition0
      // CHECK: ttg.async_wait
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: tt.store
      ttg.async_wait {num = 0 : i32}
      tt.store %ptr, %two : !tt.ptr<i32>
      ttg.warp_return
    } : (!tt.ptr<i32>) -> ()
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#store_layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#payload_layout = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
!barrier = !ttg.memdesc<2xi64, #bar, #ttg.shared_memory, mutable>
!local_flags = !ttg.memdesc<2xi32, #payload_layout, #ttg.shared_memory, mutable>
!peer_flags = !ttg.memdesc<2xi32, #bar, #ttg.shared_memory, mutable>
!updates = tensor<2xi32, #store_layout>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Complete-tx updates commute, and the wait completes both generic stores.
  // CHECK-LABEL: @async_store_payload
  // CHECK: ttng.async_shared_store
  // CHECK-NEXT: ttng.async_shared_store
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: {{.*}}ttg.local_load
  // CHECK-NEXT: {{.*}}ttg.local_load
  tt.func @async_store_payload(%data: tensor<128xi32, #store_layout>) -> tensor<128xi32, #store_layout> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %barrier = ttg.local_alloc : () -> !barrier
    %first = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>
    %second = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>
    ttng.init_barrier %barrier, 1 : !barrier
    ttng.barrier_expect %barrier, 1024, %true : !barrier
    ttng.async_shared_store %data, %first, %barrier : tensor<128xi32, #store_layout> -> !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>, !barrier
    ttng.async_shared_store %data, %second, %barrier : tensor<128xi32, #store_layout> -> !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>, !barrier
    ttng.wait_barrier %barrier, %c0 deps %first, %second : !barrier, !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>, !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>
    %a = ttg.local_load %first : !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable> -> tensor<128xi32, #store_layout>
    %b = ttg.local_load %second : !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable> -> tensor<128xi32, #store_layout>
    %result = arith.addi %a, %b : tensor<128xi32, #store_layout>
    ttng.inval_barrier %barrier : !barrier
    tt.return %result : tensor<128xi32, #store_layout>
  }

  // CHECK-LABEL: @arrive_then_wait_barrier_multicta
  tt.func @arrive_then_wait_barrier_multicta() {
    %phase = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !barrier
    // CHECK: ttng.init_barrier
    // CHECK-NEXT: ttng.cluster_barrier
    // CHECK-NEXT: ttng.arrive_barrier {{.*}} {fromCTA = 0 : i32}
    // CHECK-NEXT: ttng.wait_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.inval_barrier
    ttng.init_barrier %barrier, 1 : !barrier
    ttng.cluster_barrier
    ttng.arrive_barrier %barrier, 1 {fromCTA = 0 : i32} : !barrier
    ttng.wait_barrier %barrier, %phase : !barrier
    ttng.inval_barrier %barrier : !barrier
    tt.return
  }

  // A scatter into a sharded flag array can notify the peer CTA.
  // CHECK-LABEL: @wait_before_peer_shared_atomic
  tt.func @wait_before_peer_shared_atomic() {
    %phase = arith.constant 0 : i32
    %indices = tt.make_range {start = 0 : i32, end = 2 : i32} : !updates
    %ones = arith.constant dense<1> : !updates
    %ready = ttg.local_alloc : () -> !barrier
    %local = ttg.local_alloc : () -> !local_flags
    %peer = ttg.local_alloc : () -> !peer_flags
    ttng.init_barrier %ready, 1 : !barrier
    ttng.cluster_barrier
    ttng.arrive_barrier %ready, 1 {fromCTA = 0 : i32} : !barrier
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: {{.*}} = ttg.local_atomic_scatter_rmw
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = ttg.local_atomic_scatter_rmw
    ttng.wait_barrier %ready, %phase : !barrier
    %local_old = ttg.local_atomic_scatter_rmw exch, %local[%indices], %ones {axis = 0 : i32} : (!local_flags, !updates, !updates) -> !updates
    %peer_old = ttg.local_atomic_scatter_rmw exch, %peer[%indices], %ones {axis = 0 : i32} : (!peer_flags, !updates, !updates) -> !updates
    ttg.local_dealloc %local : !local_flags
    ttng.inval_barrier %ready : !barrier
    tt.return
  }

  // A relaxed cluster rendezvous preserves pending work. A global read can pass
  // a shared completion, but the later publication needs a CTA rendezvous.
  // CHECK-LABEL: @relaxed_cluster_preserves_thread_state
  tt.func private @relaxed_cluster_preserves_thread_state(%src: !tt.ptr<i32>, %read_done: !barrier, %next_done: !barrier) -> i32 {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
    // CHECK-NEXT: tt.load
    // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttg.async_wait {num = 0 : i32}
    ttng.cluster_barrier {relaxed = true}
    %value = tt.load %src : !tt.ptr<i32>
    ttng.cluster_barrier {relaxed = true}
    ttng.arrive_barrier %read_done, 1 : !barrier
    ttng.cluster_barrier {relaxed = true}
    ttng.arrive_barrier %next_done, 1 : !barrier
    tt.return %value : i32
  }

  // The first arrival orders the caller's pending async wait.
  // Nonidentity routing has an unknown issuer set and cannot share the
  // surrounding fixed-thread publications' rendezvous.
  // CHECK-LABEL: @different_issuers
  tt.func private @different_issuers(%barrier: !barrier) attributes {noinline = true} {
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier {{.*}} {fromCTA = 0 : i32}
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttng.arrive_barrier %barrier, 1 : !barrier
    ttng.arrive_barrier %barrier, 1 {fromCTA = 0 : i32} : !barrier
    ttng.arrive_barrier %barrier, 1 : !barrier
    tt.return
  }

  // Each local barrier receives three arrivals, including the routed arrival.
  // CHECK-LABEL: @call_publication
  tt.func @call_publication() {
    %phase = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !barrier
    ttng.init_barrier %barrier, 3 : !barrier
    // CHECK: ttg.async_wait
    // CHECK-NEXT: tt.call @different_issuers
    ttg.async_wait {num = 0 : i32}
    tt.call @different_issuers(%barrier) : (!barrier) -> ()
    ttng.wait_barrier %barrier, %phase : !barrier
    ttng.inval_barrier %barrier : !barrier
    tt.return
  }
}

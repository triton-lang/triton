// RUN: triton-opt %s -split-input-file -allow-unregistered-dialect -tritoninstrument-prepare-consan-captures="target=amd" -tritoninstrument-concurrency-sanitizer | FileCheck %s

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: tt.func private @__triton_consan_verify_write_visibility_
  // CHECK: %[[WRITE_VISIBILITY:.*]] = tt.load
  // CHECK: arith.cmpi eq, %[[WRITE_VISIBILITY]],
  // CHECK: %[[SELECTED_THREAD_BIT:.*]] = arith.shli
  // CHECK: %[[VISIBLE_THREAD_BITS:.*]] = arith.andi %[[WRITE_VISIBILITY]], %[[SELECTED_THREAD_BIT]]
  // CHECK: arith.cmpi eq, %[[VISIBLE_THREAD_BITS]], %[[SELECTED_THREAD_BIT]]
  // CHECK-LABEL: @single_local_alloc
  tt.func public @single_local_alloc() {
    // CHECK: %[[WRITE_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_VISIBILITY_GLOB]], %c0_i32

    // CHECK: %[[READ_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_VISIBILITY_GLOB]], %c0_i32

    // CHECK: %[[WRITE_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 4 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_TRACKING_GLOB]], %c0_i8

    // CHECK: %[[READ_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_TRACKING_GLOB]], %c0_i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

// CHECK-LABEL: @masked_store_barrier_workaround_is_nvidia_only
// CHECK: tt.store %{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} : !tt.ptr<i32>
// CHECK-NEXT: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 0 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  tt.func public @masked_store_barrier_workaround_is_nvidia_only(%ptr: !tt.ptr<i32>, %value: i32, %mask: i1) {
    tt.store %ptr, %value, %mask : !tt.ptr<i32>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @two_local_alloc
  tt.func public @two_local_alloc() {
    // CHECK: %[[WRITE_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_VISIBILITY_GLOB]], %c0_i32

    // CHECK: %[[READ_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_VISIBILITY_GLOB]], %c0_i32

    // CHECK: %[[WRITE_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_TRACKING_GLOB]], %c0_i8

    // CHECK: %[[READ_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 32 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_TRACKING_GLOB]], %c0_i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %1 = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    ttg.local_load %1 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @three_local_alloc
  tt.func public @three_local_alloc() {
    // CHECK: %[[WRITE_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_VISIBILITY_GLOB]], %c0_i32

    // CHECK: %[[READ_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_VISIBILITY_GLOB]], %c0_i32

    // CHECK: %[[WRITE_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_TRACKING_GLOB]], %c0_i8

    // CHECK: %[[READ_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 32 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_TRACKING_GLOB]], %c0_i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %1 = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %2 = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 12288 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    ttg.local_load %1 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    ttg.local_load %2 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @three_sub_bufs
  tt.func public @three_sub_bufs() {
    // CHECK: %[[WRITE_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_VISIBILITY_GLOB]], %c0_i32

    // CHECK: %[[READ_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_VISIBILITY_GLOB]], %c0_i32

    // CHECK: %[[WRITE_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 4 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_TRACKING_GLOB]], %c0_i8

    // CHECK: %[[READ_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_TRACKING_GLOB]], %c0_i32
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<3x32x32xf32, #shared, #smem, mutable>
    %1 = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<3x32x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttg.local_load %1 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [2, 4], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK: @read_bars_alloc
  tt.func public @read_bars_alloc() {
    // CHECK: %[[READ_BARS_G:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 4 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_BARS_G]], %c0_i8
    %c0 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<4x1xi64, #shared1, #smem, mutable>
    %bar_sub = ttg.memdesc_index %bar[%c0] : !ttg.memdesc<4x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar_sub, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %buf_sub = ttg.memdesc_index %0[%c0] : !ttg.memdesc<2x32x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    ttg.local_load %buf_sub : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @async_copy_global_to_local
  tt.func public @async_copy_global_to_local(%ptr: tensor<32x32x!tt.ptr<f16>, #blocked>) {
    // CHECK: %[[WRT_COMMITS_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 1 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRT_COMMITS_GLOB]], %c0_i8

    // CHECK: tt.call @__triton_consan_verify_write_visibility_nw1
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: tt.call @__triton_consan_check_outstanding_commits{{.*}}%[[THREAD_BIT]], %[[WRT_COMMITS_GLOB]]
    // CHECK: tt.call @__triton_consan_verify_read_visibility_nw1
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: tt.call @__triton_consan_stage_access_for_commit_nw1{{.*}}%[[THREAD_BIT]], %[[WRT_COMMITS_GLOB]]
    // CHECK: ttg.async_copy_global_to_local

    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    ttg.async_copy_global_to_local %ptr, %shmem : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @async_copy_global_to_local_with_barriers
  tt.func public @async_copy_global_to_local_with_barriers(%ptr: tensor<32x32x!tt.ptr<f16>, #blocked>) {
    // CHECK-DAG: %[[WRITE_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK-DAG: %[[READ_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK-DAG: %[[WRITE_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 4 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK-DAG: %[[READ_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>

    // CHECK-DAG: %[[WRT_COMMITS_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 2 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>

    // CHECK: tt.call @__triton_consan_init_barrier_state

    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: tt.call @__triton_consan_check_outstanding_commits{{.*}}%[[THREAD_BIT]], %[[WRT_COMMITS_GLOB]]
    // CHECK: tt.call @__triton_consan_verify_read_visibility{{.*}}({{[^,]+}}
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: tt.call @__triton_consan_stage_access_for_commit{{.*}}%[[THREAD_BIT]], %[[WRT_COMMITS_GLOB]]
    // CHECK: ttg.async_copy_global_to_local
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    ttg.async_copy_global_to_local %ptr, %shmem : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @async_commit_group
  tt.func public @async_commit_group() {
    // CHECK: tt.call @__triton_consan_commit_accesses
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.local_load %shmem : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @async_wait
  tt.func public @async_wait() {
    // CHECK: tti.experimental_lock_acquire
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: %[[THREAD_MASK:.*]] = arith.constant 1 : i64
    // CHECK: %[[OUTSTANDING_NUM:.*]] = arith.constant 42 : i32
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_writes{{.*}}(%[[THREAD_BIT]], %[[THREAD_MASK]], %[[OUTSTANDING_NUM]]
    // CHECK-NOT: tt.call @__triton_consan_clear_outstanding_commits_transfer_
    // CHECK: ttg.async_wait
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    ttg.async_wait {num = 42 : i32}
    ttg.local_load %shmem : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @local_alloc_with_src
  tt.func public @local_alloc_with_src(%data: tensor<32x32xf16, #blocked>) {
    // CHECK: %[[BUF:.*]] = ttg.local_alloc
    // CHECK: tt.call @__triton_consan_verify_write_visibility{{.*}}({{[^,]+}}
    // CHECK: tt.call @__triton_consan_verify_read_visibility{{.*}}({{[^,]+}}
    %buf = ttg.local_alloc %data {allocation.offset = 0 : i32} : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @alias_matrix_shared
  tt.func public @alias_matrix_shared() {
    // CHECK-DAG: arith.constant dense<[true, true, false, false]> : tensor<4xi1
    // CHECK-DAG: arith.constant dense<[false, true, true, false]> : tensor<4xi1
    %buf0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32xf32, #shared, #smem, mutable>
    %buf1 = ttg.local_alloc {allocation.offset = 16 : i32} : () -> !ttg.memdesc<32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_load %buf0 : !ttg.memdesc<32xf32, #shared, #smem, mutable> -> tensor<32xf32>
    ttg.local_load %buf1 : !ttg.memdesc<32xf32, #shared, #smem, mutable> -> tensor<32xf32>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @alias_matrix_shared_indexed
  tt.func public @alias_matrix_shared_indexed() {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    // CHECK-DAG: arith.constant dense<[true, false, false, false]> : tensor<4xi1
    // CHECK-DAG: arith.constant dense<[false, true, false, false]> : tensor<4xi1
    %smem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x32xf32, #shared, #smem, mutable>
    %buf0 = ttg.memdesc_index %smem[%c0_i32] : !ttg.memdesc<2x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32xf32, #shared, #smem, mutable>
    %buf1 = ttg.memdesc_index %smem[%c1_i32] : !ttg.memdesc<2x32xf32, #shared, #smem, mutable> -> !ttg.memdesc<32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_load %buf0 : !ttg.memdesc<32xf32, #shared, #smem, mutable> -> tensor<32xf32>
    ttg.local_load %buf1 : !ttg.memdesc<32xf32, #shared, #smem, mutable> -> tensor<32xf32>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @alias_matrix_shared_subslice
  tt.func public @alias_matrix_shared_subslice() {
    // CHECK-DAG: arith.constant dense<[true, true, false, false]> : tensor<4xi1
    // CHECK-DAG: arith.constant dense<[false, true, false, false]> : tensor<4xi1
    %buf0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
    %buf1 = ttg.memdesc_subslice %buf0 [32] : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> !ttg.memdesc<32xf32, #shared, #smem, mutable, 64>
    %bar = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_load %buf0 : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> tensor<64xf32>
    ttg.local_load %buf1 : !ttg.memdesc<32xf32, #shared, #smem, mutable, 64> -> tensor<32xf32>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @amdg_init_barrier
  tt.func public @amdg_init_barrier() {
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_init_barrier_state
    // CHECK: ttg.local_load
    ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    // CHECK: tt.call @__triton_consan_init_barrier_state
    amdg.init_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @amdg_wait_barrier
  tt.func public @amdg_wait_barrier() {
    // CHECK-DAG: %[[WRITE_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_VISIBILITY_GLOB]], %c0_i32

    // CHECK-DAG: %[[READ_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_VISIBILITY_GLOB]], %c0_i32

    // CHECK-DAG: %[[BARRIERS:.*]] = tti.experimental_buffer_descriptors [65536], [{{.*}}], shared_mem : tensor<1xi64

    // CHECK-DAG: %[[WRITE_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 4 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_TRACKING_GLOB]], %c0_i8

    // CHECK-DAG: %[[READ_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_TRACKING_GLOB]], %c0_i32
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_barrier_initialized
    // CHECK-DAG: tt.call @__triton_consan_set_waiting
    // CHECK-DAG: tt.call @__triton_consan_check_all_active_waiting
    // CHECK: amdg.wait_barrier {{.*}}, %[[WAIT_PHASE:[^ :]+]]
    amdg.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tti.experimental_lock_acquire
    // CHECK: tt.call @__triton_consan_transfer_visible_accesses{{.*}}(%{{[^,]+}}, %{{[^,]+}}, %[[WAIT_PHASE]], {{.*}}%[[BARRIERS]], %[[WRITE_VISIBILITY_GLOB]], %[[WRITE_TRACKING_GLOB]], %[[READ_VISIBILITY_GLOB]], %[[READ_TRACKING_GLOB]]) : {{.*}}!tt.ptr<i32>, !tt.ptr<i8>, !tt.ptr<i32>, !tt.ptr<i32>) -> ()
    // CHECK: tt.call @__triton_consan_clear_waiting
    // CHECK: tti.experimental_lock_release
    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK: tt.func private @__triton_consan_verify_and_update_barrier_state
  // CHECK: %[[BARRIER_INIT_BITS:.*]] = arith.extui {{.*}} : tensor<{{.*}}xi1{{.*}}> to tensor<{{.*}}xi32
  // CHECK: %[[BARRIER_VALID_BITS:.*]] = arith.extui {{.*}} : tensor<{{.*}}xi1{{.*}}> to tensor<{{.*}}xi32
  // CHECK: %[[BARRIER_SHIFTED_VALID_BITS:.*]] = arith.shli %[[BARRIER_VALID_BITS]]
  // CHECK: %[[BARRIER_STATUS_BITS:.*]] = arith.ori %[[BARRIER_INIT_BITS]], %[[BARRIER_SHIFTED_VALID_BITS]]
  // CHECK: %[[BARRIER_PACKED_STATUS:.*]] = "tt.reduce"(%{{.*}}) <{axis = 0 : i32}>
  // CHECK: arith.andi {{.*}} : i32
  // CHECK: "tt.reduce"
  // CHECK: tt.return %[[BARRIER_PACKED_STATUS]] : i32
  // CHECK-LABEL: @amdg_arrive_barrier
  tt.func public @amdg_arrive_barrier() {
    // CHECK-DAG: %[[BSTATE_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 4 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[BSTATE_GLOB]], %c0_i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_init_barrier_state
    // CHECK: tti.experimental_lock_acquire
    // CHECK: tt.call @__triton_consan_track_visible_accesses
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier used before initialization or after invalidation"
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier arrive underflow: current count or tx-count would become invalid"
    // CHECK-NOT: tt.call @__triton_consan_update_barrier_state
    // CHECK: tti.experimental_lock_release
    %phase = amdg.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> i32
    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @amdg_wait_barrier_without_init
  tt.func public @amdg_wait_barrier_without_init() {
    %c0_i32 = arith.constant 0 : i32
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_barrier_initialized
    // CHECK: tt.call @__triton_consan_set_waiting
    amdg.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @amdg_arrive_barrier_without_init
  tt.func public @amdg_arrive_barrier_without_init() {
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier used before initialization or after invalidation"
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier arrive underflow: current count or tx-count would become invalid"
    // CHECK-NOT: tt.call @__triton_consan_update_barrier_state
    %phase = amdg.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> i32
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [32, 32]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @async_tdm_copy_global_to_local
  tt.func public @async_tdm_copy_global_to_local(%desc: !tt.tensordesc<32x32xf32>) {
    // CHECK-DAG: %[[WRITE_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 8 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_VISIBILITY_GLOB]], %c0_i32

    // CHECK-DAG: %[[READ_VISIBILITY_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_VISIBILITY_GLOB]], %c0_i32

    // CHECK-DAG: %[[BARRIERS:.*]] = tti.experimental_buffer_descriptors [65536], [{{.*}}], shared_mem : tensor<1xi64
    // CHECK-DAG: %[[WRITE_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 4 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i8>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[WRITE_TRACKING_GLOB]], %c0_i8

    // CHECK-DAG: %[[READ_TRACKING_GLOB:.*]] = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 16 : i32, shared_cluster_state, third_party_allocation, tt.divisibility = 16 : i64} : !tt.ptr<i32>
    // CHECK: call {{.*}}fill_global_tensor{{.*}}(%[[READ_TRACKING_GLOB]], %c0_i32
    %c0_i32 = arith.constant 0 : i32
    %pred = arith.constant 1 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    amdg.init_barrier %bar, 8 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_init_barrier_state
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_verify_read_visibility
    // CHECK: tt.call @__triton_consan_publish_write_visibility
    // CHECK: tt.call @__triton_consan_set_read_visibility
    // CHECK: tt.call @__triton_consan_track_visible_accesses
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier used before initialization or after invalidation"
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier arrive underflow: current count or tx-count would become invalid"
    // CHECK-NOT: tt.call @__triton_consan_update_barrier_state
    %1 = amdg.async_tdm_copy_global_to_local %desc into %0, barrier = %bar : !tt.tensordesc<32x32xf32>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [32, 32]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @async_tdm_copy_global_to_local_two_bufs_one_barrier
  tt.func public @async_tdm_copy_global_to_local_two_bufs_one_barrier(
      %a: !tt.tensordesc<32x32xf32>,
      %b: !tt.tensordesc<32x32xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %pred = arith.constant 1 : i32

    %a_smem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %b_smem = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    amdg.init_barrier %bar, 16 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>

    // CHECK: tt.call @__triton_consan_init_barrier_state
    // First TDM copy: full effects + barrier instrumentation
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_verify_read_visibility
    // CHECK: tt.call @__triton_consan_publish_write_visibility
    // CHECK: tt.call @__triton_consan_track_visible_accesses
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier used before initialization or after invalidation"
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier arrive underflow: current count or tx-count would become invalid"
    // CHECK-NOT: tt.call @__triton_consan_update_barrier_state
    %0 = amdg.async_tdm_copy_global_to_local %a into %a_smem, barrier = %bar : !tt.tensordesc<32x32xf32>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>

    // Second TDM copy: same full instrumentation
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_verify_read_visibility
    // CHECK: tt.call @__triton_consan_publish_write_visibility
    // CHECK: tt.call @__triton_consan_track_visible_accesses
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier used before initialization or after invalidation"
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier arrive underflow: current count or tx-count would become invalid"
    // CHECK-NOT: tt.call @__triton_consan_update_barrier_state
    %1 = amdg.async_tdm_copy_global_to_local %b into %b_smem, barrier = %bar : !tt.tensordesc<32x32xf32>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>

    %c0_phase = arith.constant 0 : i32
    amdg.wait_barrier %bar, %c0_phase : !ttg.memdesc<1xi64, #shared1, #smem, mutable>

    %va = ttg.local_load %a_smem : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    %vb = ttg.local_load %b_smem : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    %_ = arith.addf %va, %vb : tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [32, 32]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @async_tdm_copy_global_to_local_no_barrier
  tt.func public @async_tdm_copy_global_to_local_no_barrier(%desc: !tt.tensordesc<32x32xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %pred = arith.constant 1 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_check_outstanding_commits_excl_self
    // CHECK: tt.call @__triton_consan_verify_read_visibility
    // CHECK: tt.call @__triton_consan_check_outstanding_commits_excl_self
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK-NOT: tt.call @__triton_consan_verify_and_update_barrier_state
    %1 = amdg.async_tdm_copy_global_to_local %desc into %0 : !tt.tensordesc<32x32xf32> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @async_tdm_copy_local_to_global
  tt.func public @async_tdm_copy_local_to_global(%desc: !tt.tensordesc<32x32xf32>, %ptr: tensor<128x128x!tt.ptr<f16>, #blocked>) {
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %shmem = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    ttg.async_copy_global_to_local %ptr, %shmem : tensor<128x128x!tt.ptr<f16>, #blocked> -> <128x128xf16, #shared, #smem, mutable>

    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_check_outstanding_commits
    // CHECK: tt.call @__triton_consan_check_outstanding_commits_excl_self
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_commit_accesses
    amdg.async_tdm_copy_local_to_global %desc from %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> !tt.tensordesc<32x32xf32>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [32, 32]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @async_tdm_load_store_no_barrier
  tt.func public @async_tdm_load_store_no_barrier(%in_desc: !tt.tensordesc<32x32xf32>, %out_desc: !tt.tensordesc<32x32xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %pred = arith.constant 1 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_check_outstanding_commits_excl_self
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_commit_accesses
    %1 = amdg.async_tdm_copy_global_to_local %in_desc into %0 : !tt.tensordesc<32x32xf32> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_check_outstanding_commits_excl_self
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_commit_accesses
    amdg.async_tdm_copy_local_to_global %out_desc from %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> !tt.tensordesc<32x32xf32>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @async_tdm_copy_local_to_global_with_barrier
  tt.func public @async_tdm_copy_local_to_global_with_barrier(%desc: !tt.tensordesc<32x32xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    amdg.init_barrier %bar, 8 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tt.call @__triton_consan_init_barrier_state
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_set_read_visibility
    // CHECK: tt.call @__triton_consan_track_visible_accesses
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier used before initialization or after invalidation"
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier arrive underflow: current count or tx-count would become invalid"
    // CHECK-NOT: tt.call @__triton_consan_update_barrier_state
    // CHECK-NOT: tt.call @__triton_consan_stage_access_for_commit
    amdg.async_tdm_copy_local_to_global %desc from %0, barrier = %bar : !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !tt.tensordesc<32x32xf32>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @async_tdm_wait
  tt.func public @async_tdm_wait() {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>

    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_both
    amdg.async_tdm_wait {num = 0 : i32}

    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @async_tdm_intrinsic_wait
  tt.func public @async_tdm_intrinsic_wait() {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>

    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_both
    amdg.async_tdm_intrinsic_wait {"ttg.num_tdm_ops" = 2 : i64, count = 2 : i32}

    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @amdg_async_wait
  tt.func public @amdg_async_wait() {
    // CHECK: tti.experimental_lock_acquire
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: %[[THREAD_MASK:.*]] = arith.constant 1 : i64
    // CHECK: %[[OUTSTANDING_NUM:.*]] = arith.constant 42 : i32
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_writes{{.*}}(%[[THREAD_BIT]], %[[THREAD_MASK]], %[[OUTSTANDING_NUM]]
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    amdg.async_wait {"ttg.num_commit_groups" = 42 : i64, num_inst = 42 : i32}
    ttg.local_load %shmem : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
    tt.return
  }
}

// -----

// Check that commit counters saturate at 127 even without async-copy mbarriers
// and that wait counts are clamped to the range [0, 127]. A token-bearing wait
// for -1 groups does not complete staged accesses.
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: tt.func private @__triton_consan_clear_outstanding_commits_transfer_writes
  // CHECK-SAME: [[$CLEAR_COMMITTED:[^(]+]](
  // CHECK: %[[OLDER:.*]] = arith.cmpi sgt, %{{.*}}, %{{.*}} : tensor<{{.*}}xi8
  // CHECK-NEXT: arith.andi %[[OLDER]], %{{.*}}
  // CHECK-LABEL: tt.func private @__triton_consan_commit_accesses
  // CHECK: %[[COMMITS:.*]] = tt.load
  // CHECK: %[[PLUS_ONE:.*]] = arith.addi %[[COMMITS]], %{{.*}} : tensor<{{.*}}xi8
  // CHECK: %[[MAX_AGE:.*]] = arith.constant dense<127> : tensor<{{.*}}xi8
  // CHECK: %[[AT_MAX:.*]] = arith.cmpi eq, %[[COMMITS]], %[[MAX_AGE]]
  // CHECK: %[[SATURATED:.*]] = arith.select %[[AT_MAX]], %[[COMMITS]], %[[PLUS_ONE]]
  // CHECK: arith.select %{{.*}}, %[[SATURATED]], %[[COMMITS]]
  // CHECK-LABEL: @amdg_async_wait_count_bounds
  tt.func public @amdg_async_wait_count_bounds() {
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: %[[THREAD_MASK:.*]] = arith.constant 1 : i64
    // CHECK: %[[NEGATIVE_NUM:.*]] = arith.constant 0 : i32
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_writes[[$CLEAR_COMMITTED]](%[[THREAD_BIT]], %[[THREAD_MASK]], %[[NEGATIVE_NUM]]
    // CHECK: %[[LARGE_NUM:.*]] = arith.constant 127 : i32
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_writes[[$CLEAR_COMMITTED]](%{{.*}}, %{{.*}}, %[[LARGE_NUM]]
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %token = ttg.async_commit_group
    %0 = amdg.async_wait %token {"ttg.num_commit_groups" = -1 : i64, num_inst = 2 : i32}
    amdg.async_wait {"ttg.num_commit_groups" = 200 : i64, num_inst = 0 : i32}
    ttg.local_load %shmem : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
    tt.return
  }
}

// -----

// A tokenless amdg.async_wait for a negative number of groups with num_inst = 0
// waits for all async copies, including loads and stores not yet committed.
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: tt.func private @__triton_consan_clear_outstanding_commits_transfer_reads
  // CHECK: %[[COMMITS:.*]] = tt.load
  // CHECK: %[[OLDER:.*]] = arith.cmpi sgt, %[[COMMITS]], %{{.*}} : tensor<{{.*}}xi8
  // CHECK: %[[STAGED_AGE:.*]] = arith.constant -1 : i8
  // CHECK: %[[STAGED_AGES:.*]] = tt.splat %[[STAGED_AGE]]
  // CHECK: %[[STAGED:.*]] = arith.cmpi eq, %[[COMMITS]], %[[STAGED_AGES]] : tensor<{{.*}}xi8
  // CHECK: arith.ori %[[OLDER]], %[[STAGED]]
  // CHECK-LABEL: tt.func private @__triton_consan_clear_outstanding_commits_transfer_writes
  // CHECK: %[[COMMITS:.*]] = tt.load
  // CHECK: %[[OLDER:.*]] = arith.cmpi sgt, %[[COMMITS]], %{{.*}} : tensor<{{.*}}xi8
  // CHECK: %[[STAGED_AGE:.*]] = arith.constant -1 : i8
  // CHECK: %[[STAGED_AGES:.*]] = tt.splat %[[STAGED_AGE]]
  // CHECK: %[[STAGED:.*]] = arith.cmpi eq, %[[COMMITS]], %[[STAGED_AGES]] : tensor<{{.*}}xi8
  // CHECK: %[[CLEARED:.*]] = arith.ori %[[OLDER]], %[[STAGED]]
  // CHECK: %[[THREAD_CLEARED:.*]] = arith.andi %[[CLEARED]], %{{.*}}
  // CHECK: arith.select %[[THREAD_CLEARED]], %{{.*}}, %[[COMMITS]]
  // CHECK-LABEL: @amdg_async_wait_all
  tt.func public @amdg_async_wait_all(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_writes
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_reads
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %source = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %ptrs = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %copy = ttg.async_copy_global_to_local %ptrs, %shmem : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    %store = amdg.async_copy_local_to_global %source, %ptrs : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    amdg.async_wait {"ttg.num_commit_groups" = -1 : i64, num_inst = 0 : i32}
    ttg.local_load %shmem : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [32, 32]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @tdm_load_no_barrier_wait
  tt.func public @tdm_load_no_barrier_wait(%desc: !tt.tensordesc<32x32xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %pred = arith.constant 1 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %1 = amdg.async_tdm_copy_global_to_local %desc into %0 : !tt.tensordesc<32x32xf32> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_both
    amdg.async_tdm_wait {num = 0 : i32}
    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @tdm_store_no_barrier_wait
  tt.func public @tdm_store_no_barrier_wait(%desc: !tt.tensordesc<32x32xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    amdg.async_tdm_copy_local_to_global %desc from %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> !tt.tensordesc<32x32xf32>
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_both
    amdg.async_tdm_wait {num = 0 : i32}
    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [32, 32]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @tdm_load_store_no_barrier_wait
  tt.func public @tdm_load_store_no_barrier_wait(%desc: !tt.tensordesc<32x32xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %pred = arith.constant 1 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %1 = amdg.async_tdm_copy_global_to_local %desc into %0 : !tt.tensordesc<32x32xf32> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    amdg.async_tdm_copy_local_to_global %desc from %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> !tt.tensordesc<32x32xf32>
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_both
    amdg.async_tdm_wait {num = 0 : i32}
    ttg.local_load %0 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @local_load_barriers
  tt.func public @local_load_barriers() {
    // CHECK: tti.experimental_buffer_descriptors
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tti.experimental_lock_acquire
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_set_read_visibility
    // CHECK: tti.experimental_lock_release
    ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @local_load_barriers_cp_async
  tt.func public @local_load_barriers_cp_async(%ptr: tensor<32x32x!tt.ptr<f16>, #blocked>) {
    // CHECK: tti.experimental_buffer_descriptors
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %shmem = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttg.async_copy_global_to_local %ptr, %shmem : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    // CHECK: ttg.async_copy_global_to_local
    // CHECK: tti.experimental_lock_acquire
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_check_outstanding_commits
    // CHECK: tt.call @__triton_consan_set_read_visibility
    // CHECK: tti.experimental_lock_release
    // CHECK: ttg.local_load
    ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @ws_allocation
  tt.func public @ws_allocation() {
    // CHECK-DAG: tti.experimental_buffer_descriptors [65536], [{{.*}}], shared_mem : tensor<1xi64,
    %smem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tti.experimental_lock_acquire
    // CHECK: tt.call @__triton_consan_set_active_mask
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: %[[THREAD_MASK:.*]] = arith.constant 2 : i64
    // CHECK: tt.call @__triton_consan_copy_write_visibility{{.*}}(%[[THREAD_BIT]], %[[THREAD_MASK]]
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: tt.call @__triton_consan_copy_read_visibility{{.*}}(%[[THREAD_BIT]]
    ttg.warp_specialize(%smem, %bar) attributes {actualRegisters = array<i32: 480, 32>, allocation.offset = 512 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      // CHECK: tti.experimental_lock_acquire
      // CHECK: tt.call @__triton_consan_verify_write_visibility
      // CHECK: tt.call @__triton_consan_set_read_visibility
      // CHECK: tti.experimental_lock_release
      ttg.local_load %smem : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16>
      ttg.warp_yield
    }
    partition0(%arg1: !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<1xi64, #shared1, #smem, mutable>) num_warps(4) {
      // CHECK: partition0
      // CHECK-DAG: tti.experimental_buffer_descriptors [65536], [{{.*}}], shared_mem : tensor<1xi64,
      // CHECK: tti.experimental_lock_acquire
      // CHECK: tt.call @__triton_consan_verify_write_visibility
      // CHECK: tt.call @__triton_consan_set_read_visibility
      // CHECK: tti.experimental_lock_release
      ttg.local_load %arg1 : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16>
      ttg.warp_return
    } : (!ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @ws_buf_ptrs_default
  tt.func public @ws_buf_ptrs_default() {
    // CHECK-DAG: tti.experimental_buffer_descriptors [65536], [{{.*}}], shared_mem
    %smem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tti.experimental_lock_acquire
    // CHECK: arith.constant 1 : i32
    // CHECK: tt.call @__triton_consan_set_active_mask
    // CHECK: tti.experimental_lock_release
    ttg.warp_specialize(%smem, %bar) attributes {actualRegisters = array<i32: 480, 32>, allocation.offset = 512 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      %c0_i32 = arith.constant 0 : i32
      %1 = ttg.memdesc_index %smem[%c0_i32] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
      ttg.local_load %1 : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16>
      ttg.warp_yield
    }
    partition0(%arg1: !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<1xi64, #shared1, #smem, mutable>) num_warps(4) {
      ttg.warp_return
    } : (!ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @ws_buf_ptrs_partition0
  tt.func public @ws_buf_ptrs_partition0() {
    // CHECK-DAG: tti.experimental_buffer_descriptors [65536], [{{.*}}], shared_mem
    %smem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: tti.experimental_lock_acquire
    // CHECK: tt.call @__triton_consan_set_active_mask
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: %[[THREAD_MASK:.*]] = arith.constant 2 : i64
    // CHECK: tt.call @__triton_consan_copy_write_visibility{{.*}}(%[[THREAD_BIT]], %[[THREAD_MASK]]
    // CHECK: %[[THREAD_BIT:.*]] = arith.constant 0 : i32
    // CHECK: tt.call @__triton_consan_copy_read_visibility{{.*}}(%[[THREAD_BIT]]
    ttg.warp_specialize(%smem, %bar) attributes {actualRegisters = array<i32: 480, 32>, allocation.offset = 512 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      ttg.warp_yield
    }
    partition0(%arg1: !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<1xi64, #shared1, #smem, mutable>) num_warps(4) {
      %c0_i32 = arith.constant 0 : i32
      %1 = ttg.memdesc_index %arg1[%c0_i32] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
      ttg.local_load %1 : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16>
      ttg.warp_return
    } : (!ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK: tt.func private @__triton_consan_check_all_active_waiting
  // CHECK: %[[DEADLOCK_WAITING_BITS:.*]] = arith.extui {{.*}} : tensor<{{.*}}xi1{{.*}}> to tensor<{{.*}}xi32
  // CHECK: %[[DEADLOCK_IDLE_BITS:.*]] = arith.extui {{.*}} : tensor<{{.*}}xi1{{.*}}> to tensor<{{.*}}xi32
  // CHECK: %[[DEADLOCK_SHIFTED_IDLE_BITS:.*]] = arith.shli %[[DEADLOCK_IDLE_BITS]]
  // CHECK: %[[DEADLOCK_BITS:.*]] = arith.ori %[[DEADLOCK_WAITING_BITS]], %[[DEADLOCK_SHIFTED_IDLE_BITS]]
  // CHECK: %[[DEADLOCK_STATUS:.*]] = "tt.reduce"(%[[DEADLOCK_BITS]]) <{axis = 0 : i32}>
  // CHECK: arith.andi {{.*}} : i32
  // CHECK-NOT: "tt.reduce"
  // CHECK: arith.cmpi eq, %[[DEADLOCK_STATUS]], {{.*}} : i32
  // CHECK-LABEL: @ws_wait_barrier
  tt.func public @ws_wait_barrier() {
    %smem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: %[[ACTIVE_MASK:.*]] = arith.constant 5 : i32
    // CHECK: tt.call @__triton_consan_set_active_mask{{.*}}(%[[ACTIVE_MASK]],
    ttg.warp_specialize(%smem, %bar) attributes {actualRegisters = array<i32: 480, 32>, allocation.offset = 512 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      // CHECK: tti.experimental_lock_acquire
      // CHECK: tt.call @__triton_consan_set_waiting
      // CHECK: tt.call @__triton_consan_check_all_active_waiting
      // CHECK: tti.experimental_lock_release
      %c0_i32 = arith.constant 0 : i32
      amdg.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttg.warp_yield
    }
    partition0(%arg1: !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, %arg2: !ttg.memdesc<1xi64, #shared1, #smem, mutable>) num_warps(4) {
      // CHECK: partition0
      // CHECK: tti.experimental_lock_acquire
      // CHECK: tt.call @__triton_consan_set_waiting
      // CHECK: tt.call @__triton_consan_check_all_active_waiting
      // CHECK: tti.experimental_lock_release
      %c0_i32 = arith.constant 0 : i32
      amdg.wait_barrier %arg2, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @ws_alias_matrix
  tt.func public @ws_alias_matrix() {
    // We expect exact overlapping-atom masks in the default region and
    // partition0 after lowering warp_specialize.
    // CHECK-DAG: arith.constant dense<[true, true, false, false]> : tensor<4xi1
    // CHECK-DAG: arith.constant dense<[false, true, true, false]> : tensor<4xi1
    %smem0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32xf32, #shared, #smem, mutable>
    %smem1 = ttg.local_alloc {allocation.offset = 16 : i32} : () -> !ttg.memdesc<32xf32, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>

    ttg.warp_specialize(%smem0, %smem1, %bar) attributes {actualRegisters = array<i32: 32, 32>, allocation.offset = 0 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 0>}
    default {
      %c0 = arith.constant 0 : i32
      ttg.local_load %smem0 : !ttg.memdesc<32xf32, #shared, #smem, mutable> -> tensor<32xf32>
      ttg.local_load %smem1 : !ttg.memdesc<32xf32, #shared, #smem, mutable> -> tensor<32xf32>
      ttg.warp_yield
    }
    partition0(%arg0: !ttg.memdesc<32xf32, #shared, #smem, mutable>, %arg1: !ttg.memdesc<32xf32, #shared, #smem, mutable>, %arg2: !ttg.memdesc<1xi64, #shared, #smem, mutable>) num_warps(1) {
      // CHECK: arith.constant dense<[true, true, false, false]> : tensor<4xi1
      // CHECK: arith.constant dense<[false, true, true, false]> : tensor<4xi1
      %c0 = arith.constant 0 : i32
      ttg.local_load %arg0 : !ttg.memdesc<32xf32, #shared, #smem, mutable> -> tensor<32xf32>
      ttg.local_load %arg1 : !ttg.memdesc<32xf32, #shared, #smem, mutable> -> tensor<32xf32>
      ttg.warp_return
    } : (!ttg.memdesc<32xf32, #shared, #smem, mutable>, !ttg.memdesc<32xf32, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

#scatter_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#scatter_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[1, 0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 512 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK: tt.func private @[[$SCATTER_HELPER:__triton_consan_verify_local_scatter_destinations[^ (]*]]
  // CHECK: %[[ACTUAL:.*]] = ttg.local_gather %arg0[%arg1] {axis = 1 : i32}
  // CHECK-NEXT: %[[MATCH:.*]] = arith.cmpi eq, %[[ACTUAL]], %arg2
  // CHECK-NEXT: tt.assert %[[MATCH]], "Non-atomic local scatter has conflicting values for the same destination"
  // CHECK-LABEL: @amd_local_scatter_conflicting_values
  tt.func public @amd_local_scatter_conflicting_values(
      %indices: tensor<4x32xi32, #scatter_blocked>,
      %values: tensor<4x32xi32, #scatter_blocked>) {
    %dst = ttg.local_alloc {allocation.offset = 0 : i32}
        : () -> !ttg.memdesc<4x32xi32, #scatter_shared, #ttg.shared_memory, mutable>
    // CHECK: tti.experimental_lock_release
    // CHECK-NEXT: llvm.fence syncscope("cluster") release
    // CHECK-NEXT: amdg.cluster_barrier_arrive
    // CHECK-NEXT: amdg.cluster_barrier_wait{{$}}
    // CHECK-NEXT: ttg.barrier none
    // CHECK-NEXT: llvm.fence syncscope("cluster") acquire
    // CHECK: %[[DESTINATION:.*]] = ttg.local_alloc
    // A CTA cannot access another CTA's shared memory. A CTA-local barrier is
    // sufficient after poison initialization.
    // CHECK: ttg.local_store {{.*}}, %[[DESTINATION]]
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NOT: amdg.cluster_barrier
    // CHECK-NOT: ttg.global_scratch_alloc
    // CHECK: tti.experimental_lock_release
    // CHECK-NEXT: ttg.local_scatter %[[DESTINATION]][%arg0], %arg1
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.call @[[$SCATTER_HELPER]](%[[DESTINATION]], %arg0, %arg1)
    // CHECK-NEXT: tti.experimental_lock_acquire
    ttg.local_scatter %dst[%indices], %values {axis = 1 : i32}
        : !ttg.memdesc<4x32xi32, #scatter_shared, #ttg.shared_memory, mutable>,
        tensor<4x32xi32, #scatter_blocked>, tensor<4x32xi32, #scatter_blocked>
    // CHECK: tti.experimental_lock_release
    // CHECK-NEXT: ttg.local_scatter %[[DESTINATION]][%arg0], %arg1
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.call @[[$SCATTER_HELPER]](%[[DESTINATION]], %arg0, %arg1)
    // CHECK-NEXT: tti.experimental_lock_acquire
    ttg.local_scatter %dst[%indices], %values {axis = 1 : i32}
        : !ttg.memdesc<4x32xi32, #scatter_shared, #ttg.shared_memory, mutable>,
        tensor<4x32xi32, #scatter_blocked>, tensor<4x32xi32, #scatter_blocked>
    // CHECK-NOT: tt.call @[[$SCATTER_HELPER]]
    // CHECK: ttg.local_atomic_scatter_rmw
    %old = ttg.local_atomic_scatter_rmw add, %dst[%indices], %values
        {axis = 1 : i32} : (!ttg.memdesc<4x32xi32, #scatter_shared,
        #ttg.shared_memory, mutable>, tensor<4x32xi32, #scatter_blocked>,
        tensor<4x32xi32, #scatter_blocked>) -> tensor<4x32xi32, #scatter_blocked>
    tt.return
  }
}

// -----

// The startup wait covers the worker warps; scatter checks stay CTA-local.
#scatter_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#scatter_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[1, 0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 512 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @amd_multi_cta_ws_startup_and_scatter
  // CHECK: llvm.fence syncscope("cluster") release
  // CHECK-NEXT: amdg.cluster_barrier_arrive
  // CHECK-NEXT: ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4>}
  // CHECK-NEXT: default {
  // CHECK-NEXT: amdg.cluster_barrier_wait
  // CHECK-NEXT: ttg.warp_yield
  // CHECK-NEXT: }
  // CHECK-NEXT: partition0() num_warps(4) {
  // CHECK-NEXT: amdg.cluster_barrier_wait
  // CHECK-NEXT: ttg.warp_return
  // CHECK-NEXT: } : () -> ()
  // CHECK-NEXT: llvm.fence syncscope("cluster") acquire
  // CHECK-NOT: amdg.cluster_barrier
  // CHECK: ttg.warp_specialize
  // CHECK: partition0
  // CHECK-NOT: amdg.cluster_barrier
  // CHECK: ttg.local_scatter
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: tt.call @__triton_consan_verify_local_scatter_destinations
  // CHECK-NEXT: ttg.warp_return
  // CHECK-NOT: amdg.cluster_barrier
  // CHECK: tt.return
  tt.func public @amd_multi_cta_ws_startup_and_scatter() {
    %dst = ttg.local_alloc {allocation.offset = 0 : i32}
        : () -> !ttg.memdesc<4x32xi32, #scatter_shared, #ttg.shared_memory, mutable>
    ttg.warp_specialize(%dst) attributes {actualRegisters = array<i32: 32, 32>, allocation.offset = 0 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !ttg.memdesc<4x32xi32, #scatter_shared, #ttg.shared_memory, mutable>) num_warps(4) {
      %indices = arith.constant dense<0> : tensor<4x32xi32, #scatter_blocked>
      %values = arith.constant dense<1> : tensor<4x32xi32, #scatter_blocked>
      ttg.local_scatter %arg0[%indices], %values {axis = 1 : i32}
          : !ttg.memdesc<4x32xi32, #scatter_shared, #ttg.shared_memory, mutable>,
          tensor<4x32xi32, #scatter_blocked>, tensor<4x32xi32, #scatter_blocked>
      ttg.warp_return
    } : (!ttg.memdesc<4x32xi32, #scatter_shared, #ttg.shared_memory, mutable>) -> ()
    tt.return
  }
}

// -----

// The startup wait must cover all 12 worker warps, including the 2 padding
// warps that AllocateWarpGroups adds after the 8- and 2-warp partitions.
// Each partition's warp count must be a power of two. To include all 12
// worker warps in the startup wait, ConSan creates partitions of 8 and 4 warps.
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 16 : i32} {
  // CHECK-LABEL: @amd_multi_cta_startup_split_workers
  // CHECK: tti.experimental_lock_release
  // CHECK-NEXT: llvm.fence syncscope("cluster") release
  // CHECK-NEXT: amdg.cluster_barrier_arrive
  // CHECK-NEXT: ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4, 12>}
  // CHECK-NEXT: default {
  // CHECK-NEXT: amdg.cluster_barrier_wait
  // CHECK-NEXT: ttg.warp_yield
  // CHECK-NEXT: }
  // CHECK-NEXT: partition0() num_warps(8) {
  // CHECK-NEXT: amdg.cluster_barrier_wait
  // CHECK-NEXT: ttg.warp_return
  // CHECK-NEXT: }
  // CHECK-NEXT: partition1() num_warps(4) {
  // CHECK-NEXT: amdg.cluster_barrier_wait
  // CHECK-NEXT: ttg.warp_return
  // CHECK-NEXT: } : () -> ()
  // CHECK-NEXT: llvm.fence syncscope("cluster") acquire
  tt.func public @amd_multi_cta_startup_split_workers() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4, 12, 14>}
    default {
      ttg.warp_yield
    }
    partition0() num_warps(8) {
      ttg.warp_return
    }
    partition1() num_warps(2) {
      ttg.warp_return
    }
    // Padding added by AllocateWarpGroups.
    partition2() num_warps(2) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

// Poisoning an allocation inside a worker partition requires only a local
// barrier.
#partition_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 512 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @amd_multi_cta_poison_in_partition
  // CHECK: llvm.fence syncscope("cluster") acquire
  // CHECK: partition0(
  // CHECK: %[[BUFFER:.*]] = ttg.local_alloc
  // CHECK: ttg.local_store {{.*}}, %[[BUFFER]]
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NOT: amdg.cluster_barrier
  // CHECK-NOT: ttg.warp_specialize
  // CHECK: ttg.warp_return
  tt.func public @amd_multi_cta_poison_in_partition() {
    ttg.warp_specialize() attributes {actualRegisters = array<i32: 32, 32>, allocation.offset = 0 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      %buffer = ttg.local_alloc {allocation.offset = 0 : i32}
          : () -> !ttg.memdesc<4x32xi32, #partition_shared, #ttg.shared_memory, mutable>
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

// A split cluster barrier arrival records the CTA's arrival in ConSan's
// barrier state without blocking. The wait polls that state until a completed
// phase is available, then runs the hardware wait.
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @amd_cluster_barrier_split_phase
  // CHECK: llvm.fence syncscope("cluster") acquire
  // CHECK: tti.experimental_lock_acquire
  // CHECK-NEXT: tt.call @__triton_consan_cluster_barrier_arrive{{.*}}(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NEXT: tti.experimental_lock_release
  // CHECK-NOT: cf.
  // CHECK: tti.experimental_assert_uniform %{{.*}}, "CTA arrived at a cluster barrier twice in the same phase"
  // CHECK-NOT: cf.
  // CHECK: tti.experimental_assert_uniform %{{.*}}, "Cluster barrier arrival before waiting on the previous phase"
  // CHECK-NOT: cf.
  // CHECK: tti.experimental_assert_uniform %{{.*}}, "Cluster barrier completion lost: a thread has not waited on the previous phase"
  // CHECK-NEXT: amdg.cluster_barrier_arrive
  // CHECK: cf.br ^[[POLL:bb[0-9]+]]
  // CHECK-NEXT: ^[[POLL]]:
  // CHECK-NEXT: tti.experimental_lock_acquire
  // CHECK-NEXT: tt.call @__triton_consan_cluster_barrier_wait{{.*}}(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NEXT: ttg.barrier global_write
  // CHECK-NEXT: %[[OK:.*]] = tt.call @__triton_consan_check_all_active_waiting
  // CHECK-NEXT: tti.experimental_lock_release
  // CHECK: tti.experimental_assert_uniform %{{.*}}, "Deadlock detected at a cluster barrier: every active thread of a CTA that has not arrived is waiting"
  // CHECK-NEXT: tti.experimental_assert_uniform %[[OK]], "Deadlock detected at a cluster barrier"
  // CHECK: cf.cond_br %{{.*}}, ^[[DONE:bb[0-9]+]], ^[[POLL]]
  // CHECK-NEXT: ^[[DONE]]:
  // CHECK-NEXT: amdg.cluster_barrier_wait
  // CHECK: tti.experimental_lock_acquire
  // CHECK: tt.call @__triton_consan_set_active_mask{{.*}}(%c0_i32{{[_0-9]*}},
  // CHECK: tt.return
  tt.func public @amd_cluster_barrier_split_phase() {
    amdg.cluster_barrier_arrive
    amdg.cluster_barrier_wait
    tt.return
  }
}

// -----

// A split cluster barrier used across warp_specialize. All regions use the
// single split barrier slot (slot 0), with one base thread per region
// (default = 0, partition0 = 1). Entering warp_specialize copies the parent's
// pending completion to every region, since each region must wait for it.
// After the join, ConSan checks that all regions consumed the same
// completions. The barrier orders execution only, so neither the arrival nor
// the wait publishes memory visibility.
#ws_cluster_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#ws_cluster_blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 512 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @amd_cluster_barrier_in_warp_specialize
  // CHECK: tt.call @__triton_consan_cluster_barrier_arrive{{.*}}(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NOT: publish_cluster
  // CHECK: amdg.cluster_barrier_arrive
  // CHECK-NOT: publish_cluster
  // CHECK: tti.experimental_lock_acquire
  // CHECK-NEXT: arith.constant 5 : i32
  // CHECK-NEXT: tt.call @__triton_consan_set_active_mask{{.*}}(%c5_i32
  // CHECK-NEXT: arith.constant 0 : i32
  // CHECK-NEXT: arith.constant 3 : i64
  // CHECK-NEXT: tt.call @__triton_consan_enter_cluster_barrier_scope{{.*}}(%c0_i32{{[_0-9]*}}, %c3_i64{{[_0-9]*}}, %{{.*}})
  // CHECK-NOT: publish_cluster
  // CHECK: tti.experimental_lock_release
  // CHECK-NEXT: ttg.warp_specialize({{.*}}consan.extra_capture_bytes = 48 : i32
  // CHECK-NEXT: default {
  // CHECK-NOT: publish_cluster
  // CHECK: tt.call @__triton_consan_cluster_barrier_wait{{.*}}(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NOT: publish_cluster
  // CHECK: amdg.cluster_barrier_wait
  // CHECK-NOT: publish_cluster
  // CHECK: tt.call @__triton_consan_cluster_barrier_arrive{{.*}}(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NOT: publish_cluster
  // CHECK: amdg.cluster_barrier_arrive
  // CHECK-NOT: publish_cluster
  // CHECK: tt.call @__triton_consan_cluster_barrier_wait{{.*}}(%c0_i32{{[_0-9]*}}, %c0_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NOT: publish_cluster
  // CHECK: amdg.cluster_barrier_wait
  // CHECK-NOT: publish_cluster
  // CHECK: partition0(
  // CHECK-NOT: publish_cluster
  // CHECK: tt.call @__triton_consan_cluster_barrier_wait{{.*}}(%c0_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NOT: publish_cluster
  // CHECK: amdg.cluster_barrier_wait
  // CHECK-NOT: publish_cluster
  // CHECK: tt.call @__triton_consan_cluster_barrier_wait{{.*}}(%c0_i32{{[_0-9]*}}, %c1_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NOT: publish_cluster
  // CHECK: amdg.cluster_barrier_wait
  // CHECK-NOT: publish_cluster
  // CHECK: ttg.warp_return
  // CHECK-NEXT: } : (
  // CHECK: tt.call @__triton_consan_publish_cta_visibility
  // CHECK: tti.experimental_lock_acquire
  // CHECK-NEXT: %[[AGREE:.*]] = tt.call @__triton_consan_exit_cluster_barrier_scope{{.*}}(%c0_i32{{[_0-9]*}}, %{{.*}})
  // CHECK-NEXT: tti.experimental_lock_release
  // CHECK-NEXT: tti.experimental_assert_uniform %[[AGREE]], "Cluster barrier completion not consumed by every warp-specialized thread"
  tt.func public @amd_cluster_barrier_in_warp_specialize() {
    %buffer = ttg.local_alloc {allocation.offset = 0 : i32}
        : () -> !ttg.memdesc<128xi32, #ws_cluster_shared, #ttg.shared_memory, mutable>
    amdg.cluster_barrier_arrive
    ttg.warp_specialize(%buffer) attributes {actualRegisters = array<i32: 32, 32>, allocation.offset = 0 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      %value = ttg.local_load %buffer
          : !ttg.memdesc<128xi32, #ws_cluster_shared, #ttg.shared_memory, mutable>
          -> tensor<128xi32, #ws_cluster_blocked>
      amdg.cluster_barrier_wait
      ttg.barrier local
      amdg.cluster_barrier_arrive
      amdg.cluster_barrier_wait
      ttg.warp_yield
    }
    partition0(%arg0: !ttg.memdesc<128xi32, #ws_cluster_shared, #ttg.shared_memory, mutable>) num_warps(4) {
      amdg.cluster_barrier_wait
      amdg.cluster_barrier_wait
      ttg.warp_return
    } : (!ttg.memdesc<128xi32, #ws_cluster_shared, #ttg.shared_memory, mutable>) -> ()
    tt.return
  }
}

// -----

// Check that ConSan emits one arrive/wait pair before the atomic for each
// implicit cluster barrier introduced by its lowering: one for release, one
// for acquire (two for acq_rel), and one for a result shared across CTAs,
// which replaces the acquire-side barrier. Cover buffer atomics, plus a
// relaxed atomic that needs no cluster barrier.
#atomic_split = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1]]}>
#atomic_replicated = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @amd_cluster_barrier_atomic_stages
  // CHECK: llvm.fence syncscope("cluster") acquire
  // CHECK: amdg.cluster_barrier_wait
  // CHECK-COUNT-4: tt.call @__triton_consan_cluster_barrier_
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.atomic_rmw add, acq_rel
  // CHECK-COUNT-2: tt.call @__triton_consan_cluster_barrier_
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.atomic_rmw add, acquire
  // CHECK-COUNT-2: tt.call @__triton_consan_cluster_barrier_
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.atomic_rmw add, release
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.atomic_rmw add, relaxed, gpu, %{{.*}} : (tensor<256x
  // CHECK-COUNT-2: tt.call @__triton_consan_cluster_barrier_
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.atomic_rmw add, relaxed, gpu, %{{.*}} : (tensor<128x
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.call @__triton_consan_cluster_barrier_arrive
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tti.experimental_assert_uniform %{{.*}}, "CTA arrived at a cluster barrier twice in the same phase; the lowering of amdg.buffer_atomic_rmw emits an arrive at the cluster barrier"
  // CHECK: tti.experimental_assert_uniform %{{.*}}, "Cluster barrier arrival before waiting on the previous phase; the lowering of amdg.buffer_atomic_rmw emits an arrive at the cluster barrier"
  // CHECK: tti.experimental_assert_uniform %{{.*}}, "Cluster barrier completion lost: a thread has not waited on the previous phase; the lowering of amdg.buffer_atomic_rmw emits an arrive at the cluster barrier"
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.call @__triton_consan_cluster_barrier_wait
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.call @__triton_consan_cluster_barrier_arrive
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.call @__triton_consan_cluster_barrier_wait
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: amdg.buffer_atomic_rmw add, acq_rel
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.return
  tt.func public @amd_cluster_barrier_atomic_stages(
      %ptrs: tensor<256x!tt.ptr<i32>, #atomic_split>,
      %vals: tensor<256xi32, #atomic_split>,
      %shared_ptrs: tensor<128x!tt.ptr<i32>, #atomic_replicated>,
      %shared_vals: tensor<128xi32, #atomic_replicated>,
      %base: !tt.ptr<i32>, %offsets: tensor<256xi32, #atomic_split>) {
    amdg.cluster_barrier_arrive
    amdg.cluster_barrier_wait
    %0 = tt.atomic_rmw add, acq_rel, gpu, %ptrs, %vals : (tensor<256x!tt.ptr<i32>, #atomic_split>, tensor<256xi32, #atomic_split>) -> tensor<256xi32, #atomic_split>
    %1 = tt.atomic_rmw add, acquire, gpu, %ptrs, %vals : (tensor<256x!tt.ptr<i32>, #atomic_split>, tensor<256xi32, #atomic_split>) -> tensor<256xi32, #atomic_split>
    %2 = tt.atomic_rmw add, release, gpu, %ptrs, %vals : (tensor<256x!tt.ptr<i32>, #atomic_split>, tensor<256xi32, #atomic_split>) -> tensor<256xi32, #atomic_split>
    %3 = tt.atomic_rmw add, relaxed, gpu, %ptrs, %vals : (tensor<256x!tt.ptr<i32>, #atomic_split>, tensor<256xi32, #atomic_split>) -> tensor<256xi32, #atomic_split>
    %4 = tt.atomic_rmw add, relaxed, gpu, %shared_ptrs, %shared_vals : (tensor<128x!tt.ptr<i32>, #atomic_replicated>, tensor<128xi32, #atomic_replicated>) -> tensor<128xi32, #atomic_replicated>
    tt.store %shared_ptrs, %4 : tensor<128x!tt.ptr<i32>, #atomic_replicated>
    %5 = amdg.buffer_atomic_rmw add, acq_rel, gpu, %vals, %base[%offsets] : !tt.ptr<i32> -> tensor<256xi32, #atomic_split>
    tt.return
  }
}

// -----

// Check that ConSan emits no arrive/wait calls for the atomic's implicit
// cluster barriers when the kernel has no explicit split cluster barriers.
#ws_atomic_blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @amd_warp_specialized_atomic_without_split_barrier
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.atomic_rmw add, acq_rel
  // CHECK-NOT: @__triton_consan_cluster_barrier_
  // CHECK: tt.return
  tt.func public @amd_warp_specialized_atomic_without_split_barrier(
      %ptrs: tensor<256x!tt.ptr<i32>, #ws_atomic_blocked>,
      %vals: tensor<256xi32, #ws_atomic_blocked>) {
    %0 = tt.atomic_rmw add, acq_rel, gpu, %ptrs, %vals : (tensor<256x!tt.ptr<i32>, #ws_atomic_blocked>, tensor<256xi32, #ws_atomic_blocked>) -> tensor<256xi32, #ws_atomic_blocked>
    ttg.warp_specialize() attributes {actualRegisters = array<i32: 32, 32>, allocation.offset = 0 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

#lifetime_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#lifetime_smem = #ttg.shared_memory
#lifetime_blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 64 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: @amd_payload_rejects_live_barrier_storage
  tt.func public @amd_payload_rejects_live_barrier_storage(
      %indices: tensor<16xi32, #lifetime_blocked>,
      %values: tensor<16xi32, #lifetime_blocked>,
      %partial: tensor<1xi32, #lifetime_blocked>) {
    %payload = ttg.local_alloc {allocation.offset = 0 : i32}
        : () -> !ttg.memdesc<16xi32, #lifetime_shared, #lifetime_smem, mutable>
    %barrier = ttg.local_alloc {allocation.offset = 0 : i32}
        : () -> !ttg.memdesc<1xi64, #lifetime_shared, #lifetime_smem, mutable>
    %uninitialized = ttg.local_alloc {allocation.offset = 8 : i32}
        : () -> !ttg.memdesc<1xi64, #lifetime_shared, #lifetime_smem, mutable>
    amdg.init_barrier %barrier, 1
        : !ttg.memdesc<1xi64, #lifetime_shared, #lifetime_smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_barrier_can_init
    // CHECK: ttg.local_load
    %value = ttg.local_load %payload
        : !ttg.memdesc<16xi32, #lifetime_shared, #lifetime_smem, mutable>
        -> tensor<16xi32>
    // CHECK: tt.call @__triton_consan_verify_barrier_can_init
    // CHECK: ttg.local_atomic_scatter_rmw
    %old = ttg.local_atomic_scatter_rmw add, %payload[%indices], %values
        {axis = 0 : i32} : (!ttg.memdesc<16xi32, #lifetime_shared,
        #lifetime_smem, mutable>, tensor<16xi32, #lifetime_blocked>,
        tensor<16xi32, #lifetime_blocked>) -> tensor<16xi32, #lifetime_blocked>
    // CHECK-NOT: tt.call @__triton_consan_track_barrier_write_for_buffer
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: "Barrier used before initialization or after invalidation"
    // CHECK: amdg.async_copy_mbarrier_arrive
    amdg.async_copy_mbarrier_arrive %uninitialized
        : !ttg.memdesc<1xi64, #lifetime_shared, #lifetime_smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_verify_read_visibility
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier invalidated while a thread is waiting"
    // CHECK: tt.call @__triton_consan_clear_barrier_write_tracking
    // CHECK: tt.call @__triton_consan_clear_barrier_read_tracking
    // CHECK-NOT: tt.call @__triton_consan_invalidate_barrier_storage
    // CHECK: tt.call @__triton_consan_publish_write_visibility
    // CHECK: ttg.local_store
    ttg.local_store %values, %payload : tensor<16xi32, #lifetime_blocked>
        -> !ttg.memdesc<16xi32, #lifetime_shared, #lifetime_smem, mutable>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    // CHECK: tt.call @__triton_consan_init_barrier_state
    amdg.init_barrier %barrier, 1
        : !ttg.memdesc<1xi64, #lifetime_shared, #lifetime_smem, mutable>
    %slice = ttg.memdesc_subslice %payload [1]
        : !ttg.memdesc<16xi32, #lifetime_shared, #lifetime_smem, mutable>
        -> !ttg.memdesc<1xi32, #lifetime_shared, #lifetime_smem, mutable, 16>
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    // CHECK: ttg.local_store
    ttg.local_store %partial, %slice : tensor<1xi32, #lifetime_blocked>
        -> !ttg.memdesc<1xi32, #lifetime_shared, #lifetime_smem, mutable, 16>
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: "Barrier used before initialization or after invalidation"
    // CHECK: amdg.async_copy_mbarrier_arrive
    amdg.async_copy_mbarrier_arrive %barrier
        : !ttg.memdesc<1xi64, #lifetime_shared, #lifetime_smem, mutable>
    tt.return
  }
}

// -----

// Partitioned padded allocations have several simultaneous physical bases.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [2, 1], order = [1, 0]}>
#inner_padded = #ttg.padded_shared<[128:+4] {order = [1, 0], shape = [4, 16]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner_padded}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 66592 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 2 : i32} {
  // CHECK-LABEL: @partitioned_padded_local_load_store
  // CHECK: ttg.local_alloc {allocation.offset = [0 : i32, 65536 : i32]}
  // CHECK: tt.call @__triton_consan_verify_write_visibility
  // CHECK: tt.call @__triton_consan_verify_read_visibility
  // CHECK: ttg.local_store
  // CHECK: tt.call @__triton_consan_verify_write_visibility
  // CHECK: ttg.local_load
  tt.func public @partitioned_padded_local_load_store(%value: tensor<16x16xf16, #blocked>) {
    %buffer = ttg.local_alloc {allocation.offset = [0 : i32, 65536 : i32]} : () -> !ttg.memdesc<16x16xf16, #partitioned, #smem, mutable>
    ttg.local_store %value, %buffer : tensor<16x16xf16, #blocked> -> !ttg.memdesc<16x16xf16, #partitioned, #smem, mutable>
    %loaded = ttg.local_load %buffer : !ttg.memdesc<16x16xf16, #partitioned, #smem, mutable> -> tensor<16x16xf16, #blocked>
    tt.return
  }
}

// -----

// Each partitioned subview has its own sanitizer lane; runtime descriptor
// selection must retain the physical base and state mask of either piece.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [2, 1], order = [1, 0]}>
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 66592 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 2 : i32} {
  // CHECK-LABEL: @partitioned_shared_subslice_masks
  // CHECK: arith.constant dense<[true, false]> : tensor<2xi1
  // CHECK: tt.call @__triton_consan_verify_write_visibility
  // CHECK: tt.call @__triton_consan_verify_read_visibility
  // CHECK: ttg.local_store
  // CHECK: arith.constant dense<[false, true]> : tensor<2xi1
  // CHECK: tt.call @__triton_consan_verify_write_visibility
  // CHECK: ttg.local_load
  // CHECK: tti.experimental_memdesc_to_i32
  // CHECK: tti.experimental_memory_offset_to_i32 0, shared_mem
  // CHECK: tti.experimental_memory_offset_to_i32 65536, shared_mem
  // CHECK: ttg.local_load
  tt.func public @partitioned_shared_subslice_masks(%value: tensor<4x16xf16, #blocked>, %choose: i1) {
    %buffer = ttg.local_alloc {allocation.offset = [0 : i32, 65536 : i32]} : () -> !ttg.memdesc<16x16xf16, #partitioned, #smem, mutable>
    %first = ttg.memdesc_subslice %buffer [0, 0] : !ttg.memdesc<16x16xf16, #partitioned, #smem, mutable> -> !ttg.memdesc<4x16xf16, #partitioned, #smem, mutable, 16x16>
    %second = ttg.memdesc_subslice %buffer [4, 0] : !ttg.memdesc<16x16xf16, #partitioned, #smem, mutable> -> !ttg.memdesc<4x16xf16, #partitioned, #smem, mutable, 16x16>
    ttg.local_store %value, %first : tensor<4x16xf16, #blocked> -> !ttg.memdesc<4x16xf16, #partitioned, #smem, mutable, 16x16>
    %loaded = ttg.local_load %second : !ttg.memdesc<4x16xf16, #partitioned, #smem, mutable, 16x16> -> tensor<4x16xf16, #blocked>
    %selected = arith.select %choose, %first, %second : !ttg.memdesc<4x16xf16, #partitioned, #smem, mutable, 16x16>
    %dynamic = ttg.local_load %selected : !ttg.memdesc<4x16xf16, #partitioned, #smem, mutable, 16x16> -> tensor<4x16xf16, #blocked>
    tt.return
  }
}

// -----

// A fused TDM load must track every physical destination independently.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 16384 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @fused_tdm_tracks_all_destinations
  // CHECK: arith.constant dense<[true, false]> : tensor<2xi1
  // CHECK: tt.call @__triton_consan_verify_write_visibility
  // CHECK: tt.call @__triton_consan_verify_read_visibility
  // CHECK: tt.call @__triton_consan_stage_access_for_commit
  // CHECK: arith.constant dense<[false, true]> : tensor<2xi1
  // CHECK: tt.call @__triton_consan_verify_write_visibility
  // CHECK: tt.call @__triton_consan_verify_read_visibility
  // CHECK: tt.call @__triton_consan_stage_access_for_commit
  // CHECK: tt.call @__triton_consan_commit_accesses
  // CHECK: amdg.async_tdm_fused_copy_global_to_local
  tt.func public @fused_tdm_tracks_all_destinations(%desc0: !tt.tensordesc<64x64xf16, #shared>, %desc1: !tt.tensordesc<64x64xf16, #shared>) {
    %first = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %second = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %token = amdg.async_tdm_fused_copy_global_to_local %desc0, %desc1 into %first, %second {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// Direct-to-LDS buffer loads participate in ordinary asynchronous-copy
// commit groups instead of being treated as synchronous shared-memory writes.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 8192 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @buffer_load_to_local_tracks_async_commit
  tt.func public @buffer_load_to_local_tracks_async_commit(%ptr: !tt.ptr<f32>, %offsets: tensor<32x64xi32, #blocked>) {
    %buffer = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_verify_read_visibility
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: amdg.buffer_load_to_local
    %token = amdg.buffer_load_to_local %ptr[%offsets] into %buffer : !tt.ptr<f32>[tensor<32x64xi32, #blocked>] -> <32x64xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK: ttg.async_commit_group
    %group = ttg.async_commit_group tokens %token
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_writes
    // CHECK-NOT: tt.call @__triton_consan_clear_outstanding_commits_transfer_
    // CHECK: ttg.async_wait
    %wait = ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

// Packed transposed LDS loads receive the synchronous read instrumentation
// described by their declared memory effects.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 1024 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @packed_transposed_load_tracks_read
  tt.func public @packed_transposed_load_tracks_read() {
    %buffer = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<16x64xi8, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_set_read_visibility
    // CHECK: amdg.local_load_packed_transposed
    %value = amdg.local_load_packed_transposed %buffer : !ttg.memdesc<16x64xi8, #shared, #smem, mutable> -> tensor<32x32xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 16}>>
    tt.return
  }
}

// -----

// An asynchronous LDS-to-global store is an outstanding shared-memory read;
// a following write must check it, and the wait retires it and updates
// read visibility.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 4096 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @async_copy_local_to_global_tracks_reads
  tt.func public @async_copy_local_to_global_tracks_reads(%dst: tensor<32x32x!tt.ptr<f32>, #blocked>, %value: tensor<32x32xf32, #blocked>) {
    %buffer = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: amdg.async_copy_local_to_global
    %token = amdg.async_copy_local_to_global %buffer, %dst : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK: ttg.async_commit_group
    %group = ttg.async_commit_group tokens %token
    // CHECK: tt.call @__triton_consan_check_outstanding_commits
    // CHECK: "Accessing buffer with pending access. Pending access type: async_copy_shared_to_global"
    // CHECK: ttg.local_store
    ttg.local_store %value, %buffer : tensor<32x32xf32, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_reads
    // CHECK-NOT: tt.call @__triton_consan_clear_outstanding_commits_transfer_
    // CHECK: ttg.async_wait
    %wait = ttg.async_wait %group {num = 0 : i32}
    tt.return
  }
}

// -----

// Like ttg.async_wait, amdg.async_wait clears completed async-store commit
// entries and updates read visibility.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 4096 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @lowered_async_wait_transfers_reads
  tt.func public @lowered_async_wait_transfers_reads(%dst: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    %buffer = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %token = amdg.async_copy_local_to_global %buffer, %dst : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %group = ttg.async_commit_group tokens %token
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_reads
    // CHECK-NOT: tt.call @__triton_consan_clear_outstanding_commits_transfer_
    // CHECK: amdg.async_wait
    amdg.async_wait {"ttg.num_commit_groups" = 0 : i64, num_inst = 0 : i32}
    tt.return
  }
}

// -----

// Async loads and stores have separate commit tables. Every commit group
// advances both, even if it contains only one direction, and a wait applies the
// same count to both: loads transfer write visibility and stores read
// visibility.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 8192 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @async_copy_load_store_streams
  tt.func public @async_copy_load_store_streams(%src: tensor<32x32x!tt.ptr<f32>, #blocked>, %dst: tensor<32x32x!tt.ptr<f32>, #blocked>, %value: tensor<32x32xf32, #blocked>) {
    %loaded = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %stored = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_stage_access_for_commit{{.*}}(%{{.*}}, %{{.*}}, %{{.*}}, %[[LOADS:.*]]) :
    // CHECK: ttg.async_copy_global_to_local
    %load = ttg.async_copy_global_to_local %src, %loaded : tensor<32x32x!tt.ptr<f32>, #blocked> -> <32x32xf32, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_commit_accesses{{.*}}(%{{.*}}, %{{.*}}, %[[LOADS]])
    // CHECK: tt.call @__triton_consan_commit_accesses{{.*}}(%{{.*}}, %{{.*}}, %[[STORES:[^)]+]])
    // CHECK: ttg.async_commit_group
    %load_group = ttg.async_commit_group tokens %load
    // CHECK: tt.call @__triton_consan_stage_access_for_commit{{.*}}(%{{.*}}, %{{.*}}, %{{.*}}, %[[STORES]]) :
    // CHECK: amdg.async_copy_local_to_global
    %store = amdg.async_copy_local_to_global %stored, %dst : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    // CHECK: tt.call @__triton_consan_commit_accesses{{.*}}(%{{.*}}, %{{.*}}, %[[LOADS]])
    // CHECK: tt.call @__triton_consan_commit_accesses{{.*}}(%{{.*}}, %{{.*}}, %[[STORES]])
    // CHECK: ttg.async_commit_group
    %store_group = ttg.async_commit_group tokens %store
    // CHECK: %[[LOAD_COUNT:.*]] = arith.constant 1 : i32
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_writes{{.*}}(%{{.*}}, %{{.*}}, %[[LOAD_COUNT]], %{{.*}}, %[[LOADS]], %{{.*}})
    // CHECK: %[[STORE_COUNT:.*]] = arith.constant 1 : i32
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_reads{{.*}}(%{{.*}}, %{{.*}}, %[[STORE_COUNT]], %{{.*}}, %[[STORES]], %{{.*}})
    // CHECK: amdg.async_wait
    amdg.async_wait {"ttg.num_commit_groups" = 1 : i64, num_inst = 0 : i32}
    // CHECK: tt.call @__triton_consan_check_outstanding_commits{{.*}}(%{{.*}}, %{{.*}}, %{{.*}}, %[[STORES]], %{{.*}})
    // CHECK-NEXT: "Accessing buffer with pending access. Pending access type: async_copy_shared_to_global"
    // CHECK: ttg.local_store
    ttg.local_store %value, %stored : tensor<32x32xf32, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// Both commit tables are passed into the partition as extra captures, which must
// fit the space reserved by capture preparation.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 8192 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 5 : i32} {
  // CHECK-LABEL: @async_copy_streams_in_partition
  tt.func public @async_copy_streams_in_partition(%ptr: !tt.ptr<f32>) {
    %loaded = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %stored = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    ttg.warp_specialize(%ptr, %loaded, %stored) attributes {actualRegisters = array<i32: 32, 32>, allocation.offset = 0 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      ttg.warp_yield
    }
    // CHECK: partition0
    // CHECK: tt.call @__triton_consan_stage_access_for_commit{{.*}}(%{{.*}}, %{{.*}}, %{{.*}}, %[[LOADS:arg[0-9]+]]) :
    // CHECK: ttg.async_copy_global_to_local
    // CHECK: tt.call @__triton_consan_stage_access_for_commit{{.*}}(%{{.*}}, %{{.*}}, %{{.*}}, %[[STORES:arg[0-9]+]]) :
    // CHECK: amdg.async_copy_local_to_global
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_writes{{.*}}(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[LOADS]], %arg{{[0-9]+}})
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_reads{{.*}}(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[STORES]], %arg{{[0-9]+}})
    partition0(%arg0: !tt.ptr<f32>, %arg1: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, %arg2: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>) num_warps(1) {
      %ptrs = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #blocked>
      %load = ttg.async_copy_global_to_local %ptrs, %arg1 : tensor<32x32x!tt.ptr<f32>, #blocked> -> <32x32xf32, #shared, #smem, mutable>
      %store = amdg.async_copy_local_to_global %arg2, %ptrs : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f32>, #blocked>
      %group = ttg.async_commit_group tokens %load, %store
      amdg.async_wait {"ttg.num_commit_groups" = 0 : i64, num_inst = 0 : i32}
      ttg.warp_return
    } : (!tt.ptr<f32>, !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, !ttg.memdesc<32x32xf32, #shared, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

// TDM gather and scatter use the TDM commit class and transfer both their
// outstanding writes and reads when the TDM wait completes.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#idx_parent = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @tdm_gather_scatter_track_commits
  tt.func public @tdm_gather_scatter_track_commits(%desc: !tt.tensordesc<64x128xf16>, %rows: tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_parent}>>) {
    %buffer = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<256x128xf16, #shared, #smem, mutable>
    %tdm_view = ttg.memdesc_subslice %buffer [0, 0] : !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128>
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK: amdg.async_tdm_gather
    %gather = amdg.async_tdm_gather %desc[%rows] to %tdm_view : tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_parent}>>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128> -> !tt.tensordesc<64x128xf16>
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: tt.call @__triton_consan_commit_accesses
    // CHECK: amdg.async_tdm_scatter
    %scatter = amdg.async_tdm_scatter %desc[%rows] from %tdm_view : tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_parent}>>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128> -> !tt.tensordesc<64x128xf16>
    // CHECK: tt.call @__triton_consan_clear_outstanding_commits_transfer_both
    // CHECK: amdg.async_tdm_wait
    %wait = amdg.async_tdm_wait %scatter {num = 0 : i32}
    tt.return
  }
}

// -----

// Barrier-completing TDM gather and scatter publish their own accesses through
// the real barrier instead of creating implicit TDM commit groups.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#idx_parent = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @tdm_gather_scatter_track_barrier
  tt.func public @tdm_gather_scatter_track_barrier(%desc: !tt.tensordesc<64x128xf16>, %rows: tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_parent}>>) {
    %buffer = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<256x128xf16, #shared, #smem, mutable>
    %tdm_view = ttg.memdesc_subslice %buffer [0, 0] : !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128>
    %barrier = ttg.local_alloc {allocation.offset = 65536 : i32} : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    amdg.init_barrier %barrier, 8 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier used before initialization or after invalidation"
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier arrive underflow: current count or tx-count would become invalid"
    // CHECK-NOT: tt.call @__triton_consan_update_barrier_state
    // CHECK-NOT: tt.call @__triton_consan_commit_accesses
    // CHECK: amdg.async_tdm_gather
    %gather = amdg.async_tdm_gather %desc[%rows] to %tdm_view, barrier = %barrier : tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_parent}>>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128>, !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier used before initialization or after invalidation"
    // CHECK: tti.experimental_assert_uniform {{.*}}, "Barrier arrive underflow: current count or tx-count would become invalid"
    // CHECK-NOT: tt.call @__triton_consan_update_barrier_state
    // CHECK-NOT: tt.call @__triton_consan_commit_accesses
    // CHECK: amdg.async_tdm_scatter
    %scatter = amdg.async_tdm_scatter %desc[%rows] from %tdm_view, barrier = %barrier : tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_parent}>>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128>, !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    tt.return
  }
}

// -----

#amd_convert_src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#amd_convert_parent = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#amd_convert_dst = #ttg.slice<{dim = 1, parent = #amd_convert_parent}>
#amd_convert_barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32, ttg.shared = 512 : i32, ttg.target = "hip:gfx1250", ttg.tensor_memory_size = 0 : i32} {
  // CHECK-LABEL: @amd_convert_layout_shared_scratch
  tt.func public @amd_convert_layout_shared_scratch(
      %value: tensor<128xi32, #amd_convert_src>) {
    %barrier = ttg.local_alloc {allocation.offset = 0 : i32}
        : () -> !ttg.memdesc<1xi64, #amd_convert_barrier, #ttg.shared_memory, mutable>
    amdg.init_barrier %barrier, 128
        : !ttg.memdesc<1xi64, #amd_convert_barrier, #ttg.shared_memory, mutable>
    %phase = amdg.arrive_barrier %barrier, 1
        : !ttg.memdesc<1xi64, #amd_convert_barrier, #ttg.shared_memory, mutable> -> i32
    amdg.wait_barrier %barrier, %phase
        : !ttg.memdesc<1xi64, #amd_convert_barrier, #ttg.shared_memory, mutable>
    // CHECK: ttg.local_dealloc
    ttg.local_dealloc %barrier
        : !ttg.memdesc<1xi64, #amd_convert_barrier, #ttg.shared_memory, mutable>
    // CHECK-NOT: tt.call @__triton_consan_verify_barrier_can_init
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: tt.call @__triton_consan_verify_read_visibility
    // CHECK: tt.call @__triton_consan_invalidate_barrier_storage
    // CHECK: tt.call @__triton_consan_publish_write_visibility
    // CHECK: ttg.convert_layout
    %converted = ttg.convert_layout %value
        {allocation.offset = 0 : i32, allocation.size = 512 : i32}
        : tensor<128xi32, #amd_convert_src>
        -> tensor<128xi32, #amd_convert_dst>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32, ttg.shared = 4 : i32, ttg.target = "hip:gfx1250", ttg.tensor_memory_size = 0 : i32} {
  // CHECK-LABEL: tt.func private @amd_scalar_atomic_callee
  // CHECK: tt.atomic_rmw
  tt.func private @amd_scalar_atomic_callee(%ptr: !tt.ptr<i32>) -> i32 {
    %one = arith.constant 1 : i32
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %one
        {allocation.offset = 0 : i32, allocation.size = 4 : i32}
        : (!tt.ptr<i32>, i32) -> i32
    tt.return %old : i32
  }

  // CHECK-LABEL: @amd_scalar_atomic_scratch_stays_cta_local
  tt.func public @amd_scalar_atomic_scratch_stays_cta_local(
      %ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
    %one = arith.constant 1 : i32
    // Skip cluster-state initialization.
    // CHECK: tti.experimental_lock_acquire
    // CHECK-NOT: arith.cmpi eq
    // CHECK: %[[AMD_SCALAR_CTA:.*]] = tti.experimental_cluster_cta_id
    // CHECK: %[[AMD_SCALAR_RECIPIENT:.*]] = arith.shli {{.*}}, %[[AMD_SCALAR_CTA]] : i32
    // CHECK-NOT: arith.cmpi eq
    // CHECK: tt.call @__triton_consan_verify_write_visibility{{.*}}%[[AMD_SCALAR_RECIPIENT]]
    // CHECK: tt.call @__triton_consan_verify_read_visibility{{.*}}%[[AMD_SCALAR_RECIPIENT]]
    // CHECK: tt.call @__triton_consan_publish_write_visibility{{.*}}%[[AMD_SCALAR_RECIPIENT]]
    // CHECK: tt.atomic_rmw
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %one
        {allocation.offset = 0 : i32, allocation.size = 4 : i32}
        : (!tt.ptr<i32>, i32) -> i32
    tt.store %out, %old : !tt.ptr<i32>
    // CHECK: tt.call @amd_scalar_atomic_callee
    %callee = tt.call @amd_scalar_atomic_callee(%ptr)
        {allocation.offset = 0 : i32, allocation.size = 4 : i32}
        : (!tt.ptr<i32>) -> i32
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 2056 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @async_copy_mbarrier_arrive(
  tt.func public @async_copy_mbarrier_arrive(%ptr: tensor<32x32x!tt.ptr<f16>, #blocked>) {
    %c0_i32 = arith.constant 0 : i32
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 2048 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 128 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // The copy stays invisible until a barrier or wait publishes it.
    // CHECK: tt.call @__triton_consan_publish_write_visibility{{.*}}(%{{[^,]+}}, %{{[^,]+}}, %c0_i64{{[_0-9]*}},
    // CHECK: tt.call @__triton_consan_stage_access_for_commit
    // CHECK: ttg.async_copy_global_to_local
    %copy = ttg.async_copy_global_to_local %ptr, %shmem : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_set_read_visibility{{.*}}(%{{[^,]+}}, %{{[^,]+}}, %c2_i64{{[_0-9]*}}, %c2_i64{{[_0-9]*}},
    // CHECK: tt.call @__triton_consan_track_barrier_write_for_buffer
    // CHECK: tt.call @__triton_consan_track_barrier_read_for_buffer
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state{{.*}}(%{{[^,]+}}, %{{[^,]+}}, %c128_i32{{[_0-9]*}},
    // CHECK: amdg.async_copy_mbarrier_arrive
    amdg.async_copy_mbarrier_arrive %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: amdg.wait_barrier
    // CHECK: tt.call @__triton_consan_transfer_visible_accesses
    // CHECK: tt.call @__triton_consan_verify_write_visibility
    // CHECK: ttg.local_load
    amdg.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %value = ttg.local_load %shmem : !ttg.memdesc<32x32xf16, #shared, #smem, mutable> -> tensor<32x32xf16, #blocked>
    // CHECK: ttg.async_commit_group
    // CHECK-NOT: @__triton_consan_publish_cta_visibility
    // CHECK: amdg.async_wait {num_inst = 0 : i32, ttg.num_commit_groups = 0 : i32}
    // CHECK-NOT: @__triton_consan_publish_cta_visibility
    // CHECK: amdg.async_wait {num_inst = 0 : i32, ttg.num_commit_groups = -1 : i32}
    %group = ttg.async_commit_group
    amdg.async_wait {num_inst = 0 : i32, ttg.num_commit_groups = 0 : i32}
    amdg.async_wait {num_inst = 0 : i32, ttg.num_commit_groups = -1 : i32}
    tt.return
  }
}

// -----

// async_copy_mbarrier_arrive arrivals use a separate logical thread than the TDM thread.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 8200 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @async_copy_mbarrier_arrive_with_tdm
  tt.func public @async_copy_mbarrier_arrive_with_tdm(%desc: !tt.tensordesc<32x32xf32>, %ptr: tensor<32x32x!tt.ptr<f16>, #blocked>) {
    %tile = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %shmem = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<32x32xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 128 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %tdm = amdg.async_tdm_copy_global_to_local %desc into %tile : !tt.tensordesc<32x32xf32> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %copy = ttg.async_copy_global_to_local %ptr, %shmem : tensor<32x32x!tt.ptr<f16>, #blocked> -> <32x32xf16, #shared, #smem, mutable>
    // CHECK: tt.call @__triton_consan_set_read_visibility{{.*}}(%{{[^,]+}}, %{{[^,]+}}, %c4_i64{{[_0-9]*}}, %c4_i64{{[_0-9]*}},
    // CHECK: amdg.async_copy_mbarrier_arrive
    amdg.async_copy_mbarrier_arrive %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 5 : i32} {
  // CHECK-LABEL: @async_copy_mbarrier_arrive_in_partition
  tt.func public @async_copy_mbarrier_arrive_in_partition() {
    %bar = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    amdg.init_barrier %bar, 32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: partition0
    // CHECK: tt.call @__triton_consan_set_read_visibility{{.*}}(%{{[^,]+}}, %{{[^,]+}}, %c8_i64{{[_0-9]*}}, %c8_i64{{[_0-9]*}},
    // CHECK: tt.call @__triton_consan_verify_and_update_barrier_state{{.*}}(%{{[^,]+}}, %{{[^,]+}}, %c32_i32{{[_0-9]*}},
    // CHECK: amdg.async_copy_mbarrier_arrive
    ttg.warp_specialize(%bar) attributes {actualRegisters = array<i32: 32, 32>, allocation.offset = 0 : i32, requestedRegisters = array<i32: 32>, warpGroupStartIds = array<i32: 4>}
    default {
      ttg.warp_yield
    }
    partition0(%arg0: !ttg.memdesc<1xi64, #shared1, #smem, mutable>) num_warps(1) {
      amdg.async_copy_mbarrier_arrive %arg0 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<1xi64, #shared1, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

// CTA0 must fill all shared-cluster state before it releases the startup lock.
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 4, maxPhase = 4, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0], CGALayout = [[1, 0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 65544 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  // CHECK-LABEL: tt.func public @multi_cta_state_before_startup_barrier
  // CHECK-COUNT-2: call {{.*}}fill_global_tensor{{.*}}%c0_i8
  // CHECK: %[[LOCK:.*]] = ttg.global_scratch_alloc {alignment = 4 : i32, nbytes = 4 : i32
  // CHECK: tti.experimental_lock_release %[[LOCK]], %{{.*}} : !tt.ptr<i32>
  // CHECK-NEXT: llvm.fence syncscope("cluster") release
  // CHECK-NEXT: amdg.cluster_barrier_arrive
  // CHECK-NEXT: amdg.cluster_barrier_wait{{$}}
  // CHECK-NEXT: ttg.barrier none
  // CHECK-NEXT: llvm.fence syncscope("cluster") acquire
  // CHECK-NOT: ttg.global_scratch_alloc
  // CHECK-NOT: fill_global_tensor
  // CHECK: tt.return
  tt.func public @multi_cta_state_before_startup_barrier(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %shmem = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %source = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    %ptrs = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x32x!tt.ptr<f16>, #blocked>
    %copy = ttg.async_copy_global_to_local %ptrs, %shmem : tensor<64x32x!tt.ptr<f16>, #blocked> -> <64x32xf16, #shared, #smem, mutable>
    %store = amdg.async_copy_local_to_global %source, %ptrs : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> -> tensor<64x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

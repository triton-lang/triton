// RUN: triton-opt %s -split-input-file --allocate-shared-memory | FileCheck %s
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv="compute-capability=80" | FileCheck %s --check-prefix=SM80
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv="compute-capability=90" | FileCheck %s --check-prefix=SM90

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [1, 0]}>

// CHECK-LABEL: module
// CHECK-SAME: ttg.shared = 131072 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {

// CHECK-LABEL: @gather_op
// TODO(jeff): Optimize the lowering to reduce shared memory usage.
tt.func @gather_op(%arg0: tensor<1024x256xi32, #blocked>, %arg1: tensor<128x256xf32, #blocked>) {
  // CHECK-NEXT: allocation.offset = 0 : i32
  // CHECK-SAME: allocation.size = 131072 : i32
  %0 = tt.gather %arg1[%arg0] {axis = 0 : i32} : (tensor<128x256xf32, #blocked>, tensor<1024x256xi32, #blocked>) -> tensor<1024x256xf32, #blocked>
  tt.return
}
}

// -----

#nested_src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#nested_dst_parent = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#nested_dst = #ttg.slice<{dim = 1, parent = #nested_dst_parent}>
#nested_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#nested_smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @nested_scratch_leaf
  tt.func private @nested_scratch_leaf(%value: tensor<128xi32, #nested_src>) {
    // CHECK: ttg.convert_layout {{.*}}allocation.offset = 0 : i32, allocation.size = 512 : i32
    %converted = ttg.convert_layout %value
        : tensor<128xi32, #nested_src> -> tensor<128xi32, #nested_dst>
    tt.return
  }

  // CHECK-LABEL: @nested_scratch_middle
  tt.func private @nested_scratch_middle(%value: tensor<128xi32, #nested_src>) {
    // CHECK: tt.call @nested_scratch_leaf{{.*}}allocation.offset = 0 : i32, allocation.size = 512 : i32
    tt.call @nested_scratch_leaf(%value) : (tensor<128xi32, #nested_src>) -> ()
    tt.return
  }

  // CHECK-LABEL: @nested_scratch_caller
  tt.func public @nested_scratch_caller(%value: tensor<128xi32, #nested_src>) {
    // CHECK: %[[LIVE_BUFFER:.*]] = ttg.local_alloc {allocation.offset = 0 : i32}
    %live = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #nested_shared, #nested_smem, mutable>
    // CHECK: tt.call @nested_scratch_middle{{.*}}allocation.offset = 512 : i32, allocation.size = 512 : i32
    tt.call @nested_scratch_middle(%value) : (tensor<128xi32, #nested_src>) -> ()
    %preserved = ttg.local_load %live
        : !ttg.memdesc<128xi32, #nested_shared, #nested_smem, mutable>
        -> tensor<128xi32, #nested_src>
    tt.return
  }
}

// -----

#reg = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!large = tensor<32768xf32, #reg>
!slot = !ttg.memdesc<32768xf32, #shared, #ttg.shared_memory>
!small = tensor<16384xf32, #reg>
!half = !ttg.memdesc<16384xf32, #shared, #ttg.shared_memory>

// SM80: module @shared_capacity attributes {{.*}}ttg.shared = 131072 : i32
// SM90: module @shared_capacity attributes {{.*}}ttg.shared = 262144 : i32
module @shared_capacity attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // SM80-LABEL: @oversized
  // SM80: ttg.local_alloc
  // SM80-NEXT: ttg.local_load
  // SM80-NEXT: ttg.local_alloc
  // SM80-NEXT: ttg.local_load
  // SM90-LABEL: @oversized
  // SM90: ttg.local_alloc
  // SM90-NEXT: ttg.local_alloc
  tt.func @oversized(%a: !large, %b: !large) -> (!large, !large) {
    %x = ttg.local_alloc %a : (!large) -> !slot
    %y = ttg.local_alloc %b : (!large) -> !slot
    %u = ttg.local_load %x : !slot -> !large
    %v = ttg.local_load %y : !slot -> !large
    tt.return %u, %v : !large, !large
  }

  // A fitting function in the same oversized module keeps its schedule.
  // SM80-LABEL: @fits
  // SM80: ttg.local_alloc
  // SM80-NEXT: ttg.local_alloc
  // SM80-NEXT: ttg.local_load
  tt.func @fits(%a: !small, %b: !small) -> (!small, !small) {
    %x = ttg.local_alloc %a : (!small) -> !half
    %y = ttg.local_alloc %b : (!small) -> !half
    %u = ttg.local_load %x : !half -> !small
    %v = ttg.local_load %y : !half -> !small
    tt.return %u, %v : !small, !small
  }
}

// -----

#reg = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tile = tensor<32768xf32, #reg>
!staged = !ttg.memdesc<32768xf32, #shared, #ttg.shared_memory>
!mutable = !ttg.memdesc<32768xf32, #shared, #ttg.shared_memory, mutable>

// SM80: module @ineligible_storage attributes {{.*}}ttg.shared = 262144 : i32
module @ineligible_storage attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Neither a cross-block use nor mutable storage can be rescheduled.
  // SM80-LABEL: tt.func @ineligible(
  // SM80: ttg.local_alloc
  // SM80-NEXT: ttg.local_alloc
  // SM80-NEXT: scf.if
  tt.func @ineligible(%a: !tile, %b: !tile, %pred: i1) -> (!tile, !tile) {
    %x = ttg.local_alloc %a : (!tile) -> !staged
    %y = ttg.local_alloc %b : (!tile) -> !mutable
    %u = scf.if %pred -> (!tile) {
      %v = ttg.local_load %x : !staged -> !tile
      scf.yield %v : !tile
    } else {
      scf.yield %a : !tile
    }
    %w = ttg.local_load %y : !mutable -> !tile
    tt.return %u, %w : !tile, !tile
  }
}

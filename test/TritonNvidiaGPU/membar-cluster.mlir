// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory --triton-tensor-memory-allocation --triton-nvidia-gpu-membar='compute-capability=90 ptx-version=80' | FileCheck --dump-input=fail --dump-input-context=30 %s
// RUN: triton-opt %s -split-input-file --triton-nvidia-gpu-insert-remote-shared-store-barriers | FileCheck %s --check-prefix=REMOTE
// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory --triton-tensor-memory-allocation --triton-nvidia-gpu-membar='compute-capability=100 ptx-version=87 infer-ordering=true' | FileCheck %s --check-prefix=ORDER

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Each CTA waits for its own copy before overwriting the destination.
  // CHECK-LABEL: @tma_payload_generic_store
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: ttg.local_store
  // REMOTE-LABEL: @tma_payload_generic_store
  // REMOTE-NOT: ttng.cluster_barrier
  // REMOTE-NOT: ttng.fence_async_shared
  // REMOTE: tt.return
  tt.func @tma_payload_generic_store(%desc: !tt.tensordesc<16x64xf16, #shared>, %value: tensor<16x64xf16, #blocked>) -> tensor<16x64xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    %mem = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %bar, 2048, %true : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %mem, %bar, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<2xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    ttg.local_store %value, %mem : tensor<16x64xf16, #blocked> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %result = ttg.local_load %mem : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    ttng.inval_barrier %bar : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    tt.return %result : tensor<16x64xf16, #blocked>
  }
}

// -----

#blockedSplitM = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#blockedSplitN = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#readSplitN = #ttg.blocked<{sizePerThread = [2, 16], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CTA n/64, warp m/32 writes and reads (m, n) in CTA m/64.
  // Only the final rendezvous needs to keep the peer's storage live.
  // CHECK-LABEL: @same_warp_remote_storage
  // CHECK: ttg.local_store
  // CHECK-NEXT: ttg.barrier warp local
  // CHECK-NEXT: {{.*}}ttg.local_load
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: tt.return
  tt.func @same_warp_remote_storage(%value: tensor<128x128xf16, #blockedSplitN>) -> tensor<128x128xf16, #readSplitN> {
    %tile = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    ttng.cluster_barrier
    ttg.local_store %value, %tile : tensor<128x128xf16, #blockedSplitN> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    %result = ttg.local_load %tile : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #readSplitN>
    tt.return %result : tensor<128x128xf16, #readSplitN>
  }

  // CHECK-LABEL: @convert_layout_cluster_barrier
  // CHECK: ttg.convert_layout
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_alloc
  tt.func @convert_layout_cluster_barrier() -> tensor<256x128xf16, #blockedSplitM> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf16, #blockedSplitM>
    %cvt = ttg.convert_layout %cst : tensor<256x128xf16, #blockedSplitM> -> tensor<256x128xf16, #blockedSplitN>
    %buf = ttg.local_alloc %cvt : (tensor<256x128xf16, #blockedSplitN>) -> !ttg.memdesc<256x128xf16, #shared, #smem, mutable>
    ttg.local_store %cvt, %buf : tensor<256x128xf16, #blockedSplitN> -> !ttg.memdesc<256x128xf16, #shared, #smem, mutable>
    %ld = ttg.local_load %buf : !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> tensor<256x128xf16, #blockedSplitM>
    tt.return %ld : tensor<256x128xf16, #blockedSplitM>
  }

  // The release already orders the conversion's peer reads before exit.
  // CHECK-LABEL: @release_after_cross_cta_conversion
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.return
  tt.func @release_after_cross_cta_conversion(%value: tensor<256x128xf16, #blockedSplitM>, %out: tensor<256x128x!tt.ptr<f16>, #blockedSplitN>) {
    %result = ttg.convert_layout %value : tensor<256x128xf16, #blockedSplitM> -> tensor<256x128xf16, #blockedSplitN>
    %old = tt.atomic_rmw fadd, release, gpu, %out, %result : (tensor<256x128x!tt.ptr<f16>, #blockedSplitN>, tensor<256x128xf16, #blockedSplitN>) -> tensor<256x128xf16, #blockedSplitN>
    tt.return
  }

  // A relaxed cluster barrier does not synchronize memory. A strong barrier
  // is still required before reusing shared memory touched by convert_layout.
  // CHECK-LABEL: @relaxed_cluster_barrier_does_not_sync_memory
  // CHECK: ttg.convert_layout
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttng.cluster_barrier{{$}}
  // CHECK-NEXT: ttg.local_alloc
  tt.func @relaxed_cluster_barrier_does_not_sync_memory() -> tensor<256x128xf16, #blockedSplitM> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf16, #blockedSplitM>
    %cvt = ttg.convert_layout %cst : tensor<256x128xf16, #blockedSplitM> -> tensor<256x128xf16, #blockedSplitN>
    ttng.cluster_barrier {relaxed = true}
    %buf = ttg.local_alloc %cvt : (tensor<256x128xf16, #blockedSplitN>) -> !ttg.memdesc<256x128xf16, #shared, #smem, mutable>
    ttg.local_store %cvt, %buf : tensor<256x128xf16, #blockedSplitN> -> !ttg.memdesc<256x128xf16, #shared, #smem, mutable>
    %ld = ttg.local_load %buf : !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> tensor<256x128xf16, #blockedSplitM>
    tt.return %ld : tensor<256x128xf16, #blockedSplitM>
  }
}

// -----

#blockedCallSrc = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#blockedCallDst = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#sharedCall = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>
#keepLayout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#keepShared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @cluster_entry_c
  // CHECK: ttg.convert_layout
  // CHECK-NEXT: ttng.cluster_barrier
  tt.func private @cluster_entry_c() {
    %cst = arith.constant dense<0.0> : tensor<256x128xf16, #blockedCallSrc>
    %cvt = ttg.convert_layout %cst : tensor<256x128xf16, #blockedCallSrc> -> tensor<256x128xf16, #blockedCallDst>
    ttng.cluster_barrier
    tt.return
  }

  // CHECK-LABEL: @cluster_entry_b
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.call @cluster_entry_c
  tt.func private @cluster_entry_b() {
    tt.call @cluster_entry_c() : () -> ()
    tt.return
  }

  // CHECK-LABEL: @cluster_entry_a
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.call @cluster_entry_b{{.*}}allocation.offset = [[CLUSTER_FRAME:[1-9][0-9]*]]
  // CHECK: ttg.convert_layout
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: tt.call @cluster_entry_b{{.*}}allocation.offset = [[CLUSTER_FRAME]]
  tt.func @cluster_entry_a() -> tensor<65536xi8, #keepLayout> {
    // Keep a larger allocation live to exercise nested frame translation at
    // a nonzero offset, while both calls reuse the conversion's scratch.
    %zeros = arith.constant dense<0> : tensor<65536xi8, #keepLayout>
    %keep = ttg.local_alloc %zeros : (tensor<65536xi8, #keepLayout>) -> !ttg.memdesc<65536xi8, #keepShared, #ttg.shared_memory, mutable>
    tt.call @cluster_entry_b() : () -> ()
    %cst = arith.constant dense<0.0> : tensor<256x128xf16, #blockedCallSrc>
    %cvt = ttg.convert_layout %cst : tensor<256x128xf16, #blockedCallSrc> -> tensor<256x128xf16, #blockedCallDst>
    tt.call @cluster_entry_b() : () -> ()
    %kept = ttg.local_load %keep : !ttg.memdesc<65536xi8, #keepShared, #ttg.shared_memory, mutable> -> tensor<65536xi8, #keepLayout>
    tt.return %kept : tensor<65536xi8, #keepLayout>
  }

  tt.func private @store_argument(%dst: !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>) attributes {noinline = true} {
    %value = arith.constant dense<3.0> : tensor<256x128xf16, #blockedCallDst>
    %staging = ttg.local_alloc %value : (tensor<256x128xf16, #blockedCallDst>) -> !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    %loaded = ttg.local_load %staging : !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable> -> tensor<256x128xf16, #blockedCallDst>
    ttg.local_store %loaded, %dst : tensor<256x128xf16, #blockedCallDst> -> !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    tt.return
  }

  tt.func private @forward_store_argument(%dst: !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>) attributes {noinline = true} {
    tt.call @store_argument(%dst) : (!ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>) -> ()
    tt.return
  }

  // The nested call writes through an argument into the conversion's reused
  // scratch, so it must wait for the conversion's cross-CTA read.
  // The callee's local allocation puts its frame at a nonzero offset, but the
  // argument still refers to the caller's allocation.
  // CHECK-LABEL: @cluster_call_argument_reuses_scratch
  // CHECK: ttg.convert_layout
  // CHECK-NEXT: ttg.local_alloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: tt.call @forward_store_argument{{.*}}allocation.offset = {{[1-9][0-9]*}}
  tt.func @cluster_call_argument_reuses_scratch() -> (tensor<256x128xf16, #blockedCallDst>, tensor<256x128xf16, #blockedCallDst>) {
    %value = arith.constant dense<0.0> : tensor<256x128xf16, #blockedCallSrc>
    %cvt = ttg.convert_layout %value : tensor<256x128xf16, #blockedCallSrc> -> tensor<256x128xf16, #blockedCallDst>
    %dst = ttg.local_alloc : () -> !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    tt.call @forward_store_argument(%dst) : (!ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>) -> ()
    %result = ttg.local_load %dst : !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable> -> tensor<256x128xf16, #blockedCallDst>
    tt.return %cvt, %result : tensor<256x128xf16, #blockedCallDst>, tensor<256x128xf16, #blockedCallDst>
  }

  // An indexed call argument retains the allocation's reuse dependency.
  // CHECK-LABEL: @cluster_call_indexed_argument_reuses_scratch
  // CHECK: ttg.convert_layout{{.*}}allocation.offset = [[INDEXED_OFFSET:[0-9]+]]
  // CHECK-DAG: ttg.local_alloc {allocation.offset = [[INDEXED_OFFSET]]
  // CHECK-DAG: ttg.memdesc_index
  // CHECK-DAG: ttng.cluster_barrier{{$}}
  // CHECK: tt.call @forward_store_argument
  tt.func @cluster_call_indexed_argument_reuses_scratch(%slot: i32) -> (tensor<256x128xf16, #blockedCallDst>, tensor<256x128xf16, #blockedCallDst>) {
    %c1 = arith.constant 1 : i32
    %index = arith.andi %slot, %c1 : i32
    %value = arith.constant dense<0.0> : tensor<256x128xf16, #blockedCallSrc>
    %cvt = ttg.convert_layout %value : tensor<256x128xf16, #blockedCallSrc> -> tensor<256x128xf16, #blockedCallDst>
    %stages = ttg.local_alloc : () -> !ttg.memdesc<2x256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    %dst = ttg.memdesc_index %stages[%index] : !ttg.memdesc<2x256x128xf16, #sharedCall, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    tt.call @forward_store_argument(%dst) : (!ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>) -> ()
    %result = ttg.local_load %dst : !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable> -> tensor<256x128xf16, #blockedCallDst>
    tt.return %cvt, %result : tensor<256x128xf16, #blockedCallDst>, tensor<256x128xf16, #blockedCallDst>
  }

  tt.func private @store_indexed_argument(%stages: !ttg.memdesc<2x256x128xf16, #sharedCall, #ttg.shared_memory, mutable>, %slot: i32) attributes {noinline = true} {
    %c1 = arith.constant 1 : i32
    %index = arith.andi %slot, %c1 : i32
    %dst = ttg.memdesc_index %stages[%index] : !ttg.memdesc<2x256x128xf16, #sharedCall, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    %value = arith.constant dense<3.0> : tensor<256x128xf16, #blockedCallDst>
    ttg.local_store %value, %dst : tensor<256x128xf16, #blockedCallDst> -> !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    tt.return
  }

  // Indexing inside the callee must retain the caller allocation's effects.
  // CHECK-LABEL: @cluster_callee_indexed_argument_reuses_scratch
  // CHECK: ttg.convert_layout{{.*}}allocation.offset = [[CALLEE_INDEXED_OFFSET:[0-9]+]]
  // CHECK-DAG: ttg.local_alloc {allocation.offset = [[CALLEE_INDEXED_OFFSET]]
  // CHECK-DAG: ttng.cluster_barrier{{$}}
  // CHECK: tt.call @store_indexed_argument
  tt.func @cluster_callee_indexed_argument_reuses_scratch(%slot: i32) -> (tensor<256x128xf16, #blockedCallDst>, tensor<256x128xf16, #blockedCallDst>) {
    %value = arith.constant dense<0.0> : tensor<256x128xf16, #blockedCallSrc>
    %cvt = ttg.convert_layout %value : tensor<256x128xf16, #blockedCallSrc> -> tensor<256x128xf16, #blockedCallDst>
    %stages = ttg.local_alloc : () -> !ttg.memdesc<2x256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    tt.call @store_indexed_argument(%stages, %slot) : (!ttg.memdesc<2x256x128xf16, #sharedCall, #ttg.shared_memory, mutable>, i32) -> ()
    %c1 = arith.constant 1 : i32
    %index = arith.andi %slot, %c1 : i32
    %dst = ttg.memdesc_index %stages[%index] : !ttg.memdesc<2x256x128xf16, #sharedCall, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable>
    %result = ttg.local_load %dst : !ttg.memdesc<256x128xf16, #sharedCall, #ttg.shared_memory, mutable> -> tensor<256x128xf16, #blockedCallDst>
    tt.return %cvt, %result : tensor<256x128xf16, #blockedCallDst>, tensor<256x128xf16, #blockedCallDst>
  }
}

// -----

#barrierEncPartial = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reuse_strong_cluster_barrier_for_init
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.cluster_barrier{{$}}
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  tt.func @reuse_strong_cluster_barrier_for_init() {
    %c0 = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrierEncPartial, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEncPartial, #smem, mutable>
    ttng.cluster_barrier
    ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEncPartial, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrierEncPartial, #smem, mutable>
    tt.return
  }
}

// -----

#barrierEncPartial = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Reuse an existing relaxed cluster barrier, but keep the fence immediately
  // in front of it.
  // CHECK-LABEL: @insert_fence_right_before_existing_relaxed_cluster_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  tt.func @insert_fence_right_before_existing_relaxed_cluster_barrier() {
    %c0 = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrierEncPartial, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEncPartial, #smem, mutable>
    ttng.cluster_barrier {relaxed = true}
    ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEncPartial, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrierEncPartial, #smem, mutable>
    tt.return
  }
}

// -----

#barrierEncWS = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @insert_fence_and_relaxed_cluster_barrier_before_warp_specialize
  // CHECK: ttng.init_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.warp_specialize
  // CHECK: ttng.wait_barrier
  tt.func @insert_fence_and_relaxed_cluster_barrier_before_warp_specialize(%idx: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %barriers = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #barrierEncWS, #smem, mutable>
    %barrier0 = ttg.memdesc_index %barriers[%c0] : !ttg.memdesc<2x1xi64, #barrierEncWS, #smem, mutable> -> !ttg.memdesc<1xi64, #barrierEncWS, #smem, mutable>
    ttng.init_barrier %barrier0, 1 : !ttg.memdesc<1xi64, #barrierEncWS, #smem, mutable>
    %barrier1 = ttg.memdesc_index %barriers[%c1] : !ttg.memdesc<2x1xi64, #barrierEncWS, #smem, mutable> -> !ttg.memdesc<1xi64, #barrierEncWS, #smem, mutable>
    ttng.init_barrier %barrier1, 1 : !ttg.memdesc<1xi64, #barrierEncWS, #smem, mutable>
    ttg.warp_specialize()
    default {
      %barrier = ttg.memdesc_index %barriers[%idx] : !ttg.memdesc<2x1xi64, #barrierEncWS, #smem, mutable> -> !ttg.memdesc<1xi64, #barrierEncWS, #smem, mutable>
      ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEncWS, #smem, mutable>
      ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrierEncWS, #smem, mutable>
      ttg.warp_yield
    }
    partition0() num_warps(1) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

#barrierEncCF = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // One arm arrives before the join. Publish each init before its first arrival.
  // CHECK-LABEL: @publish_branch_init_before_first_arrival
  // CHECK: ttng.init_barrier
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK: ttng.arrive_barrier
  // CHECK: ttng.init_barrier
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK: ttng.arrive_barrier
  tt.func @publish_branch_init_before_first_arrival(%pred: i1) {
    %c0 = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrierEncCF, #smem, mutable>
    cf.cond_br %pred, ^bb1, ^bb2
  ^bb1:
    ttng.init_barrier %barrier, 2 : !ttg.memdesc<1xi64, #barrierEncCF, #smem, mutable>
    ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEncCF, #smem, mutable>
    cf.br ^bb3
  ^bb2:
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEncCF, #smem, mutable>
    cf.br ^bb3
  ^bb3:
    ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEncCF, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrierEncCF, #smem, mutable>
    ttg.local_dealloc %barrier : !ttg.memdesc<1xi64, #barrierEncCF, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#slice1 = #ttg.slice<{dim = 1, parent = #blocked}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // If there is a cross-CTA read dependency at kernel exit, we must end with a cluster barrier.
  // CHECK-LABEL: @end_cluster_barrier_after_cross_reduce
  // CHECK: "tt.reduce"{{.*}}axis = 1
  // CHECK: ttng.cluster_barrier
  // CHECK-NEXT: tt.return
  tt.func @end_cluster_barrier_after_cross_reduce(%arg0: tensor<256x128xf16, #blocked>) -> tensor<256xf16, #slice1> {
    %red = "tt.reduce"(%arg0) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %add = arith.addf %lhs, %rhs : f16
      tt.reduce.return %add : f16
    }) {axis = 1 : i32} : (tensor<256x128xf16, #blocked>) -> tensor<256xf16, #slice1>
    tt.return %red : tensor<256xf16, #slice1>
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @no_cluster_barrier_without_shared_memory
  // CHECK-NEXT: tt.return
  tt.func @no_cluster_barrier_without_shared_memory() {
    tt.return
  }
}

// -----

#gatherSubviewBlocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0]]}>
#gatherReuseBlocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[1, 0]]}>
#gatherSubviewShared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // The indexed axis is CTA-local, but the non-indexed subslice dimension
  // selects another CTA's shard. Reusing the allocation requires a cluster
  // barrier after the gather.
  // CHECK-LABEL: @cluster_barrier_for_nonindexed_remote_gather
  // CHECK: ttg.local_gather
  // CHECK: ttg.local_dealloc
  // CHECK: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_alloc
  tt.func @cluster_barrier_for_nonindexed_remote_gather(
      %indices: tensor<2x32xi32, #gatherSubviewBlocked>,
      %replacement: tensor<4x32xi32, #gatherReuseBlocked>) -> tensor<2x32xi32, #gatherSubviewBlocked> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<4x32xi32, #gatherSubviewShared, #smem, mutable>
    %remote = ttg.memdesc_subslice %parent [2, 0] : !ttg.memdesc<4x32xi32, #gatherSubviewShared, #smem, mutable> -> !ttg.memdesc<2x32xi32, #gatherSubviewShared, #smem, mutable, 4x32>
    %gathered = ttg.local_gather %remote[%indices] {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #gatherSubviewShared, #smem, mutable, 4x32>, tensor<2x32xi32, #gatherSubviewBlocked> -> tensor<2x32xi32, #gatherSubviewBlocked>
    ttg.local_dealloc %parent : !ttg.memdesc<4x32xi32, #gatherSubviewShared, #smem, mutable>
    %reuse = ttg.local_alloc %replacement : (tensor<4x32xi32, #gatherReuseBlocked>) -> !ttg.memdesc<4x32xi32, #gatherSubviewShared, #smem, mutable>
    tt.return %gathered : tensor<2x32xi32, #gatherSubviewBlocked>
  }
}

// -----

#subviewBlocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0]]}>
#subviewOwnerBlocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[1, 0]]}>
#skewed = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [3, 0]], block = [[1, 0]]}, alignment = 16>
#subviewShared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#axisBlocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 1]]}>
#axisShared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // The gather's varying row bit maps locally. The slice's high row bit flips the CTA.
  // CHECK-LABEL: @cluster_exit_after_skewed_gather
  // CHECK: ttg.local_gather
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: tt.return
  tt.func @cluster_exit_after_skewed_gather(
      %values: tensor<4x32xi32, #subviewOwnerBlocked>,
      %indices: tensor<2x32xi32, #subviewOwnerBlocked>) -> tensor<2x32xi32, #subviewOwnerBlocked> {
    ttng.cluster_barrier
    %parent = ttg.local_alloc %values : (tensor<4x32xi32, #subviewOwnerBlocked>) -> !ttg.memdesc<4x32xi32, #skewed, #smem, mutable>
    ttng.cluster_barrier
    %view = ttg.memdesc_subslice %parent [2, 0] : !ttg.memdesc<4x32xi32, #skewed, #smem, mutable> -> !ttg.memdesc<2x32xi32, #skewed, #smem, mutable, 4x32>
    %result = ttg.local_gather %view[%indices] {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #skewed, #smem, mutable, 4x32>, tensor<2x32xi32, #subviewOwnerBlocked> -> tensor<2x32xi32, #subviewOwnerBlocked>
    tt.return %result : tensor<2x32xi32, #subviewOwnerBlocked>
  }

  // CHECK-LABEL: @cluster_barrier_for_remote_local_load
  // CHECK: ttg.local_load
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_alloc
  tt.func @cluster_barrier_for_remote_local_load(
      %replacement: tensor<4x32xi32, #subviewOwnerBlocked>) -> tensor<2x32xi32, #subviewBlocked> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %remote = ttg.memdesc_subslice %parent [2, 0] : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable> -> !ttg.memdesc<2x32xi32, #subviewShared, #smem, mutable, 4x32>
    %loaded = ttg.local_load %remote : !ttg.memdesc<2x32xi32, #subviewShared, #smem, mutable, 4x32> -> tensor<2x32xi32, #subviewBlocked>
    ttg.local_dealloc %parent : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %reuse = ttg.local_alloc %replacement : (tensor<4x32xi32, #subviewOwnerBlocked>) -> !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    tt.return %loaded : tensor<2x32xi32, #subviewBlocked>
  }

  // CHECK-LABEL: @cluster_barrier_for_remote_local_store
  // CHECK: ttg.local_store
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.local_alloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_load
  // REMOTE-LABEL: @cluster_barrier_for_remote_local_store(
  // REMOTE: ttng.cluster_barrier{{$}}
  // REMOTE-NEXT: ttg.local_store
  // REMOTE-NEXT: ttng.fence_async_shared {bCluster = true}
  // REMOTE-NEXT: ttng.cluster_barrier{{$}}
  tt.func @cluster_barrier_for_remote_local_store(
      %values: tensor<2x32xi32, #subviewBlocked>) -> tensor<4x32xi32, #subviewOwnerBlocked> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %remote = ttg.memdesc_subslice %parent [2, 0] : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable> -> !ttg.memdesc<2x32xi32, #subviewShared, #smem, mutable, 4x32>
    ttg.local_store %values, %remote : tensor<2x32xi32, #subviewBlocked> -> !ttg.memdesc<2x32xi32, #subviewShared, #smem, mutable, 4x32>
    ttg.local_dealloc %parent : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %reuse = ttg.local_alloc : () -> !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %loaded = ttg.local_load %reuse : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable> -> tensor<4x32xi32, #subviewOwnerBlocked>
    tt.return %loaded : tensor<4x32xi32, #subviewOwnerBlocked>
  }

  // CHECK-LABEL: @cluster_barrier_for_remote_source_alloc
  // CHECK: ttg.local_alloc
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.local_alloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_load
  // REMOTE-LABEL: @cluster_barrier_for_remote_source_alloc(
  // REMOTE: ttng.cluster_barrier{{$}}
  // REMOTE-NEXT: ttg.local_alloc %
  // REMOTE-NEXT: ttng.fence_async_shared {bCluster = true}
  // REMOTE-NEXT: ttng.cluster_barrier{{$}}
  tt.func @cluster_barrier_for_remote_source_alloc(
      %values: tensor<4x32xi32, #subviewBlocked>) -> tensor<4x32xi32, #subviewOwnerBlocked> {
    %remote = ttg.local_alloc %values : (tensor<4x32xi32, #subviewBlocked>) -> !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    ttg.local_dealloc %remote : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %reuse = ttg.local_alloc : () -> !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable>
    %loaded = ttg.local_load %reuse : !ttg.memdesc<4x32xi32, #subviewShared, #smem, mutable> -> tensor<4x32xi32, #subviewOwnerBlocked>
    tt.return %loaded : tensor<4x32xi32, #subviewOwnerBlocked>
  }

  // The ordinary ownership mapping is CTA-local, but runtime indices on the
  // sharded axis may select another CTA's shard.
  // CHECK-LABEL: @cluster_barrier_for_sharded_axis_gather
  // CHECK: ttg.local_gather
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_alloc
  tt.func @cluster_barrier_for_sharded_axis_gather(
      %indices: tensor<2x32xi32, #axisBlocked>,
      %replacement: tensor<2x32xi32, #axisBlocked>) -> tensor<2x32xi32, #axisBlocked> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %gathered = ttg.local_gather %parent[%indices] {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>, tensor<2x32xi32, #axisBlocked> -> tensor<2x32xi32, #axisBlocked>
    ttg.local_dealloc %parent : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %reuse = ttg.local_alloc %replacement : (tensor<2x32xi32, #axisBlocked>) -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    tt.return %gathered : tensor<2x32xi32, #axisBlocked>
  }

  // Each trip creates a new tile at the previous tile's address. The atomic
  // accesses peers and broadcasts its result through CTA-local scratch.
  // Order its peer writes before the next allocation or the kernel exit.
  // CHECK-LABEL: @cluster_barrier_for_repeated_allocation
  // CHECK: cf.br ^[[HEADER:bb[0-9]+]]
  // CHECK-COUNT-2: ttng.cluster_barrier{{$}}
  // CHECK: cf.br ^[[HEADER]]
  tt.func @cluster_barrier_for_repeated_allocation(
      %length: i32, %indices: tensor<2x32xi32, #axisBlocked>,
      %initial: tensor<2x32xi32, #axisBlocked>) -> tensor<2x32xi32, #axisBlocked> {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %result = scf.for %iv = %zero to %length step %one iter_args(%values = %initial) -> (tensor<2x32xi32, #axisBlocked>) : i32 {
      %tile = ttg.local_alloc %values : (tensor<2x32xi32, #axisBlocked>) -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
      ttng.cluster_barrier
      %old = ttg.local_atomic_scatter_rmw add, %tile[%indices], %values {axis = 1 : i32} : (!ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>, tensor<2x32xi32, #axisBlocked>, tensor<2x32xi32, #axisBlocked>) -> tensor<2x32xi32, #axisBlocked>
      scf.yield %old : tensor<2x32xi32, #axisBlocked>
    }
    tt.return %result : tensor<2x32xi32, #axisBlocked>
  }

  // Reallocating the tile leaves the persistent origin of the selected
  // descriptor live. The wait must not turn the scatter into allocator reuse.
  // CHECK-LABEL: @cluster_reallocation_of_selected_origin
  // CHECK: ttg.async_wait
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.local_scatter
  tt.func @cluster_reallocation_of_selected_origin(
      %length: i32, %indices: tensor<2x32xi32, #axisBlocked>,
      %initial: tensor<2x32xi32, #axisBlocked>) -> tensor<2x32xi32, #axisBlocked> {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %persistent = ttg.local_alloc %initial : (tensor<2x32xi32, #axisBlocked>) -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    scf.for %iv = %zero to %length step %one : i32 {
      %values = tt.splat %iv : i32 -> tensor<2x32xi32, #axisBlocked>
      %tile = ttg.local_alloc %values : (tensor<2x32xi32, #axisBlocked>) -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
      %first = arith.cmpi eq, %iv, %zero : i32
      %src = arith.select %first, %persistent, %tile : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
      %v = ttg.local_load %src : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable> -> tensor<2x32xi32, #axisBlocked>
      ttng.cluster_barrier
      ttg.async_wait {num = 0 : i32}
      ttg.local_scatter %persistent[%indices], %v {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>, tensor<2x32xi32, #axisBlocked>, tensor<2x32xi32, #axisBlocked>
      ttng.cluster_barrier
    }
    %result = ttg.local_load %persistent : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable> -> tensor<2x32xi32, #axisBlocked>
    tt.return %result : tensor<2x32xi32, #axisBlocked>
  }

  // The indexed axis and ordinary ownership mapping are both CTA-local.
  // CHECK-LABEL: @no_cluster_barrier_for_local_gather
  // CHECK: ttg.local_gather
  // CHECK: ttg.local_dealloc
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.local_alloc
  tt.func @no_cluster_barrier_for_local_gather(
      %indices: tensor<2x32xi32, #axisBlocked>,
      %replacement: tensor<2x32xi32, #axisBlocked>) -> tensor<2x32xi32, #axisBlocked> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %gathered = ttg.local_gather %parent[%indices] {axis = 0 : i32} : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>, tensor<2x32xi32, #axisBlocked> -> tensor<2x32xi32, #axisBlocked>
    ttg.local_dealloc %parent : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %reuse = ttg.local_alloc %replacement : (tensor<2x32xi32, #axisBlocked>) -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    tt.return %gathered : tensor<2x32xi32, #axisBlocked>
  }

  // CHECK-LABEL: @cluster_barrier_for_sharded_axis_scatter
  // CHECK: ttg.local_scatter
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.local_alloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_load
  tt.func @cluster_barrier_for_sharded_axis_scatter(
      %indices: tensor<2x32xi32, #axisBlocked>,
      %values: tensor<2x32xi32, #axisBlocked>) -> tensor<2x32xi32, #axisBlocked> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    ttg.local_scatter %parent[%indices], %values {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>, tensor<2x32xi32, #axisBlocked>, tensor<2x32xi32, #axisBlocked>
    ttg.local_dealloc %parent : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %reuse = ttg.local_alloc : () -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %loaded = ttg.local_load %reuse : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable> -> tensor<2x32xi32, #axisBlocked>
    tt.return %loaded : tensor<2x32xi32, #axisBlocked>
  }

  // The atomic's scratch write is CTA-local, but its explicit destination may
  // be remote. The preceding read therefore requires a barrier before the
  // atomic writes the reused physical interval.
  // CHECK-LABEL: @cluster_barrier_before_sharded_axis_atomic
  // CHECK: ttg.local_load
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.local_alloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_atomic_scatter_rmw
  // CHECK-NEXT: ttng.cluster_barrier{{$}}
  // CHECK-NEXT: tt.return
  tt.func @cluster_barrier_before_sharded_axis_atomic(
      %indices: tensor<2x32xi32, #axisBlocked>,
      %values: tensor<2x32xi32, #axisBlocked>) -> tensor<2x32xi32, #axisBlocked> {
    %first = ttg.local_alloc : () -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %loaded = ttg.local_load %first : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable> -> tensor<2x32xi32, #axisBlocked>
    ttg.local_dealloc %first : !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %second = ttg.local_alloc : () -> !ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>
    %old = ttg.local_atomic_scatter_rmw add, %second[%indices], %values {axis = 1 : i32} : (!ttg.memdesc<2x32xi32, #axisShared, #smem, mutable>, tensor<2x32xi32, #axisBlocked>, tensor<2x32xi32, #axisBlocked>) -> tensor<2x32xi32, #axisBlocked>
    tt.return %old : tensor<2x32xi32, #axisBlocked>
  }
}

// -----

#runtimeIndexBlocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0], CGALayout = [[1]]}>
#runtimeIndexShared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Runtime indices may send CTA 0 to element 6 and CTA 1 to element 0.
  // CHECK-LABEL: @cluster_barrier_for_runtime_index_on_sharded_axis
  // CHECK: ttg.local_gather
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_alloc
  tt.func @cluster_barrier_for_runtime_index_on_sharded_axis(
      %indices: tensor<8xi32, #runtimeIndexBlocked>,
      %replacement: tensor<8xi32, #runtimeIndexBlocked>) -> tensor<8xi32, #runtimeIndexBlocked> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<8xi32, #runtimeIndexShared, #smem, mutable>
    %gathered = ttg.local_gather %parent[%indices] {axis = 0 : i32} : !ttg.memdesc<8xi32, #runtimeIndexShared, #smem, mutable>, tensor<8xi32, #runtimeIndexBlocked> -> tensor<8xi32, #runtimeIndexBlocked>
    ttg.local_dealloc %parent : !ttg.memdesc<8xi32, #runtimeIndexShared, #smem, mutable>
    %reuse = ttg.local_alloc %replacement : (tensor<8xi32, #runtimeIndexBlocked>) -> !ttg.memdesc<8xi32, #runtimeIndexShared, #smem, mutable>
    tt.return %gathered : tensor<8xi32, #runtimeIndexBlocked>
  }
}

// -----

#broadcastGatherBlocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0], CGALayout = [[1]]}>
#broadcastGatherLocalBlocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0], CGALayout = [[0]]}>
#broadcastGatherShared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // The indexed axis is replaced by the runtime indices, so its result extent
  // may exceed the shared descriptor extent. Both CTA replicas remain local.
  // CHECK-LABEL: @no_cluster_barrier_for_broadcast_gather_larger_index
  // CHECK: ttg.local_gather
  // CHECK: ttg.local_dealloc
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.local_alloc
  tt.func @no_cluster_barrier_for_broadcast_gather_larger_index(
      %indices: tensor<64xi32, #broadcastGatherBlocked>,
      %replacement: tensor<32xi32, #broadcastGatherLocalBlocked>) -> tensor<64xi32, #broadcastGatherBlocked> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<32xi32, #broadcastGatherShared, #smem, mutable>
    %gathered = ttg.local_gather %parent[%indices] {axis = 0 : i32} : !ttg.memdesc<32xi32, #broadcastGatherShared, #smem, mutable>, tensor<64xi32, #broadcastGatherBlocked> -> tensor<64xi32, #broadcastGatherBlocked>
    ttg.local_dealloc %parent : !ttg.memdesc<32xi32, #broadcastGatherShared, #smem, mutable>
    %reuse = ttg.local_alloc %replacement : (tensor<32xi32, #broadcastGatherLocalBlocked>) -> !ttg.memdesc<32xi32, #broadcastGatherShared, #smem, mutable>
    tt.return %gathered : tensor<64xi32, #broadcastGatherBlocked>
  }
}

// -----

#sharedA = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#sharedB = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#smem = #ttg.shared_memory
#barTeardown = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
!aTile = !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>
!bTile = !ttg.memdesc<32x128xf16, #sharedB, #smem, mutable>
!accTile = !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
!counter = !ttg.memdesc<2xi64, #barTeardown, #smem, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 8 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @end_cluster_barrier_for_mma_with_tmem_teardown
  // CHECK: ttng.tmem_alloc
  // CHECK: ttng.tc_gen5_mma
  // CHECK: ttng.cluster_barrier
  // CHECK-NEXT: tt.return
  tt.func @end_cluster_barrier_for_mma_with_tmem_teardown() {
    %true = arith.constant true
    %a = ttg.local_alloc : () -> !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #sharedB, #smem, mutable>
    %acc = ttng.tmem_alloc : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_mma %a, %b, %acc, %true, %true {two_ctas} :
       !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>,
       !ttg.memdesc<32x128xf16, #sharedB, #smem, mutable>,
       !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }

  // The TMA store reads shared memory, so the strong barrier still covers
  // paired teardown. The relaxed barrier on the other path is insufficient.
  // CHECK-LABEL: @paired_teardown_two_exits
  // CHECK: cf.cond_br
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: ttng.inval_barrier
  // CHECK-NEXT: ttng.async_tma_copy_local_to_global
  // CHECK-NEXT: tt.return
  // CHECK: ttng.cluster_barrier {relaxed = true}
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK-NEXT: tt.return
  tt.func @paired_teardown_two_exits(%pred: i1, %out: !tt.tensordesc<256x32xf16, #sharedA>) {
    %true = arith.constant true
    %false = arith.constant false
    %c0 = arith.constant 0 : i32
    %a = ttg.local_alloc : () -> !aTile
    %b = ttg.local_alloc : () -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 1 : !counter
    %first = ttng.tc_gen5_mma %a, %b, %acc[], %false, %true, %bar[%true] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
    ttng.wait_barrier %bar, %c0 deps %a, %b : !counter, !aTile, !bTile
    cf.cond_br %pred, ^ordered, ^pending
  ^ordered:
    ttng.cluster_barrier
    ttng.inval_barrier %bar : !counter
    ttng.async_tma_copy_local_to_global %out[%c0, %c0] %a : !tt.tensordesc<256x32xf16, #sharedA>, !aTile
    tt.return
  ^pending:
    ttng.cluster_barrier {relaxed = true}
    tt.return
  }

  // The second MMA can still be running at the cluster barrier before its wait.
  // CHECK-LABEL: @paired_teardown_after_late_use
  // CHECK: ttng.wait_barrier
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: cf.cond_br
  // CHECK: ttng.tc_gen5_mma
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: ttng.wait_barrier
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK-NEXT: cf.br
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.return
  tt.func @paired_teardown_after_late_use(%pred: i1) {
    %true = arith.constant true
    %false = arith.constant false
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !aTile
    %b = ttg.local_alloc : () -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 1 : !counter
    %first = ttng.tc_gen5_mma %a, %b, %acc[], %false, %true, %bar[%true] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
    ttng.wait_barrier %bar, %c0 deps %a, %b : !counter, !aTile, !bTile
    ttng.cluster_barrier
    cf.cond_br %pred, ^again, ^exit
  ^again:
    %second = ttng.tc_gen5_mma %a, %b, %acc[], %true, %true, %bar[%true] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
    ttng.cluster_barrier
    ttng.wait_barrier %bar, %c1 deps %a, %b : !counter, !aTile, !bTile
    cf.br ^exit
  ^exit:
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#slice0 = #ttg.slice<{dim = 0, parent = #blocked}>
#slice1 = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // First reduction does not cross CTAs; second one does.
  // There should be no cluster barrier between them as tt.reduce always syncs internally before touching distributed shared memory.
  // but there should be a cluster barrier after the reduction that touches distributed shared memory
  // CHECK-LABEL: @reduce_nocross_then_cross
  // CHECK: "tt.reduce"{{.*}}axis = 0
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.barrier local
  // CHECK: "tt.reduce"{{.*}}axis = 1
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: "tt.reduce"{{.*}}axis = 0
  tt.func @reduce_nocross_then_cross(%t1: tensor<256x128xf16, #blocked>, %t2: tensor<256x128xf16, #blocked>) -> (tensor<128xf16, #slice0>, tensor<256xf16, #slice1>, tensor<128xf16, #slice0>) {
    %red_nc = "tt.reduce"(%t1) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %add = arith.addf %lhs, %rhs : f16
      tt.reduce.return %add : f16
    }) {axis = 0 : i32} : (tensor<256x128xf16, #blocked>) -> tensor<128xf16, #slice0>

    %red_c = "tt.reduce"(%t1) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %add = arith.addf %lhs, %rhs : f16
      tt.reduce.return %add : f16
    }) {axis = 1 : i32} : (tensor<256x128xf16, #blocked>) -> tensor<256xf16, #slice1>

    %red_nc2 = "tt.reduce"(%t2) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %add = arith.addf %lhs, %rhs : f16
      tt.reduce.return %add : f16
    }) {axis = 0 : i32} : (tensor<256x128xf16, #blocked>) -> tensor<128xf16, #slice0>

    tt.return %red_nc, %red_c, %red_nc2 : tensor<128xf16, #slice0>, tensor<256xf16, #slice1>, tensor<128xf16, #slice0>
  }
}

// -----

#blockedRetain = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#sliceRetain0 = #ttg.slice<{dim = 0, parent = #blockedRetain}>
#sliceRetain1 = #ttg.slice<{dim = 1, parent = #blockedRetain}>
#sharedRetain = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#tmemRetain = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // The cross-CTA reduction leaves a distributed scratch read pending and
  // forces a cluster barrier before the non-cross-CTA reduction. That barrier
  // is before the second reduction, so its scratch effects must remain pending
  // and force another cluster barrier before the two-CTA tmem copy that reuses
  // the same shared-memory offset.
  // CHECK-LABEL: @retain_scratch_effects_after_inserted_cluster_barrier
  // CHECK: "tt.reduce"{{.*}}axis = 1
  // CHECK: ttng.cluster_barrier
  // CHECK: "tt.reduce"{{.*}}axis = 0
  // CHECK: ttng.cluster_barrier
  // CHECK-NEXT: ttng.tmem_copy
  tt.func @retain_scratch_effects_after_inserted_cluster_barrier(%input: tensor<256x128xf16, #blockedRetain>) {
    %cross = "tt.reduce"(%input) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %add = arith.addf %lhs, %rhs : f16
      tt.reduce.return %add : f16
    }) {axis = 1 : i32} : (tensor<256x128xf16, #blockedRetain>) -> tensor<256xf16, #sliceRetain1>

    %local = "tt.reduce"(%input) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %add = arith.addf %lhs, %rhs : f16
      tt.reduce.return %add : f16
    }) {axis = 0 : i32} : (tensor<256x128xf16, #blockedRetain>) -> tensor<128xf16, #sliceRetain0>

    %src = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #sharedRetain, #smem, mutable>
    %dst = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmemRetain, #ttng.tensor_memory, mutable>
    ttng.tmem_copy %src, %dst : !ttg.memdesc<128x128xf32, #sharedRetain, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmemRetain, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

#blockedScratch = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#sliceScratch0 = #ttg.slice<{dim = 0, parent = #blockedScratch}>
#sliceScratch1 = #ttg.slice<{dim = 1, parent = #blockedScratch}>
#sharedScratch = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#tmemScratch = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // A cross-CTA reduction accesses scratch memory as:
  //   write scratch -> cluster barrier -> read scratch
  // The following two-CTA tmem_copy only reads the reused scratch allocation,
  // so the reduction's internal barrier makes another barrier unnecessary.
  // CHECK-LABEL: @cross_cta_reduce_then_tmem_copy
  // CHECK: "tt.reduce"{{.*}}axis = 1
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.tmem_copy
  tt.func @cross_cta_reduce_then_tmem_copy(%input: tensor<256x128xf16, #blockedScratch>) -> tensor<256xf16, #sliceScratch1> {
    %reduced = "tt.reduce"(%input) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %sum = arith.addf %lhs, %rhs : f16
      tt.reduce.return %sum : f16
    }) {axis = 1 : i32} : (tensor<256x128xf16, #blockedScratch>) -> tensor<256xf16, #sliceScratch1>
    %src = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #sharedScratch, #smem, mutable>
    %dst = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmemScratch, #ttng.tensor_memory, mutable>
    ttng.tmem_copy %src, %dst : !ttg.memdesc<128x128xf32, #sharedScratch, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmemScratch, #ttng.tensor_memory, mutable>
    tt.return %reduced : tensor<256xf16, #sliceScratch1>
  }

  // A scalar atomic CAS broadcasts its result through scratch memory as:
  //   write scratch -> cluster barrier -> read scratch
  // The following two-CTA tmem_copy only reads the reused scratch allocation,
  // so the atomic's internal barrier makes another barrier unnecessary.
  // CHECK-LABEL: @cross_cta_atomic_cas_then_tmem_copy
  // CHECK: tt.atomic_cas
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.tmem_copy
  tt.func @cross_cta_atomic_cas_then_tmem_copy(%ptr: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %result = tt.atomic_cas relaxed, gpu, %ptr, %c0, %c0 : (!tt.ptr<i32>, i32, i32) -> i32
    %src = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #sharedScratch, #smem, mutable>
    %dst = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmemScratch, #ttng.tensor_memory, mutable>
    ttng.tmem_copy %src, %dst : !ttg.memdesc<128x128xf32, #sharedScratch, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmemScratch, #ttng.tensor_memory, mutable>
    tt.return %result : i32
  }

  // After the atomic's internal barrier, its cross-CTA scratch read remains
  // pending. A CTA-local reduction then reuses that allocation for a scratch
  // write, so the read must be classified as distributed and synchronized.
  // CHECK-LABEL: @cross_cta_atomic_cas_then_local_reduce
  // CHECK: tt.atomic_cas
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: "tt.reduce"{{.*}}axis = 0
  tt.func @cross_cta_atomic_cas_then_local_reduce(%ptr: !tt.ptr<i32>, %input: tensor<256x128xf16, #blockedScratch>) -> (i32, tensor<128xf16, #sliceScratch0>) {
    %c0 = arith.constant 0 : i32
    %result = tt.atomic_cas relaxed, gpu, %ptr, %c0, %c0 : (!tt.ptr<i32>, i32, i32) -> i32
    %reduced = "tt.reduce"(%input) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %sum = arith.addf %lhs, %rhs : f16
      tt.reduce.return %sum : f16
    }) {axis = 0 : i32} : (tensor<256x128xf16, #blockedScratch>) -> tensor<128xf16, #sliceScratch0>
    tt.return %result, %reduced : i32, tensor<128xf16, #sliceScratch0>
  }

  // A scalar atomic RMW has the same scratch broadcast sequence as atomic CAS.
  // Its internal barrier also leaves only a read before the following
  // read-only reuse.
  // CHECK-LABEL: @cross_cta_atomic_rmw_then_tmem_copy
  // CHECK: tt.atomic_rmw
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.tmem_copy
  tt.func @cross_cta_atomic_rmw_then_tmem_copy(%ptr: !tt.ptr<i32>) -> i32 {
    %c1 = arith.constant 1 : i32
    %result = tt.atomic_rmw add, relaxed, gpu, %ptr, %c1 : (!tt.ptr<i32>, i32) -> i32
    %src = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #sharedScratch, #smem, mutable>
    %dst = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmemScratch, #ttng.tensor_memory, mutable>
    ttng.tmem_copy %src, %dst : !ttg.memdesc<128x128xf32, #sharedScratch, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmemScratch, #ttng.tensor_memory, mutable>
    tt.return %result : i32
  }

  // The atomic RMW's scratch access is:
  //   write scratch -> cluster barrier -> read scratch
  // A CTA-local reduction then writes the reused scratch allocation, so it
  // must wait for the pending cross-CTA read.
  // CHECK-LABEL: @cross_cta_atomic_rmw_then_local_reduce
  // CHECK: tt.atomic_rmw
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: "tt.reduce"{{.*}}axis = 0
  tt.func @cross_cta_atomic_rmw_then_local_reduce(%ptr: !tt.ptr<i32>, %input: tensor<256x128xf16, #blockedScratch>) -> (i32, tensor<128xf16, #sliceScratch0>) {
    %c1 = arith.constant 1 : i32
    %result = tt.atomic_rmw add, relaxed, gpu, %ptr, %c1 : (!tt.ptr<i32>, i32) -> i32
    %reduced = "tt.reduce"(%input) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %sum = arith.addf %lhs, %rhs : f16
      tt.reduce.return %sum : f16
    }) {axis = 0 : i32} : (tensor<256x128xf16, #blockedScratch>) -> tensor<128xf16, #sliceScratch0>
    tt.return %result, %reduced : i32, tensor<128xf16, #sliceScratch0>
  }

  // A timed atomic poll broadcasts its result through cross-CTA scratch. The
  // rendezvous between the scratch write and read makes another barrier before
  // the following read-only reuse unnecessary.
  // CHECK-LABEL: @cross_cta_atomic_poll_then_tmem_copy
  // CHECK: tt.atomic_poll
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.tmem_copy
  tt.func @cross_cta_atomic_poll_then_tmem_copy(%ptr: !tt.ptr<i32>, %expected: i32, %timeout: i64) -> i1 {
    %matched = tt.atomic_poll acquire, gpu, %ptr, %expected timeout %timeout : !tt.ptr<i32>, i32 -> i1
    %src = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #sharedScratch, #smem, mutable>
    %dst = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmemScratch, #ttng.tensor_memory, mutable>
    ttng.tmem_copy %src, %dst : !ttg.memdesc<128x128xf32, #sharedScratch, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmemScratch, #ttng.tensor_memory, mutable>
    tt.return %matched : i1
  }

  // The atomic poll's scratch access is:
  //   write scratch -> cluster barrier -> read scratch
  // A CTA-local reduction then writes the reused scratch allocation, so it
  // must wait for the pending cross-CTA read.
  // CHECK-LABEL: @cross_cta_atomic_poll_then_local_reduce
  // CHECK: tt.atomic_poll
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: "tt.reduce"{{.*}}axis = 0
  tt.func @cross_cta_atomic_poll_then_local_reduce(%ptr: !tt.ptr<i32>, %expected: i32, %timeout: i64, %input: tensor<256x128xf16, #blockedScratch>) -> (i1, tensor<128xf16, #sliceScratch0>) {
    %matched = tt.atomic_poll acquire, gpu, %ptr, %expected timeout %timeout : !tt.ptr<i32>, i32 -> i1
    %reduced = "tt.reduce"(%input) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %sum = arith.addf %lhs, %rhs : f16
      tt.reduce.return %sum : f16
    }) {axis = 0 : i32} : (tensor<256x128xf16, #blockedScratch>) -> tensor<128xf16, #sliceScratch0>
    tt.return %matched, %reduced : i1, tensor<128xf16, #sliceScratch0>
  }
}

// -----

#replicatedAtomicScratch = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0]]}>
#sharedAtomicDst = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#sharedAtomicReuse = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#tmemAtomicReuse = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
#blockedAtomicReduce = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#sliceAtomicReduce0 = #ttg.slice<{dim = 0, parent = #blockedAtomicReduce}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // A cross-CTA local atomic scatter broadcasts its result through scratch
  // while separately accessing its explicit shared-memory destination. Its
  // internal barrier leaves only a scratch read before the following read-only
  // reuse, so another cluster barrier is unnecessary.
  // CHECK-LABEL: @cross_cta_local_atomic_scatter_then_tmem_copy
  // CHECK: ttg.local_atomic_scatter_rmw
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.tmem_copy
  tt.func @cross_cta_local_atomic_scatter_then_tmem_copy(
      %indices: tensor<8x32xi32, #replicatedAtomicScratch>,
      %values: tensor<8x32xi32, #replicatedAtomicScratch>) -> tensor<8x32xi32, #replicatedAtomicScratch> {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<16x32xi32, #sharedAtomicDst, #smem, mutable>
    %dst = ttg.memdesc_subslice %parent [0, 0] : !ttg.memdesc<16x32xi32, #sharedAtomicDst, #smem, mutable> -> !ttg.memdesc<8x32xi32, #sharedAtomicDst, #smem, mutable, 16x32>
    %old = ttg.local_atomic_scatter_rmw add, %dst[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<8x32xi32, #sharedAtomicDst, #smem, mutable, 16x32>, tensor<8x32xi32, #replicatedAtomicScratch>, tensor<8x32xi32, #replicatedAtomicScratch>) -> tensor<8x32xi32, #replicatedAtomicScratch>
    %src = ttg.local_alloc : () -> !ttg.memdesc<128x32xi32, #sharedAtomicReuse, #smem, mutable>
    %tmem = ttng.tmem_alloc : () -> !ttg.memdesc<128x32xi32, #tmemAtomicReuse, #ttng.tensor_memory, mutable>
    ttng.tmem_copy %src, %tmem : !ttg.memdesc<128x32xi32, #sharedAtomicReuse, #smem, mutable>, !ttg.memdesc<128x32xi32, #tmemAtomicReuse, #ttng.tensor_memory, mutable>
    ttg.local_dealloc %parent : !ttg.memdesc<16x32xi32, #sharedAtomicDst, #smem, mutable>
    tt.return %old : tensor<8x32xi32, #replicatedAtomicScratch>
  }

  // The local atomic scatter RMW's scratch access is:
  //   write scratch -> cluster barrier -> read scratch
  // A CTA-local reduction then writes the reused scratch allocation, so it
  // must wait for the pending cross-CTA read.
  // CHECK-LABEL: @cross_cta_local_atomic_scatter_then_local_reduce
  // CHECK: ttg.local_atomic_scatter_rmw
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: "tt.reduce"{{.*}}axis = 0
  tt.func @cross_cta_local_atomic_scatter_then_local_reduce(
      %indices: tensor<8x32xi32, #replicatedAtomicScratch>,
      %values: tensor<8x32xi32, #replicatedAtomicScratch>,
      %input: tensor<256x128xi32, #blockedAtomicReduce>) -> (tensor<8x32xi32, #replicatedAtomicScratch>, tensor<128xi32, #sliceAtomicReduce0>) {
    %parent = ttg.local_alloc : () -> !ttg.memdesc<16x32xi32, #sharedAtomicDst, #smem, mutable>
    %dst = ttg.memdesc_subslice %parent [0, 0] : !ttg.memdesc<16x32xi32, #sharedAtomicDst, #smem, mutable> -> !ttg.memdesc<8x32xi32, #sharedAtomicDst, #smem, mutable, 16x32>
    %old = ttg.local_atomic_scatter_rmw add, %dst[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<8x32xi32, #sharedAtomicDst, #smem, mutable, 16x32>, tensor<8x32xi32, #replicatedAtomicScratch>, tensor<8x32xi32, #replicatedAtomicScratch>) -> tensor<8x32xi32, #replicatedAtomicScratch>
    %reduced = "tt.reduce"(%input) ({
    ^bb0(%lhs: i32, %rhs: i32):
      %sum = arith.addi %lhs, %rhs : i32
      tt.reduce.return %sum : i32
    }) {axis = 0 : i32} : (tensor<256x128xi32, #blockedAtomicReduce>) -> tensor<128xi32, #sliceAtomicReduce0>
    ttg.local_dealloc %parent : !ttg.memdesc<16x32xi32, #sharedAtomicDst, #smem, mutable>
    tt.return %old, %reduced : tensor<8x32xi32, #replicatedAtomicScratch>, tensor<128xi32, #sliceAtomicReduce0>
  }
}

// -----

#blockedSplitM = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#slice0 = #ttg.slice<{dim = 0, parent = #blockedSplitM}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#shared1d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @reduce_cluster_barrier
  // CHECK: "tt.reduce"
  // CHECK: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_alloc
  tt.func @reduce_cluster_barrier() -> tensor<128xf16, #slice0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf16, #blockedSplitM>
    %red = "tt.reduce"(%cst) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %add = arith.addf %lhs, %rhs : f16
      tt.reduce.return %add : f16
    }) {axis = 0 : i32} : (tensor<256x128xf16, #blockedSplitM>) -> tensor<128xf16, #slice0>
    %buf = ttg.local_alloc %red : (tensor<128xf16, #slice0>) -> !ttg.memdesc<128xf16, #shared1d, #smem, mutable>
    ttg.local_store %red, %buf : tensor<128xf16, #slice0> -> !ttg.memdesc<128xf16, #shared1d, #smem, mutable>
    %ld = ttg.local_load %buf : !ttg.memdesc<128xf16, #shared1d, #smem, mutable> -> tensor<128xf16, #slice0>
    tt.return %ld : tensor<128xf16, #slice0>
  }
}

// -----

#cols32 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 2], order = [0, 1], CGALayout = [[1, 0]]}>
#cols64 = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 2], order = [0, 1], CGALayout = [[1, 0]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
!acc = !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 8 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // Columns 32-63 change owning warps across the helper's rendezvous.
  // ORDER-LABEL: @tensor_join
  // ORDER: ttng.tc_gen5_fence true
  // ORDER: ttng.cluster_barrier{{$}}
  // ORDER-NEXT: ttng.tc_gen5_fence false
  tt.func private @tensor_join() attributes {noinline = true} {
    ttng.cluster_barrier
    tt.return
  }

  // ORDER-LABEL: @tensor_accesses_across_call
  // ORDER: ttng.tmem_alloc
  // ORDER: tt.call @tensor_join
  // ORDER: ttng.tmem_load
  tt.func @tensor_accesses_across_call(%x: tensor<256x128xf32, #cols64>) -> tensor<256x128xf32, #cols32> {
    %acc = ttng.tmem_alloc %x : (tensor<256x128xf32, #cols64>) -> !acc
    tt.call @tensor_join() : () -> ()
    %y = ttng.tmem_load %acc : !acc -> tensor<256x128xf32, #cols32>
    tt.return %y : tensor<256x128xf32, #cols32>
  }

  // The first load shares the initializer's warp layout. Both transfers
  // drain before the other warps read the accumulator.
  // ORDER-LABEL: @adjacent_tmem_waits
  // ORDER: ttng.tmem_wait load
  // ORDER-NEXT: ttng.tmem_wait store
  // ORDER-NEXT: ttng.tc_gen5_fence true
  // ORDER-NEXT: ttng.cluster_barrier{{$}}
  // ORDER-NEXT: ttng.tc_gen5_fence false
  tt.func @adjacent_tmem_waits(%x: tensor<256x128xf32, #cols64>) -> (tensor<256x128xf32, #cols64>, tensor<256x128xf32, #cols32>) {
    %acc = ttng.tmem_alloc %x : (tensor<256x128xf32, #cols64>) -> !acc
    %same = ttng.tmem_load %acc : !acc -> tensor<256x128xf32, #cols64>
    ttng.cluster_barrier
    %other = ttng.tmem_load %acc : !acc -> tensor<256x128xf32, #cols32>
    tt.return %same, %other : tensor<256x128xf32, #cols64>, tensor<256x128xf32, #cols32>
  }
}

// -----

#sharedA = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#sharedB = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 2], order = [0, 1], CGALayout = [[1, 0]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#smem = #ttg.shared_memory
!desc = !tt.tensordesc<256x64xf16, #sharedA>
!tile = !ttg.memdesc<256x64xf16, #sharedA, #smem, mutable>
!replacement = !ttg.memdesc<256x64xf16, #sharedB, #smem, mutable>
!input = tensor<256x64xf16, #blocked>
#bRegs = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0], CGALayout = [[0, 1]]}>
#accRegs = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 2], order = [0, 1], CGALayout = [[1, 0]]}>
!aTile = !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>
!aHalf = !ttg.memdesc<128x32xf16, #sharedA, #smem, mutable, 256x32>
!bTile = !ttg.memdesc<32x128xf16, #sharedB, #smem, mutable>
!accTile = !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
!ready = !ttg.memdesc<1xi64, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>, #smem, mutable>
!counter = !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 8 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // Each CTA must finish storing its half before signaling the lead CTA.
  // The accumulator wait orders TMEM. The later TMA wait only acquires A.
  // ORDER-LABEL: @paired_mma_publishes_accumulator
  // ORDER: ttng.tmem_wait store
  // ORDER: ttng.tc_gen5_fence true
  // ORDER: ttng.arrive_barrier {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  // ORDER-NEXT: ttng.tc_gen5_fence false
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER-NOT: ttng.tc_gen5_fence
  // ORDER: ttng.tc_gen5_mma
  // CHECK-LABEL: @paired_mma_publishes_accumulator
  // CHECK: ttng.tmem_alloc
  // CHECK: ttng.tmem_wait store
  // CHECK: ttng.arrive_barrier
  // CHECK: ttng.tc_gen5_mma
  tt.func @paired_mma_publishes_accumulator(%src: !tt.tensordesc<256x32xf16, #sharedA>) {
    %true = arith.constant true
    %c0 = arith.constant 0 : i32
    %rhs = arith.constant dense<1.0> : tensor<32x128xf16, #bRegs>
    %data = arith.constant dense<0.0> : tensor<256x128xf32, #accRegs>
    %a = ttg.local_alloc : () -> !aTile
    %b = ttg.local_alloc %rhs : (tensor<32x128xf16, #bRegs>) -> !bTile
    ttng.fence_async_shared {bCluster = true}
    %loaded = ttg.local_alloc : () -> !ready
    %ready = ttg.local_alloc : () -> !ready
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %loaded, 1 : !ready
    ttng.init_barrier %ready, 1 : !ready
    ttng.init_barrier %done, 1 : !counter
    ttng.cluster_barrier
    ttng.barrier_expect %loaded, 8192, %true : !ready
    ttng.async_tma_copy_global_to_local %src[%c0, %c0] %a, %loaded, %true : !tt.tensordesc<256x32xf16, #sharedA>, !ready -> !aTile
    %acc = ttng.tmem_alloc %data : (tensor<256x128xf32, #accRegs>) -> !accTile
    ttng.arrive_barrier %ready, 1 : !ready
    ttng.wait_barrier %ready, %c0 : !ready
    ttng.wait_barrier %loaded, %c0 deps %a : !ready, !aTile
    %tok = ttng.tc_gen5_mma %a, %b, %acc[], %true, %true, %done[%true] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
    ttng.wait_barrier %done, %c0 deps %a, %b : !counter, !aTile, !bTile
    tt.return
  }

  // The TMEM reader must fence after the rendezvous that follows the wait.
  // ORDER-LABEL: @paired_accumulator_load_after_join
  // ORDER: ttng.tc_gen5_commit
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  // ORDER: ttng.cluster_barrier{{$}}
  // ORDER-NEXT: ttng.tc_gen5_fence false
  // ORDER: ttng.tmem_load
  tt.func @paired_accumulator_load_after_join(%lhs: tensor<256x32xf16, #blocked>, %rhs: tensor<32x128xf16, #bRegs>) -> tensor<256x128xf32, #accRegs> {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %a = ttg.local_alloc %lhs : (tensor<256x32xf16, #blocked>) -> !aTile
    %b = ttg.local_alloc %rhs : (tensor<32x128xf16, #bRegs>) -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %done, 1 : !counter
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    ttng.tc_gen5_mma %a, %b, %acc, %false, %true {is_async, two_ctas} : !aTile, !bTile, !accTile
    ttng.tc_gen5_commit %done : !counter
    ttng.wait_barrier %done, %zero deps %a, %b : !counter, !aTile, !bTile
    ttng.cluster_barrier
    %value = ttng.tmem_load %acc : !accTile -> tensor<256x128xf32, #accRegs>
    tt.return %value : tensor<256x128xf32, #accRegs>
  }

  // TMA writes A. The paired MMA also needs B from both CTAs' local stores.
  // ORDER-LABEL: @paired_tma_publishes_rhs
  // ORDER-NOT: ttng.tc_gen5_fence
  // ORDER: ttng.barrier_expect {{.*}} cluster shared
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER-NOT: ttng.tc_gen5_fence
  // ORDER: ttng.tc_gen5_mma
  tt.func @paired_tma_publishes_rhs(%src: !tt.tensordesc<256x32xf16, #sharedA>, %rhs: tensor<32x128xf16, #bRegs>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %a = ttg.local_alloc : () -> !aTile
    %b = ttg.local_alloc : () -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %ready = ttg.local_alloc : () -> !ready
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %ready, 1 : !ready
    ttng.init_barrier %done, 1 : !counter
    ttng.cluster_barrier
    ttg.local_store %rhs, %b : tensor<32x128xf16, #bRegs> -> !bTile
    ttng.fence_async_shared {bCluster = true}
    ttng.barrier_expect %ready, 8192, %true : !ready
    ttng.async_tma_copy_global_to_local %src[%zero, %zero] %a, %ready, %true : !tt.tensordesc<256x32xf16, #sharedA>, !ready -> !aTile
    ttng.wait_barrier %ready, %zero : !ready
    %tok = ttng.tc_gen5_mma %a, %b, %acc[], %false, %true, %done[%true] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
    ttng.wait_barrier %done, %zero deps %a, %b : !counter, !aTile, !bTile
    tt.return
  }

  // Only the producer accesses global memory after the grid wait. The
  // paired MMA must acquire the shared writes to A and B. Its completion
  // cannot relay the grid wait to the default role.
  // ORDER-LABEL: @grid_wait_before_terminal_mma
  // ORDER: tt.grid_dependency_wait
  // ORDER: ttng.barrier_expect {{.*}} cluster shared
  // ORDER: partition0
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttng.tc_gen5_mma
  tt.func @grid_wait_before_terminal_mma(%src: !tt.tensordesc<256x32xf16, #sharedA>, %rhs: tensor<32x128xf16, #bRegs>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %a = ttg.local_alloc : () -> !aTile
    %b = ttg.local_alloc : () -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %ready = ttg.local_alloc : () -> !ready
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %ready, 1 : !ready
    ttng.init_barrier %done, 1 : !counter
    ttng.cluster_barrier
    ttg.warp_specialize(%a, %b, %acc, %ready, %done)
    default {
      tt.grid_dependency_wait
      ttg.local_store %rhs, %b : tensor<32x128xf16, #bRegs> -> !bTile
      ttng.fence_async_shared {bCluster = true}
      ttng.barrier_expect %ready, 8192, %true : !ready
      ttng.async_tma_copy_global_to_local %src[%zero, %zero] %a, %ready, %true : !tt.tensordesc<256x32xf16, #sharedA>, !ready -> !aTile
      ttng.wait_barrier %done, %zero : !counter
      ttg.warp_yield
    }
    partition0(%left: !aTile, %right: !bTile, %dst: !accTile, %full: !ready, %complete: !counter) num_warps(1) {
      %phase = arith.constant 0 : i32
      %yes = arith.constant true
      %no = arith.constant false
      ttng.wait_barrier %full, %phase : !ready
      %tok = ttng.tc_gen5_mma %left, %right, %dst[], %no, %yes, %complete[%yes] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
      ttg.warp_return
    } : (!aTile, !bTile, !accTile, !ready, !counter) -> ()
    tt.return
  }

  // Both CTAs write into CTA 0's half of A and wait on their own counters.
  // CTA 1 must publish its remote write before the leader issues the MMA.
  // ORDER-LABEL: @paired_mma_consumes_remote_tma_subslice
  // ORDER: ttng.async_tma_copy_global_to_local
  // ORDER: ttng.wait_barrier
  // ORDER-NOT: ttng.cluster_barrier
  // ORDER: ttng.arrive_barrier %[[READY:[^,]+]], {{.*}} cluster full
  // ORDER: ttng.wait_barrier %[[READY]], {{.*}} cluster full
  // ORDER: ttng.tc_gen5_mma
  tt.func @paired_mma_consumes_remote_tma_subslice(%src: !tt.tensordesc<128x32xf16, #sharedA>, %lhs: tensor<256x32xf16, #blocked>, %rhs: tensor<32x128xf16, #bRegs>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %a = ttg.local_alloc %lhs : (tensor<256x32xf16, #blocked>) -> !aTile
    %lower = ttg.memdesc_subslice %a [0, 0] : !aTile -> !aHalf
    %b = ttg.local_alloc %rhs : (tensor<32x128xf16, #bRegs>) -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %copy = ttg.local_alloc : () -> !counter
    %ready = ttg.local_alloc : () -> !ready
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %copy, 1 : !counter
    ttng.init_barrier %ready, 1 : !ready
    ttng.init_barrier %done, 1 : !counter
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    ttng.barrier_expect %copy, 4096, %true : !counter
    ttng.async_tma_copy_global_to_local %src[%zero, %zero] %lower, %copy, %true : !tt.tensordesc<128x32xf16, #sharedA>, !counter -> !aHalf
    ttng.wait_barrier %copy, %zero deps %lower : !counter, !aHalf
    ttng.arrive_barrier %ready, 1 : !ready
    ttng.wait_barrier %ready, %zero : !ready
    %tok = ttng.tc_gen5_mma %a, %b, %acc[], %false, %true, %done[%true] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
    ttng.wait_barrier %done, %zero deps %a, %b : !counter, !aTile, !bTile
    tt.return
  }

  // Equal accumulator addresses and shapes only pipeline in the same warp.
  // The default partition consumes the worker's partial sum.
  // ORDER-LABEL: @accumulator_across_mma_warps
  // ORDER: ttg.warp_specialize
  // ORDER: ttng.wait_barrier
  // ORDER-NEXT: ttng.tc_gen5_fence false
  // ORDER: ttng.tc_gen5_mma
  // ORDER: ttng.wait_barrier
  // ORDER-NOT: ttng.tc_gen5_fence
  // ORDER: ttg.warp_yield
  // ORDER: partition0
  // ORDER: ttng.tc_gen5_mma
  tt.func @accumulator_across_mma_warps(%lhs: tensor<256x32xf16, #blocked>, %rhs: tensor<32x128xf16, #bRegs>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %a = ttg.local_alloc %lhs : (tensor<256x32xf16, #blocked>) -> !aTile
    %b = ttg.local_alloc %rhs : (tensor<32x128xf16, #bRegs>) -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %first = ttg.local_alloc : () -> !counter
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %first, 1 : !counter
    ttng.init_barrier %done, 1 : !counter
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    ttg.warp_specialize(%a, %b, %acc, %first)
    default {
      ttng.wait_barrier %first, %zero : !counter
      %next = ttng.tc_gen5_mma %a, %b, %acc[], %true, %true, %done[%true] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
      ttng.wait_barrier %done, %zero : !counter
      ttg.warp_yield
    }
    partition0(%left: !aTile, %right: !bTile, %dst: !accTile, %ready: !counter) num_warps(1) {
      %yes = arith.constant true
      %no = arith.constant false
      %initial = ttng.tc_gen5_mma %left, %right, %dst[], %no, %yes, %ready[%yes] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
      ttg.warp_return
    } : (!aTile, !bTile, !accTile, !counter) -> ()
    tt.return
  }

  // Each reader warp can return the accumulator before the whole partition
  // joins to reuse the layout conversion's scratch on the next iteration.
  // ORDER-LABEL: @paired_accumulator_reuse
  // ORDER: ttng.init_barrier {{.*}}, 8 :
  // ORDER: ttng.init_barrier %[[FULL:.*]], 1 :
  // ORDER: ttng.inval_barrier %[[FULL]]
  // ORDER: ttng.init_barrier %[[FULL]], 1 :
  // ORDER: ttg.warp_specialize
  // ORDER: ttng.wait_barrier
  // ORDER: ttng.tc_gen5_fence false
  // ORDER: ttng.tmem_load
  // ORDER: ttng.tmem_wait load
  // ORDER: ttng.tc_gen5_fence true
  // ORDER-NEXT: ttg.barrier warp local
  // ORDER: ttng.arrive_barrier {{.*}}, 8 cluster relaxed {per_warp}
  // ORDER-NOT: ttng.tc_gen5_fence
  // ORDER: ttg.barrier local
  // ORDER-NEXT: {{.*}}ttg.convert_layout
  // ORDER: partition0
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  // ORDER: ttng.tc_gen5_fence false
  // ORDER: ttng.arrive_barrier {{.*}}, 1 :
  // The issuer must fence its own local wait after the relay.
  // ORDER: partition1
  // ORDER: ttng.tc_gen5_mma
  // ORDER: ttng.wait_barrier {{[^:]+, %[^ ]+}} :
  // ORDER-NEXT: ttng.tc_gen5_fence false
  // ORDER: ttng.tc_gen5_mma
  // ORDER: ttg.warp_return
  // ORDER-NOT: ttng.inval_barrier
  // ORDER: ttng.cluster_barrier
  // ORDER-NOT: ttng.inval_barrier
  // ORDER: tt.return
  tt.func @paired_accumulator_reuse(%lhs: tensor<256x32xf16, #blocked>, %rhs: tensor<32x128xf16, #bRegs>) -> tensor<256x128xf32, #blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %a = ttg.local_alloc %lhs : (tensor<256x32xf16, #blocked>) -> !aTile
    %b = ttg.local_alloc %rhs : (tensor<32x128xf16, #bRegs>) -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %empty = ttg.local_alloc : () -> !ready
    %full = ttg.local_alloc : () -> !counter
    %relay = ttg.local_alloc : () -> !counter
    ttng.init_barrier %relay, 1 : !counter
    ttng.init_barrier %empty, 1 : !ready
    // Reinitialization reuses the bytes, unlike the terminal cleanup.
    ttng.init_barrier %full, 1 : !counter
    ttng.inval_barrier %full : !counter
    ttng.init_barrier %full, 1 : !counter
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    %result = ttg.warp_specialize(%a, %b, %acc, %empty, %full, %relay)
    default {
      %init = arith.constant dense<0.0> : tensor<256x128xf32, #blocked>
      %sum = scf.for %phase = %c0 to %c2 step %c1 iter_args(%value = %init) -> (tensor<256x128xf32, #blocked>) : i32 {
        ttng.wait_barrier %full, %phase : !counter
        %x = ttng.tmem_load %acc : !accTile -> tensor<256x128xf32, #accRegs>
        ttng.arrive_barrier %empty, 1 : !ready
        %tile = ttg.convert_layout %x : tensor<256x128xf32, #accRegs> -> tensor<256x128xf32, #blocked>
        %updated = arith.addf %value, %tile : tensor<256x128xf32, #blocked>
        scf.yield %updated : tensor<256x128xf32, #blocked>
      }
      ttg.warp_yield %sum : tensor<256x128xf32, #blocked>
    }
    partition0(%a0: !aTile, %b0: !bTile, %acc0: !accTile, %free: !ready, %done0: !counter, %signal: !counter) num_warps(1) {
      %phase = arith.constant 0 : i32
      ttng.wait_barrier %free, %phase : !ready
      ttng.arrive_barrier %signal, 1 : !counter
      ttg.warp_return
    }
    partition1(%left: !aTile, %right: !bTile, %dst: !accTile, %free1: !ready, %done: !counter, %returned: !counter) num_warps(1) {
      %true0 = arith.constant true
      %false0 = arith.constant false
      %zero = arith.constant 0 : i32
      %first = ttng.tc_gen5_mma %left, %right, %dst[], %false0, %true0, %done[%true0] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
      ttng.wait_barrier %returned, %zero : !counter
      %next = ttng.tc_gen5_mma %left, %right, %dst[], %true0, %true0, %done[%true0] {is_async, two_ctas, multicast} : !aTile, !bTile, !accTile, !counter
      ttg.warp_return
    } : (!aTile, !bTile, !accTile, !ready, !counter, !counter) -> tensor<256x128xf32, #blocked>
    ttng.inval_barrier %empty : !ready
    ttg.local_dealloc %empty : !ready
    ttng.inval_barrier %full : !counter
    tt.return %result : tensor<256x128xf32, #blocked>
  }

  // CHECK-LABEL: @mma_v5_two_ctas_wait_barrier_no_cluster
  // CHECK: ttng.init_barrier
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttng.tc_gen5_mma
  // CHECK-NEXT: ttng.tc_gen5_commit
  // CHECK: ttng.wait_barrier
  // CHECK: ttng.cluster_barrier
  // CHECK: ttg.local_store
  // CHECK: tt.return
  tt.func @mma_v5_two_ctas_wait_barrier_no_cluster() -> tensor<256x32xf16, #blocked> {
    %a = ttg.local_alloc : () -> !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<32x128xf16, #sharedB, #smem, mutable>
    %acc = ttng.tmem_alloc : () -> !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<256x32xf16, #blocked>
    ttng.init_barrier %barrier, 2 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttg.barrier local
    ttng.tc_gen5_mma %a, %b, %acc, %true, %true, %barrier[%true] {is_async, two_ctas} :
       !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>,
       !ttg.memdesc<32x128xf16, #sharedB, #smem, mutable>,
       !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>,
       !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.tc_gen5_commit %barrier : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 deps %a, %b :
      !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>,
      !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>,
      !ttg.memdesc<32x128xf16, #sharedB, #smem, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>
    ttg.local_dealloc %b : !ttg.memdesc<32x128xf16, #sharedB, #smem, mutable>
    ttg.local_dealloc %barrier : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>
    ttg.local_store %cst, %buf : tensor<256x32xf16, #blocked> -> !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable>
    %ld = ttg.local_load %buf : !ttg.memdesc<256x32xf16, #sharedA, #smem, mutable> -> tensor<256x32xf16, #blocked>
    tt.return %ld : tensor<256x32xf16, #blocked>
  }

  // The TMA reads each CTA's local tile until the common wait. A peer can
  // overwrite the same bytes once the allocator reuses them.
  // CHECK-LABEL: @conditional_tma_store_before_peer_reuse
  // CHECK: ttg.local_alloc {allocation.offset = [[TILE:[0-9]+]]
  // CHECK: ttng.async_tma_copy_local_to_global
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.async_tma_store_wait
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: ttg.local_alloc {{.*}}allocation.offset = [[TILE]]
  tt.func @conditional_tma_store_before_peer_reuse(%desc: !desc, %values: !input, %issue: i1) -> !input {
    %zero = arith.constant 0 : i32
    %tile = ttg.local_alloc : () -> !tile
    scf.if %issue {
      ttg.local_store %values, %tile : !input -> !tile
      ttng.fence_async_shared {bCluster = false}
      ttng.async_tma_copy_local_to_global %desc[%zero, %zero] %tile : !desc, !tile
    }
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    ttg.local_dealloc %tile : !tile
    %new = ttg.local_alloc %values : (!input) -> !replacement
    ttng.cluster_barrier
    %read = ttg.local_load %new : !replacement -> !input
    tt.return %read : !input
  }

  // Only the branch that issued the TMA needs to order its read before reuse.
  // The other branch drains an empty group.
  // CHECK-LABEL: @tma_wait_on_sibling_branch
  // CHECK: ttg.local_alloc {{.*}}allocation.offset = [[OLD:[0-9]+]]
  // CHECK: ttng.async_tma_store_wait
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: ttng.async_tma_store_wait
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.local_alloc {{.*}}allocation.offset = [[OLD]]
  tt.func @tma_wait_on_sibling_branch(%desc: !desc, %values: !input, %issue: i1) -> !input {
    %zero = arith.constant 0 : i32
    scf.if %issue {
      %tile = ttg.local_alloc %values : (!input) -> !tile
      ttng.fence_async_shared {bCluster = false}
      ttng.async_tma_copy_local_to_global %desc[%zero, %zero] %tile : !desc, !tile
      ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
      ttng.cluster_barrier
    } else {
      ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    }
    %new = ttg.local_alloc %values : (!input) -> !replacement
    ttng.cluster_barrier
    %read = ttg.local_load %new : !replacement -> !input
    tt.return %read : !input
  }

  // The first rendezvous can precede completion of the TMA read.
  // CHECK-LABEL: @opaque_tma_wait_before_peer_reuse
  // CHECK: ttg.inline_asm "cp.async.bulk.wait_group.read 0;"
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: ttg.local_alloc
  tt.func @opaque_tma_wait_before_peer_reuse(%desc: !desc, %values: !input) -> !input {
    %zero = arith.constant 0 : i32
    %tile = ttg.local_alloc %values : (!input) -> !tile
    ttng.fence_async_shared {bCluster = false}
    ttng.async_tma_copy_local_to_global %desc[%zero, %zero] %tile : !desc, !tile
    ttng.cluster_barrier
    ttg.inline_asm "cp.async.bulk.wait_group.read 0;" {constraints = "", pure = false} : () -> ()
    ttg.local_dealloc %tile : !tile
    %new = ttg.local_alloc %values : (!input) -> !replacement
    ttng.cluster_barrier
    %read = ttg.local_load %new : !replacement -> !input
    tt.return %read : !input
  }
}

// -----

#sharedA = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#sharedB = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#regsA = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[1, 0]]}>
#regsB = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 1]]}>
!aTile = !ttg.memdesc<256x32xf16, #sharedA, #ttg.shared_memory, mutable>
!bTile = !ttg.memdesc<32x128xf16, #sharedB, #ttg.shared_memory, mutable>
!accTile = !ttg.memdesc<256x128xf32, #tmem, #ttng.tensor_memory, mutable>
!counter = !ttg.memdesc<2xi64, #barrierEnc, #ttg.shared_memory, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:107", "ttg.threads-per-warp" = 32 : i32} {
  // The MMA can still be reading B after the cluster barrier and the
  // early A notification. The full commit's wait must acquire those reads
  // before the second cluster barrier can order the overwrite.
  // ORDER-LABEL: @paired_commit_after_cluster_barrier
  // ORDER: ttng.tc_gen5_mma
  // ORDER: ttng.cluster_barrier{{$}}
  // ORDER: ttng.tc_gen5_commit %[[EARLY:[^ ]+]] {early_a_release}
  // ORDER: ttng.tc_gen5_commit %[[DONE:[^ ]+]] :
  // ORDER: ttng.wait_barrier %[[EARLY]], {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier %[[DONE]], {{.*}} cluster shared
  // ORDER: ttng.cluster_barrier{{$}}
  // ORDER: ttg.local_store
  tt.func @paired_commit_after_cluster_barrier(%lhs: tensor<256x32xf16, #regsA>, %rhs: tensor<32x128xf16, #regsB>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %a = ttg.local_alloc %lhs : (tensor<256x32xf16, #regsA>) -> !aTile
    %b = ttg.local_alloc %rhs : (tensor<32x128xf16, #regsB>) -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %early = ttg.local_alloc : () -> !counter
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %early, 1 : !counter
    ttng.init_barrier %done, 1 : !counter
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    ttng.tc_gen5_mma %a, %b, %acc, %false, %true {is_async, two_ctas} : !aTile, !bTile, !accTile
    ttng.cluster_barrier
    ttng.tc_gen5_commit %early {early_a_release} : !counter
    ttng.tc_gen5_commit %done : !counter
    ttng.wait_barrier %early, %zero deps %a : !counter, !aTile
    ttng.wait_barrier %done, %zero deps %b, %acc : !counter, !bTile, !accTile
    ttng.cluster_barrier
    %next = arith.constant dense<0.0> : tensor<32x128xf16, #regsB>
    ttg.local_store %next, %b : tensor<32x128xf16, #regsB> -> !bTile
    tt.return
  }

  // A can be overwritten before the full commit completes.
  // ORDER-LABEL: @paired_early_a_reuse
  // ORDER: ttng.tc_gen5_commit %[[EARLY:[^ ]+]] {early_a_release}
  // ORDER: ttng.wait_barrier %[[EARLY]], {{.*}} cluster shared
  // ORDER: ttg.local_store
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  tt.func @paired_early_a_reuse(%lhs: tensor<256x32xf16, #regsA>, %rhs: tensor<32x128xf16, #regsB>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %a = ttg.local_alloc %lhs : (tensor<256x32xf16, #regsA>) -> !aTile
    %b = ttg.local_alloc %rhs : (tensor<32x128xf16, #regsB>) -> !bTile
    %acc = ttng.tmem_alloc : () -> !accTile
    %early = ttg.local_alloc : () -> !counter
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %early, 1 : !counter
    ttng.init_barrier %done, 1 : !counter
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    ttng.tc_gen5_mma %a, %b, %acc, %false, %true {is_async, two_ctas} : !aTile, !bTile, !accTile
    ttng.tc_gen5_commit %early {early_a_release} : !counter
    ttng.tc_gen5_commit %done : !counter
    ttng.wait_barrier %early, %zero deps %a : !counter, !aTile
    %next = arith.constant dense<0.0> : tensor<256x32xf16, #regsA>
    ttg.local_store %next, %a : tensor<256x32xf16, #regsA> -> !aTile
    ttng.wait_barrier %done, %zero deps %b, %acc : !counter, !bTile, !accTile
    tt.return
  }
}

// -----

#blockedSplitM = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#slice0 = #ttg.slice<{dim = 0, parent = #blockedSplitM}>
#shared1d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // One barrier in the loop orders the reduction's peer reads before
  // either the next reduction or the allocation on exit.
  // CHECK-LABEL: @scf_for_reduce_cluster_barrier
  // CHECK: cf.br ^[[HEADER:bb[0-9]+]]
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: cf.br ^[[HEADER]]
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.return
  tt.func @scf_for_reduce_cluster_barrier() -> tensor<128xf16, #slice0> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf16, #blockedSplitM>
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %init = arith.constant dense<0.000000e+00> : tensor<128xf16, #slice0>
    %loop_res = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> (tensor<128xf16, #slice0>) {
      %red = "tt.reduce"(%cst) ({
      ^bb0(%lhs: f16, %rhs: f16):
        %add = arith.addf %lhs, %rhs : f16
        tt.reduce.return %add : f16
      }) {axis = 0 : i32} : (tensor<256x128xf16, #blockedSplitM>) -> tensor<128xf16, #slice0>
      scf.yield %red : tensor<128xf16, #slice0>
    }
    %buf = ttg.local_alloc %loop_res : (tensor<128xf16, #slice0>) -> !ttg.memdesc<128xf16, #shared1d, #smem, mutable>
    ttg.local_store %loop_res, %buf : tensor<128xf16, #slice0> -> !ttg.memdesc<128xf16, #shared1d, #smem, mutable>
    %ld = ttg.local_load %buf : !ttg.memdesc<128xf16, #shared1d, #smem, mutable> -> tensor<128xf16, #slice0>
    tt.return %ld : tensor<128xf16, #slice0>
  }
}

// -----

#blockedSrc = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#blockedDst = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[1, 0]]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Negative test: no cluster barrier should be inserted for multiCTA when the layouts don't cross CTAs
  // CHECK-LABEL: @no_cluster_convert_block_trivial
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.return
  tt.func @no_cluster_convert_block_trivial() -> tensor<256x128xf16, #blockedSrc> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf16, #blockedSrc>
    %cvt = ttg.convert_layout %cst : tensor<256x128xf16, #blockedSrc> -> tensor<256x128xf16, #blockedDst>
    %buf = ttg.local_alloc %cvt : (tensor<256x128xf16, #blockedDst>) -> !ttg.memdesc<256x128xf16, #shared, #smem, mutable>
    ttg.local_store %cvt, %buf : tensor<256x128xf16, #blockedDst> -> !ttg.memdesc<256x128xf16, #shared, #smem, mutable>
    %ld = ttg.local_load %buf : !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> tensor<256x128xf16, #blockedSrc>
    tt.return %ld : tensor<256x128xf16, #blockedSrc>
  }
}

// -----

#blockedTmaSrc = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#blockedTmaDst = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#nvmmaTma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEncTma = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Non-distributed convert_layout followed by multicast TMA should still
  // insert a cluster barrier before the TMA.
  // The same barrier publishes the counter initialization.
  // CHECK-LABEL: @convert_layout_trivial_then_tma_multicast_cluster_barrier
  // CHECK: ttng.init_barrier
  // CHECK: ttg.convert_layout
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  tt.func @convert_layout_trivial_then_tma_multicast_cluster_barrier(%input: tensor<64x128xf16, #blockedTmaSrc>, %desc: !tt.tensordesc<64x128xf16, #nvmmaTma>) -> tensor<64x128xf16, #blockedTmaDst> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEncTma, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEncTma, #smem, mutable>
    %cvt = ttg.convert_layout %input : tensor<64x128xf16, #blockedTmaSrc> -> tensor<64x128xf16, #blockedTmaDst>
    %dst = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmmaTma, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %dst, %barrier, %true {multicast} :
        !tt.tensordesc<64x128xf16, #nvmmaTma>, !ttg.memdesc<2xi64, #barrierEncTma, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmmaTma, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 deps %dst :
        !ttg.memdesc<2xi64, #barrierEncTma, #smem, mutable>,
        !ttg.memdesc<64x128xf16, #nvmmaTma, #smem, mutable>
    ttg.local_dealloc %dst : !ttg.memdesc<64x128xf16, #nvmmaTma, #smem, mutable>
    ttg.local_dealloc %barrier : !ttg.memdesc<2xi64, #barrierEncTma, #smem, mutable>
    tt.return %cvt : tensor<64x128xf16, #blockedTmaDst>
  }
}

// -----

#blockedSplitM = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#slice1 = #ttg.slice<{dim = 1, parent = #blockedSplitM}>
#shared1d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // No dependency barrier is needed when the reduction axis is not split.
  // CHECK-LABEL: @no_cluster_reduce_unsplit_axis
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.local_load
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: tt.return
  tt.func @no_cluster_reduce_unsplit_axis() -> tensor<256xf16, #slice1> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf16, #blockedSplitM>
    %red = "tt.reduce"(%cst) ({
    ^bb0(%lhs: f16, %rhs: f16):
      %add = arith.addf %lhs, %rhs : f16
      tt.reduce.return %add : f16
    }) {axis = 1 : i32} : (tensor<256x128xf16, #blockedSplitM>) -> tensor<256xf16, #slice1>
    %buf = ttg.local_alloc %red : (tensor<256xf16, #slice1>) -> !ttg.memdesc<256xf16, #shared1d, #smem, mutable>
    ttg.local_store %red, %buf : tensor<256xf16, #slice1> -> !ttg.memdesc<256xf16, #shared1d, #smem, mutable>
    %ld = ttg.local_load %buf : !ttg.memdesc<256xf16, #shared1d, #smem, mutable> -> tensor<256xf16, #slice1>
    tt.return %ld : tensor<256xf16, #slice1>
  }
}

// -----

#sharedA = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#sharedB = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 2], order = [0, 1], CGALayout = [[0, 0]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1, CGALayout = [[0, 0]]>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // Negative test: no cluster barrier should be inserted for multiCTA MMA when the twoCTAs is not set
  // CHECK-LABEL: @no_cluster_mma_without_two_ctas
  // CHECK: ttng.init_barrier
  // CHECK-NOT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NOT: ttng.cluster_barrier {relaxed = true}
  // CHECK: tt.return
  tt.func @no_cluster_mma_without_two_ctas() -> tensor<128x16xf16, #blocked> {
    %true = arith.constant true
    %c0 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x16xf16, #blocked>
    %a = ttg.local_alloc : () -> !ttg.memdesc<128x16xf16, #sharedA, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<16x128xf16, #sharedB, #smem, mutable>
    %acc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.tc_gen5_mma %a, %b, %acc, %true, %true, %barrier[%true] {is_async} :
       !ttg.memdesc<128x16xf16, #sharedA, #smem, mutable>,
       !ttg.memdesc<16x128xf16, #sharedB, #smem, mutable>,
       !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
       !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 deps %a, %b :
      !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>,
      !ttg.memdesc<128x16xf16, #sharedA, #smem, mutable>,
      !ttg.memdesc<16x128xf16, #sharedB, #smem, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<128x16xf16, #sharedA, #smem, mutable>
    ttg.local_dealloc %b : !ttg.memdesc<16x128xf16, #sharedB, #smem, mutable>
    ttg.local_dealloc %barrier : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x16xf16, #sharedA, #smem, mutable>
    ttg.local_store %cst, %buf : tensor<128x16xf16, #blocked> -> !ttg.memdesc<128x16xf16, #sharedA, #smem, mutable>
    %ld = ttg.local_load %buf : !ttg.memdesc<128x16xf16, #sharedA, #smem, mutable> -> tensor<128x16xf16, #blocked>
    tt.return %ld : tensor<128x16xf16, #blocked>
  }
}

// -----

#sharedCLC = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#barrierCLC = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CLC multicasts completion through the cluster, so it needs init sync even
  // if the barrier allocation shape looks per-CTA.
  // ORDER-LABEL: @cluster_clc_with_per_cta_barrier
  // ORDER: ttng.clc_try_cancel
  // ORDER: ttng.barrier_expect {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttng.cluster_barrier{{$}}
  // ORDER: ttng.clc_load_result
  // CHECK-LABEL: @cluster_clc_with_per_cta_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.clc_try_cancel
  // CHECK-NEXT: ttng.tc_gen5_commit
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttng.wait_barrier {{.*}}, %false deps
  // CHECK-NEXT: ttng.inval_barrier
  // CHECK: ttng.clc_load_result
  // CHECK-NEXT: tt.return
  tt.func @cluster_clc_with_per_cta_barrier() -> i128 {
    %phase = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %result = ttg.local_alloc {alignment = 16 : i32} : () -> !ttg.memdesc<2xi64, #sharedCLC, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierCLC, #smem, mutable>
    ttng.init_barrier %barrier, 2 : !ttg.memdesc<2xi64, #barrierCLC, #smem, mutable>
    ttng.clc_try_cancel %result, %barrier :
      !ttg.memdesc<2xi64, #sharedCLC, #smem, mutable>,
      !ttg.memdesc<2xi64, #barrierCLC, #smem, mutable>
    ttng.tc_gen5_commit %barrier : !ttg.memdesc<2xi64, #barrierCLC, #smem, mutable>
    ttng.barrier_expect %barrier, 16 {fromCTA = 0 : i32}, %true :
      !ttg.memdesc<2xi64, #barrierCLC, #smem, mutable>
    ttng.wait_barrier %barrier, %phase deps %result : !ttg.memdesc<2xi64, #barrierCLC, #smem, mutable>, !ttg.memdesc<2xi64, #sharedCLC, #smem, mutable>
    ttng.cluster_barrier
    ttng.wait_barrier %barrier, %phase, %false deps %result : !ttg.memdesc<2xi64, #barrierCLC, #smem, mutable>, !ttg.memdesc<2xi64, #sharedCLC, #smem, mutable>
    ttng.inval_barrier %barrier : !ttg.memdesc<2xi64, #barrierCLC, #smem, mutable>
    %response = ttng.clc_load_result %result : !ttg.memdesc<2xi64, #sharedCLC, #smem, mutable> -> i128
    tt.return %response : i128
  }
}

// -----

#blockedStore = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#blockedStoreOwner = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1]]}>
#sharedStoreLocal = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#sharedStoreRemote = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#regsByRow = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0], CGALayout = [[1, 0]]}>
#regsByCol = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 1]]}>
#smemByCol = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>
#barrierStore = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
!columns = !ttg.memdesc<16x16xi32, #smemByCol, #smem, mutable>
!bulkTile = !ttg.memdesc<256xi32, #sharedStoreLocal, #smem, mutable>
!copyTile = !ttg.memdesc<256xi32, #sharedStoreRemote, #smem, mutable>
!bulkBar = !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
!leaderBar = !ttg.memdesc<1xi64, #sharedStoreLocal, #smem, mutable>
!offsets = tensor<256xi32, #blockedStoreOwner>
!pointers = tensor<256x!tt.ptr<i32>, #blockedStoreOwner>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Both CTAs store through %dst after the multicast copy. A possible
  // alias with %src does not strengthen the shared acquire.
  // ORDER-LABEL: @bulk_copy_before_global_store
  // ORDER: ttng.async_bulk_copy_global_to_local
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttng.cluster_barrier{{$}}
  // ORDER: tt.store
  tt.func @bulk_copy_before_global_store(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %tile = ttg.local_alloc : () -> !bulkTile
    %bar = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %bar, 1 : !bulkBar
    ttng.barrier_expect %bar, 1024, %true : !bulkBar
    ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %bar, %true {multicast} : !tt.ptr<i32>, !bulkTile, !bulkBar
    ttng.wait_barrier %bar, %zero deps %tile : !bulkBar, !bulkTile
    ttng.cluster_barrier
    %i = tt.make_range {start = 0 : i32, end = 256 : i32} : !offsets
    %base = tt.splat %dst : !tt.ptr<i32> -> !pointers
    %ptrs = tt.addptr %base, %i : !pointers, !offsets
    tt.store %ptrs, %i : !pointers
    tt.return
  }

  // A software handoff can relay work acquired by an explicit grid wait.
  // ORDER-LABEL: @grid_wait_before_peer_signal
  // ORDER: tt.grid_dependency_wait
  // ORDER: ttng.arrive_barrier {{.*}} cluster full
  // ORDER: ttng.wait_barrier {{.*}} cluster full
  // ORDER: tt.load
  tt.func @grid_wait_before_peer_signal(%src: !pointers) -> !offsets {
    %zero = arith.constant 0 : i32
    %done = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %done, 1 : !bulkBar
    ttng.cluster_barrier
    tt.grid_dependency_wait
    ttng.arrive_barrier %done, 1 {fromCTA = 0 : i32} : !bulkBar
    ttng.wait_barrier %done, %zero : !bulkBar
    %data = tt.load %src : !pointers
    tt.return %data : !offsets
  }

  // The worker can pass synchronization to a later global load at the join.
  // ORDER-LABEL: @grid_wait_before_worker_join
  // ORDER: tt.grid_dependency_wait
  // ORDER: ttng.arrive_barrier {{.*}} cluster full
  // ORDER: partition0
  // ORDER: ttng.wait_barrier {{.*}} cluster full
  // ORDER: tt.load
  tt.func @grid_wait_before_worker_join(%src: !pointers) -> !offsets {
    %done = ttg.local_alloc : () -> !leaderBar
    ttng.init_barrier %done, 1 : !leaderBar
    ttng.cluster_barrier
    ttg.warp_specialize(%done)
    default {
      tt.grid_dependency_wait
      ttng.arrive_barrier %done, 1 : !leaderBar
      ttg.warp_yield
    }
    partition0(%bar: !leaderBar) num_warps(1) {
      %zero = arith.constant 0 : i32
      ttng.wait_barrier %bar, %zero : !leaderBar
      ttg.warp_return
    } : (!leaderBar) -> ()
    ttng.cluster_barrier
    %data = tt.load %src : !pointers
    tt.return %data : !offsets
  }

  // Each CTA consumes its own copy before signaling. The waiter
  // does not access the shared destination.
  // ORDER-LABEL: @copy_group_before_peer_signal
  // ORDER: ttg.async_commit_group
  // ORDER: ttg.async_wait
  // ORDER: ttng.arrive_barrier {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  tt.func @copy_group_before_peer_signal(%src: !pointers) -> !offsets {
    %zero = arith.constant 0 : i32
    %tile = ttg.local_alloc : () -> !copyTile
    %done = ttg.local_alloc : () -> !leaderBar
    ttng.init_barrier %done, 1 : !leaderBar
    ttng.cluster_barrier
    ttg.async_copy_global_to_local %src, %tile : !pointers -> !copyTile
    ttg.async_commit_group
    ttg.async_wait {num = 0 : i32}
    %value = ttg.local_load %tile : !copyTile -> !offsets
    ttng.arrive_barrier %done, 1 : !leaderBar
    ttng.wait_barrier %done, %zero : !leaderBar
    tt.return %value : !offsets
  }

  // Only the second wait can complete the copy. The first wait drains
  // older groups while the copy is still in the open group.
  // ORDER-LABEL: @copy_wait_before_commit
  // ORDER: ttg.async_wait
  // ORDER: ttng.arrive_barrier {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  // ORDER: ttg.async_commit_group
  // ORDER: ttg.async_wait
  // ORDER: ttng.arrive_barrier {{.*}} cluster leader
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttg.local_load
  tt.func @copy_wait_before_commit(%src: !pointers) -> !offsets {
    %zero = arith.constant 0 : i32
    %tile = ttg.local_alloc : () -> !copyTile
    %first = ttg.local_alloc : () -> !leaderBar
    %second = ttg.local_alloc : () -> !leaderBar
    ttng.init_barrier %first, 1 : !leaderBar
    ttng.init_barrier %second, 1 : !leaderBar
    ttg.async_copy_global_to_local %src, %tile : !pointers -> !copyTile
    ttg.async_wait {num = 0 : i32}
    ttng.arrive_barrier %first, 1 : !leaderBar
    ttng.wait_barrier %first, %zero : !leaderBar
    ttg.async_commit_group
    ttg.async_wait {num = 0 : i32}
    ttng.arrive_barrier %second, 1 : !leaderBar
    ttng.wait_barrier %second, %zero : !leaderBar
    %value = ttg.local_load %tile : !copyTile -> !offsets
    tt.return %value : !offsets
  }

  // The selected arrival must publish the shared copy. Only the wait
  // followed by a shared load needs an acquire.
  // ORDER-LABEL: @selected_peer_arrival
  // ORDER: ttng.arrive_barrier {{.*}} cluster leader
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttg.local_load
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  // ORDER: tt.store
  tt.func @selected_peer_arrival(%src: !pointers, %dst: !pointers, %read: i1) -> !offsets {
    %zero = arith.constant 0 : i32
    %zeros = arith.constant dense<0> : !offsets
    %tile = ttg.local_alloc : () -> !copyTile
    %a = ttg.local_alloc : () -> !leaderBar
    %b = ttg.local_alloc : () -> !leaderBar
    ttng.init_barrier %a, 1 : !leaderBar
    ttng.init_barrier %b, 1 : !leaderBar
    ttng.cluster_barrier
    ttg.async_copy_global_to_local %src, %tile : !pointers -> !copyTile
    ttg.async_commit_group
    ttg.async_wait {num = 0 : i32}
    %bar = arith.select %read, %a, %b : !leaderBar
    ttng.arrive_barrier %bar, 1 : !leaderBar
    %result = scf.if %read -> (!offsets) {
      ttng.wait_barrier %a, %zero : !leaderBar
      %value = ttg.local_load %tile : !copyTile -> !offsets
      scf.yield %value : !offsets
    } else {
      ttng.wait_barrier %b, %zero : !leaderBar
      tt.store %dst, %zeros : !pointers
      scf.yield %zeros : !offsets
    }
    tt.return %result : !offsets
  }

  // The multicast copy requires a shared acquire even though the other
  // peer counter carries no payload.
  // ORDER-LABEL: @selected_peer_wait
  // ORDER: ttng.arrive_barrier {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  tt.func @selected_peer_wait(%src: !tt.ptr<i32>, %copy: i1) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %tile = ttg.local_alloc : () -> !bulkTile
    %a = ttg.local_alloc : () -> !bulkBar
    %b = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %a, 1 : !bulkBar
    ttng.init_barrier %b, 1 : !bulkBar
    ttng.cluster_barrier
    scf.if %copy {
      ttng.barrier_expect %a, 1024, %true : !bulkBar
      ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %a, %true {multicast} : !tt.ptr<i32>, !bulkTile, !bulkBar
    } else {
      ttng.arrive_barrier %b, 1 {fromCTA = 0 : i32} : !bulkBar
    }
    %bar = arith.select %copy, %a, %b : !bulkBar
    ttng.wait_barrier %bar, %zero deps %tile : !bulkBar, !bulkTile
    tt.return
  }

  // The relaxed peer handoff must preserve the local copy's CTA acquire.
  // ORDER-LABEL: @selected_local_or_peer_wait
  // ORDER: ttng.arrive_barrier {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster full
  tt.func @selected_local_or_peer_wait(%src: !tt.ptr<i32>, %copy: i1) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %tile = ttg.local_alloc : () -> !bulkTile
    %a = ttg.local_alloc : () -> !bulkBar
    %b = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %a, 1 : !bulkBar
    ttng.init_barrier %b, 1 : !bulkBar
    ttng.cluster_barrier
    scf.if %copy {
      ttng.barrier_expect %a, 1024, %true : !bulkBar
      ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %a, %true : !tt.ptr<i32>, !bulkTile, !bulkBar
    } else {
      ttng.arrive_barrier %b, 1 {fromCTA = 0 : i32} : !bulkBar
    }
    %bar = arith.select %copy, %a, %b : !bulkBar
    ttng.wait_barrier %bar, %zero deps %tile : !bulkBar, !bulkTile
    tt.return
  }

  // Both CTAs read %src. Only the branch that reuses the shared tile
  // needs an acquire. A possible alias through %dst has no effect.
  // ORDER-LABEL: @relay_bulk_copy_before_shared_reuse
  // ORDER: ttng.wait_barrier {{.*}} deps {{[^ ]+}} :
  // ORDER: ttng.arrive_barrier {{.*}} cluster leader
  // ORDER: cf.cond_br
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttg.local_store
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  // ORDER: tt.store
  tt.func @relay_bulk_copy_before_shared_reuse(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %overwrite: i1) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %tile = ttg.local_alloc : () -> !bulkTile
    %local = ttg.local_alloc : () -> !bulkBar
    %done = ttg.local_alloc : () -> !leaderBar
    ttng.init_barrier %local, 1 : !bulkBar
    ttng.init_barrier %done, 1 : !leaderBar
    ttng.cluster_barrier
    ttng.barrier_expect %local, 1024, %true : !bulkBar
    ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %local, %true : !tt.ptr<i32>, !bulkTile, !bulkBar
    ttng.wait_barrier %local, %zero deps %tile : !bulkBar, !bulkTile
    ttng.arrive_barrier %done, 1 : !leaderBar
    scf.if %overwrite {
      ttng.wait_barrier %done, %zero : !leaderBar
      %zeros = arith.constant dense<0> : tensor<256xi32, #blockedStore>
      ttg.local_store %zeros, %tile : tensor<256xi32, #blockedStore> -> !bulkTile
    } else {
      ttng.wait_barrier %done, %zero : !leaderBar
      tt.store %dst, %zero : !tt.ptr<i32>
    }
    tt.return
  }

  // Both copy workers report to CTA 0. Its relay tells both default roles
  // they can read the shared tile. Neither software handoff can be relaxed.
  // ORDER-LABEL: @relay_bulk_copy_across_roles
  // ORDER: ttg.warp_specialize
  // ORDER: ttng.wait_barrier {{.*}} cluster full
  // ORDER: ttg.local_load
  // ORDER: partition0
  // ORDER: ttng.async_bulk_copy_global_to_local
  // ORDER: ttng.wait_barrier {{.*}} deps {{[^ ]+}} :
  // ORDER: ttng.arrive_barrier {{.*}} cluster full
  // ORDER: partition1
  // ORDER: ttng.wait_barrier {{.*}} cluster full
  // ORDER: ttng.arrive_barrier {{.*}} cluster full {{.*}}fromCTA
  tt.func @relay_bulk_copy_across_roles(%src: !tt.ptr<i32>) -> tensor<256xi32, #blockedStore> {
    %zero = arith.constant 0 : i32
    %tile = ttg.local_alloc : () -> !bulkTile
    %joined = ttg.local_alloc : () -> !leaderBar
    %release = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %joined, 1 : !leaderBar
    ttng.init_barrier %release, 1 : !bulkBar
    ttng.cluster_barrier
    %result = ttg.warp_specialize(%src, %tile, %joined, %release)
    default {
      ttng.wait_barrier %release, %zero : !bulkBar
      %value = ttg.local_load %tile : !bulkTile -> tensor<256xi32, #blockedStore>
      ttg.warp_yield %value : tensor<256xi32, #blockedStore>
    }
    partition0(%input: !tt.ptr<i32>, %buf: !bulkTile, %report: !leaderBar, %unused: !bulkBar) num_warps(1) {
      %phase = arith.constant 0 : i32
      %true = arith.constant true
      %local = ttg.local_alloc : () -> !bulkBar
      ttng.init_barrier %local, 1 : !bulkBar
      ttng.barrier_expect %local, 1024, %true : !bulkBar
      ttng.async_bulk_copy_global_to_local %input, %buf, 1024, %local, %true : !tt.ptr<i32>, !bulkTile, !bulkBar
      ttng.wait_barrier %local, %phase deps %buf : !bulkBar, !bulkTile
      ttng.arrive_barrier %report, 1 : !leaderBar
      ttg.warp_return
    }
    partition1(%unusedPtr: !tt.ptr<i32>, %unusedTile: !bulkTile, %reports: !leaderBar, %notify: !bulkBar) num_warps(1) {
      %relayPhase = arith.constant 0 : i32
      ttng.wait_barrier %reports, %relayPhase : !leaderBar
      ttng.arrive_barrier %notify, 1 {fromCTA = 0 : i32} : !bulkBar
      ttg.warp_return
    } : (!tt.ptr<i32>, !bulkTile, !leaderBar, !bulkBar) -> tensor<256xi32, #blockedStore>
    tt.return %result : tensor<256xi32, #blockedStore>
  }

  // A partial wait can leave the store reading %send. Fuse the acquire
  // into the first mbarrier wait until a draining read wait covers %send.
  // ORDER-LABEL: @shared_acquire_with_pending_store
  // ORDER: ttng.async_tma_store_wait {pendings = 1 : i32, read_only}
  // ORDER: ttng.wait_barrier {{.*}} cluster full :
  // ORDER: ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
  // ORDER: ttng.wait_barrier {{.*}} cluster shared :
  tt.func @shared_acquire_with_pending_store(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %data: tensor<256xi32, #blockedStore>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %send = ttg.local_alloc %data : (tensor<256xi32, #blockedStore>) -> !bulkTile
    %tile = ttg.local_alloc : () -> !bulkTile
    %ready = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %ready, 1 : !bulkBar
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    ttng.async_bulk_copy_local_to_global %dst, %send, 1024, %true : !tt.ptr<i32>, !bulkTile
    ttng.barrier_expect %ready, 1024 {fromCTA = 0 : i32}, %true : !bulkBar
    ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %ready, %true : !tt.ptr<i32>, !bulkTile, !bulkBar
    ttng.async_tma_store_wait {pendings = 1 : i32, read_only}
    ttng.wait_barrier %ready, %zero deps %tile : !bulkBar, !bulkTile
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only} deps %send : !bulkTile
    ttng.wait_barrier %ready, %zero deps %tile : !bulkBar, !bulkTile
    tt.return
  }

  // The first store wait completes the shared reads. Completing the global
  // write as well does not strengthen the second expectation or wait.
  // ORDER-LABEL: @bulk_store_before_global_load
  // ORDER: ttng.barrier_expect {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttng.barrier_expect {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: tt.load
  tt.func @bulk_store_before_global_load(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %data: tensor<256xi32, #blockedStore>) -> !offsets {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %send = ttg.local_alloc %data : (tensor<256xi32, #blockedStore>) -> !bulkTile
    %tile = ttg.local_alloc : () -> !bulkTile
    %first = ttg.local_alloc : () -> !bulkBar
    %second = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %first, 1 : !bulkBar
    ttng.init_barrier %second, 1 : !bulkBar
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    ttng.async_bulk_copy_local_to_global %dst, %send, 1024, %true : !tt.ptr<i32>, !bulkTile
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    ttng.barrier_expect %first, 1024 {fromCTA = 0 : i32}, %true : !bulkBar
    ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %first, %true : !tt.ptr<i32>, !bulkTile, !bulkBar
    ttng.wait_barrier %first, %zero deps %tile : !bulkBar, !bulkTile
    ttng.async_tma_store_wait {pendings = 0 : i32}
    ttng.barrier_expect %second, 1024 {fromCTA = 0 : i32}, %true : !bulkBar
    ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %second, %true : !tt.ptr<i32>, !bulkTile, !bulkBar
    ttng.wait_barrier %second, %zero deps %tile : !bulkBar, !bulkTile
    %i = tt.make_range {start = 0 : i32, end = 256 : i32} : !offsets
    %base = tt.splat %src : !tt.ptr<i32> -> !pointers
    %ptrs = tt.addptr %base, %i : !pointers, !offsets
    %value = tt.load %ptrs : !pointers
    tt.return %value : !offsets
  }

  // Only a rendezvous after the store wait orders the shared source read.
  // In the other branch the mbarrier orders it before %send is reused.
  // ORDER-LABEL: @cluster_barrier_around_store_wait
  // ORDER: ttng.async_bulk_copy_local_to_global
  // ORDER: ttng.cluster_barrier{{$}}
  // ORDER: ttng.async_tma_store_wait
  // ORDER: ttng.barrier_expect {{.*}} cluster full
  // ORDER: ttng.wait_barrier {{.*}} cluster full
  // ORDER: ttng.async_tma_store_wait
  // ORDER: ttng.cluster_barrier{{$}}
  // ORDER: ttng.barrier_expect {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttg.local_store
  tt.func @cluster_barrier_around_store_wait(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %data: tensor<256xi32, #blockedStore>, %pending: i1) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %send = ttg.local_alloc %data : (tensor<256xi32, #blockedStore>) -> !bulkTile
    %tile = ttg.local_alloc : () -> !bulkTile
    %first = ttg.local_alloc : () -> !bulkBar
    %second = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %first, 1 : !bulkBar
    ttng.init_barrier %second, 1 : !bulkBar
    ttng.fence_async_shared {bCluster = true}
    ttng.cluster_barrier
    ttng.async_bulk_copy_local_to_global %dst, %send, 1024, %true : !tt.ptr<i32>, !bulkTile
    scf.if %pending {
      ttng.cluster_barrier
      ttng.async_tma_store_wait {pendings = 0 : i32, read_only} deps %send : !bulkTile
      ttng.barrier_expect %first, 1024 {fromCTA = 0 : i32}, %true : !bulkBar
      ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %first, %true : !tt.ptr<i32>, !bulkTile, !bulkBar
      ttng.wait_barrier %first, %zero deps %tile : !bulkBar, !bulkTile
    } else {
      ttng.async_tma_store_wait {pendings = 0 : i32} deps %send : !bulkTile
      ttng.cluster_barrier
      ttng.barrier_expect %second, 1024 {fromCTA = 0 : i32}, %true : !bulkBar
      ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %second, %true : !tt.ptr<i32>, !bulkTile, !bulkBar
      ttng.wait_barrier %second, %zero deps %tile : !bulkBar, !bulkTile
    }
    ttg.local_store %data, %send : tensor<256xi32, #blockedStore> -> !bulkTile
    tt.return
  }

  // The leader's expectation also orders its earlier peer arrival before
  // the peer invalidates that counter.
  // ORDER-LABEL: @expect_before_invalidation
  // ORDER: ttng.arrive_barrier
  // ORDER: ttng.barrier_expect {{.*}} cluster full
  // ORDER: ttng.wait_barrier {{.*}} cluster full
  // ORDER: ttng.inval_barrier
  tt.func @expect_before_invalidation(%src: !tt.ptr<i32>) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %tile = ttg.local_alloc : () -> !bulkTile
    %previous = ttg.local_alloc : () -> !bulkBar
    %ready = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %previous, 1 : !bulkBar
    ttng.init_barrier %ready, 1 : !bulkBar
    ttng.arrive_barrier %previous, 1 {fromCTA = 0 : i32} : !bulkBar
    ttng.barrier_expect %ready, 1024 {fromCTA = 0 : i32}, %true : !bulkBar
    ttng.async_bulk_copy_global_to_local %src, %tile, 1024, %ready, %true {multicast} : !tt.ptr<i32>, !bulkTile, !bulkBar
    ttng.wait_barrier %ready, %zero : !bulkBar
    ttng.inval_barrier %previous : !bulkBar
    tt.return
  }

  // A block-local async shared store completes only the issuing CTA's barrier,
  // so its initialization does not need cluster-wide visibility.
  // CHECK-LABEL: @local_async_shared_store_with_per_cta_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NOT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.async_shared_store
  // CHECK: tt.return
  tt.func @local_async_shared_store_with_per_cta_barrier(%src: tensor<128xi32, #blockedStore>) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #sharedStoreLocal, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.async_shared_store %src, %dst, %barrier : tensor<128xi32, #blockedStore> -> !ttg.memdesc<128xi32, #sharedStoreLocal, #smem, mutable>, !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    tt.return
  }

  // The cluster barrier orders both the peer reads and the direct arrivals.
  // Neither can complete asynchronously at the subsequent wait.
  // CHECK-LABEL: @ordered_peer_load_before_wait
  // CHECK: ttg.local_load
  // CHECK: ttng.arrive_barrier
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: ttng.wait_barrier
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.return
  tt.func @ordered_peer_load_before_wait(%src: tensor<128xi32, #blockedStoreOwner>) -> tensor<128xi32, #blockedStore> {
    %zero = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    %tile = ttg.local_alloc %src : (tensor<128xi32, #blockedStoreOwner>) -> !ttg.memdesc<128xi32, #sharedStoreRemote, #smem, mutable>
    ttng.cluster_barrier
    %result = ttg.local_load %tile : !ttg.memdesc<128xi32, #sharedStoreRemote, #smem, mutable> -> tensor<128xi32, #blockedStore>
    ttng.arrive_barrier %bar, 1 {fromCTA = 0 : i32} : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.cluster_barrier
    ttng.wait_barrier %bar, %zero : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    tt.return %result : tensor<128xi32, #blockedStore>
  }

  // Each CTA sends half its rows to the peer. The local expectation
  // registers 512 bytes, and the wait acquires the completed columns.
  // ORDER-LABEL: @cluster_async_shared_store_with_per_cta_barrier
  // ORDER: ttng.barrier_expect {{.*}}, 512,
  // ORDER: ttng.async_shared_store
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER: ttg.local_load
  // CHECK-LABEL: @cluster_async_shared_store_with_per_cta_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_shared_store
  // CHECK: tt.return
  tt.func @cluster_async_shared_store_with_per_cta_barrier(%src: tensor<16x16xi32, #regsByRow>) -> tensor<16x16xi32, #regsByCol> {
    %true = arith.constant true
    %zero = arith.constant 0 : i32
    %dst = ttg.local_alloc : () -> !columns
    %barrier = ttg.local_alloc : () -> !bulkBar
    ttng.init_barrier %barrier, 1 : !bulkBar
    ttng.barrier_expect %barrier, 512, %true : !bulkBar
    ttng.async_shared_store %src, %dst, %barrier : tensor<16x16xi32, #regsByRow> -> !columns, !bulkBar
    ttng.wait_barrier %barrier, %zero deps %dst : !bulkBar, !columns
    %value = ttg.local_load %dst : !columns -> tensor<16x16xi32, #regsByCol>
    tt.return %value : tensor<16x16xi32, #regsByCol>
  }

  // A local write to a previous allocation lifetime conflicts with the remote
  // async store after that physical interval is reused. This exercises the
  // generic distributed-access classifier independently of init visibility.
  // CHECK-LABEL: @cluster_hazard_before_remote_async_shared_store
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.cluster_barrier{{$}}
  // CHECK-NEXT: ttng.async_shared_store
  // CHECK: tt.return
  tt.func @cluster_hazard_before_remote_async_shared_store(
      %initial: tensor<128xi32, #blockedStoreOwner>,
      %src: tensor<128xi32, #blockedStore>) {
    %first = ttg.local_alloc %initial : (tensor<128xi32, #blockedStoreOwner>) -> !ttg.memdesc<128xi32, #sharedStoreRemote, #smem, mutable>
    ttg.local_dealloc %first : !ttg.memdesc<128xi32, #sharedStoreRemote, #smem, mutable>
    %dst = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #sharedStoreRemote, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.async_shared_store %src, %dst, %barrier : tensor<128xi32, #blockedStore> -> !ttg.memdesc<128xi32, #sharedStoreRemote, #smem, mutable>, !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    tt.return
  }

  tt.func private @async_store_arguments(%src: tensor<128xi32, #blockedStore>, %dst: !ttg.memdesc<128xi32, #sharedStoreLocal, #smem, mutable>, %barrier: !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>) attributes {noinline = true} {
    ttng.async_shared_store %src, %dst, %barrier : tensor<128xi32, #blockedStore> -> !ttg.memdesc<128xi32, #sharedStoreLocal, #smem, mutable>, !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    tt.return
  }

  // The helper only accesses caller-owned buffers. Their dependencies do not
  // involve allocator reuse and need no additional cluster barriers.
  // CHECK-LABEL: @cluster_call_without_allocator_reuse
  // CHECK: ttng.barrier_expect
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.call @async_store_arguments
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.wait_barrier
  // CHECK: tt.return
  tt.func @cluster_call_without_allocator_reuse(%src: tensor<128xi32, #blockedStore>) -> tensor<128xi32, #blockedStore> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %dst = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #sharedStoreLocal, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    ttng.barrier_expect %barrier, 512 {fromCTA = 0 : i32}, %true : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    tt.call @async_store_arguments(%src, %dst, %barrier) : (tensor<128xi32, #blockedStore>, !ttg.memdesc<128xi32, #sharedStoreLocal, #smem, mutable>, !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>) -> ()
    ttng.wait_barrier %barrier, %c0, %true deps %dst : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>, !ttg.memdesc<128xi32, #sharedStoreLocal, #smem, mutable>
    %result = ttg.local_load %dst : !ttg.memdesc<128xi32, #sharedStoreLocal, #smem, mutable> -> tensor<128xi32, #blockedStore>
    ttng.inval_barrier %barrier : !ttg.memdesc<2xi64, #barrierStore, #smem, mutable>
    tt.return %result : tensor<128xi32, #blockedStore>
  }
}

// -----

#sharedCommit = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierCommit = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
#regs = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 0]]}>
!lhs = !ttg.memdesc<128x128xf16, #tmem, #ttng.tensor_memory, mutable>
!rhs = !ttg.memdesc<128x128xf16, #sharedCommit, #smem, mutable>
!acc = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
!counter = !ttg.memdesc<2xi64, #barrierCommit, #smem, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // The commit uses A's layout to multicast completion. Each MMA reads
  // its own A, so the store can wait until after the local arrival.
  // CHECK-LABEL: @multicast_commit_keeps_lhs_local
  // ORDER-LABEL: @multicast_commit_keeps_lhs_local
  // ORDER: ttng.arrive_barrier {{.*}}, 1 :
  // ORDER: ttng.tc_gen5_commit
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  // CHECK: ttng.tmem_alloc
  // CHECK-NOT: ttng.tmem_wait store
  // CHECK: ttng.arrive_barrier
  // CHECK: ttng.tmem_wait store
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_mma
  // CHECK: ttng.tc_gen5_commit
  tt.func @multicast_commit_keeps_lhs_local() {
    %true = arith.constant true
    %false = arith.constant false
    %c0 = arith.constant 0 : i32
    %input = arith.constant dense<1.0> : tensor<128x128xf16, #regs>
    %b = ttg.local_alloc %input : (tensor<128x128xf16, #regs>) -> !rhs
    ttng.fence_async_shared {bCluster = false}
    %done = ttg.local_alloc : () -> !counter
    // One local arrival and a commit from each CTA.
    ttng.init_barrier %done, 3 : !counter
    ttng.cluster_barrier
    %acc = ttng.tmem_alloc : () -> !acc
    %a = ttng.tmem_alloc %input : (tensor<128x128xf16, #regs>) -> !lhs
    ttng.arrive_barrier %done, 1 : !counter
    ttng.tc_gen5_mma %a, %b, %acc, %false, %true {is_async} : !lhs, !rhs, !acc
    ttng.tc_gen5_commit %done descs %a : !counter, !lhs
    ttng.wait_barrier %done, %c0 deps %a, %b, %acc : !counter, !lhs, !rhs, !acc
    tt.return
  }

  // A commit with multicast descriptors can complete per-CTA barriers on
  // other CTAs even when this is not a two-CTA MMA kernel.
  // CHECK-LABEL: @cluster_tc_gen5_commit_multicast_with_per_cta_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_commit
  // CHECK: tt.return
  tt.func @cluster_tc_gen5_commit_multicast_with_per_cta_barrier(%desc: !ttg.memdesc<128x128xf16, #sharedCommit, #smem>) {
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierCommit, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierCommit, #smem, mutable>
    ttng.tc_gen5_commit %barrier descs %desc : !ttg.memdesc<2xi64, #barrierCommit, #smem, mutable>, !ttg.memdesc<128x128xf16, #sharedCommit, #smem>
    tt.return
  }
}

// -----

#sharedMMA = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierMMA = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#tmemMMA = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
#smem = #ttg.shared_memory
#accRegs = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 0]]}>
!operand = !ttg.memdesc<128x128xf16, #sharedMMA, #smem, mutable>
!accTile = !ttg.memdesc<128x128xf32, #tmemMMA, #ttng.tensor_memory, mutable>
!ready = !ttg.memdesc<1xi64, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>, #smem, mutable>
!counter = !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // Both CTAs signal the lead CTA and multicast completion. Each MMA
  // reads only its own accumulator, so the store can wait until the MMA.
  // CHECK-LABEL: @independent_mmas_keep_accumulator_local
  // CHECK: ttng.tmem_alloc
  // CHECK-NOT: ttng.tmem_wait store
  // CHECK: ttng.arrive_barrier
  // CHECK: ttng.tmem_wait store
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_mma
  tt.func @independent_mmas_keep_accumulator_local() {
    %true = arith.constant true
    %c0 = arith.constant 0 : i32
    %input = arith.constant dense<1.0> : tensor<128x128xf16, #accRegs>
    %data = arith.constant dense<0.0> : tensor<128x128xf32, #accRegs>
    %tile = ttg.local_alloc %input : (tensor<128x128xf16, #accRegs>) -> !operand
    ttng.fence_async_shared {bCluster = false}
    %ready = ttg.local_alloc : () -> !ready
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %ready, 1 : !ready
    ttng.init_barrier %done, 2 : !counter
    ttng.cluster_barrier
    %acc = ttng.tmem_alloc %data : (tensor<128x128xf32, #accRegs>) -> !accTile
    ttng.arrive_barrier %ready, 1 : !ready
    ttng.wait_barrier %ready, %c0 : !ready
    %tok = ttng.tc_gen5_mma %tile, %tile, %acc[], %true, %true, %done[%true] {is_async, multicast} : !operand, !operand, !accTile, !counter
    ttng.wait_barrier %done, %c0 deps %tile : !counter, !operand
    tt.return
  }

  // Multicast MMA completion also fans out to per-CTA barriers without
  // requiring a two-CTA MMA.
  // CHECK-LABEL: @cluster_tc_gen5_mma_multicast_with_per_cta_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_mma
  // CHECK: tt.return
  tt.func @cluster_tc_gen5_mma_multicast_with_per_cta_barrier(%a: !ttg.memdesc<128x128xf16, #sharedMMA, #smem>, %b: !ttg.memdesc<128x128xf16, #sharedMMA, #smem>, %acc: !ttg.memdesc<128x128xf32, #tmemMMA, #ttng.tensor_memory, mutable>) {
    %false = arith.constant false
    %true = arith.constant true
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>
    ttng.tc_gen5_mma %a, %b, %acc, %false, %true, %barrier[%true] {is_async, multicast} : !ttg.memdesc<128x128xf16, #sharedMMA, #smem>, !ttg.memdesc<128x128xf16, #sharedMMA, #smem>, !ttg.memdesc<128x128xf32, #tmemMMA, #ttng.tensor_memory, mutable>, !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>
    tt.return
  }
}

// -----

#barrierFromCTA = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
!acc = tensor<128xf32, #blocked>
#smem = #ttg.shared_memory
!counter = !ttg.memdesc<2xi64, #barrierFromCTA, #smem, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Both peer initializations share a release. The routed arrivals carry
  // no further memory effects.
  // ORDER-LABEL: @publish_inits_across_local_counter
  // ORDER: ttng.init_barrier %[[LOCAL:[^,]+]],
  // ORDER: ttng.init_barrier %[[FIRST:[^,]+]],
  // ORDER: ttng.init_barrier %[[SECOND:[^,]+]],
  // ORDER: ttng.wait_barrier %[[LOCAL]], %{{[^ ]+}} :
  // ORDER: ttng.arrive_barrier %[[FIRST]], {{.*}} cluster relaxed {{.*}}fromCTA
  // ORDER: ttng.arrive_barrier %[[SECOND]], {{.*}} cluster relaxed {{.*}}fromCTA
  // ORDER: ttng.wait_barrier %[[FIRST]], {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier %[[SECOND]], {{.*}} cluster relaxed
  // ORDER-NEXT: ttng.cluster_barrier{{$}}
  // CHECK-LABEL: @publish_inits_across_local_counter
  // CHECK: ttng.init_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.init_barrier
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK: ttng.arrive_barrier {{.*}}fromCTA
  // CHECK-NOT: ttng.fence_mbarrier_init_release_cluster
  // CHECK: tt.return
  tt.func @publish_inits_across_local_counter() {
    %c0 = arith.constant 0 : i32
    %local = ttg.local_alloc : () -> !counter
    %first = ttg.local_alloc : () -> !counter
    %second = ttg.local_alloc : () -> !counter
    ttng.init_barrier %local, 1 : !counter
    ttng.init_barrier %first, 1 : !counter
    ttng.arrive_barrier %local, 1 : !counter
    ttng.init_barrier %second, 1 : !counter
    ttng.wait_barrier %local, %c0 : !counter
    ttng.arrive_barrier %first, 1 {fromCTA = 0 : i32} : !counter
    ttng.arrive_barrier %second, 1 {fromCTA = 0 : i32} : !counter
    ttng.wait_barrier %first, %c0 : !counter
    ttng.wait_barrier %second, %c0 : !counter
    tt.return
  }

  // Result #1 is used only within its CTA. Both remote counter inits can
  // share one cluster barrier before the routed arrival through result #2.
  // Forwarding descriptors through a dot wait does not access their storage.
  // ORDER-LABEL: @dot_wait_forwards_descriptors
  // ORDER: ttng.warp_group_dot_wait
  // ORDER: ttng.arrive_barrier {{.*}}#2, {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster relaxed
  // CHECK-LABEL: @dot_wait_forwards_descriptors
  // CHECK: %[[WAIT:[0-9]+]]:3 = ttng.warp_group_dot_wait
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.arrive_barrier %[[WAIT]]#1,
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.init_barrier
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK: ttng.arrive_barrier %[[WAIT]]#2, {{.*}}fromCTA
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.arrive_barrier {{.*}}fromCTA
  tt.func @dot_wait_forwards_descriptors(%acc: !acc) {
    %zero = arith.constant 0 : i32
    %local = ttg.local_alloc : () -> !counter
    %first = ttg.local_alloc : () -> !counter
    %second = ttg.local_alloc : () -> !counter
    %waited:3 = ttng.warp_group_dot_wait %acc, %local, %first {pendings = 0 : i32} : !acc, !counter, !counter
    ttng.init_barrier %local, 1 : !counter
    ttng.init_barrier %first, 1 : !counter
    ttng.arrive_barrier %waited#1, 1 : !counter
    ttng.init_barrier %second, 1 : !counter
    ttng.arrive_barrier %waited#2, 1 {fromCTA = 0 : i32} : !counter
    ttng.arrive_barrier %second, 1 {fromCTA = 0 : i32} : !counter
    ttng.wait_barrier %first, %zero : !counter
    ttng.wait_barrier %second, %zero : !counter
    tt.return
  }

  // A remote arrival can signal a per-CTA barrier before its peer has
  // completed initialization, so initialization requires cluster sync.
  // CHECK-LABEL: @cluster_fromCTA_with_per_cta_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  tt.func @cluster_fromCTA_with_per_cta_barrier() {
    %true = arith.constant true
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierFromCTA, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierFromCTA, #smem, mutable>
    ttng.barrier_expect %barrier, 16 {fromCTA = 0 : i32}, %true : !ttg.memdesc<2xi64, #barrierFromCTA, #smem, mutable>
    tt.return
  }
}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Multicast TMA still needs init sync even if the barrier allocation shape
  // looks per-CTA.
  // CHECK-LABEL: @cluster_tma_multicast_with_per_cta_barrier
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK: tt.return
  tt.func @cluster_tma_multicast_with_per_cta_barrier(%desc: !tt.tensordesc<64x128xf16, #nvmma>) -> tensor<64x128xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf16, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %barrier, %true {multicast} :
      !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 deps %buf :
      !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>,
      !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttg.local_dealloc %buf : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttg.local_dealloc %barrier : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    %buf2 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttg.local_store %cst, %buf2 : tensor<64x128xf16, #blocked> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %ld = ttg.local_load %buf2 : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable> -> tensor<64x128xf16, #blocked>
    tt.return %ld : tensor<64x128xf16, #blocked>
  }

  // Only the leader waits on the paired counter. Its peer must observe
  // completion before it overwrites its local replica.
  // ORDER-LABEL: @paired_tma_before_local_reuse
  // ORDER: ttng.barrier_expect {{.*}} cluster relaxed
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // CHECK-LABEL: @paired_tma_before_local_reuse
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK: ttng.wait_barrier
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK: ttg.local_store
  tt.func @paired_tma_before_local_reuse(%desc: !tt.tensordesc<64x128xf16, #nvmma>) -> tensor<64x128xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf16, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttng.barrier_expect %barrier, 16384, %true : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %barrier, %true :
      !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 deps %buf :
      !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>,
      !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttg.local_dealloc %buf : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttg.local_dealloc %barrier : !ttg.memdesc<1xi64, #barrierEnc, #smem, mutable>
    %buf2 = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttg.local_store %cst, %buf2 : tensor<64x128xf16, #blocked> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %ld = ttg.local_load %buf2 : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable> -> tensor<64x128xf16, #blocked>
    tt.return %ld : tensor<64x128xf16, #blocked>
  }
}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Each CTA waits for its multicast replica before reading a view of it.
  // CHECK-LABEL: @no_cluster_when_same_allocation
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK: ttng.async_tma_copy_global_to_local
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.wait_barrier
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.local_load
  // CHECK: ttng.cluster_barrier{{$}}
  // CHECK-NEXT: tt.return
  tt.func @no_cluster_when_same_allocation(%desc: !tt.tensordesc<64x128xf16, #nvmma>) -> tensor<32x128xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.barrier_expect %barrier, 16384, %true : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %barrier, %true {multicast} :
      !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 deps %buf :
      !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>,
      !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %view = ttg.memdesc_subslice %buf [32, 0] : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable> -> !ttg.memdesc<32x128xf16, #nvmma, #smem, mutable, 64x128>
    %ld = ttg.local_load %view : !ttg.memdesc<32x128xf16, #nvmma, #smem, mutable, 64x128> -> tensor<32x128xf16, #blocked>
    tt.return %ld : tensor<32x128xf16, #blocked>
  }
}

// -----

#sharedA = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#sharedB = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16, CGALayout = [[0, 1]]}>
#barrierTMA = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#barrierMMA = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1, CGALayout = [[1, 0]], twoCTAs = true>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // Exact TTGIR shape for:
  // test_tma_mma_shared_inputs[True-True-ctas_per_cga1-reps0-warps2]
  // with smem allocations outside the loop.
  // If we fully manage the shared memory and the allocator does not create any new aliases,
  // then we shouldn't emit any cluster barriers
  // CHECK-LABEL: @example_matmul
  // ORDER-LABEL: @example_matmul
  // Only the leader needs to publish the previous paired TMA completion.
  // Successive MMAs in the same warp pipeline the same accumulator. The
  // loop backedge carries shared buffer reuse, with no TMEM handoff.
  // ORDER-NOT: ttng.tc_gen5_fence
  // ORDER: ttng.barrier_expect {{.*}} cluster leader
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER-NOT: ttng.tc_gen5_fence
  // ORDER: ttng.tc_gen5_mma
  // ORDER: ttng.wait_barrier {{.*}} cluster shared
  // ORDER-NOT: ttng.tc_gen5_fence
  // ORDER: tt.return
  // CHECK: ttg.local_alloc
  // CHECK: ttg.local_alloc
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.init_barrier
  // CHECK: ttng.tmem_alloc
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK: cf.cond_br
  // CHECK: ttng.barrier_expect
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK-NOT: ttg.barrier local
  // CHECK: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.wait_barrier
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_mma
  // CHECK: ttng.wait_barrier
  tt.func @example_matmul(%a_desc: !tt.tensordesc<256x16xf16, #sharedA>, %b_desc: !tt.tensordesc<16x64xf16, #sharedB>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %c16 = arith.constant 16 : i32
    %c0_idx = arith.constant 0 : index
    %c4_idx = arith.constant 4 : index
    %c1_idx = arith.constant 1 : index
    %smem_a = ttg.local_alloc : () -> !ttg.memdesc<256x16xf16, #sharedA, #smem, mutable>
    %smem_b = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #sharedB, #smem, mutable>
    %bTMA = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrierTMA, #smem, mutable>
    %bMMA = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>
    ttng.init_barrier %bTMA, 1 : !ttg.memdesc<1xi64, #barrierTMA, #smem, mutable>
    ttng.init_barrier %bMMA, 1 : !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>
    %acc_tmem = ttng.tmem_alloc : () -> !ttg.memdesc<256x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %phase_init = arith.constant 0 : i32
    %phase_tma = scf.for %k = %c0_idx to %c4_idx step %c1_idx iter_args(%phase = %phase_init) -> (i32) {
      %k_i32 = arith.index_cast %k : index to i32
      ttng.barrier_expect %bTMA, 5120, %true : !ttg.memdesc<1xi64, #barrierTMA, #smem, mutable>
      %offs = arith.muli %k_i32, %c16 : i32
      ttng.async_tma_copy_global_to_local %a_desc[%c0, %offs] %smem_a, %bTMA, %true :
        !tt.tensordesc<256x16xf16, #sharedA>, !ttg.memdesc<1xi64, #barrierTMA, #smem, mutable> -> !ttg.memdesc<256x16xf16, #sharedA, #smem, mutable>
      ttng.async_tma_copy_global_to_local %b_desc[%offs, %c0] %smem_b, %bTMA, %true :
        !tt.tensordesc<16x64xf16, #sharedB>, !ttg.memdesc<1xi64, #barrierTMA, #smem, mutable> -> !ttg.memdesc<16x64xf16, #sharedB, #smem, mutable>
      ttng.wait_barrier %bTMA, %phase, %true deps %smem_a, %smem_b :
        !ttg.memdesc<1xi64, #barrierTMA, #smem, mutable>,
        !ttg.memdesc<256x16xf16, #sharedA, #smem, mutable>,
        !ttg.memdesc<16x64xf16, #sharedB, #smem, mutable>
      %next_phase = arith.xori %phase, %c1 : i32
      %use_acc = arith.cmpi ne, %k_i32, %c0 : i32
      %mma_tok = ttng.tc_gen5_mma %smem_a, %smem_b, %acc_tmem[], %use_acc, %true, %bMMA[%true] {is_async, two_ctas, multicast} :
         !ttg.memdesc<256x16xf16, #sharedA, #smem, mutable>,
         !ttg.memdesc<16x64xf16, #sharedB, #smem, mutable>,
         !ttg.memdesc<256x64xf32, #tmem, #ttng.tensor_memory, mutable>,
         !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>
      ttng.wait_barrier %bMMA, %phase, %true deps %smem_a, %smem_b :
        !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>,
        !ttg.memdesc<256x16xf16, #sharedA, #smem, mutable>,
        !ttg.memdesc<16x64xf16, #sharedB, #smem, mutable>
      scf.yield %next_phase : i32
    }
    ttg.local_dealloc %bTMA : !ttg.memdesc<1xi64, #barrierTMA, #smem, mutable>
    ttg.local_dealloc %bMMA : !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>
    ttg.local_dealloc %smem_a : !ttg.memdesc<256x16xf16, #sharedA, #smem, mutable>
    ttg.local_dealloc %smem_b : !ttg.memdesc<16x64xf16, #sharedB, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @insert_fence_and_relaxed_cluster_barrier_before_commit_after_tmem_copy
  // CHECK: ttng.init_barrier
  // CHECK: ttng.tmem_copy
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_commit
  // CHECK-NEXT: ttng.wait_barrier
  tt.func @insert_fence_and_relaxed_cluster_barrier_before_commit_after_tmem_copy() {
    %c0 = arith.constant 0 : i32
    %src = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %dst = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.tmem_copy %src, %dst : !ttg.memdesc<128x128xf32, #shared, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_commit %barrier : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    tt.return
  }
}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Each CTA waits for its own replica. The next multicast must wait for
  // every peer's read of the old tile before overwriting the same storage.
  // CHECK-LABEL: @cluster_barrier_between_lifetimes_same_offset
  // CHECK: ttng.init_barrier
  // CHECK: ttg.local_alloc
  // CHECK: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK: ttng.wait_barrier
  // CHECK: ttg.local_dealloc
  // CHECK: ttg.local_alloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK: ttng.wait_barrier
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttg.local_load
  tt.func @cluster_barrier_between_lifetimes_same_offset(%desc: !tt.tensordesc<64x128xf16, #nvmma>) -> tensor<64x128xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true

    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>
    // a lifetime start
    %a = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %a, %barrier, %true {multicast} :
      !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 deps %a :
      !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>,
      !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %t = ttg.local_load %a : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable> -> tensor<64x128xf16, #blocked>
    ttg.local_dealloc %a : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    // a lifetime end

    // b lifetime start
    %b = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %b, %barrier, %true {multicast} :
      !tt.tensordesc<64x128xf16, #nvmma>, !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 deps %b :
      !ttg.memdesc<2xi64, #barrierEnc, #smem, mutable>,
      !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    %t2 = ttg.local_load %b : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable> -> tensor<64x128xf16, #blocked>
    ttg.local_dealloc %b : !ttg.memdesc<64x128xf16, #nvmma, #smem, mutable>
    // b lifetime end

    tt.return %t2 : tensor<64x128xf16, #blocked>
  }
}

// -----

#tmaShared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0], [0, 0]]}>
#barrierEnc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1], [2]]}>
#reuseShared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0], [2, 0]]}>
#remoteBlocked = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 1], [0, 2]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Track multicast TMA writes through memdesc views when the underlying
  // shared-memory allocation is reused. The TMA layout forms two independent
  // multicast groups, while the replacement store targets all four CTAs.
  // CHECK-LABEL: @cluster_barrier_for_multicast_tma_memdesc_view
  // CHECK: ttng.async_tma_copy_global_to_local
  // CHECK: ttng.wait_barrier
  // CHECK: ttg.local_dealloc
  // CHECK: ttg.local_alloc
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: ttg.local_store
  tt.func @cluster_barrier_for_multicast_tma_memdesc_view(%desc: !tt.tensordesc<128x64xf16, #tmaShared>, %v: tensor<64x256xf16, #remoteBlocked>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<4xi64, #barrierEnc, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<4xi64, #barrierEnc, #smem, mutable>
    ttng.barrier_expect %barrier, 8192, %true : !ttg.memdesc<4xi64, #barrierEnc, #smem, mutable>
    %buffers = ttg.local_alloc : () -> !ttg.memdesc<1x128x64xf16, #tmaShared, #smem, mutable>
    %dst = ttg.memdesc_index %buffers[%c0] : !ttg.memdesc<1x128x64xf16, #tmaShared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #tmaShared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %dst, %barrier, %true {multicast} :
      !tt.tensordesc<128x64xf16, #tmaShared>, !ttg.memdesc<4xi64, #barrierEnc, #smem, mutable> -> !ttg.memdesc<128x64xf16, #tmaShared, #smem, mutable>
    ttng.wait_barrier %barrier, %c0, %true deps %dst :
      !ttg.memdesc<4xi64, #barrierEnc, #smem, mutable>,
      !ttg.memdesc<128x64xf16, #tmaShared, #smem, mutable>
    ttg.local_dealloc %buffers : !ttg.memdesc<1x128x64xf16, #tmaShared, #smem, mutable>
    %reuse = ttg.local_alloc : () -> !ttg.memdesc<64x256xf16, #reuseShared, #smem, mutable>
    ttg.local_store %v, %reuse : tensor<64x256xf16, #remoteBlocked> -> !ttg.memdesc<64x256xf16, #reuseShared, #smem, mutable>
    tt.return
  }
}

// -----

#barrierEncMC = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // multicastCTA absent is not a cross-CTA op; no fence or cluster barrier should be inserted.
  // CHECK-LABEL: @cluster_arrive_barrier_no_multicastCTA_no_sync
  // CHECK: ttng.init_barrier
  // CHECK-NOT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: ttng.arrive_barrier
  tt.func @cluster_arrive_barrier_no_multicastCTA_no_sync() {
    %c0 = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEncMC, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEncMC, #smem, mutable>
    ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEncMC, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<2xi64, #barrierEncMC, #smem, mutable>
    tt.return
  }
}

// -----

#barrierEncMC = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Multicast arrive is a cross-CTA op; the pass should auto-insert
  // fence + relaxed cluster barrier between init and arrive_barrier multicast.
  // CHECK-LABEL: @cluster_arrive_barrier_multicast_init_sync
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.fence_mbarrier_init_release_cluster
  // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  tt.func @cluster_arrive_barrier_multicast_init_sync() {
    %c0 = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrierEncMC, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #barrierEncMC, #smem, mutable>
    ttng.arrive_barrier %barrier, 1 {multicastCTA = 1 : i32} : !ttg.memdesc<2xi64, #barrierEncMC, #smem, mutable>
    ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<2xi64, #barrierEncMC, #smem, mutable>
    tt.return
  }
}

// -----

#local_subslice_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0]]}>
#local_subslice_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // local_atomic_scatter_rmw has both scratch buffer and share mem
  // dependencies

  // CHECK-LABEL: @local_atomic_scratch_with_sharemem_dependency
  tt.func @local_atomic_scratch_with_sharemem_dependency(%out: !tt.ptr<i32>, %vals: tensor<2x32xi32, #local_subslice_blocked>) {
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable>
    %idx = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    %old = ttg.local_atomic_scatter_rmw add, %src[%idx], %vals {axis = 1 : i32} : (!ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable>, tensor<2x32xi32, #local_subslice_blocked>, tensor<2x32xi32, #local_subslice_blocked>) -> tensor<2x32xi32, #local_subslice_blocked>
    %ptrs = tt.splat %out : !tt.ptr<i32> -> tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>
    %offs = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    %out_ptrs = tt.addptr %ptrs, %offs : tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>, tensor<2x32xi32, #local_subslice_blocked>
    tt.store %out_ptrs, %old : tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>
    tt.return
  }
}

// -----

#src = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[1, 0]]}>
#dst = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 1]]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32, rank = 1, CGALayout = [[0]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
!counter = !ttg.memdesc<2xi64, #barrier, #smem, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Worker remote reads must finish before the parent reuses their scratch.
  // CHECK-LABEL: @worker_scratch_reuse_requires_cluster_barrier
  tt.func @worker_scratch_reuse_requires_cluster_barrier(%input: !tt.ptr<i32>, %desc: !tt.tensordesc<64xi32, #shared>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !counter
    %flag = ttg.local_alloc : () -> !counter
    ttng.init_barrier %flag, 1 : !counter
    ttg.warp_specialize(%input, %bar, %flag) attributes {warpGroupStartIds = array<i32: 4>}
    default {
      ttng.wait_barrier %flag, %c0 : !counter
      ttng.arrive_barrier %bar, 1 {fromCTA = 0 : i32} : !counter
      ttng.wait_barrier %bar, %c0 : !counter
      ttg.warp_yield
    }
    partition0(%in: !tt.ptr<i32>, %counter: !counter, %ready: !counter) num_warps(4) {
      // Publish the worker's init before the flag lets its sibling send
      // a cross-CTA notification to the counter.
      // CHECK: partition0
      // CHECK: ttng.init_barrier
      // CHECK: ttng.cluster_barrier{{$}}
      // CHECK: ttng.arrive_barrier
      ttng.init_barrier %counter, 1 : !counter
      ttng.arrive_barrier %ready, 1 : !counter
      %ptrs = tt.splat %in : !tt.ptr<i32> -> tensor<16x16x!tt.ptr<i32>, #src>
      %value = tt.load %ptrs : tensor<16x16x!tt.ptr<i32>, #src>
      %converted = ttg.convert_layout %value : tensor<16x16xi32, #src> -> tensor<16x16xi32, #dst>
      tt.print "converted" {hex = false, isSigned = array<i32: 1>} : %converted : tensor<16x16xi32, #dst>
      // CHECK: ttg.warp_return
      ttg.warp_return
    } : (!tt.ptr<i32>, !counter, !counter) -> ()
    %buffer = ttg.local_alloc : () -> !ttg.memdesc<2x64xi32, #shared, #smem, mutable>
    %page = ttg.memdesc_index %buffer[%c1] : !ttg.memdesc<2x64xi32, #shared, #smem, mutable> -> !ttg.memdesc<64xi32, #shared, #smem, mutable>
    ttng.barrier_expect %bar, 256, %true : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    ttng.fence_async_shared {bCluster = true}
    // CHECK: ttng.fence_async_shared
    // CHECK-NEXT: ttng.cluster_barrier
    // CHECK-NEXT: ttng.async_tma_copy_global_to_local
    ttng.async_tma_copy_global_to_local %desc[%c0] %page, %bar, %true {multicast} : !tt.tensordesc<64xi32, #shared>, !ttg.memdesc<2xi64, #barrier, #smem, mutable> -> !ttg.memdesc<64xi32, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c1, %true deps %page : !ttg.memdesc<2xi64, #barrier, #smem, mutable>, !ttg.memdesc<64xi32, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    tt.return
  }
}

// -----

#histSplit = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1]]}>
#histBroadcast = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // The first histogram's remote reads must finish before the second one
  // initializes the same scratch, even though that histogram is CTA-local.
  // CHECK-LABEL: @cross_cta_histogram_scratch_reuse
  // CHECK: tt.histogram {{.*}}allocation.offset = [[HIST_SCRATCH:[0-9]+]]
  // CHECK-NEXT: ttng.cluster_barrier
  // CHECK-NEXT: tt.histogram {{.*}}allocation.offset = [[HIST_SCRATCH]]
  tt.func @cross_cta_histogram_scratch_reuse(%input: tensor<2048xi32, #histSplit>, %local: tensor<2048xi32, #histBroadcast>) -> (tensor<512xi32, #histSplit>, tensor<512xi32, #histBroadcast>) {
    %hist = tt.histogram %input : tensor<2048xi32, #histSplit> -> tensor<512xi32, #histSplit>
    %next = tt.histogram %local : tensor<2048xi32, #histBroadcast> -> tensor<512xi32, #histBroadcast>
    tt.return %hist, %next : tensor<512xi32, #histSplit>, tensor<512xi32, #histBroadcast>
  }

  // Fully replicated inputs do not need cross-CTA histogram communication.
  // CHECK-LABEL: @local_histogram_scratch_reuse
  // CHECK: tt.histogram
  // CHECK-NOT: ttng.cluster_barrier
  // CHECK: tt.histogram
  tt.func @local_histogram_scratch_reuse(%input: tensor<2048xi32, #histBroadcast>, %local: tensor<2048xi32, #histBroadcast>) -> (tensor<512xi32, #histSplit>, tensor<512xi32, #histBroadcast>) {
    %hist = tt.histogram %input : tensor<2048xi32, #histBroadcast> -> tensor<512xi32, #histSplit>
    %next = tt.histogram %local : tensor<2048xi32, #histBroadcast> -> tensor<512xi32, #histBroadcast>
    tt.return %hist, %next : tensor<512xi32, #histSplit>, tensor<512xi32, #histBroadcast>
  }
}

// -----

#barrierMMA = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#tmemMMA = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, CGALayout = [[0, 0]]>
#smem = #ttg.shared_memory
#accRegs = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 0]]}>
!accTile = !ttg.memdesc<128x128xf32, #tmemMMA, #ttng.tensor_memory, mutable>
!counter = !ttg.memdesc<2xi64, #barrierMMA, #smem, mutable>
!fp8 = !ttg.memdesc<128x128xf8E5M2, #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8, CGALayout = [[0, 0]]}>, #smem, mutable>
!scaleSrc = !ttg.memdesc<128x4xi8, #ttg.shared_linear<{offset = [[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], block = [[0, 0]]}, alignment = 16>, #smem, mutable>
!scale = !ttg.memdesc<128x4xi8, #ttng.tensor_memory_scales_encoding<CGALayout = [[0, 0]]>, #ttng.tensor_memory, mutable>
!wideSrc = !ttg.memdesc<128x8xi8, #ttg.shared_linear<{offset = [[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]], block = [[0, 0]]}, alignment = 16>, #smem, mutable>
!wideScale = !ttg.memdesc<128x8xi8, #ttng.tensor_memory_scales_encoding<CGALayout = [[0, 0]]>, #ttng.tensor_memory, mutable>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // Only the read between the copies matters. If that MMA can be skipped,
  // the wait must order the overwrite. The last copy needs no MMA.
  // ORDER-LABEL: @reuse_mma_scales
  // ORDER: ttng.tc_gen5_mma_scaled
  // ORDER: ttng.wait_barrier
  // ORDER-NOT: ttng.tc_gen5_fence false
  // ORDER: cf.br
  // ORDER: ttng.tc_gen5_mma_scaled
  // ORDER: ttng.wait_barrier
  // ORDER-NEXT: ttng.tc_gen5_fence false
  // ORDER: ttng.tmem_copy
  tt.func @reuse_mma_scales(%always: i1, %pred: i1) {
    %true = arith.constant true
    %false = arith.constant false
    %zero = arith.constant 0 : i32
    %ones = arith.constant dense<1.0> : tensor<128x128xf8E5M2, #accRegs>
    %scales = arith.constant dense<127> : tensor<128x4xi8, #accRegs>
    %x = ttg.local_alloc %ones : (tensor<128x128xf8E5M2, #accRegs>) -> !fp8
    %src = ttg.local_alloc %scales : (tensor<128x4xi8, #accRegs>) -> !scaleSrc
    %s = ttng.tmem_alloc : () -> !scale
    %acc = ttng.tmem_alloc : () -> !accTile
    %first = ttg.local_alloc : () -> !counter
    %second = ttg.local_alloc : () -> !counter
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %first, 1 : !counter
    ttng.init_barrier %second, 1 : !counter
    ttng.init_barrier %done, 1 : !counter
    ttng.fence_async_shared {bCluster = false}
    scf.if %always {
      ttng.tmem_copy %src, %s : !scaleSrc, !scale
      ttng.tc_gen5_mma_scaled %x, %x, %acc, %s, %s, %false, %true lhs = e5m2 rhs = e5m2 {is_async} : !fp8, !fp8, !accTile, !scale, !scale
      ttng.tc_gen5_commit %first : !counter
      ttng.wait_barrier %first, %zero : !counter
    } else {
      ttng.tmem_copy %src, %s : !scaleSrc, !scale
      ttng.tc_gen5_mma_scaled %x, %x, %acc, %s, %s, %false, %pred lhs = e5m2 rhs = e5m2 {is_async} : !fp8, !fp8, !accTile, !scale, !scale
      ttng.tc_gen5_commit %second : !counter
      ttng.wait_barrier %second, %zero : !counter
    }
    ttng.tmem_copy %src, %s : !scaleSrc, !scale
    ttng.tc_gen5_commit %done : !counter
    ttng.wait_barrier %done, %zero : !counter
    tt.return
  }

  // FP8 with K=128 reads four scales per row. The second copy also
  // overwrites the other four, so the first wait must order those writes.
  // ORDER-LABEL: @reuse_partial_mma_scales
  // ORDER: ttng.tc_gen5_mma_scaled
  // ORDER: ttng.wait_barrier
  // ORDER-NEXT: ttng.tc_gen5_fence false
  // ORDER: ttng.tmem_copy
  tt.func @reuse_partial_mma_scales() {
    %true = arith.constant true
    %false = arith.constant false
    %zero = arith.constant 0 : i32
    %ones = arith.constant dense<1.0> : tensor<128x128xf8E5M2, #accRegs>
    %scales = arith.constant dense<127> : tensor<128x8xi8, #accRegs>
    %x = ttg.local_alloc %ones : (tensor<128x128xf8E5M2, #accRegs>) -> !fp8
    %src = ttg.local_alloc %scales : (tensor<128x8xi8, #accRegs>) -> !wideSrc
    %s = ttng.tmem_alloc : () -> !wideScale
    %acc = ttng.tmem_alloc : () -> !accTile
    %first = ttg.local_alloc : () -> !counter
    %done = ttg.local_alloc : () -> !counter
    ttng.init_barrier %first, 1 : !counter
    ttng.init_barrier %done, 1 : !counter
    ttng.fence_async_shared {bCluster = false}
    ttng.tmem_copy %src, %s : !wideSrc, !wideScale
    ttng.tc_gen5_mma_scaled %x, %x, %acc, %s, %s, %false, %true lhs = e5m2 rhs = e5m2, %first[%true] {is_async} : !fp8, !fp8, !accTile, !wideScale, !wideScale, !counter
    ttng.wait_barrier %first, %zero : !counter
    ttng.tmem_copy %src, %s : !wideSrc, !wideScale
    ttng.tc_gen5_commit %done : !counter
    ttng.wait_barrier %done, %zero : !counter
    tt.return
  }
}

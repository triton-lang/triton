// RUN: triton-opt %s -split-input-file -tritoninstrument-global-sanitizer --allocate-shared-memory-nv --triton-nvidia-gpu-membar --triton-nvidia-gpu-cluster-barrier-mbar-allocator --tritongpu-global-scratch-memory-allocation --convert-triton-gpu-to-llvm | FileCheck %s

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @bulk_load_range
  // CHECK: %[[BYTES:.*]] = llvm.mlir.constant(48 : i32)
  // CHECK-NOT: llvm.alloca
  // CHECK: llvm.call @__triton_gsan_load_range(%{{.*}}, %{{.*}}, %[[BYTES]], %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i32) -> ()
  tt.func @bulk_load_range(%src: !tt.ptr<i8>, %pred: i1) {
    tti.experimental_gsan_load_range %src, 48, %pred : !tt.ptr<i8>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @bulk_store_range
  // CHECK: %[[BYTES:.*]] = llvm.mlir.constant(48 : i32)
  // CHECK-NOT: llvm.alloca
  // CHECK: llvm.call @__triton_gsan_store_range(%{{.*}}, %{{.*}}, %[[BYTES]], %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i32) -> ()
  tt.func @bulk_store_range(%src: !tt.ptr<i8>, %pred: i1) {
    tti.experimental_gsan_store_range %src, 48, %pred : !tt.ptr<i8>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @load_store
  // CHECK: llvm.call @__triton_gsan_init({{.*}}) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, i32, !llvm.ptr, i32) -> ()
  // CHECK: nvvm.barrier
  // CHECK: llvm.store %{{.*}} : i64, !llvm.ptr
  // CHECK: llvm.store %{{.*}} : i8, !llvm.ptr
  // CHECK: llvm.call @__triton_gsan_load_tensor(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i32) -> ()
  // CHECK-2: ld.global
  // CHECK: llvm.call @__triton_gsan_store_tensor(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i32) -> ()
  // CHECK-2: st.global
  tt.func @load_store(%ptrs: tensor<256x!tt.ptr<f32>, #blocked>, %mask: tensor<256xi1, #blocked>,
                      %other: tensor<256xf32, #blocked>, %vals: tensor<256xf32, #blocked>) {
    %loaded = tt.load %ptrs, %mask, %other : tensor<256x!tt.ptr<f32>, #blocked>
    tt.store %ptrs, %vals, %mask : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @unmasked_store
  // CHECK: llvm.call @__triton_gsan_store_tensor(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i32) -> ()
  tt.func @unmasked_store(%ptrs: tensor<128x!tt.ptr<i32>, #blocked>, %vals: tensor<128xi32, #blocked>) {
    tt.store %ptrs, %vals : tensor<128x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @unmasked_atomic_add
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(ptr, array<8 x ptr>, i8)>
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  tt.func @unmasked_atomic_add(%ptr: !tt.ptr<i32>, %val: i32) {
    %0 = tt.atomic_rmw add, relaxed, gpu, %ptr, %val : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.target" = "cuda:86", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @bf16_atomic_add_prehopper
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.cond_br
  // CHECK: llvm.atomicrmw fadd
  // CHECK-NOT: atom.add.bf16
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  tt.func @bf16_atomic_add_prehopper(%ptr: !tt.ptr<bf16>, %val: bf16) {
    %0 = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %val : (!tt.ptr<bf16>, bf16) -> bf16
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @atomic_load_store
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.gpu.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK-NEXT: llvm.fence syncscope("device") acquire
  // CHECK: nvvm.barrier
  // CHECK: llvm.load %{{.*}} : !llvm.ptr<3> -> i32
  // CHECK: llvm.fence release
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}st.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  tt.func @atomic_load_store(%ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %mask: i1) {
    %loaded = tt.atomic_load acquire, gpu, %ptr, %mask : (!tt.ptr<i32>, i1) -> i32
    tt.atomic_store release, sys, %out, %loaded, %mask : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @tensor_atomic_load_store
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.gpu.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}st.relaxed.gpu.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  tt.func @tensor_atomic_load_store(%ptrs: tensor<256x!tt.ptr<i32>, #blocked>,
                                    %mask: tensor<256xi1, #blocked>) {
    %loaded = tt.atomic_load relaxed, gpu, %ptrs, %mask : (tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi1, #blocked>) -> tensor<256xi32, #blocked>
    tt.atomic_store relaxed, gpu, %ptrs, %loaded, %mask : tensor<256x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----

#blocked4 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @unpredicated_tensor_atomic_load_store
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK-NEXT: %{{.*}} = llvm.inline_asm has_side_effects {{.*}}ld.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK-NEXT: %{{.*}} = llvm.inline_asm has_side_effects {{.*}}ld.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK-NEXT: %{{.*}} = llvm.inline_asm has_side_effects {{.*}}ld.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK-NEXT: %{{.*}} = llvm.inline_asm has_side_effects {{.*}}ld.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK-NEXT: llvm.inline_asm has_side_effects {{.*}}st.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK-NEXT: llvm.inline_asm has_side_effects {{.*}}st.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK-NEXT: llvm.inline_asm has_side_effects {{.*}}st.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK-NEXT: llvm.inline_asm has_side_effects {{.*}}st.relaxed.sys.global.b32
  // CHECK: llvm.return
  tt.func @unpredicated_tensor_atomic_load_store(
      %ptrs: tensor<512x!tt.ptr<i32>, #blocked4>) {
    %loaded = tt.atomic_load relaxed, sys, %ptrs : (tensor<512x!tt.ptr<i32>, #blocked4>) -> tensor<512xi32, #blocked4>
    tt.atomic_store relaxed, sys, %ptrs, %loaded : tensor<512x!tt.ptr<i32>, #blocked4>
    tt.return
  }
}

// -----

#blocked4 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @sharded_atomic_load_acquire
  // CHECK-COUNT-4: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.sys.global.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK-NEXT: llvm.fence acquire
  // CHECK: nvvm.barrier
  // CHECK: llvm.call @__triton_gsan_kernel_exit
  // CHECK-NEXT: llvm.return
  tt.func @sharded_atomic_load_acquire(
      %ptrs: tensor<512x!tt.ptr<i32>, #blocked4>,
      %mask: tensor<512xi1, #blocked4>) {
    %loaded = tt.atomic_load acquire, sys, %ptrs, %mask : (tensor<512x!tt.ptr<i32>, #blocked4>, tensor<512xi1, #blocked4>) -> tensor<512xi32, #blocked4>
    tt.return
  }
}

// -----

#blocked4 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @sharded_atomic_store_release
  // CHECK: nvvm.barrier
  // CHECK: llvm.fence release
  // CHECK-COUNT-4: llvm.inline_asm has_side_effects {{.*}}st.relaxed.sys.global.b32
  tt.func @sharded_atomic_store_release(
      %ptrs: tensor<512x!tt.ptr<i32>, #blocked4>,
      %values: tensor<512xi32, #blocked4>,
      %mask: tensor<512xi1, #blocked4>) {
    tt.atomic_store release, sys, %ptrs, %values, %mask : tensor<512x!tt.ptr<i32>, #blocked4>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @atomic_poll
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.sys.global.b32
  // CHECK: llvm.fence acquire
  // CHECK: nvvm.barrier
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: nvvm.barrier
  tt.func @atomic_poll(%ptr: !tt.ptr<i32>, %expected: i32) {
    %matched = tt.atomic_poll acquire, sys, %ptr, %expected : !tt.ptr<i32>, i32 -> i1
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @atomic_poll_tensor
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.sys.global.b32
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.sys.global.b32
  // CHECK: nvvm.barrier
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: nvvm.barrier
  tt.func @atomic_poll_tensor(%ptr: tensor<256x!tt.ptr<i32>, #blocked>, %expected: tensor<256xi32, #blocked>) {
    %matched = tt.atomic_poll acquire, sys, %ptr, %expected : tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked> -> tensor<256xi1, #blocked>
    tt.return
  }
}

// -----

#shared_i32 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @atomic_tensor_desc
  // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i32>
  // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i16>
  // CHECK: llvm.call @__triton_gsan_atomic_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
  tt.func @atomic_tensor_desc(%desc: !tt.tensordesc<8x32xi32, #shared_i32>) {
    %c0_i32 = arith.constant 0 : i32
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<8x32xi32, #shared_i32, #smem, mutable>
    ttng.async_tma_reduce add, %desc[%c0_i32, %c0_i32] %buf : !tt.tensordesc<8x32xi32, #shared_i32>, !ttg.memdesc<8x32xi32, #shared_i32, #smem, mutable>
    tt.return
  }
}

// -----

#shared_i64 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 64}>
#smem = #ttg.shared_memory
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @tma_i64_atomic_shadow_cells
  // CHECK-DAG: %[[ATOMIC_ELEMENT_BYTES:.*]] = llvm.mlir.constant(8 : i32)
  // CHECK: llvm.call @__triton_gsan_atomic_tensor_desc(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[ATOMIC_ELEMENT_BYTES]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
  tt.func @tma_i64_atomic_shadow_cells(%desc: !tt.tensordesc<8x16xi64, #shared_i64>) {
    %c0_i32 = arith.constant 0 : i32
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<8x16xi64, #shared_i64, #smem, mutable>
    ttng.async_tma_reduce add, %desc[%c0_i32, %c0_i32] %buf : !tt.tensordesc<8x16xi64, #shared_i64>, !ttg.memdesc<8x16xi64, #shared_i64, #smem, mutable>
    tt.return
  }
}

// -----

#byte_vec = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: llvm.func @byte_access_preserves_mask_holes
  // Each thread keeps all four byte pointers and masks, rather than replacing
  // them with a single four-byte access enabled by the OR of the masks.
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(array<4 x i64>, array<4 x i8>)>
  // CHECK: llvm.call @__triton_gsan_load_tensor
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(array<4 x i64>, array<4 x i8>)>
  // CHECK: llvm.call @__triton_gsan_store_tensor
  tt.func @byte_access_preserves_mask_holes(%ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32},
                                          %mask: tensor<128xi1, #byte_vec>) {
    %offsets = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #byte_vec>
    %base = tt.splat %ptr : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>, #byte_vec>
    %ptrs = tt.addptr %base, %offsets : tensor<128x!tt.ptr<i8>, #byte_vec>, tensor<128xi32, #byte_vec>
    %values = tt.load %ptrs, %mask : tensor<128x!tt.ptr<i8>, #byte_vec>
    tt.store %ptrs, %values, %mask : tensor<128x!tt.ptr<i8>, #byte_vec>
    tt.return
  }
}

// -----

#blocked_rows_parent = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked_rows = #ttg.slice<{dim = 0, parent = #blocked_rows_parent}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: llvm.func @indexed_tma_gather_scatter
  tt.func @indexed_tma_gather_scatter(%desc: !tt.tensordesc<1x32xf32, #shared>,
                                      %x_offsets: tensor<32xi32, #blocked_rows>,
                                      %y_offset: i32, %pred: i1) {
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %barrier = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<{{[0-9]+}} x i32>
    // CHECK: llvm.call @__triton_gsan_load_indexed_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
    ttng.async_tma_gather %desc[%x_offsets, %y_offset] %buf, %barrier, %pred : !tt.tensordesc<1x32xf32, #shared>, tensor<32xi32, #blocked_rows>, i32, !ttg.memdesc<1xi64, #bar, #smem, mutable>, !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, i1
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<{{[0-9]+}} x i32>
    // CHECK: llvm.call @__triton_gsan_store_indexed_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
    ttng.async_tma_scatter %desc[%x_offsets, %y_offset] %buf : !tt.tensordesc<1x32xf32, #shared>, tensor<32xi32, #blocked_rows>, i32, !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.profile_scratch_memory_size" = 128 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @cluster_barrier
  // CHECK-DAG: %[[NUM_CTAS:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-DAG: %[[PROFILE_BYTES:.*]] = llvm.mlir.constant(128 : i64) : i64
  // CHECK-DAG: %[[TWO:.*]] = llvm.mlir.constant(2 : i32) : i32
  // CHECK: %[[CLUSTER_BASE:.*]] = llvm.mul %{{.*}}, %[[NUM_CTAS]] : i64
  // CHECK: %{{.*}} = llvm.mul %[[CLUSTER_BASE]], %[[PROFILE_BYTES]] : i64
  // CHECK: %[[SCRATCH:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i8
  // CHECK: %[[ELECT_INIT:.*]] = nvvm.elect.sync -> i1
  // CHECK: %[[CTA_RANK_INIT:.*]] = nvg.cluster_id
  // CHECK: %[[INIT_SCRATCH:.*]] = llvm.addrspacecast %[[SCRATCH]] : !llvm.ptr<1> to !llvm.ptr
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_init(%[[INIT_SCRATCH]], %{{.*}}) : (!llvm.ptr, i32) -> ()
  // CHECK: %[[ELECT_SYNC:.*]] = nvvm.elect.sync -> i1
  // CHECK: %[[CTA_RANK_SYNC:.*]] = nvg.cluster_id
  // CHECK: %[[SYNC_SCRATCH:.*]] = llvm.addrspacecast %[[SCRATCH]] : !llvm.ptr<1> to !llvm.ptr
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_sync(%{{.*}}, %[[SYNC_SCRATCH]], %{{.*}}, %[[TWO]], %[[CTA_RANK_SYNC]], %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, !llvm.ptr, i32) -> ()
  tt.func @cluster_barrier() {
    %scratch = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 128 : i32, shared_cluster_state, third_party_allocation, ttg.global_scratch_memory_offset = 0 : i32} : !tt.ptr<i8>
    tti.experimental_gsan_cluster_barrier_init %scratch : <i8>
    tti.experimental_gsan_cluster_barrier_sync %scratch : <i8>
    tt.return
  }
}

// -----

#shared_f16 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_f16_gsan_merge
  tt.func @tma_f16_gsan_merge(%desc: !tt.tensordesc<32x64xf16, #shared_f16>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x64xf16, #shared_f16, #smem, mutable>
    %barrier = ttg.local_alloc {allocation.offset = 4096 : i32} : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i32>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i16>
    // CHECK: llvm.call @__triton_gsan_load_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
    ttng.async_tma_copy_global_to_local %desc[%c0_i32, %c0_i32] %buf, %barrier, %true : !tt.tensordesc<32x64xf16, #shared_f16>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared_f16, #smem, mutable>
    tt.return
  }
}

// -----

#shared_f16 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_f16_atomic_shadow_cell
  // CHECK: llvm.call @__triton_gsan_atomic_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
  tt.func @tma_f16_atomic_shadow_cell(%desc: !tt.tensordesc<32x64xf16, #shared_f16>) {
    %c0_i32 = arith.constant 0 : i32
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<32x64xf16, #shared_f16, #smem, mutable>
    ttng.async_tma_reduce add, %desc[%c0_i32, %c0_i32] %buf : !tt.tensordesc<32x64xf16, #shared_f16>, !ttg.memdesc<32x64xf16, #shared_f16, #smem, mutable>
    tt.return
  }
}

// -----

#shared_f16 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @tma_f16_gsan_merge_4warps
  tt.func @tma_f16_gsan_merge_4warps(%desc: !tt.tensordesc<128x64xf16, #shared_f16>) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %buf = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x64xf16, #shared_f16, #smem, mutable>
    %barrier = ttg.local_alloc {allocation.offset = 16384 : i32} : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i32>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i16>
    // CHECK: llvm.call @__triton_gsan_load_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
    ttng.async_tma_copy_global_to_local %desc[%c0_i32, %c0_i32] %buf, %barrier, %true : !tt.tensordesc<128x64xf16, #shared_f16>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared_f16, #smem, mutable>
    tt.return
  }
}

// -----

#mbarrier_pair = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0], [1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @mbarrier_release_acquire
  // CHECK-DAG: %[[OFFSET_MASK:.*]] = llvm.mlir.constant(16777215 : i32) : i32
  // CHECK-DAG: %[[LEADER_MASK:.*]] = llvm.mlir.constant({{.*}} : i32) : i32
  // CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK-DAG: %[[WAIT_ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[TABLE_ELECT:.*]] = nvvm.elect.sync -> i1
  // CHECK: %[[TABLE_CTA:.*]] = nvg.cluster_id
  // CHECK: llvm.call @__triton_gsan_mbarrier_table_init(%[[TABLE:.*]], %{{.*}}, %{{.*}}) : (!llvm.ptr, i32, i32) -> ()
  // CHECK: %[[INIT_ELECT:.*]] = nvvm.elect.sync -> i1
  // CHECK: %[[INIT_LEADER_CTA:.*]] = nvg.cluster_id
  // CHECK: %[[INIT_CTA:.*]] = nvg.cluster_id
  // CHECK: %[[INIT_ADDRESS:.*]] = llvm.ptrtoint %{{.*}} : !llvm.ptr<3> to i32
  // CHECK: %[[INIT_OFFSET:.*]] = llvm.and %[[INIT_ADDRESS]], %[[OFFSET_MASK]] : i32
  // CHECK: %[[INIT_TABLE:.*]] = llvm.addrspacecast %{{.*}} : !llvm.ptr<1> to !llvm.ptr
  // CHECK: llvm.call @__triton_gsan_mbarrier_init(%[[INIT_TABLE]], %[[INIT_OFFSET]], %{{.*}}, %[[INIT_CTA]], %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
  // CHECK: nvvm.cluster.arrive aligned
  // CHECK-NEXT: nvvm.cluster.wait aligned
  // CHECK: %[[ARRIVE_CTA:.*]] = nvg.cluster_id
  // CHECK: %[[ARRIVE_ELECT:.*]] = nvvm.elect.sync -> i1
  // CHECK: %[[LEADER_RANK:.*]] = llvm.and %[[ARRIVE_CTA]], %{{.*}} : i32
  // CHECK: %[[RECIPIENTS:.*]] = llvm.shl %[[ONE]], %[[LEADER_RANK]] : i32
  // CHECK: llvm.call @__triton_gsan_mbarrier_arrive(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[RECIPIENTS]], %[[ONE]], %[[ARRIVE_CTA]], %[[ONE]], %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
  // CHECK: %[[WAIT_ELECT:.*]] = nvvm.elect.sync -> i1
  // CHECK: %[[WAIT_WARP_ELECT:.*]] = llvm.and %{{.*}}, %[[WAIT_ELECT]] : i1
  // CHECK: %[[WAIT_OP_PRED:.*]] = llvm.and %[[WAIT_WARP_ELECT]], %{{.*}} : i1
  // CHECK: %[[WAIT_LEADER_CTA:.*]] = nvg.cluster_id
  // CHECK: %[[WAIT_RANK_IN_GROUP:.*]] = llvm.and %[[WAIT_LEADER_CTA]], %[[ONE]] : i32
  // CHECK: %[[WAIT_IS_LEADER:.*]] = llvm.icmp "eq" %[[WAIT_RANK_IN_GROUP]], %[[WAIT_ZERO]] : i32
  // CHECK: %[[WAIT_PRED:.*]] = llvm.and %[[WAIT_OP_PRED]], %[[WAIT_IS_LEADER]] : i1
  // CHECK: %[[WAIT_CTA:.*]] = nvg.cluster_id
  // CHECK: %[[WAIT_PRED_I32:.*]] = llvm.zext %[[WAIT_PRED]] : i1 to i32
  // CHECK: llvm.call @__triton_gsan_mbarrier_wait(%{{.*}}, %{{.*}}, %{{.*}}, %[[WAIT_PRED_I32]], %[[WAIT_CTA]], %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
  tt.func @mbarrier_release_acquire(%phase: i32, %pred: i1) {
    %barrier = ttg.local_alloc {allocation.offset = 64 : i32} : () -> !ttg.memdesc<2xi64, #mbarrier_pair, #smem, mutable>
    ttng.init_barrier %barrier, 1 : !ttg.memdesc<2xi64, #mbarrier_pair, #smem, mutable>
    ttng.arrive_barrier %barrier, 1, %pred : !ttg.memdesc<2xi64, #mbarrier_pair, #smem, mutable>
    ttng.wait_barrier %barrier, %phase, %pred : !ttg.memdesc<2xi64, #mbarrier_pair, #smem, mutable>
    tt.return
  }
}

// -----

#mbarrier_local = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
!counter = !ttg.memdesc<2xi64, #mbarrier_local, #smem, mutable>
!slots = !ttg.memdesc<2x2xi64, #mbarrier_local, #smem, mutable>

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // Publish the first slot before its remote shadow arrival. While the second
  // slot is pending, local arrivals and peer arrivals on the first slot only
  // need the ordinary hardware init ordering.
  // CHECK-LABEL: llvm.func @gsan_publish_matching_peer_slot
  // CHECK-COUNT-2: llvm.call @__triton_gsan_mbarrier_init(
  // CHECK: nvvm.cluster.arrive aligned
  // CHECK: llvm.call @__triton_gsan_mbarrier_arrive(
  // CHECK: llvm.call @__triton_gsan_mbarrier_init(
  // CHECK-NOT: nvvm.cluster.arrive aligned
  // CHECK: llvm.call @__triton_gsan_mbarrier_wait(
  // CHECK: nvvm.cluster.arrive aligned
  // CHECK: llvm.call @__triton_gsan_mbarrier_arrive(
  tt.func @gsan_publish_matching_peer_slot() {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %slots = ttg.local_alloc : () -> !slots
    %published = ttg.memdesc_index %slots[%zero] : !slots -> !counter
    %pending = ttg.memdesc_index %slots[%one] : !slots -> !counter
    %local = ttg.local_alloc : () -> !counter
    ttng.init_barrier %local, 1 : !counter
    ttng.init_barrier %published, 2 : !counter
    ttng.arrive_barrier %published, 1 {fromCTA = 0 : i32} : !counter
    ttng.init_barrier %pending, 2 : !counter
    ttng.arrive_barrier %local, 1 : !counter
    ttng.arrive_barrier %pending, 1 : !counter
    ttng.arrive_barrier %published, 1 {fromCTA = 0 : i32} : !counter
    ttng.wait_barrier %published, %zero : !counter
    ttng.cluster_barrier
    ttng.arrive_barrier %pending, 1 {fromCTA = 0 : i32} : !counter
    ttng.wait_barrier %pending, %zero : !counter
    ttng.wait_barrier %local, %zero : !counter
    tt.return
  }
}

// -----

#mbarrier_local = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.profile_scratch_memory_size" = 192 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: llvm.func @mbarrier_two_cta_source_predicate
  // CHECK-DAG: %[[SOURCE_MASK:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK-DAG: %[[SOURCE_ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[ARRIVE_CTA:.*]] = nvg.cluster_id
  // CHECK: %[[SOURCE_ELECT:.*]] = nvvm.elect.sync -> i1
  // CHECK: %[[SOURCE_WARP_ELECT:.*]] = llvm.and %{{.*}}, %[[SOURCE_ELECT]] : i1
  // CHECK: %[[SOURCE_ELECT_PRED:.*]] = llvm.and %[[SOURCE_WARP_ELECT]], %{{.*}} : i1
  // CHECK: %[[SOURCE_PRED_CTA:.*]] = nvg.cluster_id
  // CHECK: %[[SOURCE_RANK:.*]] = llvm.and %[[SOURCE_PRED_CTA]], %[[SOURCE_MASK]] : i32
  // CHECK: %[[SOURCE_LEADER:.*]] = llvm.icmp "eq" %[[SOURCE_RANK]], %[[SOURCE_ZERO]] : i32
  // CHECK: %[[SOURCE_PRED:.*]] = llvm.and %[[SOURCE_ELECT_PRED]], %[[SOURCE_LEADER]] : i1
  // CHECK: %[[SOURCE_PRED_I32:.*]] = llvm.zext %[[SOURCE_PRED]] : i1 to i32
  // CHECK: llvm.call @__triton_gsan_mbarrier_arrive(%{{.*}}, %{{.*}}, %{{.*}}, %[[SOURCE_PRED_I32]], %{{.*}}, %[[SOURCE_MASK]], %[[ARRIVE_CTA]], %[[SOURCE_ZERO]], %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
  tt.func @mbarrier_two_cta_source_predicate(%pred: i1) {
    %scratch = ttg.global_scratch_alloc {alignment = 16 : i32, nbytes = 192 : i32, shared_cluster_state, third_party_allocation, ttg.global_scratch_memory_offset = 0 : i32} : !tt.ptr<i8>
    %barrier = ttg.local_alloc {allocation.offset = 64 : i32} : () -> !ttg.memdesc<1xi64, #mbarrier_local, #smem, mutable>
    tti.experimental_gsan_mbarrier_arrive %scratch, %barrier, %pred, 1 {multicast = true, multicastMasks = array<i32: 1>, publishClock = false, sourceBroadcastMask = 1 : i32} : <i8>, !ttg.memdesc<1xi64, #mbarrier_local, #smem, mutable>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @gsan_atomic_ordering_one_cta
  // CHECK: llvm.call @__triton_gsan_init
  // CHECK: nvvm.barrier
  // CHECK: nvvm.barrier
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: nvvm.barrier
  // CHECK: nvvm.barrier
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: nvvm.barrier
  tt.func @gsan_atomic_ordering_one_cta(%ptr: !tt.ptr<i32>, %val: i32, %mask: i1) {
    %c0 = arith.constant 0 : i32
    %rmw = tt.atomic_rmw add, acq_rel, gpu, %ptr, %val, %mask : (!tt.ptr<i32>, i32, i1) -> i32
    %cas = tt.atomic_cas acq_rel, gpu, %ptr, %c0, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @atomic_cluster_sync
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_init
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_sync
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_sync
  tt.func @atomic_cluster_sync(%ptr: !tt.ptr<i32>) {
    %one = arith.constant 1 : i32
    %release = tt.atomic_rmw add, release, gpu, %ptr, %one : (!tt.ptr<i32>, i32) -> i32
    %acquire = tt.atomic_rmw add, acquire, gpu, %ptr, %one : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @gsan_atomic_ordering_two_ctas
  // CHECK: llvm.call @__triton_gsan_init
  // CHECK: nvvm.barrier
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  tt.func @gsan_atomic_ordering_two_ctas(%ptr: !tt.ptr<i32>, %val: i32, %mask: i1) {
    %c0 = arith.constant 0 : i32
    %rmw = tt.atomic_rmw add, acq_rel, gpu, %ptr, %val, %mask : (!tt.ptr<i32>, i32, i1) -> i32
    %cas = tt.atomic_cas acq_rel, gpu, %ptr, %c0, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return
  }
}

// -----

#broadcasted_registers = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @gsan_canonical_register_accesses
  // CHECK-DAG: %[[LOAD_COUNT:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(array<1 x i64>, array<1 x i8>)>
  // CHECK: llvm.call @__triton_gsan_load_tensor(%{{.*}}, %{{.*}}, %[[LOAD_COUNT]], %{{.*}}, %{{.*}}, %{{.*}})
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(array<1 x i64>, array<1 x i8>)>
  // CHECK: llvm.call @__triton_gsan_store_tensor(%{{.*}}, %{{.*}}, %[[LOAD_COUNT]], %{{.*}}, %{{.*}}, %{{.*}})
  tt.func @gsan_canonical_register_accesses(
      %ptrs: tensor<1x!tt.ptr<i32>, #broadcasted_registers>,
      %vals: tensor<1xi32, #broadcasted_registers>,
      %mask: tensor<1xi1, #broadcasted_registers>) {
    %loaded = tt.load %ptrs, %mask : tensor<1x!tt.ptr<i32>, #broadcasted_registers>
    tt.store %ptrs, %vals, %mask : tensor<1x!tt.ptr<i32>, #broadcasted_registers>
    tt.return
  }
}

// -----

#broadcasted_registers = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @gsan_distinct_register_accesses
  // CHECK-DAG: %[[DISTINCT_LOAD_COUNT:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(array<4 x i64>, array<4 x i8>)>
  // CHECK: llvm.call @__triton_gsan_load_tensor(%{{.*}}, %{{.*}}, %[[DISTINCT_LOAD_COUNT]], %{{.*}}, %{{.*}}, %{{.*}})
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(array<4 x i64>, array<4 x i8>)>
  // CHECK: llvm.call @__triton_gsan_store_tensor(%{{.*}}, %{{.*}}, %[[DISTINCT_LOAD_COUNT]], %{{.*}}, %{{.*}}, %{{.*}})
  tt.func @gsan_distinct_register_accesses(
      %ptrs: tensor<128x!tt.ptr<i32>, #broadcasted_registers>,
      %vals: tensor<128xi32, #broadcasted_registers>,
      %mask: tensor<128xi1, #broadcasted_registers>) {
    %loaded = tt.load %ptrs, %mask : tensor<128x!tt.ptr<i32>, #broadcasted_registers>
    tt.store %ptrs, %vals, %mask : tensor<128x!tt.ptr<i32>, #broadcasted_registers>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @atomic_cluster_sync_warp_specialized
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_init
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_sync
  // CHECK: atom.global.gpu.release
  tt.func @atomic_cluster_sync_warp_specialized(%ptr: !tt.ptr<i32>) {
    ttg.warp_specialize()
    default {
      %one = arith.constant 1 : i32
      %release = tt.atomic_rmw add, release, gpu, %ptr, %one : (!tt.ptr<i32>, i32) -> i32
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @gsan_atomic_broadcast_one_cta
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK-NOT: {{st.shared|nvvm.barrier}}
  // CHECK: nvvm.shfl.sync idx
  // CHECK-NOT: {{st.shared|nvvm.barrier}}
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK-NOT: {{st.shared|nvvm.barrier}}
  // CHECK: nvvm.shfl.sync idx
  // CHECK-NOT: {{st.shared|nvvm.barrier}}
  // CHECK: llvm.return
  tt.func @gsan_atomic_broadcast_one_cta(%ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %val: i32, %mask: i1) {
    %c0 = arith.constant 0 : i32
    %rmw = tt.atomic_rmw add, relaxed, gpu, %ptr, %val, %mask : (!tt.ptr<i32>, i32, i1) -> i32
    tt.store %out, %rmw : !tt.ptr<i32>
    %cas = tt.atomic_cas relaxed, gpu, %ptr, %c0, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.store %out, %cas : !tt.ptr<i32>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @gsan_atomic_broadcast_two_ctas
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: st.shared
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<7>
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: st.shared
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<7>
  tt.func @gsan_atomic_broadcast_two_ctas(%ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %val: i32, %mask: i1) {
    %c0 = arith.constant 0 : i32
    %rmw = tt.atomic_rmw add, relaxed, gpu, %ptr, %val, %mask : (!tt.ptr<i32>, i32, i1) -> i32
    tt.store %out, %rmw : !tt.ptr<i32>
    %cas = tt.atomic_cas relaxed, gpu, %ptr, %c0, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.store %out, %cas : !tt.ptr<i32>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @gsan_relaxed_dead_atomic_results
  // CHECK: llvm.call @__triton_gsan_init
  // CHECK: nvvm.barrier
  // CHECK-NOT: nvvm.barrier
  // CHECK-NOT: nvvm.cluster.arrive
  // CHECK: llvm.return
  tt.func @gsan_relaxed_dead_atomic_results(%ptr: !tt.ptr<i32>, %val: i32, %mask: i1) {
    %c0 = arith.constant 0 : i32
    %rmw = tt.atomic_rmw add, relaxed, gpu, %ptr, %val, %mask : (!tt.ptr<i32>, i32, i1) -> i32
    %cas = tt.atomic_cas relaxed, gpu, %ptr, %c0, %val : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @relaxed_atomic_has_no_cluster_sync
  // CHECK-NOT: __triton_gsan_cluster_barrier
  // CHECK: llvm.return
  tt.func @relaxed_atomic_has_no_cluster_sync(%ptr: !tt.ptr<i32>) {
    %one = arith.constant 1 : i32
    %relaxed = tt.atomic_rmw add, relaxed, gpu, %ptr, %one : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }
}

// -----

#blockedSplitM = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#blockedSplitN = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[0, 1]]}>

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @convert_layout_cluster_sync
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_init
  // CHECK: llvm.call @__triton_gsan_cluster_barrier_sync
  tt.func @convert_layout_cluster_sync() {
    %value = arith.constant dense<0.000000e+00> : tensor<256x128xf16, #blockedSplitM>
    %converted = ttg.convert_layout %value : tensor<256x128xf16, #blockedSplitM> -> tensor<256x128xf16, #blockedSplitN>
    tt.return
  }
}

// -----

#vec = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @vector_atomic_load_store
  // CHECK-DAG: %[[BYTES:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK-DAG: %[[ELEM_BYTES:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar({{.*}}, %[[BYTES]], %[[ELEM_BYTES]],
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.gpu.global.v2.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.gpu.global.v2.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.fence syncscope("device") acquire
  // CHECK: nvvm.barrier
  // CHECK: llvm.fence syncscope("device") release
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}st.relaxed.gpu.global.v2.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}st.relaxed.gpu.global.v2.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  tt.func @vector_atomic_load_store(
      %ptrs: tensor<512x!tt.ptr<i32>, #vec> {tt.contiguity = 4 : i32, tt.divisibility = 16 : i32},
      %mask: tensor<512xi1, #vec> {tt.constancy = 4 : i32}) {
    %loaded = tt.atomic_load acquire, gpu, %ptrs, %mask : (tensor<512x!tt.ptr<i32>, #vec>, tensor<512xi1, #vec>) -> tensor<512xi32, #vec>
    tt.atomic_store release, gpu, %ptrs, %loaded, %mask : tensor<512x!tt.ptr<i32>, #vec>
    tt.return
  }
}

// -----

#packed = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @packed_atomic_load_store
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.gpu.global.v2.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.relaxed.gpu.global.v2.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.fence syncscope("device") release
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}st.relaxed.gpu.global.v2.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}st.relaxed.gpu.global.v2.b32
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar
  tt.func @packed_atomic_load_store(
      %ptrs: tensor<2048x!tt.ptr<i8>, #packed> {tt.contiguity = 16 : i32, tt.divisibility = 16 : i32},
      %mask: tensor<2048xi1, #packed> {tt.constancy = 16 : i32}) {
    %loaded = tt.atomic_load relaxed, gpu, %ptrs, %mask : (tensor<2048x!tt.ptr<i8>, #packed>, tensor<2048xi1, #packed>) -> tensor<2048xi8, #packed>
    tt.atomic_store release, gpu, %ptrs, %loaded, %mask : tensor<2048x!tt.ptr<i8>, #packed>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Four consecutive bytes with independent masks must remain four one-byte
  // accesses. Rounding their masks up to a shadow word touches inactive bytes.
  // CHECK-LABEL: llvm.func @independently_masked_bytes
  // CHECK-DAG: %[[FOUR:.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK: llvm.call @__triton_gsan_store_tensor(%{{.*}}, %{{.*}}, %[[FOUR]], %[[ONE]],
  // CHECK: llvm.call @__triton_gsan_load_tensor(%{{.*}}, %{{.*}}, %[[FOUR]], %[[ONE]],
  tt.func @independently_masked_bytes(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32},
                                      %mask: tensor<512xi1, #blocked>) {
    %offsets = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32, #blocked>
    %bases = tt.splat %base : !tt.ptr<i8> -> tensor<512x!tt.ptr<i8>, #blocked>
    %ptrs = tt.addptr %bases, %offsets : tensor<512x!tt.ptr<i8>, #blocked>, tensor<512xi32, #blocked>
    %values = arith.constant dense<1> : tensor<512xi8, #blocked>
    tt.store %ptrs, %values, %mask : tensor<512x!tt.ptr<i8>, #blocked>
    %loaded = tt.load %ptrs, %mask : tensor<512x!tt.ptr<i8>, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @tma_im2col_3d
  tt.func @tma_im2col_3d(%desc: !ttng.tensordesc_im2col<32x64xf16, #shared>, %coord: i32, %offset: i16, %pred: i1) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<3 x i32>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i16>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<1 x i16>
    // CHECK: llvm.call @__triton_gsan_load_im2col_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
    // CHECK: cp.async.bulk.tensor.3d.shared::cta.global.im2col
    ttng.async_tma_copy_global_to_local %desc[%coord, %coord, %coord] offsets = [%offset] %buf, %barrier, %pred : !ttng.tensordesc_im2col<32x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @tma_im2col_4d
  tt.func @tma_im2col_4d(%desc: !ttng.tensordesc_im2col<32x64xf16, #shared>, %coord: i32, %offset: i16, %pred: i1) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<4 x i32>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i16>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i16>
    // CHECK: llvm.call @__triton_gsan_load_im2col_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
    // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col
    ttng.async_tma_copy_global_to_local %desc[%coord, %coord, %coord, %coord] offsets = [%offset, %offset] %buf, %barrier, %pred : !ttng.tensordesc_im2col<32x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: llvm.func @tma_im2col_5d
  tt.func @tma_im2col_5d(%desc: !ttng.tensordesc_im2col<32x64xf16, #shared>, %coord: i32, %offset: i16, %pred: i1) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<5 x i32>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<2 x i16>
    // CHECK: llvm.alloca %{{.*}} x !llvm.array<3 x i16>
    // CHECK: llvm.call @__triton_gsan_load_im2col_tensor_desc(%{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i32, i32, i32, i32, !llvm.ptr, i32) -> ()
    // CHECK: cp.async.bulk.tensor.5d.shared::cta.global.im2col
    ttng.async_tma_copy_global_to_local %desc[%coord, %coord, %coord, %coord, %coord] offsets = [%offset, %offset, %offset] %buf, %barrier, %pred : !ttng.tensordesc_im2col<32x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @global_proxy_fence
  tt.func @global_proxy_fence() {
    // CHECK: nvvm.fence.proxy <async.shared>, space = <cta>
    // CHECK-NOT: llvm.call @__triton_gsan_fence_async_global
    // CHECK: nvvm.fence.proxy <async.global>
    // CHECK: llvm.call @__triton_gsan_fence_async_global({{.*}}) : (!llvm.ptr, i32, i32, i32, !llvm.ptr, i32) -> ()
    ttng.fence_async_shared {bCluster = false}
    ttng.fence_async_global
    tt.return
  }
}

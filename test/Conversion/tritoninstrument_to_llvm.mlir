// RUN: triton-opt %s -split-input-file --allocate-shared-memory --convert-triton-gpu-to-llvm | FileCheck %s --dump-input-context 20 --implicit-check-not=tti.
// RUN: split-file %s %t
// RUN: triton-opt %t/region-simplification.mlir --convert-nv-gpu-to-llvm | FileCheck %s --check-prefix=MERGED
// RUN: triton-opt %t/region-simplification.mlir --convert-nv-gpu-to-llvm=consan | FileCheck %s --check-prefix=NORMAL
// RUN: triton-opt %t/region-simplification.mlir --convert-triton-gpu-to-llvm | FileCheck %s --check-prefix=MERGED
// RUN: triton-opt %t/region-simplification.mlir --convert-triton-gpu-to-llvm=consan | FileCheck %s --check-prefix=NORMAL
// RUN: triton-opt %t/region-simplification.mlir --pass-pipeline='builtin.module(llvm.func(canonicalize-llvm-ir))' | FileCheck %s --check-prefix=MERGED
// RUN: triton-opt %t/region-simplification.mlir --pass-pipeline='builtin.module(llvm.func(canonicalize-llvm-ir{consan}))' | FileCheck %s --check-prefix=NORMAL
// RUN: triton-opt %t/lock-acquire.mlir --allocate-shared-memory --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_90 -mattr=+ptx83 | FileCheck %s --check-prefix=PTX

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK: global internal constant @tensor_constant_1([34359738368, 68719476736]) {addr_space = 0 : i32} : !llvm.array<2 x i64>
// CHECK: global internal constant @tensor_constant_0([0, 42]) {addr_space = 0 : i32} : !llvm.array<2 x i64>

// CHECK-LABEL: @experimental_buffer_descriptors_tmem
// CHECK-DAG: llvm.mlir.constant(4294967295 : i64) : i64
tt.func private @experimental_buffer_descriptors_tmem() -> tensor<2xi64, #blocked> {
  %result = tti.experimental_buffer_descriptors [0, 42], [8, 16], tensor_mem : tensor<2xi64, #blocked>
  tt.return %result : tensor<2xi64, #blocked>
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK: global internal constant @tensor_constant_1([17179869184, 51539607552])
// CHECK: global internal constant @tensor_constant_0([0, 42])

// CHECK-LABEL: @experimental_buffer_descriptors_shared
// CHECK-DAG: llvm.mlir.constant(16777215 : i64) : i64
tt.func private @experimental_buffer_descriptors_shared() -> tensor<2xi64, #blocked> {
  %result = tti.experimental_buffer_descriptors [0, 42], [4, 12], shared_mem : tensor<2xi64, #blocked>
  tt.return %result : tensor<2xi64, #blocked>
}
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @experimental_assert_uniform(
// CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32)
// CHECK: %[[RAW_TID:.*]] = nvvm.read.ptx.sreg.tid.x
// CHECK: %[[TID:.*]] = llvm.and %[[RAW_TID]], %{{.*}} : i32
// CHECK: %[[NOT_THREAD_ZERO:.*]] = llvm.icmp "ne" %[[TID]], %[[ZERO]] : i32
// CHECK: %[[CONDITION:.*]] = llvm.or %[[NOT_THREAD_ZERO]], %arg0 : i1
// CHECK: llvm.cond_br
// CHECK: llvm.call @__assertfail
// CHECK-NOT: llvm.cond_br
// CHECK: llvm.return
tt.func private @experimental_assert_uniform(%arg0: i1) {
  tti.experimental_assert_uniform %arg0, "uniform assertion"
  tt.return
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @experimental_lock_acquire
// CHECK: %[[CAS:.*]] = llvm.cmpxchg {{.*}} syncscope("device") acquire acquire
// CHECK: %[[ACQUIRED:.*]] = llvm.extractvalue %[[CAS]][1]
// CHECK: llvm.cond_br %[[ACQUIRED]],
// CHECK: nvvm.barrier
tt.func private @experimental_lock_acquire(
  %lock: !tt.ptr<i32>,
  %pred: i1
) {
  tti.experimental_lock_acquire %lock, %pred : !tt.ptr<i32>
  tt.return
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @experimental_lock_release
// CHECK: nvvm.barrier
// CHECK: atom.global.release.gpu.exch.b32
tt.func private @experimental_lock_release(
  %lock: !tt.ptr<i32>,
  %pred: i1
) {
  tti.experimental_lock_release %lock, %pred : !tt.ptr<i32>
  tt.return
}
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @uncontended_lock
// CHECK-NOT: cmpxchg
// CHECK: nvvm.barrier
// CHECK: llvm.cond_br
// CHECK: nvvm.barrier
// CHECK-NOT: atom.global.release
// CHECK: llvm.return
tt.func private @uncontended_lock(%lock: !tt.ptr<i32>, %pred: i1) {
  tti.experimental_lock_acquire %lock, %pred {uncontended} : !tt.ptr<i32>
  tti.experimental_lock_release %lock, %pred {uncontended} : !tt.ptr<i32>
  tt.return
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @experimental_memdesc_to_i32
// CHECK:  llvm.ptrtoint %{{.*}} : !llvm.ptr<3> to i32
tt.func private @experimental_memdesc_to_i32(
  %memdesc: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
) -> i32 {
  %result = tti.experimental_memdesc_to_i32 %memdesc : !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
  tt.return %result : i32
}
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @experimental_pointer_memdesc_to_i32
// CHECK-DAG: %[[POINTER_BYTES:.*]] = llvm.mlir.constant(8 : i32) : i32
// CHECK: llvm.mul {{.*}}, %[[POINTER_BYTES]] : i32
tt.func private @experimental_pointer_memdesc_to_i32(
  %memdesc: !ttg.memdesc<4x!tt.ptr<i32>, #shared, #smem, mutable>
) -> i32 {
  %result = tti.experimental_memdesc_to_i32 %memdesc : !ttg.memdesc<4x!tt.ptr<i32>, #shared, #smem, mutable>
  tt.return %result : i32
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
// CHECK-LABEL: @experimental_memory_offset_to_i32_shared
// CHECK-DAG: %[[OFFSET:.*]] = llvm.mlir.constant(42 : i32)
// CHECK-DAG: %[[MASK:.*]] = llvm.mlir.constant(16777215 : i32)
// CHECK: %[[BASE:.*]] = llvm.ptrtoint %arg0 : !llvm.ptr<3> to i32
// CHECK: %[[ADDRESS:.*]] = llvm.add %[[BASE]], %[[OFFSET]] : i32
// CHECK: llvm.and %[[ADDRESS]], %[[MASK]] : i32
tt.func private @experimental_memory_offset_to_i32_shared() -> i32 {
  %result = tti.experimental_memory_offset_to_i32 42, shared_mem
  tt.return %result : i32
}

// CHECK-LABEL: @experimental_memory_offset_to_i32_tensor
// CHECK-DAG: %[[OFFSET:.*]] = llvm.mlir.constant(65539 : i32)
// CHECK: %[[BASE_PTR:.*]] = nvg.tensor_memory_base
// CHECK: %[[BASE:.*]] = llvm.ptrtoint %[[BASE_PTR]] : !llvm.ptr<6> to i32
// CHECK: llvm.add %[[BASE]], %[[OFFSET]] : i32
tt.func private @experimental_memory_offset_to_i32_tensor() -> i32 {
  %result = tti.experimental_memory_offset_to_i32 65539, tensor_mem
  tt.return %result : i32
}
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @experimental_fpsan_embed
// CHECK-NOT: tti.experimental_fpsan_embed
// CHECK: %[[RAW:.*]] = llvm.bitcast %arg0 : f32 to i32
// CHECK-NOT: llvm.inline_asm
// CHECK: llvm.mul %[[RAW]],
// CHECK: llvm.xor
tt.func private @experimental_fpsan_embed(%arg0: f32) -> i32 {
  %0 = tti.experimental_fpsan_embed %arg0 : (f32) -> i32
  tt.return %0 : i32
}
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @experimental_fpsan_unembed
// CHECK-NOT: tti.experimental_fpsan_unembed
// CHECK: llvm.mul %arg0,
// CHECK: llvm.xor
// CHECK: llvm.bitcast %{{.*}} : i32 to f32
tt.func private @experimental_fpsan_unembed(%arg0: i32) -> f32 {
  %0 = tti.experimental_fpsan_unembed %arg0 : (i32) -> f32
  tt.return %0 : f32
}
}

// -----

#tile = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @load_shared_tile
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xi16>
  tt.func private @load_shared_tile(%i: i32, %j: i32) -> tensor<16x32xi16, #tile> {
    %src = ttg.local_alloc : () -> !ttg.memdesc<128x64xi16, #shared, #ttg.shared_memory, mutable>
    %tile = tti.experimental_local_load_tile %src[%i, %j] : !ttg.memdesc<128x64xi16, #shared, #ttg.shared_memory, mutable> -> tensor<16x32xi16, #tile>
    tt.return %tile : tensor<16x32xi16, #tile>
  }
}

// -----

#local_gather_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 1]]}>
#local_gather_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
// CHECK-LABEL: @experimental_local_gather
// CHECK: nvvm.mapa
// CHECK: llvm.load {{.*}} : !llvm.ptr<7> -> i32
tt.func private @experimental_local_gather(%out: !tt.ptr<i32>) {
  %src = ttg.local_alloc {allocation.offset = [0 : i32, 256 : i32]} : () -> !ttg.memdesc<2x32xi32, #local_gather_shared, #ttg.shared_memory, mutable>
  %idx = arith.constant dense<0> : tensor<2x32xi32, #local_gather_blocked>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %g = tti.experimental_local_gather %src[%idx] offsets = [%c1, %c0] {axis = 0 : i32} : !ttg.memdesc<2x32xi32, #local_gather_shared, #ttg.shared_memory, mutable>, tensor<2x32xi32, #local_gather_blocked> -> tensor<2x32xi32, #local_gather_blocked>
  %ptrs = tt.splat %out : !tt.ptr<i32> -> tensor<2x32x!tt.ptr<i32>, #local_gather_blocked>
  %offs = arith.constant dense<0> : tensor<2x32xi32, #local_gather_blocked>
  %out_ptrs = tt.addptr %ptrs, %offs : tensor<2x32x!tt.ptr<i32>, #local_gather_blocked>, tensor<2x32xi32, #local_gather_blocked>
  tt.store %out_ptrs, %g : tensor<2x32x!tt.ptr<i32>, #local_gather_blocked>
  tt.return
}
}

// -----

//--- lock-acquire.mlir

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @lock_acquire
  // CHECK: llvm.cmpxchg {{.*}} syncscope("block") acquire acquire
  // PTX-LABEL: .visible .entry lock_acquire(
  // PTX: atom.acquire.cta.global.cas.b32
  // PTX: bar.sync
  // PTX: atom.global.release.cta.exch.b32
  tt.func public @lock_acquire(%lock: !tt.ptr<i32>, %pred: i1) {
    tti.experimental_lock_acquire %lock, %pred {ctaLocal} : !tt.ptr<i32>
    tti.experimental_lock_release %lock, %pred {ctaLocal} : !tt.ptr<i32>
    tt.return
  }
}

// -----

//--- region-simplification.mlir
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  // MERGED-LABEL: llvm.func @repeated_blocks
  // MERGED: llvm.store
  // MERGED-NOT: llvm.store
  // NORMAL-LABEL: llvm.func @repeated_blocks
  // NORMAL-COUNT-2: llvm.store
  llvm.func @repeated_blocks(%pred: i1, %ptr: !llvm.ptr, %val: i32) {
    llvm.cond_br %pred, ^left, ^right
  ^left:
    llvm.store %val, %ptr : i32, !llvm.ptr
    llvm.return
  ^right:
    llvm.store %val, %ptr : i32, !llvm.ptr
    llvm.return
  }
}

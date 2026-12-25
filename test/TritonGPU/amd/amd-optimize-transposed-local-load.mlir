// RUN: triton-opt %s -split-input-file --tritonamdgpu-optimize-transposed-local-load | FileCheck %s
// RUN: triton-opt %s -split-input-file --tritonamdgpu-optimize-transposed-local-load --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s --check-prefix=LLVM

// The transpose of a row-major tile is written back row-major: give the
// local_load a layout that ds_load_tr16_b128 produces and whose transpose has
// 8 contiguous bf16 per thread along the destination rows.

// CHECK: #[[$LOAD:.*]] = #ttg.linear<{register = {{\[\[}}1, 0], [2, 0], [4, 0]{{.*}}lane = {{\[\[}}0, 1], [0, 2], [0, 4]
// CHECK-LABEL: @transpose_to_local_alloc
// CHECK: %[[LD:.*]] = ttg.local_load %{{.*}} -> tensor<64x64xbf16, #[[$LOAD]]>
// CHECK: %[[TR:.*]] = tt.trans %[[LD]] {order = array<i32: 1, 0>}
// CHECK: ttg.local_alloc %[[TR]]
// LLVM-LABEL: @transpose_to_local_alloc
// LLVM-COUNT-4: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"
// LLVM-NOT: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"
// LLVM-COUNT-4: llvm.store {{.*}} : vector<8xbf16>
// LLVM-NOT: llvm.store {{.*}} : vector<1xbf16>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @transpose_to_local_alloc(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) -> !ttg.memdesc<64x64xbf16, #shared, #smem> {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #blocked1>
    %2 = ttg.local_alloc %1 : (tensor<64x64xbf16, #blocked1>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    tt.return %2 : !ttg.memdesc<64x64xbf16, #shared, #smem>
  }
}

// -----

// Same for a local_store into an existing buffer, with a non-square tile.

// CHECK-LABEL: @transpose_to_local_store
// CHECK: %[[LD:.*]] = ttg.local_load %{{.*}} -> tensor<128x64xf16, #linear>
// CHECK: %[[TR:.*]] = tt.trans %[[LD]]
// CHECK: ttg.local_store %[[TR]], %{{.*}} : tensor<64x128xf16, #linear1>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @transpose_to_local_store(%src: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, %dst: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>) {
    %0 = ttg.local_load %src : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #blocked>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<128x64xf16, #blocked> -> tensor<64x128xf16, #blocked1>
    ttg.local_store %1, %dst : tensor<64x128xf16, #blocked1> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// The destination is column-major, so the transpose keeps the source's
// contiguous dimension contiguous: nothing to do.

// CHECK-LABEL: @no_transpose_through_shared
// CHECK: ttg.local_load %{{.*}} -> tensor<64x64xbf16, #blocked{{[0-9]*}}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @no_transpose_through_shared(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) -> !ttg.memdesc<64x64xbf16, #shared1, #smem> {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #blocked1>
    %2 = ttg.local_alloc %1 : (tensor<64x64xbf16, #blocked1>) -> !ttg.memdesc<64x64xbf16, #shared1, #smem>
    tt.return %2 : !ttg.memdesc<64x64xbf16, #shared1, #smem>
  }
}

// -----

// The transpose feeds a register computation, not a shared memory store.

// CHECK-LABEL: @transpose_to_registers
// CHECK: ttg.local_load %{{.*}} -> tensor<64x64xbf16, #blocked{{[0-9]*}}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @transpose_to_registers(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) -> tensor<64x64xbf16, #blocked1> {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #blocked1>
    %2 = arith.addf %1, %1 : tensor<64x64xbf16, #blocked1>
    tt.return %2 : tensor<64x64xbf16, #blocked1>
  }
}

// -----

// No transposing LDS load for 32-bit elements.

// CHECK-LABEL: @transpose_f32
// CHECK: ttg.local_load %{{.*}} -> tensor<64x64xf32, #blocked{{[0-9]*}}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @transpose_f32(%src: !ttg.memdesc<64x64xf32, #shared, #smem, mutable>) -> !ttg.memdesc<64x64xf32, #shared, #smem> {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> tensor<64x64xf32, #blocked>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #blocked1>
    %2 = ttg.local_alloc %1 : (tensor<64x64xf32, #blocked1>) -> !ttg.memdesc<64x64xf32, #shared, #smem>
    tt.return %2 : !ttg.memdesc<64x64xf32, #shared, #smem>
  }
}

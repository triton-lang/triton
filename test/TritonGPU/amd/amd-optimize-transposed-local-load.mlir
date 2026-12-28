// RUN: triton-opt %s -split-input-file --tritonamdgpu-optimize-transposed-local-load | FileCheck %s
// RUN: triton-opt %s -split-input-file --tritonamdgpu-optimize-transposed-local-load --tritongpu-remove-layout-conversions | FileCheck %s --check-prefix=RLC
// RUN: triton-opt %s -split-input-file --tritonamdgpu-optimize-transposed-local-load --tritongpu-remove-layout-conversions --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s --check-prefix=LLVM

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

// The transposed value is returned in registers instead of being stored.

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

// -----

// Element-wise ops between the transpose and the shared memory store take the
// new layout too. Their constant operands are converted to it, and
// RemoveLayoutConversions recreates them in the new layout.

// CHECK-LABEL: @transpose_elementwise_to_local_alloc
// CHECK: %[[LD:.*]] = ttg.local_load %{{.*}} -> tensor<64x64xbf16, #linear>
// CHECK: %[[TR:.*]] = tt.trans %[[LD]] {{.*}} -> tensor<64x64xbf16, #[[$T:linear1]]>
// CHECK: %[[C0:.*]] = ttg.convert_layout %{{.*}} -> tensor<64x64xbf16, #[[$T]]>
// CHECK: %[[MUL:.*]] = arith.mulf %[[TR]], %[[C0]] : tensor<64x64xbf16, #[[$T]]>
// CHECK: %[[C1:.*]] = ttg.convert_layout %{{.*}} -> tensor<64x64xbf16, #[[$T]]>
// CHECK: %[[ADD:.*]] = arith.addf %[[MUL]], %[[C1]] : tensor<64x64xbf16, #[[$T]]>
// CHECK: ttg.local_alloc %[[ADD]]
// RLC-LABEL: @transpose_elementwise_to_local_alloc
// RLC-NOT: ttg.convert_layout
// RLC: tt.return
// LLVM-LABEL: @transpose_elementwise_to_local_alloc
// LLVM-COUNT-4: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"
// LLVM-NOT: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"
// LLVM-COUNT-4: llvm.store {{.*}} : vector<8xbf16>, !llvm.ptr<3>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @transpose_elementwise_to_local_alloc(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) -> !ttg.memdesc<64x64xbf16, #shared, #smem> {
    %cst = arith.constant dense<2.000000e+00> : tensor<64x64xbf16, #blocked1>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<64x64xbf16, #blocked1>
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #blocked1>
    %2 = arith.mulf %1, %cst : tensor<64x64xbf16, #blocked1>
    %3 = arith.addf %2, %cst_0 : tensor<64x64xbf16, #blocked1>
    %4 = ttg.local_alloc %3 : (tensor<64x64xbf16, #blocked1>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    tt.return %4 : !ttg.memdesc<64x64xbf16, #shared, #smem>
  }
}

// -----

// A global store whose threads already store 8 contiguous bf16 along the
// rows: the store and its pointers take the new layout.

// CHECK-LABEL: @transpose_to_global_store
// CHECK: %[[LD:.*]] = ttg.local_load %{{.*}} -> tensor<64x64xbf16, #linear>
// CHECK: %[[TR:.*]] = tt.trans %[[LD]] {{.*}} -> tensor<64x64xbf16, #[[$T:linear1]]>
// CHECK: %[[PTR:.*]] = ttg.convert_layout %{{.*}} -> tensor<64x64x!tt.ptr<bf16>, #[[$T]]>
// CHECK: tt.store %[[PTR]], %[[TR]] : tensor<64x64x!tt.ptr<bf16>, #[[$T]]>
// RLC-LABEL: @transpose_to_global_store
// RLC-NOT: ttg.convert_layout
// RLC: tt.store %{{.*}} : tensor<64x64x!tt.ptr<bf16>, #linear1>
// LLVM-LABEL: @transpose_to_global_store
// LLVM-COUNT-4: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"
// LLVM-NOT: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"
// LLVM-COUNT-4: llvm.store {{.*}} : vector<8xbf16>, !llvm.ptr<1>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @transpose_to_global_store(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>, %y: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %ld: i32 {tt.divisibility = 16 : i32}) {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked1>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked1> -> tensor<64x64xbf16, #blocked>
    %rows = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %r2 = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %lds = tt.splat %ld : i32 -> tensor<64x1xi32, #blocked>
    %r3 = arith.muli %r2, %lds : tensor<64x1xi32, #blocked>
    %c2 = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %rb = tt.broadcast %r3 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %cb = tt.broadcast %c2 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %offs = arith.addi %rb, %cb : tensor<64x64xi32, #blocked>
    %base = tt.splat %y : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #blocked>
    %ptrs = tt.addptr %base, %offs : tensor<64x64x!tt.ptr<bf16>, #blocked>, tensor<64x64xi32, #blocked>
    tt.store %ptrs, %1 : tensor<64x64x!tt.ptr<bf16>, #blocked>
    tt.return
  }
}

// -----

// The transposed value is multiplied by a tensor loaded from global memory
// before the global store. The global load, the element-wise ops and the
// store all take the new layout, with no conversion left between them.

// CHECK-LABEL: @transpose_mul_global_load_to_global_store
// CHECK: ttg.local_load %{{.*}} -> tensor<64x64xbf16, #linear>
// CHECK: tt.load %{{.*}} : tensor<64x64x!tt.ptr<bf16>, #[[$T:linear1]]>
// CHECK: arith.mulf %{{.*}} : tensor<64x64xf32, #[[$T]]>
// CHECK: tt.store %{{.*}} : tensor<64x64x!tt.ptr<bf16>, #[[$T]]>
// RLC-LABEL: @transpose_mul_global_load_to_global_store
// RLC-NOT: ttg.convert_layout
// RLC: tt.store %{{.*}} : tensor<64x64x!tt.ptr<bf16>, #linear1>
// LLVM-LABEL: @transpose_mul_global_load_to_global_store
// LLVM-COUNT-4: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"
// LLVM-NOT: llvm.call_intrinsic "llvm.amdgcn.ds.load.tr16.b128"
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @transpose_mul_global_load_to_global_store(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>, %z: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %y: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %ld: i32 {tt.divisibility = 16 : i32}) {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked1>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked1> -> tensor<64x64xbf16, #blocked>
    %rows = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %r2 = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %lds = tt.splat %ld : i32 -> tensor<64x1xi32, #blocked>
    %r3 = arith.muli %r2, %lds : tensor<64x1xi32, #blocked>
    %c2 = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %rb = tt.broadcast %r3 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %cb = tt.broadcast %c2 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %offs = arith.addi %rb, %cb : tensor<64x64xi32, #blocked>
    %zbase = tt.splat %z : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #blocked>
    %zptrs = tt.addptr %zbase, %offs : tensor<64x64x!tt.ptr<bf16>, #blocked>, tensor<64x64xi32, #blocked>
    %zv = tt.load %zptrs : tensor<64x64x!tt.ptr<bf16>, #blocked>
    %tf = arith.extf %1 : tensor<64x64xbf16, #blocked> to tensor<64x64xf32, #blocked>
    %zf = arith.extf %zv : tensor<64x64xbf16, #blocked> to tensor<64x64xf32, #blocked>
    %prod = arith.mulf %tf, %zf : tensor<64x64xf32, #blocked>
    %out = arith.truncf %prod : tensor<64x64xf32, #blocked> to tensor<64x64xbf16, #blocked>
    %ybase = tt.splat %y : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #blocked>
    %yptrs = tt.addptr %ybase, %offs : tensor<64x64x!tt.ptr<bf16>, #blocked>, tensor<64x64xi32, #blocked>
    tt.store %yptrs, %out : tensor<64x64x!tt.ptr<bf16>, #blocked>
    tt.return
  }
}

// -----

// Each thread stores a single element to global memory, so a vector per
// thread in the new layout would spread every store over more cache lines:
// nothing to do.

// CHECK-LABEL: @transpose_to_narrow_global_store
// CHECK: ttg.local_load %{{.*}} -> tensor<64x64xbf16, #blocked{{[0-9]*}}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @transpose_to_narrow_global_store(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>, %y: !tt.ptr<bf16>, %ld: i32) {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked1>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked1> -> tensor<64x64xbf16, #blocked>
    %rows = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cols = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %r2 = tt.expand_dims %rows {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
    %lds = tt.splat %ld : i32 -> tensor<64x1xi32, #blocked>
    %r3 = arith.muli %r2, %lds : tensor<64x1xi32, #blocked>
    %c2 = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %rb = tt.broadcast %r3 : tensor<64x1xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %cb = tt.broadcast %c2 : tensor<1x64xi32, #blocked> -> tensor<64x64xi32, #blocked>
    %offs = arith.addi %rb, %cb : tensor<64x64xi32, #blocked>
    %base = tt.splat %y : !tt.ptr<bf16> -> tensor<64x64x!tt.ptr<bf16>, #blocked>
    %ptrs = tt.addptr %base, %offs : tensor<64x64x!tt.ptr<bf16>, #blocked>, tensor<64x64xi32, #blocked>
    tt.store %ptrs, %1 : tensor<64x64x!tt.ptr<bf16>, #blocked>
    tt.return
  }
}

// -----

// On gfx950 (wave64) the transposing LDS load is ds_read_b64_tr_b16, which
// reads 4 contiguous bf16 per lane: the first 2 lane bases go along the source
// buffer's contiguous dimension. The lowering of this layout is checked in
// test/Conversion/amd/ds_transpose.mlir.

// CHECK: #[[$LOAD950:.*]] = #ttg.linear<{register = {{\[\[}}1, 0], [2, 0], [4, 0], [0, 32]], lane = {{\[\[}}0, 1], [0, 2], [8, 0], [16, 0], [32, 0], [0, 4]], warp = {{\[\[}}0, 8], [0, 16]]
// CHECK-LABEL: @transpose_to_local_alloc_gfx950
// CHECK: %[[LD:.*]] = ttg.local_load %{{.*}} -> tensor<64x64xbf16, #[[$LOAD950]]>
// CHECK: %[[TR:.*]] = tt.trans %[[LD]] {order = array<i32: 1, 0>}
// CHECK: ttg.local_alloc %[[TR]]
// LLVM-LABEL: @transpose_to_local_alloc_gfx950
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @transpose_to_local_alloc_gfx950(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) -> !ttg.memdesc<64x64xbf16, #shared, #smem> {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #blocked1>
    %2 = ttg.local_alloc %1 : (tensor<64x64xbf16, #blocked1>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    tt.return %2 : !ttg.memdesc<64x64xbf16, #shared, #smem>
  }
}

// -----

// gfx942 has no transposing LDS load: nothing to do.

// CHECK-LABEL: @no_transposing_load_on_gfx942
// CHECK: ttg.local_load %{{.*}} -> tensor<64x64xbf16, #blocked{{[0-9]*}}>
// LLVM-LABEL: @no_transposing_load_on_gfx942
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @no_transposing_load_on_gfx942(%src: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) -> !ttg.memdesc<64x64xbf16, #shared, #smem> {
    %0 = ttg.local_load %src : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    %1 = tt.trans %0 {order = array<i32: 1, 0>} : tensor<64x64xbf16, #blocked> -> tensor<64x64xbf16, #blocked1>
    %2 = ttg.local_alloc %1 : (tensor<64x64xbf16, #blocked1>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    tt.return %2 : !ttg.memdesc<64x64xbf16, #shared, #smem>
  }
}

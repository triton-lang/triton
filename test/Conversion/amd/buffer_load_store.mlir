// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx942 | FileCheck %s --check-prefixes=CHECK,ATOMIC,CDNA,GATHER
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 | FileCheck %s --check-prefixes=CHECK,ATOMIC,CDNA,GATHER
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1100 | FileCheck %s --check-prefixes=CHECK,ATOMIC,RDNA,GATHER
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1170 | FileCheck %s --check-prefixes=CHECK,ATOMIC,RDNA,GATHER
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s --check-prefixes=GATHER

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
    // CHECK-LABEL: buffer_load
    tt.func @buffer_load(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0>{tt.divisibility=16:i32}) {
        // CHECK: %[[c_mask:.*]] = llvm.mlir.constant(true) : i1
        // CHECK: %[[offset:.*]] = llvm.select %[[c_mask]]
        // CHECK: rocdl.raw.ptr.buffer.load {{.*}}, %[[offset]], {{.*}}, {{.*}}
        %ret = amdg.buffer_load %arg0[%offset] {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.ptr<f32> -> tensor<128xf32, #blocked0>
        tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
    // CHECK-LABEL: buffer_load_mask
    tt.func @buffer_load_mask(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0> {tt.divisibility=16:i32}, %N : i32 {tt.divisibility = 16 : i32}) {
        %c256_i32 = arith.constant 256 : i32
        %0 = tt.get_program_id x : i32
        %1 = arith.muli %0, %c256_i32 : i32
        %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked0>
        %3 = tt.splat %1 : i32 -> tensor<128xi32, #blocked0>
        %4 = arith.addi %3, %2 : tensor<128xi32, #blocked0>
        %5 = tt.splat %N: i32 -> tensor<128xi32, #blocked0>
        %7 = arith.cmpi slt, %4, %5: tensor<128xi32, #blocked0>
        // CHECK: %[[mask:.*]] = llvm.extractvalue %{{.*}} : !llvm.struct<(i1, i1, i1, i1)>
        // CHECK: %[[offset:.*]] = llvm.select %[[mask]]
        // CHECK: rocdl.raw.ptr.buffer.load {{.*}}, %[[offset]]
        %ret = amdg.buffer_load %arg0[%offset], %7 stride = %c256_i32 : !tt.ptr<f32> -> tensor<128xf32, #blocked0>
        tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
    // CHECK-LABEL: buffer_load_mask_other
    tt.func @buffer_load_mask_other(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0> {tt.divisibility=16:i32}, %N : i32 {tt.divisibility = 16 : i32}) {
        %c256_i32 = arith.constant 256 : i32
        %0 = tt.get_program_id x : i32
        %1 = arith.muli %0, %c256_i32 : i32
        %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked0>
        %3 = tt.splat %1 : i32 -> tensor<128xi32, #blocked0>
        %4 = arith.addi %3, %2 : tensor<128xi32, #blocked0>
        %5 = tt.splat %N: i32 -> tensor<128xi32, #blocked0>
        %7 = arith.cmpi slt, %4, %5: tensor<128xi32, #blocked0>
        %other = arith.constant dense<0.00e+00> : tensor<128xf32, #blocked0>
        // CHECK: %[[mask:.*]] = llvm.extractvalue %{{.*}} : !llvm.struct<(i1, i1, i1, i1)>
        // CHECK: %[[offset:.*]] = llvm.select %[[mask]]
        // CHECK: rocdl.raw.ptr.buffer.load {{.*}}, %[[offset]]
        // CHECK: llvm.select
        %ret = amdg.buffer_load %arg0[%offset], %7, %other stride = %c256_i32: !tt.ptr<f32> -> tensor<128xf32, #blocked0>
        tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
    // CHECK-LABEL: buffer_store
    tt.func @buffer_store(%value : tensor<128xf32, #blocked0>, %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0>{tt.divisibility=16:i32}) {
        // CHECK: %[[mask:.*]] = llvm.mlir.constant(true) : i1
        // CHECK: %[[offset:.*]] = llvm.select %[[mask]]
        // CHECK: rocdl.raw.ptr.buffer.store {{.*}}, {{.*}}, %[[offset]], {{.*}}, {{.*}}
        %c256_i32 = arith.constant 256 : i32
        amdg.buffer_store %value, %arg0[%offset] stride = %c256_i32 {cachePolicy = #tt.cache_policy<cache_modifier = cs, eviction_policy = evict_normal>} : !tt.ptr<f32> -> tensor<128xf32, #blocked0>
        tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
    // CHECK-LABEL: buffer_store_mask
    tt.func @buffer_store_mask(%value : tensor<128xf32, #blocked0>, %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0> {tt.divisibility=16:i32}, %N : i32 {tt.divisibility = 16 : i32}) {
        %c256_i32 = arith.constant 256 : i32
        %0 = tt.get_program_id x : i32
        %1 = arith.muli %0, %c256_i32 : i32
        %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked0>
        %3 = tt.splat %1 : i32 -> tensor<128xi32, #blocked0>
        %4 = arith.addi %3, %2 : tensor<128xi32, #blocked0>
        %5 = tt.splat %N: i32 -> tensor<128xi32, #blocked0>
        %7 = arith.cmpi slt, %4, %5: tensor<128xi32, #blocked0>
        // CHECK: %[[mask0:.*]] = llvm.extractvalue %{{.*}} : !llvm.struct<(i1, i1, i1, i1)>
        // CHECK: %[[mask1:.*]] = llvm.mlir.constant(true) : i1
        // CHECK: %[[mask2:.*]] = llvm.and %[[mask1]], %[[mask0]]
        // CHECK: %[[offset:.*]] = llvm.select %[[mask2]]
        // CHECK: rocdl.raw.ptr.buffer.store {{.*}}, {{.*}}, %[[offset]]
        amdg.buffer_store %value, %arg0[%offset], %7 stride = %N : !tt.ptr<f32> -> tensor<128xf32, #blocked0>
        tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_load_store_vec4
    tt.func @buffer_load_store_vec4(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32) {
        %c256_i32 = arith.constant 256 : i32
        %0 = tt.get_program_id x : i32
        %1 = arith.muli %0, %c256_i32 : i32
        %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
        %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
        %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
        // Load 8 elements from A with two vectorized load instructions
        // CHECK-COUNT-2: rocdl.raw.ptr.buffer.load {{.*}} : vector<4xf32>
        %9 = amdg.buffer_load %arg0[%4] stride = %arg3 : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        // Load 8 elements from B with two vectorized load instructions
        // CHECK-COUNT-2: rocdl.raw.ptr.buffer.load {{.*}} : vector<4xf32>
        %10 = amdg.buffer_load %arg1[%4] stride = %arg3 : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        %11 = arith.addf %9, %10 : tensor<256xf32, #blocked0>
        // Store 8 elements into C with two vectorized store instructions
        // CHECK-COUNT-2: rocdl.raw.ptr.buffer.store {{.*}} : vector<4xf32>
        amdg.buffer_store %11, %arg2[%4] stride = %arg3 : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: buffer_load_8xf16
  tt.func public @buffer_load_8xf16(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %1 = tt.splat %arg2 : i32 -> tensor<256x64xi32, #blocked>
    %2 = tt.expand_dims %0 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
    %3 = tt.broadcast %2 : tensor<1x64xi32, #blocked> -> tensor<256x64xi32, #blocked>
    %4 = arith.addi %3, %1 : tensor<256x64xi32, #blocked>
    // Load 16 f16 elements check for correct vector size of instruction (4xi32 = 8xf16)
    // CHECK-COUNT-4: rocdl.raw.ptr.buffer.load {{.*}} : vector<4xi32>
    %5 = amdg.buffer_load %arg0[%4] : !tt.ptr<f16> -> tensor<256x64xf16, #blocked>
    // CHECK-COUNT-4: rocdl.raw.ptr.buffer.store {{.*}} : vector<4xi32>
    amdg.buffer_store %5, %arg0[%4] : !tt.ptr<f16> -> tensor<256x64xf16, #blocked>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_load_store_vec1
    tt.func @buffer_load_store_vec1(%arg0: !tt.ptr<f32> , %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32) {
        %c256_i32 = arith.constant 256 : i32
        %0 = tt.get_program_id x : i32
        %1 = arith.muli %0, %c256_i32 : i32
        %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
        %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
        %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
        %5 = tt.splat %arg3 : i32 -> tensor<256xi32, #blocked0>
        %7 = arith.cmpi slt, %4, %5: tensor<256xi32, #blocked0>
        // Load 8 elements from A with eight scalar load instructions
        // CHECK-COUNT-8: rocdl.raw.ptr.buffer.load {{.*}} : f32
        %9 = amdg.buffer_load %arg0[%4], %7 stride = %arg3 : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        // Load 8 elements from B with two scalar load instructions
        // CHECK-COUNT-8: rocdl.raw.ptr.buffer.load {{.*}} : f32
        %10 = amdg.buffer_load %arg1[%4], %7 stride = %arg3 : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        %11 = arith.addf %9, %10 : tensor<256xf32, #blocked0>
        // Store 8 elements into C with two scalar store instructions
        // CHECK-COUNT-8: rocdl.raw.ptr.buffer.store {{.*}} : f32
        amdg.buffer_store %11, %arg2[%4], %7 stride = %arg3 : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
    // CHECK-LABEL: buffer_load_store_vec2
    tt.func @buffer_load_store_vec2(%arg0: !tt.ptr<f16> {tt.divisibility = 4 : i32}, %arg1: !tt.ptr<f16>{tt.divisibility = 4 : i32}, %arg2: !tt.ptr<f16>{tt.divisibility = 4: i32}, %arg3: i32{tt.divisibility = 4: i32}) {
        %c256_i32 = arith.constant 256 : i32
        %0 = tt.get_program_id x : i32
        %1 = arith.muli %0, %c256_i32 : i32
        %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
        %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
        %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
        %5 = tt.splat %arg3 : i32 -> tensor<256xi32, #blocked0>
        %7 = arith.cmpi slt, %4, %5: tensor<256xi32, #blocked0>
        // Load 8 fp16 elements from A with four i32 scalar load instructions
        // CHECK-COUNT-4: rocdl.raw.ptr.buffer.load {{.*}} : i32
        %9 = amdg.buffer_load %arg0[%4], %7 stride = %arg3 : !tt.ptr<f16> -> tensor<256xf16, #blocked0>
        // Load 8 fp16 elements from B with four i32 scalar load instructions
        // CHECK-COUNT-4: rocdl.raw.ptr.buffer.load {{.*}} : i32
        %10 = amdg.buffer_load %arg1[%4], %7 stride = %arg3 : !tt.ptr<f16> -> tensor<256xf16, #blocked0>
        %11 = arith.addf %9, %10 : tensor<256xf16, #blocked0>
        // Store 8 fp16 elements into C with four i32 scalar store instructionss
        // CHECK-COUNT-4: rocdl.raw.ptr.buffer.store {{.*}} : i32
        amdg.buffer_store %11, %arg2[%4], %7 stride = %arg3 : !tt.ptr<f16> -> tensor<256xf16, #blocked0>
        tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
    // CHECK-LABEL: buffer_atomic
    tt.func @buffer_atomic_rmw_fadd(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset : tensor<128xi32, #blocked0>{tt.divisibility=16:i32}, %N: i32, %values : tensor<128xf32, #blocked0>, %stride: i32 {tt.divisibility=16:i32}) {
        %c128_i32 = arith.constant 128 : i32
        %0 = tt.get_program_id x : i32
        %1 = arith.muli %0, %c128_i32 : i32
        %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked0>
        %3 = tt.splat %1 : i32 -> tensor<128xi32, #blocked0>
        %4 = arith.addi %3, %2 : tensor<128xi32, #blocked0>
        %5 = tt.splat %N: i32 -> tensor<128xi32, #blocked0>
        %mask = arith.cmpi slt, %4, %5: tensor<128xi32, #blocked0>
        // CHECK: %[[mask0:.*]] = llvm.extractvalue %{{.*}} : !llvm.struct<(i1, i1, i1, i1)>
        // CDNA: %[[FLAGS:.*]] = llvm.mlir.constant(159744 : i32) : i32
        // CDNA: rocdl.make.buffer.rsrc {{.*}}, %[[FLAGS]]
        // RDNA: %[[FLAGS:.*]] = llvm.mlir.constant(822243328 : i32) : i32
        // RDNA: rocdl.make.buffer.rsrc {{.*}}, %[[FLAGS]]
        // There should be a single release fence before any atomics
        // CHECK: llvm.fence syncscope("agent") release
        // CHECK: %[[mask1:.*]] = llvm.mlir.constant(true) : i1
        // CHECK: %[[mask2:.*]] = llvm.and %[[mask1]], %[[mask0]]
        // CHECK: %[[offset:.*]] = llvm.select %[[mask2]]
        // ATOMIC-NEXT: %[[SOFFSET:.*]] = llvm.mlir.constant(0 : i32) : i32
        // ATOMIC-NEXT: %[[CPOL:.*]] = llvm.mlir.constant(0 : i32) : i32
        // ATOMIC-NEXT: %[[result:.*]] = llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fadd"({{.*}}, {{.*}}, %[[offset]], %[[SOFFSET]], %[[CPOL]]) : (f32, !llvm.ptr<8>, i32, i32, i32) -> f32
        // ATOMIC-COUNT-3: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fadd"
        // ATOMIC-NOT: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fadd"

        // We will have 4 calls to fadd, since the sizePerThread is 4. Scope/ordering instructions will be
        // generated by the lowering of llvm.fence
        %ret = amdg.buffer_atomic_rmw fadd, acq_rel, gpu, %values, %arg0[%offset], %mask stride = %stride : !tt.ptr<f32> -> tensor<128xf32, #blocked0>

        // There should be a single acquire fence after all of the atomics
        // CHECK: llvm.fence syncscope("agent") acquire
        tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_fadd_used
    tt.func @buffer_atomic_rmw_fadd_used(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offsets : tensor<32xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<32xf32, #blocked0>) -> tensor<32xf32, #blocked0> {
        // CHECK: %[[CPOL:.*]] = llvm.mlir.constant(1 : i32) : i32
        // CHECK-NEXT: %[[RESULT:.*]] = llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fadd"({{.*}}, {{.*}}, {{.*}}, {{.*}}, %[[CPOL]]) : (f32, !llvm.ptr<8>, i32, i32, i32) -> f32
        // CHECK-NOT: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fadd"
        %ret = amdg.buffer_atomic_rmw fadd, relaxed, gpu, %values, %arg0[%offsets] : !tt.ptr<f32> -> tensor<32xf32, #blocked0>
        %used = arith.addf %ret, %values : tensor<32xf32, #blocked0>
        tt.return %used : tensor<32xf32, #blocked0>
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_fadd_acquire
    // No release fence before the atomic for acquire ordering
    // CHECK-NOT: llvm.fence syncscope("agent") release
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fadd"({{.*}}) : (f32, !llvm.ptr<8>, i32, i32, i32) -> f32
    // CHECK: llvm.fence syncscope("agent") acquire
    tt.func public @buffer_atomic_rmw_fadd_acquire(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offsets : tensor<64xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<64xf32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw fadd, acquire, gpu, %values, %arg0[%offsets] : !tt.ptr<f32> -> tensor<64xf32, #blocked0>
        tt.return
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_fadd_release
    // CHECK: llvm.fence syncscope("agent") release
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fadd"({{.*}}) : (f32, !llvm.ptr<8>, i32, i32, i32) -> f32
    // No acquire fence after the atomic for release ordering
    // CHECK-NOT: llvm.fence syncscope("agent") acquire
    tt.func public @buffer_atomic_rmw_fadd_release(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offsets : tensor<64xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<64xf32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw fadd, release, gpu, %values, %arg0[%offsets] : !tt.ptr<f32> -> tensor<64xf32, #blocked0>
        tt.return
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_xchg_i32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.swap"({{.*}}) : (i32, !llvm.ptr<8>, i32, i32, i32) -> i32
    tt.func public @buffer_atomic_rmw_xchg_i32(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xi32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw exch, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
        tt.return
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // Swaps exchange an integer of the same width: the backend has no f64 buffer swap pattern.
    // CHECK-LABEL: buffer_atomic_rmw_xchg_f64
    // CHECK: %[[BITS:.*]] = llvm.bitcast %{{.*}} : vector<1xf64> to i64
    // CHECK: %[[OLD:.*]] = llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.swap"(%[[BITS]], {{.*}}) : (i64, !llvm.ptr<8>, i32, i32, i32) -> i64
    // CHECK: llvm.bitcast %[[OLD]] : i64 to vector<1xf64>
    tt.func public @buffer_atomic_rmw_xchg_f64(%arg0: !tt.ptr<f64> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xf64, #blocked0>) -> tensor<256xf64, #blocked0> {
        %ret = amdg.buffer_atomic_rmw exch, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<f64> -> tensor<256xf64, #blocked0>
        tt.return %ret : tensor<256xf64, #blocked0>
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_xchg_f32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.swap"({{.*}}) : (i32, !llvm.ptr<8>, i32, i32, i32) -> i32
    tt.func public @buffer_atomic_rmw_xchg_f32(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xf32, #blocked0>) -> tensor<256xf32, #blocked0> {
        %ret = amdg.buffer_atomic_rmw exch, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        tt.return %ret : tensor<256xf32, #blocked0>
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // Packed 16-bit swaps exchange a single i32: the backend has no v2i16/v2f16 buffer swap pattern.
    // CHECK-LABEL: buffer_atomic_rmw_xchg_f16
    // CHECK: %[[BITS:.*]] = llvm.bitcast %{{.*}} : vector<2xf16> to i32
    // CHECK: %[[OLD:.*]] = llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.swap"(%[[BITS]], {{.*}}) : (i32, !llvm.ptr<8>, i32, i32, i32) -> i32
    // CHECK: llvm.bitcast %[[OLD]] : i32 to vector<2xf16>
    tt.func public @buffer_atomic_rmw_xchg_f16(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %values : tensor<512xf16, #blocked0>) -> tensor<512xf16, #blocked0> {
        %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked0>
        %ret = amdg.buffer_atomic_rmw exch, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<f16> -> tensor<512xf16, #blocked0>
        tt.return %ret : tensor<512xf16, #blocked0>
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_fmax_f32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fmax"({{.*}}) : (f32, !llvm.ptr<8>, i32, i32, i32) -> f32
    tt.func public @buffer_atomic_rmw_fmax_f32(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xf32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw max, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        tt.return
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_fmin_f32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.fmin"({{.*}}) : (f32, !llvm.ptr<8>, i32, i32, i32) -> f32
    tt.func public @buffer_atomic_rmw_fmin_f32(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xf32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw min, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<f32> -> tensor<256xf32, #blocked0>
        tt.return
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_smax_i32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.smax"({{.*}}) : (i32, !llvm.ptr<8>, i32, i32, i32) -> i32
    tt.func public @buffer_atomic_rmw_smax_i32(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xi32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw max, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
        tt.return
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_smin_i32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.smin"({{.*}}) : (i32, !llvm.ptr<8>, i32, i32, i32) -> i32
    tt.func public @buffer_atomic_rmw_smin_i32(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xi32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw min, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
        tt.return
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_umax_i32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.umax"({{.*}}) : (i32, !llvm.ptr<8>, i32, i32, i32) -> i32
    tt.func public @buffer_atomic_rmw_umax_i32(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xi32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw umax, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
        tt.return
    }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_atomic_rmw_umin_i32
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.umin"({{.*}}) : (i32, !llvm.ptr<8>, i32, i32, i32) -> i32
    tt.func public @buffer_atomic_rmw_umin_i32(%arg0: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %offsets : tensor<256xi32, #blocked0>{tt.divisibility=16:i32}, %values : tensor<256xi32, #blocked0>) {
        %ret = amdg.buffer_atomic_rmw umin, acq_rel, gpu, %values, %arg0[%offsets] : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
        tt.return
    }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
    // CHECK-LABEL: buffer_load_layout_vectorization
    tt.func public @buffer_load_layout_vectorization(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
        %c1_i32 = arith.constant 1 : i32
        %21 = tt.splat %c1_i32 : i32 -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %22 = tt.expand_dims %21 {axis = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x16xi32, #blocked>
        %23 = tt.broadcast %22 : tensor<1x16xi32, #blocked> -> tensor<8x16xi32, #blocked>
        // Each thread has to load 8xi16
        // We expect vector size == 1 (i16) for the generated loads as sizePerThread = [1, 1]
        // CHECK-COUNT-8: rocdl.raw.ptr.buffer.load {{.*}}, {{.*}}, {{.*}}, {{.*}} : i16
        // CHECK-NOT: rocdl.raw.ptr.buffer.load
        %24 = amdg.buffer_load %arg0[%23] : !tt.ptr<f16> -> tensor<8x16xf16, #blocked>
        tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: strided_buffer_load_and_store
  tt.func public @strided_buffer_load_and_store(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    %cst = arith.constant dense<2> : tensor<1024xi32, #blocked>
    %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %1 = arith.muli %0, %cst : tensor<1024xi32, #blocked>
    // CHECK-COUNT-4: rocdl.raw.ptr.buffer.load {{.*}}, {{.*}}, {{.*}}, {{.*}} : f32
    // CHECK-NOT: rocdl.raw.ptr.buffer.load
    %2 = amdg.buffer_load %arg0[%1] : !tt.ptr<f32> -> tensor<1024xf32, #blocked>
    // CHECK-COUNT-4: rocdl.raw.ptr.buffer.store {{.*}}, {{.*}}, {{.*}}, {{.*}}, {{.*}} : f32
    // CHECK-NOT: rocdl.raw.ptr.buffer.store
    amdg.buffer_store %2, %arg1[%1] : !tt.ptr<f32> -> tensor<1024xf32, #blocked>
    tt.return
  }
}

// -----

// Explicit descriptors keep their bounds. Masked-off lanes use the size-aligned
// out-of-bounds offset, which ends past any 32-bit num_records.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: buffer_descriptor_rmw
  tt.func @buffer_descriptor_rmw(%base: !tt.ptr<i32>, %offset: tensor<64xi32, #blocked>, %value: tensor<64xi32, #blocked>, %mask: tensor<64xi1, #blocked>, %soffset: i32) {
    %bound = arith.constant -1 : i32
    // CHECK: %[[DESC:.*]] = rocdl.make.buffer.rsrc
    %desc = amdg.make_buffer_desc %base, %bound : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    // CHECK: llvm.mul
    // CHECK: llvm.select
    // CHECK-NOT: rocdl.make.buffer.rsrc
    // CHECK: llvm.call_intrinsic "llvm.amdgcn.raw.ptr.buffer.atomic.add"({{.*}}%[[DESC]]
    %old = amdg.buffer_atomic_rmw add, relaxed, gpu, %value, %desc[%offset], %mask soffset = %soffset : i32 : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: buffer_pointer_mask
  tt.func @buffer_pointer_mask(%base: !tt.ptr<f32>, %offsets: tensor<64xi32, #blocked>, %mask: tensor<64xi1, #blocked>) {
    // CHECK: %[[LOAD_OOB:.*]] = llvm.mlir.constant(-2147483648 : i32) : i32
    // CHECK: %[[LOAD_OFF:.*]] = llvm.select %{{.*}}, %{{.*}}, %[[LOAD_OOB]] : i1, i32
    // CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %[[LOAD_OFF]], %{{.*}}, 0 : f32
    %x = amdg.buffer_load %base[%offsets], %mask : !tt.ptr<f32> -> tensor<64xf32, #blocked>
    // CHECK: %[[STORE_OOB:.*]] = llvm.mlir.constant(-2147483648 : i32) : i32
    // CHECK: %[[STORE_OFF:.*]] = llvm.select %{{.*}}, %{{.*}}, %[[STORE_OOB]] : i1, i32
    // CHECK: rocdl.raw.ptr.buffer.store %{{.*}}, %{{.*}}, %[[STORE_OFF]], %{{.*}}, 0 : f32
    amdg.buffer_store %x, %base[%offsets], %mask : !tt.ptr<f32> -> tensor<64xf32, #blocked>
    tt.return
  }

  // CHECK-LABEL: buffer_descriptor_mask
  tt.func @buffer_descriptor_mask(%desc: !amdg.buffer_desc<f32>, %offsets: tensor<64xi32, #blocked>, %mask: tensor<64xi1, #blocked>) {
    // CHECK: %[[OOB:.*]] = llvm.mlir.constant(-1 : i32) : i32
    // CHECK: %[[OFF:.*]] = llvm.select %{{.*}}, %{{.*}}, %[[OOB]] : i1, i32
    // CHECK: rocdl.raw.ptr.buffer.load %{{.*}}, %[[OFF]], %{{.*}}, 0 : f32
    %x = amdg.buffer_load %desc[%offsets], %mask : !amdg.buffer_desc<f32> -> tensor<64xf32, #blocked>
    tt.return
  }
}

// -----

// The gather address depends on an index read by amdg.buffer_load. The index is
// constant over each thread's 8 elements, so the gather keeps one 8-wide load.
#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // GATHER-LABEL: buffer_load_index_gather_vec8
  tt.func @buffer_load_index_gather_vec8(%idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %src: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %cols = arith.constant dense<64> : tensor<256xi32, #blocked0>
    %stride = arith.constant dense<1024> : tensor<256xi32, #blocked0>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %row = arith.divsi %4, %cols : tensor<256xi32, #blocked0>
    %col = arith.remsi %4, %cols : tensor<256xi32, #blocked0>
    %5 = amdg.buffer_load %idx[%row] : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
    %6 = arith.muli %5, %stride : tensor<256xi32, #blocked0>
    %7 = arith.addi %col, %6 : tensor<256xi32, #blocked0>
    %8 = tt.splat %src : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %9 = tt.addptr %8, %7 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    // GATHER-NOT: llvm.load {{.*}} -> vector<1xf16>
    // GATHER: llvm.load {{.*}} -> vector<8xf16>
    // GATHER-NOT: llvm.load {{.*}} -> vector<1xf16>
    %10 = tt.load %9 : tensor<256x!tt.ptr<f16>, #blocked0>
    %11 = tt.splat %out : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %12 = tt.addptr %11, %4 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    tt.store %12, %10 : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.return
  }
}

// -----

// Same gather with an i64 index.
#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // GATHER-LABEL: buffer_load_index_gather_vec8_i64
  tt.func @buffer_load_index_gather_vec8_i64(%idx: !tt.ptr<i64> {tt.divisibility = 16 : i32}, %src: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %cols = arith.constant dense<64> : tensor<256xi32, #blocked0>
    %stride = arith.constant dense<1024> : tensor<256xi64, #blocked0>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %row = arith.divsi %4, %cols : tensor<256xi32, #blocked0>
    %col = arith.remsi %4, %cols : tensor<256xi32, #blocked0>
    %5 = amdg.buffer_load %idx[%row] : !tt.ptr<i64> -> tensor<256xi64, #blocked0>
    %6 = arith.muli %5, %stride : tensor<256xi64, #blocked0>
    %col64 = arith.extsi %col : tensor<256xi32, #blocked0> to tensor<256xi64, #blocked0>
    %7 = arith.addi %col64, %6 : tensor<256xi64, #blocked0>
    %8 = tt.splat %src : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %9 = tt.addptr %8, %7 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi64, #blocked0>
    // GATHER-NOT: llvm.load {{.*}} -> vector<1xf16>
    // GATHER: llvm.load {{.*}} -> vector<8xf16>
    // GATHER-NOT: llvm.load {{.*}} -> vector<1xf16>
    %10 = tt.load %9 : tensor<256x!tt.ptr<f16>, #blocked0>
    %11 = tt.splat %out : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %12 = tt.addptr %11, %4 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    tt.store %12, %10 : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.return
  }
}

// -----

// The index load is masked by col < 4, which is constant over runs of 4
// elements only, so each index is uniform over 4 elements: two 4-wide loads.
#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // GATHER-LABEL: buffer_load_index_gather_mask
  tt.func @buffer_load_index_gather_mask(%idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %src: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %cols = arith.constant dense<64> : tensor<256xi32, #blocked0>
    %c4 = arith.constant dense<4> : tensor<256xi32, #blocked0>
    %zero = arith.constant dense<0> : tensor<256xi32, #blocked0>
    %stride = arith.constant dense<1024> : tensor<256xi32, #blocked0>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %row = arith.divsi %4, %cols : tensor<256xi32, #blocked0>
    %col = arith.remsi %4, %cols : tensor<256xi32, #blocked0>
    %m = arith.cmpi slt, %col, %c4 : tensor<256xi32, #blocked0>
    %5 = amdg.buffer_load %idx[%row], %m, %zero : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
    %6 = arith.muli %5, %stride : tensor<256xi32, #blocked0>
    %7 = arith.addi %col, %6 : tensor<256xi32, #blocked0>
    %8 = tt.splat %src : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %9 = tt.addptr %8, %7 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    // GATHER-NOT: llvm.load {{.*}} -> vector<8xf16>
    // GATHER-COUNT-2: llvm.load {{.*}} -> vector<4xf16>
    // GATHER-NOT: llvm.load {{.*}} -> vector<8xf16>
    %10 = tt.load %9 : tensor<256x!tt.ptr<f16>, #blocked0>
    %11 = tt.splat %out : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %12 = tt.addptr %11, %4 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    tt.store %12, %10 : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.return
  }
}

// -----

// Masked-off lanes read `other`, which varies per element here, so the index is
// not uniform and the gather is not vectorized.
#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // GATHER-LABEL: buffer_load_index_gather_other
  tt.func @buffer_load_index_gather_other(%idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %src: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %m: tensor<256xi1, #blocked0> {tt.constancy = 8 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %cols = arith.constant dense<64> : tensor<256xi32, #blocked0>
    %stride = arith.constant dense<1024> : tensor<256xi32, #blocked0>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %row = arith.divsi %4, %cols : tensor<256xi32, #blocked0>
    %col = arith.remsi %4, %cols : tensor<256xi32, #blocked0>
    %5 = amdg.buffer_load %idx[%row], %m, %col : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
    %6 = arith.muli %5, %stride : tensor<256xi32, #blocked0>
    %7 = arith.addi %col, %6 : tensor<256xi32, #blocked0>
    %8 = tt.splat %src : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %9 = tt.addptr %8, %7 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    // GATHER-NOT: llvm.load {{.*}} -> vector<{{[248]}}xf16>
    // GATHER-COUNT-8: llvm.load {{.*}} -> vector<1xf16>
    // GATHER-NOT: llvm.load {{.*}} -> vector<{{[248]}}xf16>
    %10 = tt.load %9 : tensor<256x!tt.ptr<f16>, #blocked0>
    %11 = tt.splat %out : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %12 = tt.addptr %11, %4 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    tt.store %12, %10 : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.return
  }
}

// -----

// A tensor soffset is uniform across lanes but here differs between the 8
// registers of a thread (v[i, j] = idx[i + j]), so the gather is not vectorized.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // GATHER-LABEL: buffer_load_index_gather_tensor_soffset
  tt.func @buffer_load_index_gather_tensor_soffset(%idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %src: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %stride = arith.constant dense<1024> : tensor<32x8xi32, #blocked>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %rows = tt.broadcast %1 : tensor<32x1xi32, #blocked> -> tensor<32x8xi32, #blocked>
    %2 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x8xi32, #blocked>
    %cols = tt.broadcast %3 : tensor<1x8xi32, #blocked> -> tensor<32x8xi32, #blocked>
    %4 = amdg.buffer_load %idx[%rows] soffset = %cols : tensor<32x8xi32, #blocked> : !tt.ptr<i32> -> tensor<32x8xi32, #blocked>
    %5 = arith.muli %4, %stride : tensor<32x8xi32, #blocked>
    %6 = arith.addi %5, %cols : tensor<32x8xi32, #blocked>
    %7 = tt.splat %src : !tt.ptr<f16> -> tensor<32x8x!tt.ptr<f16>, #blocked>
    %8 = tt.addptr %7, %6 : tensor<32x8x!tt.ptr<f16>, #blocked>, tensor<32x8xi32, #blocked>
    // GATHER-NOT: llvm.load {{.*}} -> vector<{{[248]}}xf16>
    // GATHER-COUNT-8: llvm.load {{.*}} -> vector<1xf16>
    // GATHER-NOT: llvm.load {{.*}} -> vector<{{[248]}}xf16>
    %9 = tt.load %8 : tensor<32x8x!tt.ptr<f16>, #blocked>
    %10 = arith.muli %rows, %stride : tensor<32x8xi32, #blocked>
    %11 = arith.addi %10, %cols : tensor<32x8xi32, #blocked>
    %12 = tt.splat %out : !tt.ptr<f16> -> tensor<32x8x!tt.ptr<f16>, #blocked>
    %13 = tt.addptr %12, %11 : tensor<32x8x!tt.ptr<f16>, #blocked>, tensor<32x8xi32, #blocked>
    tt.store %13, %9 : tensor<32x8x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----

// Scatter through an index read by amdg.buffer_load: the index is constant over
// each thread's 8 elements, so the store keeps one 8-wide store.
#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // GATHER-LABEL: buffer_load_index_scatter_vec8
  tt.func @buffer_load_index_scatter_vec8(%idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %vals: tensor<256xf16, #blocked0>) {
    %c256_i32 = arith.constant 256 : i32
    %cols = arith.constant dense<64> : tensor<256xi32, #blocked0>
    %stride = arith.constant dense<1024> : tensor<256xi32, #blocked0>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %row = arith.divsi %4, %cols : tensor<256xi32, #blocked0>
    %col = arith.remsi %4, %cols : tensor<256xi32, #blocked0>
    %5 = amdg.buffer_load %idx[%row] : !tt.ptr<i32> -> tensor<256xi32, #blocked0>
    %6 = arith.muli %5, %stride : tensor<256xi32, #blocked0>
    %7 = arith.addi %col, %6 : tensor<256xi32, #blocked0>
    %8 = tt.splat %out : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %9 = tt.addptr %8, %7 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    // GATHER-NOT: llvm.store {{.*}} : vector<1xf16>
    // GATHER: llvm.store {{.*}} : vector<8xf16>
    // GATHER-NOT: llvm.store {{.*}} : vector<1xf16>
    tt.store %9, %vals : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.return
  }
}

// -----

// Scatter-add (the index_add / embedding backward shape) through an index read
// by amdg.buffer_load: pairs of elements share an index row, so the bf16 atomics
// are packed statically instead of being chosen per element at runtime.
#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // GATHER-LABEL: buffer_load_index_scatter_add_bf16
  tt.func @buffer_load_index_scatter_add_bf16(%idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %vals: tensor<512xbf16, #blocked0>) {
    %c512_i32 = arith.constant 512 : i32
    %cols = arith.constant dense<64> : tensor<512xi32, #blocked0>
    %stride = arith.constant dense<1024> : tensor<512xi32, #blocked0>
    %true = arith.constant dense<true> : tensor<512xi1, #blocked0>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c512_i32 : i32
    %2 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<512xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<512xi32, #blocked0>
    %row = arith.divsi %4, %cols : tensor<512xi32, #blocked0>
    %col = arith.remsi %4, %cols : tensor<512xi32, #blocked0>
    %5 = amdg.buffer_load %idx[%row] : !tt.ptr<i32> -> tensor<512xi32, #blocked0>
    %6 = arith.muli %5, %stride : tensor<512xi32, #blocked0>
    %7 = arith.addi %col, %6 : tensor<512xi32, #blocked0>
    %8 = tt.splat %out : !tt.ptr<bf16> -> tensor<512x!tt.ptr<bf16>, #blocked0>
    %9 = tt.addptr %8, %7 : tensor<512x!tt.ptr<bf16>, #blocked0>, tensor<512xi32, #blocked0>
    // GATHER-NOT: llvm.atomicrmw fadd {{.*}} bf16 {{.*}}
    // GATHER-COUNT-4: llvm.atomicrmw fadd {{.*}} vector<2xbf16>
    // GATHER-NOT: llvm.atomicrmw fadd
    %10 = tt.atomic_rmw fadd, relaxed, gpu, %9, %vals, %true : (tensor<512x!tt.ptr<bf16>, #blocked0>, tensor<512xbf16, #blocked0>, tensor<512xi1, #blocked0>) -> tensor<512xbf16, #blocked0>
    tt.return
  }
}

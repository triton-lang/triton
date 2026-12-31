// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 --convert-builtin-func-to-llvm | FileCheck %s
// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1251 --convert-builtin-func-to-llvm | FileCheck %s
// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250-strict --convert-builtin-func-to-llvm | FileCheck %s --check-prefix=STRICT

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load
  tt.func public @tdm_load(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant 1 : i32
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // The descriptor is built as two vectors (<4xi32> + <8xi32>) via a
    // sequence of insertelement / extractelement ops; just check the final
    // intrinsic call gets the right operand types.
    // CHECK: llvm.insertelement{{.*}} : vector<4xi32>
    // CHECK: llvm.insertelement{{.*}} : vector<8xi32>
    // The copy advances global_addr in place via a <2xi64> view of group0 (one
    // i64 add; no ptrtoint/GEP round-trip, no trunc/lshr split).
    // CHECK: llvm.bitcast{{.*}}vector<4xi32> to vector<2xi64>
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK: rocdl.s.wait.tensorcnt 0
    %3 = amdg.async_tdm_intrinsic_wait  {count = 0 : i32}
    %4 = ttg.local_load %1 : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_store
  tt.func public @tdm_store(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %2 = arith.constant dense<0.000000e+00> : tensor<64x64xf16, #blocked>
    ttg.local_store %2, %1 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // The descriptor is built as two vectors (<4xi32> + <8xi32>) via a
    // sequence of insertelement / extractelement ops; just check the final
    // intrinsic call gets the right operand types.
    // CHECK: llvm.insertelement{{.*}} : vector<4xi32>
    // CHECK: llvm.insertelement{{.*}} : vector<8xi32>
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    amdg.async_tdm_copy_local_to_global %0 from %1: !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x64xf16, #shared>
    // CHECK: rocdl.s.wait.tensorcnt 0
    %3 = amdg.async_tdm_intrinsic_wait  {count = 0 : i32}
    tt.return
  }
}

// -----

// Check that CTA offsets are computed and applied to base pointer for multi-cta layouts
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_multi_cta
  tt.func public @tdm_load_multi_cta(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant 1 : i32

    // CHECK-DAG: %[[STRIDE0:.*]] = llvm.mlir.constant(128 : i64) : i64
    // CHECK-DAG: %[[STRIDE1:.*]] = llvm.mlir.constant(1 : i32) : i32
    // CHECK: %[[STRIDE0_TRUNC:.*]] = llvm.trunc %[[STRIDE0]] : i64 to i32
    // The stride is inserted into group1 (<8 x i32>), then the CTA-offset
    // computation re-extracts it to multiply into the per-dim offset.  The
    // per-dim offsets are summed and the total feeds `getelementptr` for
    // the load.
    // CHECK: llvm.insertelement %[[STRIDE0_TRUNC]]{{.*}}: vector<8xi32>
    // CHECK: llvm.mul
    // CHECK: llvm.getelementptr
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>

    // CHECK: "llvm.amdgcn.tensor.load.to.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// Check that CTA offsets are computed and applied to base pointer for multi-cta layouts (store)
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>
#blocked_store = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_store_multi_cta
  tt.func public @tdm_store_multi_cta(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32

    // CHECK-DAG: %[[STRIDE0:.*]] = llvm.mlir.constant(128 : i64) : i64
    // CHECK-DAG: %[[STRIDE1:.*]] = llvm.mlir.constant(1 : i32) : i32
    // CHECK-DAG: rocdl.cluster.workgroup.id.x
    // CHECK-DAG: %[[STRIDE0_TRUNC:.*]] = llvm.trunc %[[STRIDE0]] : i64 to i32
    // Same as the load case above: stride is inserted into group1, then
    // re-extracted for the CTA-offset multiply, which feeds getelementptr.
    // CHECK-DAG: llvm.insertelement %[[STRIDE0_TRUNC]]{{.*}}: vector<8xi32>
    // CHECK: llvm.mul
    // CHECK: llvm.getelementptr
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    amdg.async_tdm_copy_local_to_global %0 from %1: !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x64xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1], [0, 2], [0, 0], [0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 16 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_multicast
  // STRICT-LABEL: tdm_load_multicast
  // STRICT-NOT: llvm.mlir.constant(4369 : i32)
  // STRICT: "llvm.amdgcn.tensor.load.to.lds"
  tt.func public @tdm_load_multicast(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant 1 : i32

    // Check we compute the multicast mask and used it in the second group of SGPRs (vector<8xi32>)
    // CHECK-DAG: %[[GROUP_MASK:.*]] = llvm.mlir.constant(4369 : i32) : i32
    // CHECK-DAG: %[[NON_FREE_BITS:.*]] = llvm.mlir.constant(-13 : i32) : i32
    // CHECK-DAG: %[[CTA_ID:.*]] = rocdl.cluster.workgroup.id.x
    // CHECK: %[[SHIFT_AMOUNT:.*]] = llvm.and %[[CTA_ID]], %[[NON_FREE_BITS]]
    // CHECK: %[[CTA_MASK:.*]] = llvm.shl %[[GROUP_MASK]], %[[SHIFT_AMOUNT]]
    // The multicast OR result is stamped directly into the vector<8xi32> group.
    // CHECK: %[[TMP:.*]] = llvm.or %{{.*}}, %[[CTA_MASK]]
    // CHECK: llvm.insertelement %[[TMP]]
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>


    // CHECK: "llvm.amdgcn.tensor.load.to.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0], [0, 0], [0, 0], [0, 0]]}>
#slice1 = #ttg.slice<{dim = 1, parent = #blocked1}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1], [0, 2], [0, 0], [0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 16 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_multicast
  tt.func public @tdm_gather_multicast(
    %tensorDesc: !tt.tensordesc<8x64xf16, #shared1>,
    %memDesc: !ttg.memdesc<8x64xf16, #shared1, #smem, mutable>,
    %row_indices: tensor<8xi32, #slice1>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32

    // CHECK-DAG: %[[GROUP_MASK:.*]] = llvm.mlir.constant(4369 : i32) : i32
    // CHECK-DAG: %[[NON_FREE_BITS:.*]] = llvm.mlir.constant(-13 : i32) : i32
    // CHECK-DAG: %[[CTA_ID:.*]] = rocdl.cluster.workgroup.id.x
    // CHECK: %[[SHIFT_AMOUNT:.*]] = llvm.and %[[CTA_ID]], %[[NON_FREE_BITS]]
    // CHECK: %[[CTA_MASK:.*]] = llvm.shl %[[GROUP_MASK]], %[[SHIFT_AMOUNT]]
    // CHECK: %[[G1_0_WITH_MASK:.*]] = llvm.or %{{.*}}, %[[CTA_MASK]]
    // CHECK: %[[G1_0_MASKED:.*]] = llvm.and %[[G1_0_WITH_MASK]]
    // CHECK: llvm.insertelement %[[G1_0_MASKED]]
    amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<8xi32, #slice1>, !ttg.memdesc<8x64xf16, #shared1, #smem, mutable> -> !tt.tensordesc<8x64xf16, #shared1>
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_prefetch_regular
  tt.func public @tdm_prefetch_regular(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant true
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x64xf16, #shared>

    // Non-speculative prefetches clamp each coordinate. Speculative prefetches
    // do not clamp.
    // CHECK-NOT: llvm.intr.umin{{.*}}i64
    // CHECK: llvm.intr.umin{{.*}} : (i32, i32) -> i32
    // CHECK: llvm.intr.umin{{.*}} : (i32, i32) -> i32
    // CHECK-NOT: llvm.intr.umin{{.*}}i64
    // CHECK: rocdl.global.prefetch %{{.*}}, 9 : !llvm.ptr<1>
    amdg.tdm_prefetch %0[%c_offset, %c_offset], %c_pred, speculative = false : !tt.tensordesc<64x64xf16, #shared>

    // CHECK-NOT: llvm.intr.umin
    // CHECK: rocdl.global.prefetch %{{.*}}, 8 : !llvm.ptr<1>
    amdg.tdm_prefetch %0[%c_offset, %c_offset], %c_pred, speculative = true : !tt.tensordesc<64x64xf16, #shared>
    tt.return
  }
}

// -----


#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0], [0, 0]]}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 0], [1, 0]]}>
#shared3 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 0], [0, 0]]}>
#shared4 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1], [0, 2]]}>
#shared5 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#issue1 = #ttg.linear<{register = [], lane = [[1, 0], [2, 0], [0, 0], [0, 0], [0, 0]], warp = [[4, 0], [8, 0]], block = [[32, 0], [16, 0]]}>
#issue2 = #ttg.linear<{register = [], lane = [[1, 0], [2, 0], [0, 0], [0, 0], [0, 0]], warp = [[4, 0], [8, 0]], block = [[16, 0], [32, 0]]}>
#issue3 = #ttg.linear<{register = [], lane = [[1, 0], [0, 0], [0, 0], [0, 0], [0, 0]], warp = [[2, 0], [4, 0]], block = [[8, 0], [16, 0]]}>
#issue4 = #ttg.linear<{register = [], lane = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], warp = [[0, 0], [0, 0]], block = [[1, 0], [2, 0]]}>
#issue5 = #ttg.linear<{register = [], lane = [[1, 0], [2, 0], [4, 0], [0, 0], [0, 0]], warp = [[8, 0], [16, 0]], block = [[0, 1], [32, 0]]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_prefetch_cga
  tt.func public @tdm_prefetch_cga(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 1024 : i32
    %c_stride0 = arith.constant 1024 : i64
    %c_stride1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %desc1 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x128xf16, #shared1>
    %desc2 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x128xf16, #shared2>
    %desc3 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <32x128xf16, #shared3>
    %desc4 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <4x128xf16, #shared3>
    %desc5 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x64xf16, #shared4>
    %desc6 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x256xf16, #shared4>
    // CHECK: rocdl.global.prefetch %{{.*}}, 9 : !llvm.ptr<1>
    %off1 = amdg.tdm_prefetch %desc1[%c0, %c0], %true, speculative = false returnOffsets : !tt.tensordesc<64x128xf16, #shared1> -> tensor<64x1xi64, #issue1>
    // With the peer bit first, the CTA order is the same as for four peers.
    // CHECK: rocdl.global.prefetch %{{.*}}, 9 : !llvm.ptr<1>
    %off2 = amdg.tdm_prefetch %desc2[%c0, %c0], %true, speculative = false returnOffsets : !tt.tensordesc<64x128xf16, #shared2> -> tensor<64x1xi64, #issue2>
    // CHECK: rocdl.global.prefetch %{{.*}}, 9 : !llvm.ptr<1>
    %off3 = amdg.tdm_prefetch %desc3[%c0, %c0], %true, speculative = false returnOffsets : !tt.tensordesc<32x128xf16, #shared3> -> tensor<32x1xi64, #issue3>
    // Warps that repeat the four lines prefetch the last element of the tensor.
    // CHECK: llvm.select %{{.*}}, %{{.*}}, %{{.*}} : i1, i64
    // CHECK: rocdl.global.prefetch %{{.*}}, 9 : !llvm.ptr<1>
    %off4 = amdg.tdm_prefetch %desc4[%c0, %c0], %true, speculative = false returnOffsets : !tt.tensordesc<4x128xf16, #shared3> -> tensor<4x1xi64, #issue4>
    // CHECK: rocdl.global.prefetch %{{.*}}, 9 : !llvm.ptr<1>
    %off5 = amdg.tdm_prefetch %desc5[%c0, %c0], %true, speculative = false returnOffsets : !tt.tensordesc<64x64xf16, #shared4> -> tensor<64x1xi64, #issue2>
    // CHECK: rocdl.global.prefetch %{{.*}}, 9 : !llvm.ptr<1>
    %off6 = amdg.tdm_prefetch %desc6[%c0, %c0], %true, speculative = false returnOffsets : !tt.tensordesc<64x256xf16, #shared4> -> tensor<64x2xi64, #issue5>
    %desc7 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <64x64xf16, #shared5>
    // CHECK: rocdl.global.prefetch %{{.*}}, 9 : !llvm.ptr<1>
    %off7 = amdg.tdm_prefetch %desc7[%c0, %c0], %true, speculative = false returnOffsets : !tt.tensordesc<64x64xf16, #shared5> -> tensor<64x1xi64, #issue2>
    // CHECK-NOT: rocdl.global.prefetch
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_wait_inst
  tt.func public @tdm_wait_inst() {
    // CHECK: rocdl.s.wait.tensorcnt 0
    %3 = amdg.async_tdm_intrinsic_wait  {count = 0 : i32}
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_wait_token_block_arg
  tt.func public @tdm_wait_token_block_arg(%lb: i32, %ub: i32) {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #shared, #smem, mutable>
    // CHECK: rocdl.s.wait.tensorcnt 0
    // CHECK-NOT: unrealized_conversion_cast
    %w = amdg.async_tdm_intrinsic_wait {count = 0 : i32}
    %v0 = ttg.local_load %alloc token %w : !ttg.memdesc<16x16xf16, #shared, #smem, mutable> -> tensor<16x16xf16, #blocked>
    cf.br ^bb1(%w : !ttg.async.token)
  ^bb1(%t: !ttg.async.token):
    %v = ttg.local_load %alloc token %t : !ttg.memdesc<16x16xf16, #shared, #smem, mutable> -> tensor<16x16xf16, #blocked>
    %c = arith.cmpi slt, %lb, %ub : i32
    cf.cond_br %c, ^bb1(%t : !ttg.async.token), ^bb2
  ^bb2:
    // CHECK: llvm.return
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [128, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_2d_with_padding
  tt.func public @tdm_2d_with_padding(
    %tensorDesc: !tt.tensordesc<128x64xf16>,
    %memDesc: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
  ) {
    %c0_i32 = arith.constant 0 : i32
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<128x64xf16>
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    tt.return
  }
}

// -----

#idx_parent = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1], CGALayout = [[0, 1]]}>
#idx = #ttg.slice<{dim = 0, parent = #idx_parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_scatter_multi_cta
  tt.func public @tdm_scatter_multi_cta(
    %tensorDesc: !tt.tensordesc<256x128xf16>,
    %memDesc: !ttg.memdesc<256x128xf16, #shared, #smem, mutable>,
    %row_indices: tensor<256xi32, #idx>
  ) {
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<256xi32, #idx>, !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<256x128xf16>
    // CHECK-COUNT-4: "llvm.amdgcn.tensor.store.from.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
    tt.return
  }
}

// -----

#idx_parent = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1], CGALayout = [[0, 0]]}>
#idx = #ttg.slice<{dim = 0, parent = #idx_parent}>
#shared = #ttg.padded_shared<[64:+16] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [128, 0]], block = [[0, 64]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_scatter_multi_cta_n
  tt.func public @tdm_scatter_multi_cta_n(
    %tensorDesc: !tt.tensordesc<256x128xf16>,
    %memDesc: !ttg.memdesc<256x128xf16, #shared, #smem, mutable>,
    %row_indices: tensor<256xi32, #idx>
  ) {
    // CHECK: rocdl.cluster.workgroup.id.x
    // CHECK: llvm.getelementptr
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<256xi32, #idx>, !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<256x128xf16>
    // CHECK-COUNT-8: "llvm.amdgcn.tensor.store.from.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
    tt.return
  }
}

// -----

#idx_parent = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1], CGALayout = [[0, 1], [0, 0]]}>
#idx = #ttg.slice<{dim = 0, parent = #idx_parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0], [0, 1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_scatter_multi_cta_mn
  tt.func public @tdm_scatter_multi_cta_mn(
    %tensorDesc: !tt.tensordesc<256x128xf16>,
    %memDesc: !ttg.memdesc<256x128xf16, #shared, #smem, mutable>,
    %row_indices: tensor<256xi32, #idx>
  ) {
    // CHECK: rocdl.cluster.workgroup.id.x
    // CHECK: llvm.getelementptr
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<256xi32, #idx>, !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<256x128xf16>
    // CHECK-COUNT-4: "llvm.amdgcn.tensor.store.from.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
    tt.return
  }
}

// -----

#shared_5d = #ttg.padded_shared<[16:+4] {order = [4, 3, 2, 1, 0], shape = [8, 8, 8, 16, 16]}>
#smem_5d = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_5d_with_padding
  tt.func public @tdm_5d_with_padding(
    %tensorDesc: !tt.tensordesc<8x8x8x16x16xf16>,
    %memDesc: !ttg.memdesc<8x8x8x16x16xf16, #shared_5d, #smem_5d, mutable>
  ) {
    %c0_i32 = arith.constant 0 : i32
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<8x8x8x16x16xf16, #shared_5d, #smem_5d, mutable> -> !tt.tensordesc<8x8x8x16x16xf16>
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    tt.return
  }
}

// -----

// Scatter with padded shared layout: padding interval = innermost block dim.
#idx_parent = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#idx_layout = #ttg.slice<{dim = 1, parent = #idx_parent}>
#shared_scatter_pad = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [8, 64]}>
#smem_scatter_pad = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_scatter_with_padding
  tt.func public @tdm_scatter_with_padding(
    %tensorDesc: !tt.tensordesc<8x64xf16>,
    %memDesc: !ttg.memdesc<8x64xf16, #shared_scatter_pad, #smem_scatter_pad, mutable>,
    %row_indices: tensor<8xi32, #idx_layout>
  ) {
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<8xi32, #idx_layout>, !ttg.memdesc<8x64xf16, #shared_scatter_pad, #smem_scatter_pad, mutable> -> !tt.tensordesc<8x64xf16>
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"({{.+}}) : (vector<4xi32>, vector<8xi32>, vector<4xi32>, vector<4xi32>, vector<8xi32>, i32) -> ()
    tt.return
  }
}

// -----

// Partial TDM copy: warp_used_hint = 0x0F picks K=4 active warps out of 8.
// The warp sublayout of the TDM LinearLayout is an identity over K=4 warps
// (low 2 bits of warpId drive offsets), so the free-variable mask for the
// "warp" input dim is 0b100 (bit 2 is redundant).  Predication is
// (warpId & 4) == 0, i.e. warps 0..3 are active and warps 4..7 issue a
// no-op TDM.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_warp_used_hint_predication
  tt.func public @tdm_load_warp_used_hint_predication(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 256 : i32
    %c_stride0 = arith.constant 256 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant 1 : i32
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <256x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
    // CHECK-DAG: %[[FREE_MASK:.*]] = llvm.mlir.constant(4 : i32) : i32
    // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[MASKED:.*]] = llvm.and %{{.*}}, %[[FREE_MASK]] : i32
    // CHECK: %[[IS_ACTIVE:.*]] = llvm.icmp "eq" %[[MASKED]], %[[ZERO]] : i32
    // CHECK: %[[LAYOUT_PRED:.*]] = llvm.select %[[IS_ACTIVE]], %{{.*}}, %{{.*}} : i1, i32
    // CHECK: llvm.and %{{.*}}, %[[LAYOUT_PRED]] : i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 {warp_used_hint = 15 : i32} : !tt.tensordesc<256x64xf16, #shared> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// Partial TDM copy with partitioned layout.  warp_used_hint = 0x03 selects
// K=2 active warps out of 4, matching numLogicalPieces (2) so the copy
// fits in a single TDM instruction.  The redundant warp bit is bit 1 of
// warpId (free mask = 2).
#shared_inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #shared_inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_warp_used_hint_partitioned
  tt.func public @tdm_load_warp_used_hint_partitioned(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 256 : i32
    %c_stride0 = arith.constant 256 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant 1 : i32
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <128x16xf16, #partitioned>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x16xf16, #partitioned, #smem, mutable>
    // CHECK-DAG: %[[FREE_MASK:.*]] = llvm.mlir.constant(2 : i32) : i32
    // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
    // CHECK: %[[MASKED:.*]] = llvm.and %{{.*}}, %[[FREE_MASK]] : i32
    // CHECK: llvm.icmp "eq" %[[MASKED]], %[[ZERO]] : i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 {warp_used_hint = 3 : i32} : !tt.tensordesc<128x16xf16, #partitioned> -> !ttg.memdesc<128x16xf16, #partitioned, #smem, mutable>
    tt.return
  }
}

// -----

// TDM stride slots are 48 bits wide. Verify that an i64 stride is split
// into low-32 and high-16 pieces and not silently truncated to i32.
#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_64bit_stride
  // CHECK-SAME: %{{.*}}: !llvm.ptr<1> {{.*}}, %[[STRIDE:.*]]: i64,
  tt.func public @tdm_load_64bit_stride(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                                        %stride0: i64, %shape0: i32, %shape1: i32) {
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant 1 : i32
    // CHECK: %[[HI64:.*]] = llvm.lshr %[[STRIDE]], %{{.*}} : i64
    // CHECK: %[[HI32:.*]] = llvm.trunc %[[HI64]] : i64 to i32
    // CHECK: llvm.insertelement %{{.*}}, %{{.*}} : vector<8xi32>
    %0 = tt.make_tensor_descriptor %arg0, [%shape0, %shape1], [%stride0, %c_stride1] : <f16>, <64x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// Same as above but for 3D. 4D and 5D share the logic so a test would be redundant.
#shared = #ttg.padded_shared<[16:+4] {order = [2, 1, 0], shape = [4, 16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_64bit_stride_3d
  // CHECK-SAME: %{{.*}}: !llvm.ptr<1> {{.*}}, %[[S0:.*]]: i64, %[[S1:.*]]: i64,
  tt.func public @tdm_load_64bit_stride_3d(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                                           %stride0: i64, %stride1: i64,
                                           %shape0: i32, %shape1: i32, %shape2: i32) {
    %c_stride2 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant 1 : i32
    // CHECK-DAG: llvm.lshr %[[S0]], %{{.*}} : i64
    // CHECK-DAG: llvm.lshr %[[S1]], %{{.*}} : i64
    %0 = tt.make_tensor_descriptor %arg0, [%shape0, %shape1, %shape2], [%stride0, %stride1, %c_stride2] : <f16>, <4x16x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<4x16x64xf16, #shared, #smem, mutable>
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 : !tt.tensordesc<4x16x64xf16, #shared> -> !ttg.memdesc<4x16x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// Rank-reducing padded load: 2D [1, 64] descriptor into a 1D [64] allocation.
#desc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [1, 64]}>
#alloc = #ttg.padded_shared<[64:+8] {order = [0], shape = [64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_rank_reducing_padded
  tt.func public @tdm_load_rank_reducing_padded(%arg0: !tt.ptr<i16> {tt.divisibility = 16 : i32}) {
    %c_shape0 = arith.constant 1 : i32
    %c_shape1 = arith.constant 64 : i32
    %c_stride0 = arith.constant 64 : i64
    %c_stride1 = arith.constant 1 : i64
    %c_offset = arith.constant 0 : i32
    %c_pred = arith.constant 1 : i32
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape0, %c_shape1], [%c_stride0, %c_stride1] : <i16>, <1x64xi16, #desc>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<64xi16, #alloc, #smem, mutable>
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 : !tt.tensordesc<1x64xi16, #desc> -> !ttg.memdesc<64xi16, #alloc, #smem, mutable>
    tt.return
  }
}

// -----

// Select the single pipeline buffer before a rank-reducing partial load.
#padded_desc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [1, 64]}>
#padded_alloc = #ttg.padded_shared<[64:+8] {order = [0], shape = [128]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_partial_selected_buffer
  tt.func @tdm_load_partial_selected_buffer(%desc: !tt.tensordesc<1x64xf16, #padded_desc>) {
    %c0 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x128xf16, #padded_alloc, #smem, mutable>
    %dst = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<1x128xf16, #padded_alloc, #smem, mutable> -> !ttg.memdesc<128xf16, #padded_alloc, #smem, mutable>
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %token = amdg.async_tdm_copy_global_to_local %desc into %dst : !tt.tensordesc<1x64xf16, #padded_desc> -> !ttg.memdesc<128xf16, #padded_alloc, #smem, mutable>
    tt.return
  }
}

// -----

// Selecting a buffer removes the non-unit pipeline dimension from the operand.
// Buffer 1 starts after 64 elements plus 8 padding elements, or 144 bytes.
#padded = #ttg.padded_shared<[64:+8] {order = [0], shape = [64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_selected_pipeline_buffer
  tt.func @tdm_load_selected_pipeline_buffer(%desc: !tt.tensordesc<64xf16, #padded>) {
    // CHECK-DAG: %[[INTERVAL:.*]] = llvm.mlir.constant(6 : i32)
    // CHECK-DAG: %[[PADDING:.*]] = llvm.mlir.constant(3 : i32)
    // CHECK-DAG: %[[WIDTH:.*]] = llvm.mlir.constant(64 : i32)
    // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32)
    // CHECK-DAG: %[[SMEM:.*]] = llvm.mlir.addressof @global_smem
    // CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(1 : i32)
    // CHECK: %[[OFFSET:.*]] = llvm.mul %[[ONE]], %[[WIDTH]] : i32
    // CHECK: %[[CHUNKS:.*]] = llvm.lshr %[[OFFSET]], %[[INTERVAL]] : i32
    // CHECK: %[[PAD:.*]] = llvm.shl %[[CHUNKS]], %[[PADDING]] : i32
    // CHECK: %[[PADS:.*]] = llvm.add %[[PAD]], %[[ZERO]] : i32
    // CHECK: %[[PADDED:.*]] = llvm.add %[[OFFSET]], %[[PADS]] : i32
    // CHECK: %[[BUFFER:.*]] = llvm.getelementptr %[[SMEM]][%[[PADDED]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    %c1 = arith.constant 1 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x64xf16, #padded, #smem, mutable>
    %dst = ttg.memdesc_index %alloc[%c1] : !ttg.memdesc<2x64xf16, #padded, #smem, mutable> -> !ttg.memdesc<64xf16, #padded, #smem, mutable>
    // CHECK: %[[BASE:.*]] = llvm.getelementptr %[[BUFFER]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: %[[WARP:.*]] = llvm.getelementptr %[[BASE]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: llvm.ptrtoint %[[WARP]] : !llvm.ptr<3> to i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %token = amdg.async_tdm_copy_global_to_local %desc into %dst : !tt.tensordesc<64xf16, #padded> -> !ttg.memdesc<64xf16, #padded, #smem, mutable>
    tt.return
  }
}

// -----

// Multi-chunk gather: 16 row indices lower to two TDM instructions.  Chunk 1's
// LDS address is chunk 0 + a compile-time-constant byte delta (8 rows * 64 cols
// * 2 bytes = 1024), and chunk 1 updates the group0 descriptor produced for
// chunk 0.
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_multichunk
  // CHECK-DAG: %[[DELTA:.*]] = llvm.mlir.constant(1024 : i32) : i32
  // CHECK: %[[C0:.*]] = llvm.ptrtoint %{{.*}} : !llvm.ptr<3> to i32
  // CHECK: %[[G0_C0:.*]] = llvm.insertelement %[[C0]], %{{.*}}[%{{.*}} : i32] : vector<4xi32>
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"(%[[G0_C0]],
  // CHECK: %[[G0_SEQ:.*]] = llvm.inline_asm has_side_effects {{.*}} "", "=s,0" %[[G0_C0]] : (vector<4xi32>) -> vector<4xi32>
  // CHECK: %[[C1:.*]] = llvm.add %[[C0]], %[[DELTA]] : i32
  // CHECK: %[[G0_C1:.*]] = llvm.insertelement %[[C1]], %[[G0_SEQ]][%{{.*}} : i32] : vector<4xi32>
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"(%[[G0_C1]],
  tt.func public @tdm_gather_multichunk(
    %tensorDesc: !tt.tensordesc<16x64xf16, #shared>,
    %memDesc: !ttg.memdesc<16x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<16xi32, #slice>
  ) {
    amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<16x64xf16, #shared>
    tt.return
  }
}

// -----

// Padded multi-chunk gather: the chunk delta (8 rows) is a whole number of pad
// intervals, so the byte delta carries the padding too --
// (8*64 + (8*64/64)*4) * 2 bytes = 1088 -- and chunk 1 updates the group0
// descriptor produced for chunk 0.
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#shared = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_multichunk_padded
  // CHECK-DAG: %[[DELTA:.*]] = llvm.mlir.constant(1088 : i32) : i32
  // CHECK: %[[C0:.*]] = llvm.ptrtoint %{{.*}} : !llvm.ptr<3> to i32
  // CHECK: %[[G0_C0:.*]] = llvm.insertelement %[[C0]], %{{.*}}[%{{.*}} : i32] : vector<4xi32>
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"(%[[G0_C0]],
  // CHECK: %[[G0_SEQ:.*]] = llvm.inline_asm has_side_effects {{.*}} "", "=s,0" %[[G0_C0]] : (vector<4xi32>) -> vector<4xi32>
  // CHECK: %[[C1:.*]] = llvm.add %[[C0]], %[[DELTA]] : i32
  // CHECK: %[[G0_C1:.*]] = llvm.insertelement %[[C1]], %[[G0_SEQ]][%{{.*}} : i32] : vector<4xi32>
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"(%[[G0_C1]],
  tt.func public @tdm_gather_multichunk_padded(
    %tensorDesc: !tt.tensordesc<16x64xf16, #shared>,
    %memDesc: !ttg.memdesc<16x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<16xi32, #slice>
  ) {
    amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<16x64xf16, #shared>
    tt.return
  }
}

// -----

// Row-partitioned gather: 2 partitions x 2 groups give 8-row pieces, so the 32
// i16 indices issue 4 instructions of 8 rows instead of 2 of 16.
#blocked = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_partitioned_rows
  // CHECK-COUNT-4: "llvm.amdgcn.tensor.load.to.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.load.to.lds"
  tt.func public @tdm_gather_partitioned_rows(
    %tensorDesc: !tt.tensordesc<32x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<32x64xf16, #partitioned, #smem, mutable>,
    %row_indices: tensor<32xi16, #slice>
  ) {
    amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<32xi16, #slice>, !ttg.memdesc<32x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<32x64xf16, #partitioned>
    tt.return
  }
}

// -----

// Rows split across warps: each warp gathers one 8-row piece with a single
// instruction, selecting its partition base from the warp id.
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_partitioned_rows_split
  // CHECK-DAG: %[[C3:.*]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK-DAG: %[[C8:.*]] = llvm.mlir.constant(8 : i32) : i32
  // CHECK: rocdl.wave.id
  // The partition is bit 3 of the warp's first row.
  // CHECK: %[[PBIT:.*]] = llvm.and %{{.*}}, %[[C8]] : i32
  // CHECK: llvm.lshr %[[PBIT]], %[[C3]] : i32
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.load.to.lds"
  tt.func public @tdm_gather_partitioned_rows_split(
    %tensorDesc: !tt.tensordesc<32x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<32x64xf16, #partitioned, #smem, mutable>,
    %row_indices: tensor<32xi16, #slice>
  ) {
    amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<32xi16, #slice>, !ttg.memdesc<32x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<32x64xf16, #partitioned>
    tt.return
  }
}

// -----

// Row-partitioned scatter: 8-row pieces cap the 32 i16 indices at 4
// instructions, each reading from its partition's base.
#blocked = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#inner = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [8, 64]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_scatter_partitioned_rows
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK-COUNT-4: "llvm.amdgcn.tensor.store.from.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
  tt.func public @tdm_scatter_partitioned_rows(
    %tensorDesc: !tt.tensordesc<32x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<32x64xf16, #partitioned, #smem, mutable>,
    %row_indices: tensor<32xi16, #slice>
  ) {
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<32xi16, #slice>, !ttg.memdesc<32x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<32x64xf16, #partitioned>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_large_1d
  // tile_dim0 occupies bits 31:16, so each warp encodes (65536 / 4) << 16.
  // CHECK: %[[TILE_DIM0:.*]] = llvm.mlir.constant(1073741824 : i32)
  // CHECK: llvm.or %{{.*}}, %[[TILE_DIM0]] : i32
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"
  tt.func public @tdm_large_1d(%ptr: !tt.ptr<f16>, %n: i32) {
    %c1 = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %ptr, [%n], [%c1] : <f16>, <65536xf16, #shared>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<65536xf16, #shared, #smem, mutable>
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<65536xf16, #shared> -> !ttg.memdesc<65536xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// Two column partitions let each warp encode a 1x32768 tile.
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 1, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_large_partitioned_columns
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"
  // CHECK: "llvm.amdgcn.tensor.store.from.lds"
  tt.func public @tdm_large_partitioned_columns(%ptr: !tt.ptr<i8>, %m: i32, %n: i32, %stride: i64, %i: i32, %j: i32) {
    %c1 = arith.constant 1 : i64
    %base = tt.make_tensor_descriptor %ptr, [%m, %n], [%stride, %c1] : <i8>, <2x65536xi8, #partitioned>
    %desc = amdg.update_tensor_descriptor %base add_offsets = [%i, %j] : !tt.tensordesc<2x65536xi8, #partitioned>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x65536xi8, #partitioned, #smem, mutable>
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<2x65536xi8, #partitioned> -> !ttg.memdesc<2x65536xi8, #partitioned, #smem, mutable>
    amdg.async_tdm_intrinsic_wait {count = 0 : i32}
    amdg.async_tdm_copy_local_to_global %desc from %buf : !ttg.memdesc<2x65536xi8, #partitioned, #smem, mutable> -> !tt.tensordesc<2x65536xi8, #partitioned>
    tt.return
  }
}

// -----

// Row-partitioned TDM store: each warp's 16-row tile lies in one 64-row piece,
// so one instruction per warp reads from its partition's base.
#inner = #ttg.padded_shared<[256:+16] {order = [1, 0], shape = [64, 256]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_store_partitioned_rows
  // tile_dim0 is widened to 256 + 16 = 272 (encoded as 272 << 16, i.e. 17825792), and the tensor width is
  // capped at the tile width so the padding is dropped as out of bounds.
  // CHECK-DAG: llvm.mlir.constant(17825792 : i32) : i32
  // CHECK-DAG: %[[W:.*]] = llvm.mlir.constant(256 : i32) : i32
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK: %[[LT:.*]] = llvm.icmp "ult" %[[D:.*]], %[[W]] : i32
  // CHECK: llvm.select %[[LT]], %[[D]], %[[W]] : i1, i32
  // CHECK: "llvm.amdgcn.tensor.store.from.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
  tt.func public @tdm_store_partitioned_rows(
    %tensorDesc: !tt.tensordesc<128x256xi8, #partitioned>,
    %memDesc: !ttg.memdesc<128x256xi8, #partitioned, #smem, mutable>
  ) {
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<128x256xi8, #partitioned, #smem, mutable> -> !tt.tensordesc<128x256xi8, #partitioned>
    tt.return
  }
}

// -----

// Column-partitioned TDM store: each of the 4 warps reads one 32-column piece.
#inner = #ttg.padded_shared<[32:+8] {order = [1, 0], shape = [64, 32]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 1, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_store_partitioned_cols
  // tile_dim0 = 32 + 8 = 40 (40 << 16), width capped at the 32-column piece.
  // CHECK-DAG: llvm.mlir.constant(2621440 : i32) : i32
  // CHECK-DAG: %[[W:.*]] = llvm.mlir.constant(32 : i32) : i32
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK: %[[LT:.*]] = llvm.icmp "ult" %[[D:.*]], %[[W]] : i32
  // CHECK: llvm.select %[[LT]], %[[D]], %[[W]] : i1, i32
  // CHECK: "llvm.amdgcn.tensor.store.from.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
  tt.func public @tdm_store_partitioned_cols(
    %tensorDesc: !tt.tensordesc<64x128xf16, #partitioned>,
    %memDesc: !ttg.memdesc<64x128xf16, #partitioned, #smem, mutable>
  ) {
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<64x128xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<64x128xf16, #partitioned>
    tt.return
  }
}

// -----

// Row-partitioned TDM store with 8 pieces and 4 warps: 2 instructions per warp.
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 4, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_store_partitioned_multi_instr
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK: "llvm.amdgcn.tensor.store.from.lds"
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK: "llvm.amdgcn.tensor.store.from.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
  tt.func public @tdm_store_partitioned_multi_instr(
    %tensorDesc: !tt.tensordesc<64x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<64x64xf16, #partitioned, #smem, mutable>
  ) {
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<64x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<64x64xf16, #partitioned>
    tt.return
  }
}

// -----

// Row-partitioned TDM copies with the rows split across 2 CTAs: each CTA holds
// 128 rows = 8 pieces, so 4 warps need 2 instructions per warp.
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 4, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_partitioned_multi_instr_cta_rows
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK-COUNT-2: "llvm.amdgcn.tensor.load.to.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.load.to.lds"
  tt.func public @tdm_load_partitioned_multi_instr_cta_rows(
    %tensorDesc: !tt.tensordesc<256x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<256x64xf16, #partitioned, #smem, mutable>
  ) {
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<256x64xf16, #partitioned> -> !ttg.memdesc<256x64xf16, #partitioned, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: tdm_store_partitioned_multi_instr_cta_rows
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK-COUNT-2: "llvm.amdgcn.tensor.store.from.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
  tt.func public @tdm_store_partitioned_multi_instr_cta_rows(
    %tensorDesc: !tt.tensordesc<256x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<256x64xf16, #partitioned, #smem, mutable>
  ) {
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<256x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<256x64xf16, #partitioned>
    tt.return
  }
}

// -----

// Same copies with the columns split across 2 CTAs: each CTA holds 256x32 =
// 8 pieces of 32 rows, so 4 warps need 2 instructions per warp.
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 4, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_partitioned_multi_instr_cta_cols
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK-COUNT-2: "llvm.amdgcn.tensor.load.to.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.load.to.lds"
  tt.func public @tdm_load_partitioned_multi_instr_cta_cols(
    %tensorDesc: !tt.tensordesc<256x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<256x64xf16, #partitioned, #smem, mutable>
  ) {
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<256x64xf16, #partitioned> -> !ttg.memdesc<256x64xf16, #partitioned, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: tdm_store_partitioned_multi_instr_cta_cols
  // CHECK: llvm.extractelement %{{.*}}[%{{.*}} : i32] : vector<2x!llvm.ptr<3>>
  // CHECK-COUNT-2: "llvm.amdgcn.tensor.store.from.lds"
  // CHECK-NOT: "llvm.amdgcn.tensor.store.from.lds"
  tt.func public @tdm_store_partitioned_multi_instr_cta_cols(
    %tensorDesc: !tt.tensordesc<256x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<256x64xf16, #partitioned, #smem, mutable>
  ) {
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<256x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<256x64xf16, #partitioned>
    tt.return
  }
}

// -----

// TDM block has just 4 elements. Warps 4..7 have no work and must be
// predicated off rather than handed an empty tile.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_store_1d_block_smaller_than_num_warps
  tt.func public @tdm_store_1d_block_smaller_than_num_warps(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape], [%c_stride0] : <f32>, <4xf32, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<4xf32, #shared, #smem, mutable>
    // CHECK-DAG: %[[FREE_MASK:.*]] = llvm.mlir.constant(4 : i32) : i32
    // CHECK: %[[MASKED:.*]] = llvm.and %{{.*}}, %[[FREE_MASK]] : i32
    // CHECK: %[[IS_ACTIVE:.*]] = llvm.icmp "eq" %[[MASKED]], %{{.*}} : i32
    // CHECK: llvm.select %[[IS_ACTIVE]]
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"
    amdg.async_tdm_copy_local_to_global %0 from %1 : !ttg.memdesc<4xf32, #shared, #smem, mutable> -> !tt.tensordesc<4xf32, #shared>
    tt.return
  }
}

// -----

// TDM block has just 16 (4*4) elements. Warps 16..31 have no work and must be
// predicated off rather than handed an empty tile.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_store_2d_block_smaller_than_num_warps
  tt.func public @tdm_store_2d_block_smaller_than_num_warps(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <4x4xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<4x4xf16, #shared, #smem, mutable>
    // CHECK-DAG: %[[FREE_MASK:.*]] = llvm.mlir.constant(16 : i32) : i32
    // CHECK: %[[MASKED:.*]] = llvm.and %{{.*}}, %[[FREE_MASK]] : i32
    // CHECK: %[[IS_ACTIVE:.*]] = llvm.icmp "eq" %[[MASKED]], %{{.*}} : i32
    // CHECK: llvm.select %[[IS_ACTIVE]]
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"
    amdg.async_tdm_copy_local_to_global %0 from %1 : !ttg.memdesc<4x4xf16, #shared, #smem, mutable> -> !tt.tensordesc<4x4xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#idx = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_scope_cache_policy
  tt.func public @tdm_scope_cache_policy(
    %desc: !tt.tensordesc<64x64xf16, #shared>,
    %smem: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
    %rows_desc: !tt.tensordesc<8x64xf16, #shared>,
    %rows: !ttg.memdesc<8x64xf16, #shared, #smem, mutable>,
    %idx: tensor<8xi32, #idx>
  ) {
    // CHECK-DAG: %[[LOAD_AUX:.*]] = llvm.mlir.constant(17 : i32) : i32
    // CHECK-DAG: %[[STORE_AUX:.*]] = llvm.mlir.constant(26 : i32) : i32
    // CHECK-DAG: %[[GATHER_AUX:.*]] = llvm.mlir.constant(19 : i32) : i32
    // CHECK-DAG: %[[SCATTER_AUX:.*]] = llvm.mlir.constant(24 : i32) : i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[LOAD_AUX]])
    %0 = amdg.async_tdm_copy_global_to_local %desc into %smem {scope = 1 : i32, cachePolicy = #amdg.cache_policy_gfx12<temporal = none>} : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[STORE_AUX]])
    %1 = amdg.async_tdm_copy_local_to_global %desc from %smem {scope = 3 : i32, cachePolicy = #amdg.cache_policy_gfx12<temporal = high>} : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x64xf16, #shared>
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[GATHER_AUX]])
    %2 = amdg.async_tdm_gather %rows_desc[%idx] to %rows {scope = 1 : i32, cachePolicy = #amdg.cache_policy_gfx12<temporal = last_use>} : tensor<8xi32, #idx>, !ttg.memdesc<8x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<8x64xf16, #shared>
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[SCATTER_AUX]])
    %3 = amdg.async_tdm_scatter %rows_desc[%idx] from %rows {scope = 3 : i32} : tensor<8xi32, #idx>, !ttg.memdesc<8x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<8x64xf16, #shared>
    tt.return
  }
}

// -----

// Same partial copy as tdm_load_warp_used_hint_predication, but with an
// mbarrier. Warps 4..7 keep the user's pred and get a NOP descriptor instead
// (workgroup_mask and tile_dim0 cleared), so every warp sends its arrive.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_warp_used_hint_barrier
  tt.func public @tdm_load_warp_used_hint_barrier(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>) {
    %c_shape = arith.constant 256 : i32
    %c_stride0 = arith.constant 256 : i64
    %c_stride1 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <256x64xf16, #shared>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
    // CHECK-DAG: %[[BAR_EN:.*]] = llvm.mlir.constant(262144 : i32) : i32
    // CHECK-DAG: %[[HI_MASK:.*]] = llvm.mlir.constant(-65536 : i32) : i32
    // CHECK-DAG: %[[LO_MASK:.*]] = llvm.mlir.constant(65535 : i32) : i32
    // CHECK-DAG: %[[FREE_MASK:.*]] = llvm.mlir.constant(4 : i32) : i32
    // CHECK: %[[MASKED:.*]] = llvm.and %{{.*}}, %[[FREE_MASK]] : i32
    // CHECK: %[[IS_ACTIVE:.*]] = llvm.icmp "eq" %[[MASKED]], %{{.*}} : i32
    // CHECK-NOT: llvm.select %[[IS_ACTIVE]],
    // CHECK: llvm.or %{{.*}}, %[[BAR_EN]] : i32
    // CHECK: %[[BAR_ADDR:.*]] = llvm.ptrtoint %{{.*}} : !llvm.ptr<3> to i32
    // CHECK: llvm.lshr %[[BAR_ADDR]],
    // CHECK: %[[G1_0_NOP:.*]] = llvm.and %[[G1_0:[^,]*]], %[[HI_MASK]] : i32
    // CHECK-NEXT: llvm.select %[[IS_ACTIVE]], %[[G1_0]], %[[G1_0_NOP]] : i1, i32
    // CHECK-NEXT: %[[G1_3:.*]] = llvm.extractelement %{{.*}} : vector<8xi32>
    // CHECK-NEXT: %[[G1_3_NOP:.*]] = llvm.and %[[G1_3]], %[[LO_MASK]] : i32
    // CHECK-NEXT: llvm.select %[[IS_ACTIVE]], %[[G1_3]], %[[G1_3_NOP]] : i1, i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1, barrier = %bar {warp_used_hint = 15 : i32} : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<256x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// A load may fill the start of a larger destination. The warps split the
// block's 64 rows, so each warp writes 16 full rows starting 16 * 64 = 1024
// elements after the previous one.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_partial_block
  tt.func public @tdm_load_partial_block(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 256 : i32
    %c_stride0 = arith.constant 64 : i64
    %c_stride1 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <bf16>, <64x64xbf16, #shared>
    // CHECK-DAG: %[[WARP_SHIFT:.*]] = llvm.mlir.constant(10 : i32) : i32
    // CHECK-DAG: %[[SMEM:.*]] = llvm.mlir.addressof @global_smem
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    // CHECK: %[[WARP_OFFSET:.*]] = llvm.shl %{{.*}}, %[[WARP_SHIFT]] : i32
    // CHECK: %[[OFFSET:.*]] = llvm.or disjoint %[[WARP_OFFSET]], %{{.*}} : i32
    // CHECK: %[[XOR:.*]] = llvm.xor %{{.*}}, %[[OFFSET]] : i32
    // CHECK: %[[LOAD_WARP:.*]] = llvm.getelementptr %[[SMEM]][%[[XOR]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, bf16
    // CHECK: llvm.ptrtoint %[[LOAD_WARP]] : !llvm.ptr<3> to i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %2 = amdg.async_tdm_copy_global_to_local %0 into %1 : !tt.tensordesc<64x64xbf16, #shared> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// Multi-chunk gather with an mbarrier. Warps 1..3 hold redundant indices:
// chunk 0 gives them a NULL descriptor and no barrier, while the last chunk
// keeps the user's pred, turns them into NOPs, and carries the barrier.
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_multichunk_barrier
  // CHECK-DAG: %[[BAR_EN:.*]] = llvm.mlir.constant(262144 : i32) : i32
  // CHECK-DAG: %[[BAR_CLEAR:.*]] = llvm.mlir.constant(-262145 : i32) : i32
  // CHECK-DAG: %[[MODE:.*]] = llvm.mlir.constant(-1073741824 : i32) : i32
  // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[USER_PRED:.*]] = llvm.extractelement %{{.*}}[%[[ZERO]] : i32] : vector<4xi32>
  // CHECK: %[[IS_ACTIVE:.*]] = llvm.icmp "eq" %{{.*}}, %[[ZERO]] : i32
  // CHECK: %[[PRED:.*]] = llvm.select %[[IS_ACTIVE]], %[[USER_PRED]], %[[ZERO]] : i1, i32
  // CHECK: llvm.or %[[PRED]], %[[MODE]] : i32
  // CHECK: llvm.and %{{.*}}, %[[BAR_CLEAR]] : i32
  // CHECK-NOT: llvm.or %{{.*}}, %[[BAR_EN]] : i32
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"
  // CHECK: llvm.or %[[USER_PRED]], %[[MODE]] : i32
  // CHECK-COUNT-2: llvm.select %[[IS_ACTIVE]],
  // CHECK: llvm.or %{{.*}}, %[[BAR_EN]] : i32
  // CHECK: "llvm.amdgcn.tensor.load.to.lds"
  tt.func public @tdm_gather_multichunk_barrier(
    %tensorDesc: !tt.tensordesc<16x64xf16, #shared>,
    %memDesc: !ttg.memdesc<16x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<16xi32, #slice>,
    %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>
  ) {
    %0 = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc, barrier = %bar : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !tt.tensordesc<16x64xf16, #shared>
    tt.return
  }
}

// -----

// TDM pads the per-warp offsets it adds to the base of a row subview of a
// padded layout, so the base pads the subview offset separately: for
// [64:+4], offset + ((offset >> 6) << 2).
#padded_desc = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [128, 64]}>
#padded_alloc = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [256, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_store_padded_row_subview
  tt.func public @tdm_load_store_padded_row_subview(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 256 : i32
    %c_stride0 = arith.constant 64 : i64
    %c_stride1 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <f16>, <128x64xf16, #padded_desc>
    // CHECK: %[[SMEM:.*]] = llvm.mlir.addressof @global_smem
    // CHECK-DAG: %[[INTERVAL:.*]] = llvm.mlir.constant(6 : i32) : i32
    // CHECK-DAG: %[[PADDING:.*]] = llvm.mlir.constant(2 : i32) : i32
    %1 = ttg.local_alloc : () -> !ttg.memdesc<256x64xf16, #padded_alloc, #smem, mutable>
    %2 = ttg.memdesc_subslice %1[128, 0] : !ttg.memdesc<256x64xf16, #padded_alloc, #smem, mutable> -> !ttg.memdesc<128x64xf16, #padded_alloc, #smem, mutable, 256x64>
    // CHECK: %[[LOAD_CHUNKS:.*]] = llvm.lshr %[[LOAD_OFFSET:.*]], %[[INTERVAL]] : i32
    // CHECK: %[[LOAD_PAD:.*]] = llvm.shl %[[LOAD_CHUNKS]], %[[PADDING]] : i32
    // CHECK: %[[LOAD_PADS:.*]] = llvm.add %[[LOAD_PAD]], %{{.*}} : i32
    // CHECK: %[[LOAD_PADDED:.*]] = llvm.add %[[LOAD_OFFSET]], %[[LOAD_PADS]] : i32
    // CHECK: %[[LOAD_BASE:.*]] = llvm.getelementptr %[[SMEM]][%[[LOAD_PADDED]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: %[[LOAD_WARP:.*]] = llvm.getelementptr %[[LOAD_BASE]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: llvm.ptrtoint %[[LOAD_WARP]] : !llvm.ptr<3> to i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %3 = amdg.async_tdm_copy_global_to_local %0 into %2 : !tt.tensordesc<128x64xf16, #padded_desc> -> !ttg.memdesc<128x64xf16, #padded_alloc, #smem, mutable, 256x64>
    // CHECK: %[[STORE_CHUNKS:.*]] = llvm.lshr %[[STORE_OFFSET:.*]], %[[INTERVAL]] : i32
    // CHECK: %[[STORE_PAD:.*]] = llvm.shl %[[STORE_CHUNKS]], %[[PADDING]] : i32
    // CHECK: %[[STORE_PADS:.*]] = llvm.add %[[STORE_PAD]], %{{.*}} : i32
    // CHECK: %[[STORE_PADDED:.*]] = llvm.add %[[STORE_OFFSET]], %[[STORE_PADS]] : i32
    // CHECK: %[[STORE_BASE:.*]] = llvm.getelementptr %[[SMEM]][%[[STORE_PADDED]]] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: %[[STORE_WARP:.*]] = llvm.getelementptr %[[STORE_BASE]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: llvm.ptrtoint %[[STORE_WARP]] : !llvm.ptr<3> to i32
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"
    %4 = amdg.async_tdm_copy_local_to_global %0 from %2 : !ttg.memdesc<128x64xf16, #padded_alloc, #smem, mutable, 256x64> -> !tt.tensordesc<128x64xf16, #padded_desc>
    tt.return
  }
}

// -----

// Gather and scatter address a row subview from its base, i.e. the allocation
// base advanced by the subview offset.
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_scatter_row_subview
  tt.func public @tdm_gather_scatter_row_subview(
    %tensorDesc: !tt.tensordesc<16x64xf16, #shared>,
    %row_indices: tensor<16xi32, #slice>
  ) {
    // CHECK: %[[SMEM:.*]] = llvm.mlir.addressof @global_smem
    %0 = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    %1 = ttg.memdesc_subslice %0[16, 0] : !ttg.memdesc<32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable, 32x64>
    // CHECK: %[[GATHER_BASE:.*]] = llvm.getelementptr %[[SMEM]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: %[[GATHER_ROWS:.*]] = llvm.getelementptr %[[GATHER_BASE]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: llvm.ptrtoint %[[GATHER_ROWS]] : !llvm.ptr<3> to i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %2 = amdg.async_tdm_gather %tensorDesc[%row_indices] to %1 : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable, 32x64> -> !tt.tensordesc<16x64xf16, #shared>
    // CHECK: %[[SCATTER_BASE:.*]] = llvm.getelementptr %[[SMEM]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: %[[SCATTER_ROWS:.*]] = llvm.getelementptr %[[SCATTER_BASE]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, f16
    // CHECK: llvm.ptrtoint %[[SCATTER_ROWS]] : !llvm.ptr<3> to i32
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %1 : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable, 32x64> -> !tt.tensordesc<16x64xf16, #shared>
    tt.return
  }
}

// -----

// A row subview keeps the dense layout of its shape, so TDM addresses it from
// the subview base: the per-warp LDS address must be derived from the base
// advanced by the subview offset, not from the start of the allocation.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_store_row_subview
  tt.func public @tdm_load_store_row_subview(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 256 : i32
    %c_stride0 = arith.constant 64 : i64
    %c_stride1 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] : <bf16>, <128x64xbf16, #shared>
    // CHECK: %[[SMEM:.*]] = llvm.mlir.addressof @global_smem
    %1 = ttg.local_alloc : () -> !ttg.memdesc<256x64xbf16, #shared, #smem, mutable>
    %2 = ttg.memdesc_subslice %1[128, 0] : !ttg.memdesc<256x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable, 256x64>
    // CHECK: %[[LOAD_BASE:.*]] = llvm.getelementptr %[[SMEM]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, bf16
    // CHECK: %[[LOAD_WARP:.*]] = llvm.getelementptr %[[LOAD_BASE]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, bf16
    // CHECK: llvm.ptrtoint %[[LOAD_WARP]] : !llvm.ptr<3> to i32
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"
    %3 = amdg.async_tdm_copy_global_to_local %0 into %2 : !tt.tensordesc<128x64xbf16, #shared> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable, 256x64>
    // CHECK: %[[STORE_BASE:.*]] = llvm.getelementptr %[[SMEM]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, bf16
    // CHECK: %[[STORE_WARP:.*]] = llvm.getelementptr %[[STORE_BASE]][%{{.*}}] : (!llvm.ptr<3>, i32) -> !llvm.ptr<3>, bf16
    // CHECK: llvm.ptrtoint %[[STORE_WARP]] : !llvm.ptr<3> to i32
    // CHECK: "llvm.amdgcn.tensor.store.from.lds"
    %4 = amdg.async_tdm_copy_local_to_global %0 from %2 : !ttg.memdesc<128x64xbf16, #shared, #smem, mutable, 256x64> -> !tt.tensordesc<128x64xbf16, #shared>
    tt.return
  }
}

// -----

// TDM loads into one piece of a partitioned buffer (a subslice along partitionDim) are verified against the inner
// layout and lowered as single-base copies: one instruction each, with or without warp_used_hint, fused or not.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #shared}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_one_piece_of_partitioned
  tt.func public @tdm_load_one_piece_of_partitioned(%desc: !tt.tensordesc<1x64x256xui8, #shared>) {
    %lds = ttg.local_alloc : () -> !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable>
    %p0 = ttg.memdesc_subslice %lds[0, 0, 0] : !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    %p1 = ttg.memdesc_subslice %lds[1, 0, 0] : !ttg.memdesc<2x64x256xi8, #partitioned, #smem, mutable> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    // CHECK-COUNT-3: llvm.amdgcn.tensor.load.to.lds
    // CHECK-NOT: llvm.amdgcn.tensor.load.to.lds
    // CHECK: llvm.return
    %0 = amdg.async_tdm_copy_global_to_local %desc into %p1 : !tt.tensordesc<1x64x256xui8, #shared> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    %1 = amdg.async_tdm_copy_global_to_local %desc into %p0 {warp_used_hint = 1 : i32} : !tt.tensordesc<1x64x256xui8, #shared> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    %2 = amdg.async_tdm_fused_copy_global_to_local %desc, %desc into %p0, %p1 {warp_used_hints = array<i32: 1, 2>} : !tt.tensordesc<1x64x256xui8, #shared>, !tt.tensordesc<1x64x256xui8, #shared> -> !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>, !ttg.memdesc<1x64x256xi8, #partitioned, #smem, mutable, 2x64x256>
    tt.return
  }
}

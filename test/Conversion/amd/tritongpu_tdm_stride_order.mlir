// RUN: triton-opt %s --split-input-file --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 --verify-diagnostics | FileCheck %s

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_load_nan_padding(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 128 : i32
    %c_stride0 = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    // expected-error @+2 {{Padding with non-zero in TDM is not supported on CDNA5.}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride0, %c_stride1] {padding = 2 : i32} : <f16>, <64x64xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_load_runtime_strides(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride0: i64, %stride1: i64) {
    %c_shape = arith.constant 128 : i32
    // expected-error @+2 {{last dimension must have stride 1}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%stride0, %stride1] : <f16>, <64x64xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_1x1_tensor
  tt.func public @tdm_1x1_tensor(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %stride1: i64) {
    %c_shape = arith.constant 1 : i32
    %c_stride1 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride1, %c_stride1] : <f16>, <64x64xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_wrong_stride_order(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %runtime_stride: i64) {
    %c_shape = arith.constant 128 : i32
    %c_stride1 = arith.constant 1 : i64
    // expected-error @+2 {{last dimension must have stride 1}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%c_stride1, %runtime_stride] : <f16>, <64x64xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [0, 1], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_wrong_smem_order(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %runtime_stride: i64) {
    %c_shape = arith.constant 128 : i32
    %c_stride1 = arith.constant 1 : i64
    // expected-error @+2 {{requires shared order [rank-1, rank-2, ..., 0]}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape], [%runtime_stride, %c_stride1] : <f16>, <64x64xf16, #shared>
    tt.return
  }
}

// -----

// Positive test case for 1x1x1 tensor
#shared = #ttg.padded_shared<[32:+4] {order = [0, 1, 2], shape = [1, 1, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_1x1x1
  tt.func public @tdm_1x1x1(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %c_stride1 = arith.constant 1 : i64
    %c_shape = arith.constant 1 : i32
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape, %c_shape], [%c_stride1, %c_stride1, %c_stride1] : <f16>, <1x1x1xf16, #shared>
    tt.return
  }
}

// -----

// Positive test case for Xx1x1 tensor
#shared = #ttg.padded_shared<[32:+4] {order = [0, 1, 2], shape = [1, 1, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_Xx1x1
  tt.func public @tdm_Xx1x1(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %runtime_stride: i64) {
    %c_stride1 = arith.constant 1 : i64
    %c_shape = arith.constant 1 : i32
    %c_shape2 = arith.constant 128 : i32
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape2, %c_shape, %c_shape], [%runtime_stride, %c_stride1, %c_stride1] : <f16>, <1x1x1xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [0, 1, 2], shape = [1, 1, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_1xix1(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %runtime_stride: i64) {
    %c_stride1 = arith.constant 1 : i64
    %c_shape = arith.constant 1 : i32
    %c_shape2 = arith.constant 128 : i32
    // expected-error @+2 {{requires all stride 1 dimensions to be consecutive starting from the last dimension}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape2, %c_shape], [%c_stride1, %runtime_stride, %c_stride1] : <f16>, <1x1x1xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[32:+4] {order = [0, 1, 2], shape = [1, 1, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_1xix1(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %runtime_stride: i64) {
    %c_stride1 = arith.constant 1 : i64
    %c_shape = arith.constant 1 : i32
    %c_shape2 = arith.constant 128 : i32
    // expected-error @+2 {{requires all stride 1 dimensions to be consecutive starting from the last dimension}}
    // expected-error @+1 {{failed to legalize operation}}
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape, %c_shape2], [%c_stride1, %runtime_stride, %c_stride1] : <f16>, <1x1x1xf16, #shared>
    tt.return
  }
}

// -----

// Getting the order from a layout with unit dimension might place unit dimensions at the back
// Check the we do not error out for such cases since they do not affect the physical layout anways
#shared = #ttg.padded_shared<[64:+8] {order = [3, 1, 2, 0], shape = [1, 16, 1, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_unit_block_dims
  tt.func public @tdm_unit_block_dims(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}) {
    %c_shape = arith.constant 128 : i32
    %c_stride = arith.constant 128 : i64
    %c_stride1 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c_shape, %c_shape, %c_shape, %c_shape], [%c_stride, %c_stride, %c_stride, %c_stride1] : <bf16>, <1x16x1x64xbf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [5, 4, 3, 2, 1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_descriptor_rank_too_large(%ptr: !tt.ptr<f16>) {
    %shape = arith.constant 64 : i32
    %stride = arith.constant 64 : i64
    %one = arith.constant 1 : i64
    // expected-error @+2 {{TDM supports 1D to 5D descriptors}}
    // expected-error @+1 {{failed to legalize operation}}
    %desc = tt.make_tensor_descriptor %ptr, [%shape, %shape, %shape, %shape, %shape, %shape], [%stride, %stride, %stride, %stride, %stride, %one] : <f16>, <2x2x2x2x2x2xf16, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_descriptor_boolean_element_type(%ptr: !tt.ptr<i1>) {
    %shape = arith.constant 64 : i32
    %stride = arith.constant 64 : i64
    %one = arith.constant 1 : i64
    // expected-error @+2 {{TDM requires 8-, 16-, 32-, or 64-bit elements}}
    // expected-error @+1 {{failed to legalize operation}}
    %desc = tt.make_tensor_descriptor %ptr, [%shape, %shape], [%stride, %one] : <i1>, <32x64xi1, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[1024:+8] {order = [1, 0], shape = [128, 128]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_iterated_padding
  tt.func public @tdm_load_iterated_padding(%ptr: !tt.ptr<bf16>, %height: i32) {
    %shape = arith.constant 128 : i32
    %stride = arith.constant 160 : i64
    %one = arith.constant 1 : i64
    %desc = tt.make_tensor_descriptor %ptr, [%height, %shape], [%stride, %one] : <bf16>, <128x128xbf16, #shared>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
    // 32 rows per wave, four iterations of eight rows each.
    // CHECK: llvm.mlir.constant(524288 : i32)
    // CHECK: %[[ROWS:.*]] = llvm.mlir.constant(8 : i32)
    // CHECK: %[[G1:.*]] = llvm.insertelement %[[ROWS]], {{.*}} : vector<8xi32>
    // CHECK: %[[STEP:.*]] = llvm.mlir.constant(8 : i64)
    // CHECK: %[[INC:.*]] = llvm.mul {{.*}}, %[[STEP]] : i64
    // CHECK: llvm.mlir.constant(1032 : i32)
    // CHECK: llvm.trunc %[[INC]] : i64 to i32
    // CHECK: llvm.mlir.constant(196608 : i32)
    // CHECK: %[[G2:.*]] = llvm.insertelement {{.*}} : vector<4xi32>
    // The two bounds comparisons can be emitted in either order.
    // CHECK: %[[VALID:.*]] = llvm.or {{.*}} : i32
    // CHECK-DAG: %[[NONEMPTY:.*]] = llvm.icmp "ne" %[[VALID]],
    // CHECK-DAG: %[[SHORT:.*]] = llvm.icmp "ult" %[[VALID]],
    // CHECK: %[[CROSSES:.*]] = llvm.and %[[NONEMPTY]], %[[SHORT]] : i1
    // CHECK: %[[SPLIT:.*]] = llvm.and {{.*}}, %[[CROSSES]] : i1
    // CHECK: llvm.cond_br %[[SPLIT]], ^[[TAIL:bb[0-9]+]]({{.*}}), ^[[FAST:bb[0-9]+]]
    // CHECK: ^[[FAST]]:
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"({{.*}}, %[[G1]], %[[G2]],
    // CHECK: llvm.br ^[[DONE:bb[0-9]+]]
    // A boundary wave groups complete intervals, a partial interval and
    // the zero-fill suffix separately, re-encoding the count for each run.
    // CHECK: ^[[TAIL]](%[[IDX:.*]]: i32):
    // CHECK: %[[START:.*]] = llvm.mul %[[IDX]], %[[HEIGHT:.*]] : i32
    // CHECK: %[[DIFF:.*]] = llvm.sub %[[VALID]], %[[START]] : i32
    // CHECK: %[[LEFT:.*]] = llvm.intr.smax(%[[DIFF]],
    // CHECK: %[[EMPTY:.*]] = llvm.icmp "eq" %[[LEFT]],
    // CHECK: %[[FULL:.*]] = llvm.udiv %[[VALID]], %[[HEIGHT]]
    // CHECK: %[[NEXT:.*]] = llvm.intr.umax(%[[FULL]],
    // CHECK: %[[END:.*]] = llvm.select %[[EMPTY]], %[[TOTAL:.*]], %[[NEXT]]
    // CHECK: %[[LAST:.*]] = llvm.icmp "eq" %[[END]], %[[TOTAL]]
    // CHECK: %[[LEN:.*]] = llvm.sub %[[END]], %[[IDX]]
    // CHECK: %[[COUNT:.*]] = llvm.sub %[[LEN]],
    // CHECK: %[[BITS:.*]] = llvm.shl %[[COUNT]],
    // CHECK: %[[PACKED:.*]] = llvm.or {{.*}}, %[[BITS]]
    // CHECK: %[[RUN2:.*]] = llvm.insertelement %[[PACKED]], %[[G2]]
    // CHECK: llvm.shl %[[LEFT]],
    // CHECK: llvm.mlir.constant(-262145 : i32)
    // CHECK: %[[FLAGS:.*]] = llvm.select %[[LAST]],
    // CHECK: %[[RUN1:.*]] = llvm.insertelement %[[FLAGS]],
    // CHECK: "llvm.amdgcn.tensor.load.to.lds"({{.*}}, %[[RUN1]], %[[RUN2]],
    // CHECK: llvm.cond_br %[[LAST]], ^[[DONE]], ^[[TAIL]](%[[END]] : i32)
    // CHECK-NOT: "llvm.amdgcn.tensor.load.to.lds"
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<128x128xbf16, #shared> -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[1024:+8] {order = [1, 0], shape = [32, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_partial_interval(%desc: !tt.tensordesc<32x64xf16, #shared>, %buf: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{TDM iteration requires whole rows per padding interval and whole intervals per wave}}
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<32x64xf16, #shared> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

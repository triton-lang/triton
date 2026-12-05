// RUN: triton-opt %s -split-input-file -tritonamdgpu-gsan-instrument-direct-async | FileCheck %s

// Buffer global-to-LDS copies are checked with the same address model and
// merge hints as buffer loads (see amd-gsan-instrument-buffer-ops.mlir).
// GSan checks a lane's contiguous run as one access only if the hints claim
// the in-bounds mask constant over it, which must not happen when
// num_records can cut the run: the merged check would count bytes that the
// hardware drops.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // num_records is a multiple of 16 bytes: runs of four f32 are never cut.
  // CHECK-LABEL: @desc_bound_multiple_of_run
  // CHECK: %[[INB:.+]] = arith.cmpi ule, %{{.+}}, %{{.+}} {tt.constancy = dense<4> : tensor<1xi32>}
  // CHECK: %[[ADDR:.+]] = tt.bitcast %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<256> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], false, %[[INB]]
  // CHECK-NOT: tti.experimental_gsan_tensor_access
  // CHECK: amdg.buffer_load_to_local
  tt.func @desc_bound_multiple_of_run(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %num_records: i32 {tt.divisibility = 16 : i32}, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f32> -> !amdg.buffer_desc<f32>
    %token = amdg.buffer_load_to_local %desc[%offsets] into %dst : !amdg.buffer_desc<f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }

  // num_records may end inside a run, so each element is checked on its own.
  // CHECK-LABEL: @desc_bound_may_cut_run
  // CHECK: %[[INB:.+]] = arith.cmpi ule, %{{.+}}, %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %{{.+}}, false, %[[INB]]
  tt.func @desc_bound_may_cut_run(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %num_records: i32, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f32> -> !amdg.buffer_desc<f32>
    %token = amdg.buffer_load_to_local %desc[%offsets] into %dst : !amdg.buffer_desc<f32>[tensor<256xi32, #blocked>] -> <256xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // A num_records that is a multiple of 8 never cuts an f64 element between
  // its dwords, so whole elements are checked (see
  // @amd_buffer_async_partial_dword in gsan.mlir for a bound that may).
  // CHECK-LABEL: @f64_bound_multiple_of_element
  // CHECK-NOT: tt.ptr<i32>
  // CHECK: tti.experimental_gsan_tensor_access %{{.+}}, false, %{{.+}} : tensor<128x!tt.ptr<f64>, #blocked>
  // CHECK-NOT: tti.experimental_gsan_tensor_access
  // CHECK: amdg.buffer_load_to_local
  tt.func @f64_bound_multiple_of_element(%base: !tt.ptr<f64>, %num_records: i32 {tt.divisibility = 8 : i32}, %offsets: tensor<128xi32, #blocked>, %dst: !ttg.memdesc<128xf64, #shared, #smem, mutable>) {
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f64> -> !amdg.buffer_desc<f64>
    %token = amdg.buffer_load_to_local %desc[%offsets] into %dst : !amdg.buffer_desc<f64>[tensor<128xi32, #blocked>] -> <128xf64, #shared, #smem, mutable>
    tt.return
  }

  // Sub-dword elements are bounds-checked by their issued dword: the end of
  // each element's dword, not of the element, is compared with the bound.
  // With num_records a multiple of 16 bytes, runs of eight f16 (16 bytes,
  // whole dwords) are never cut.
  // CHECK-LABEL: @f16_dword_groups
  // CHECK: %[[POS:[a-zA-Z0-9_]+]] = arith.muli
  // CHECK: %[[VOFF:[a-zA-Z0-9_]+]] = arith.muli
  // CHECK: %[[DWORD:[a-zA-Z0-9_]+]] = arith.subi %[[VOFF]], %[[POS]]
  // CHECK: %[[START:[a-zA-Z0-9_]+]] = arith.extui %[[DWORD]]
  // CHECK: %[[END:[a-zA-Z0-9_]+]] = arith.addi %[[START]], %{{.+}}
  // CHECK: %[[INB:[a-zA-Z0-9_]+]] = arith.cmpi ule, %[[END]], %{{.+}} {tt.constancy = dense<8> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %{{.+}}, false, %[[INB]] : tensor<128x!tt.ptr<f16>, #blocked>
  tt.func @f16_dword_groups(%base: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %num_records: i32 {tt.divisibility = 16 : i32}, %dst: !ttg.memdesc<128xf16, #shared, #smem, mutable>) {
    %offsets = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f16> -> !amdg.buffer_desc<f16>
    %token = amdg.buffer_load_to_local %desc[%offsets] into %dst : !amdg.buffer_desc<f16>[tensor<128xi32, #blocked>] -> <128xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// AMD direct copies retain their async tokens and check only global memory at
// issue time.  The buffer address uses independently wrapped unsigned i32
// byte offsets and descriptor bounds, so masks and OOB zero-fill do not add
// false global accesses.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx950"} {
  // CHECK-LABEL: @amd_direct_store
  // CHECK-SAME: %[[DST:[a-zA-Z0-9_]+]]: tensor<64x!tt.ptr<f32>, #blocked>
  // CHECK-SAME: %[[MASK:[a-zA-Z0-9_]+]]: tensor<64xi1, #blocked>
  tt.func @amd_direct_store(%src: !ttg.memdesc<64xf32, #shared, #smem, mutable>, %dst: tensor<64x!tt.ptr<f32>, #blocked>, %mask: tensor<64xi1, #blocked>) {
    // CHECK: tti.experimental_gsan_tensor_access %[[DST]], true, %[[MASK]]
    // CHECK: %[[TOK:[a-zA-Z0-9_]+]] = amdg.async_copy_local_to_global {{.*}}, %[[DST]] mask %[[MASK]]
    %token = amdg.async_copy_local_to_global %src, %dst mask %mask : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> tensor<64x!tt.ptr<f32>, #blocked>
    // CHECK: ttg.async_wait %[[TOK]]
    ttg.async_wait %token {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @amd_buffer_async
  // CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<f32>
  // CHECK-SAME: %[[BOUND:[a-zA-Z0-9_]+]]: i32
  // CHECK-SAME: %[[OFF:[a-zA-Z0-9_]+]]: tensor<64xi32, #blocked>
  // CHECK-SAME: %[[SOFF:[a-zA-Z0-9_]+]]: i32
  // CHECK-SAME: %[[USERMASK:[a-zA-Z0-9_]+]]: tensor<64xi1, #blocked>
  tt.func @amd_buffer_async(%base: !tt.ptr<f32>, %bound: i32, %offsets: tensor<64xi32, #blocked>, %soffset: i32, %mask: tensor<64xi1, #blocked>, %other: tensor<64xf32, #blocked>, %dst: !ttg.memdesc<64xf32, #shared, #smem, mutable>) {
    %desc = amdg.make_buffer_desc %base, %bound : !tt.ptr<f32> -> !amdg.buffer_desc<f32>
    // CHECK-DAG: %[[FOUR:[a-zA-Z0-9_]+]] = arith.constant dense<4> : tensor<64xi32
    // CHECK-DAG: %[[VOFF:[a-zA-Z0-9_]+]] = arith.muli %[[OFF]], %[[FOUR]]
    // CHECK-DAG: %[[V64:[a-zA-Z0-9_]+]] = arith.extui %[[VOFF]]
    // CHECK-DAG: %[[SFOUR:[a-zA-Z0-9_]+]] = arith.constant 4 : i32
    // CHECK-DAG: %[[SWRAP:[a-zA-Z0-9_]+]] = arith.muli %[[SOFF]], %[[SFOUR]]
    // CHECK-DAG: %[[S64:[a-zA-Z0-9_]+]] = arith.extui %[[SWRAP]]
    // CHECK-DAG: %[[SSPLAT:[a-zA-Z0-9_]+]] = tt.splat %[[S64]]
    // CHECK-DAG: %[[BYTES:[a-zA-Z0-9_]+]] = arith.addi %[[SSPLAT]], %[[V64]]
    // CHECK-DAG: %[[B64:[a-zA-Z0-9_]+]] = arith.extui %[[BOUND]]
    // CHECK-DAG: %[[BSPLAT:[a-zA-Z0-9_]+]] = tt.splat %[[B64]]
    // CHECK-DAG: %[[END:[a-zA-Z0-9_]+]] = arith.addi %[[BYTES]], {{.*}}
    // CHECK-DAG: %[[INBOUNDS:[a-zA-Z0-9_]+]] = arith.cmpi ule, %[[END]], %[[BSPLAT]]
    // CHECK-DAG: %[[ACTIVE:[a-zA-Z0-9_]+]] = arith.andi %[[USERMASK]], %[[INBOUNDS]]
    // CHECK-DAG: %[[BYTEBASE:[a-zA-Z0-9_]+]] = tt.bitcast %[[BASE]] : !tt.ptr<f32> -> !tt.ptr<i8>
    // CHECK-DAG: %[[PTRS:[a-zA-Z0-9_]+]] = tt.splat %[[BYTEBASE]]
    // CHECK-DAG: %[[ADDRS:[a-zA-Z0-9_]+]] = tt.addptr %[[PTRS]], %[[BYTES]]
    // CHECK-DAG: %[[TYPED:[a-zA-Z0-9_]+]] = tt.bitcast %[[ADDRS]]
    // CHECK: tti.experimental_gsan_tensor_access %[[TYPED]], false, %[[ACTIVE]]
    // CHECK: %[[COPY:[a-zA-Z0-9_]+]] = amdg.buffer_load_to_local {{.*}}[%[[OFF]]] mask = %[[USERMASK]] other = {{.*}} soffset = %[[SOFF]]
    %token = amdg.buffer_load_to_local %desc[%offsets] mask = %mask other = %other soffset = %soffset into %dst : !amdg.buffer_desc<f32>[tensor<64xi32, #blocked>] tensor<64xf32, #blocked> -> <64xf32, #shared, #smem, mutable>
    // CHECK: ttg.async_wait %[[COPY]]
    ttg.async_wait %token {num = 0 : i32}
    tt.return
  }
}

// -----

// A dynamic bound can cut an f64 element between its two dwords.  Only its
// in-bounds dwords should enter shadow memory; counting the whole element
// would spuriously report races past the bound in fine-grained pools.
#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx950"} {
  // CHECK-LABEL: @amd_buffer_async_partial_dword
  tt.func @amd_buffer_async_partial_dword(%base: !tt.ptr<f64>, %bound: i32, %offsets: tensor<128xi32, #blocked>, %dst: !ttg.memdesc<128xf64, #shared, #smem, mutable>) {
    %desc = amdg.make_buffer_desc %base, %bound : !tt.ptr<f64> -> !amdg.buffer_desc<f64>
    // CHECK: %[[BYTES:[a-zA-Z0-9_]+]] = arith.extui
    // CHECK: %[[FIRSTEND:[a-zA-Z0-9_]+]] = arith.addi %[[BYTES]], %[[FOUR:[a-zA-Z0-9_]+]] :
    // CHECK: %[[FIRSTMASK:[a-zA-Z0-9_]+]] = arith.cmpi ule, %[[FIRSTEND]], %[[BOUND:[a-zA-Z0-9_]+]] {
    // CHECK: %[[FIRSTADDR:[a-zA-Z0-9_]+]] = tt.addptr %{{.+}}, %[[BYTES]] :
    // CHECK: %[[FIRSTPTR:[a-zA-Z0-9_]+]] = tt.bitcast %[[FIRSTADDR]] {{.*}}-> tensor<128x!tt.ptr<i32>
    // CHECK: %[[SECONDSTART:[a-zA-Z0-9_]+]] = arith.addi %[[BYTES]], %[[FOUR]] :
    // CHECK: %[[SECONDEND:[a-zA-Z0-9_]+]] = arith.addi %[[SECONDSTART]], %[[FOUR]] :
    // CHECK: %[[SECONDMASK:[a-zA-Z0-9_]+]] = arith.cmpi ule, %[[SECONDEND]], %[[BOUND]] {
    // CHECK: %[[SECONDADDR:[a-zA-Z0-9_]+]] = tt.addptr %{{.+}}, %[[SECONDSTART]] :
    // CHECK: %[[SECONDPTR:[a-zA-Z0-9_]+]] = tt.bitcast %[[SECONDADDR]] {{.*}}-> tensor<128x!tt.ptr<i32>
    // CHECK: tti.experimental_gsan_tensor_access %[[FIRSTPTR]], false, %[[FIRSTMASK]]
    // CHECK: tti.experimental_gsan_tensor_access %[[SECONDPTR]], false, %[[SECONDMASK]]
    // CHECK-NOT: tti.experimental_gsan_tensor_access
    // CHECK: amdg.buffer_load_to_local
    %token = amdg.buffer_load_to_local %desc[%offsets] into %dst : !amdg.buffer_desc<f64>[tensor<128xi32, #blocked>] -> <128xf64, #shared, #smem, mutable>
    tt.return
  }
}

// RUN: triton-opt %s -split-input-file -tritonamdgpu-gsan-instrument -verify-diagnostics | FileCheck %s

// GSan checks AMD buffer ops on the global addresses they access; see
// GSanBufferAccess.h for the footprint rules.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Pointer base, scalar soffset, and mask: one read check under the user mask
  // and the default bound.
  // CHECK-LABEL: @load_ptr_base
  // CHECK-SAME: (%[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<f32>, %[[OFF:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>, %[[SOFF:[a-zA-Z0-9_]+]]: i32, %[[MASK:[a-zA-Z0-9_]+]]: tensor<256xi1, #blocked>)
  // CHECK-DAG: %[[FOUR:.+]] = arith.constant dense<4> : tensor<256xi32, #blocked>
  // CHECK-DAG: %[[VOFF:.+]] = arith.muli %[[OFF]], %[[FOUR]] : tensor<256xi32, #blocked>
  // CHECK-DAG: %[[VOFF64:.+]] = arith.extui %[[VOFF]] : tensor<256xi32, #blocked> to tensor<256xi64, #blocked>
  // CHECK-DAG: %[[SOFFB:.+]] = arith.muli %[[SOFF]], %{{.+}} : i32
  // CHECK-DAG: %[[SOFF64:.+]] = arith.extui %[[SOFFB]] : i32 to i64
  // CHECK-DAG: %[[SOFFT:.+]] = tt.splat %[[SOFF64]] : i64 -> tensor<256xi64, #blocked>
  // CHECK-DAG: %[[BYTES:.+]] = arith.addi %[[SOFFT]], %[[VOFF64]] : tensor<256xi64, #blocked>
  // CHECK-DAG: %[[SIZE:.+]] = arith.constant dense<4> : tensor<256xi64, #blocked>
  // CHECK-DAG: %[[END:.+]] = arith.addi %[[BYTES]], %[[SIZE]] : tensor<256xi64, #blocked>
  // CHECK-DAG: %[[BOUND:.+]] = arith.constant dense<2147483646> : tensor<256xi64, #blocked>
  // CHECK-DAG: %[[INB:.+]] = arith.cmpi ule, %[[END]], %[[BOUND]] : tensor<256xi64, #blocked>
  // CHECK-DAG: %[[EFF:.+]] = arith.andi %[[MASK]], %[[INB]] {{.*}}: tensor<256xi1, #blocked>
  // CHECK-DAG: %[[BASE8:.+]] = tt.bitcast %[[BASE]] : !tt.ptr<f32> -> !tt.ptr<i8>
  // CHECK-DAG: %[[SPLAT:.+]] = tt.splat %[[BASE8]] : !tt.ptr<i8> -> tensor<256x!tt.ptr<i8>, #blocked>
  // CHECK-DAG: %[[ADDR8:.+]] = tt.addptr %[[SPLAT]], %[[BYTES]] : tensor<256x!tt.ptr<i8>, #blocked>, tensor<256xi64, #blocked>
  // CHECK-DAG: %[[ADDR:.+]] = tt.bitcast %[[ADDR8]] {{.*}}: tensor<256x!tt.ptr<i8>, #blocked> -> tensor<256x!tt.ptr<f32>, #blocked>
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], false, %[[EFF]]
  // CHECK-NEXT: amdg.buffer_load %[[BASE]][%[[OFF]]], %[[MASK]] soffset = %[[SOFF]]
  // CHECK-NOT: tti.experimental_gsan
  tt.func @load_ptr_base(%base: !tt.ptr<f32>, %offsets: tensor<256xi32, #blocked>, %soffset: i32, %mask: tensor<256xi1, #blocked>) -> tensor<256xf32, #blocked> {
    %0 = amdg.buffer_load %base[%offsets], %mask soffset = %soffset : i32 : !tt.ptr<f32> -> tensor<256xf32, #blocked>
    tt.return %0 : tensor<256xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Descriptor with a tensor soffset and no mask: one write check bounded by
  // unsigned num_records.
  // CHECK-LABEL: @store_desc_base
  // CHECK-SAME: (%[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<f16>, %[[NUM:[a-zA-Z0-9_]+]]: i32, %[[OFF:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>, %[[SOFF:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>
  // CHECK-DAG: %[[TWO:.+]] = arith.constant dense<2> : tensor<256xi32, #blocked>
  // CHECK-DAG: %[[SOFFB:.+]] = arith.muli %[[SOFF]], %[[TWO]]
  // CHECK-DAG: %[[SOFF64:.+]] = arith.extui %[[SOFFB]]
  // CHECK-DAG: %[[BYTES:.+]] = arith.addi %[[SOFF64]], %{{.+}}
  // CHECK-DAG: %[[NUM64:.+]] = arith.extui %[[NUM]] : i32 to i64
  // CHECK-DAG: %[[BOUND:.+]] = tt.splat %[[NUM64]] : i64 -> tensor<256xi64, #blocked>
  // CHECK-DAG: %[[INB:.+]] = arith.cmpi ule, %{{.+}}, %[[BOUND]]
  // CHECK-DAG: %[[ADDR:.+]] = tt.bitcast %{{.+}} {{.*}}: tensor<256x!tt.ptr<i8>, #blocked> -> tensor<256x!tt.ptr<f16>, #blocked>
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], true, %[[INB]]
  // CHECK-NEXT: amdg.buffer_store
  tt.func @store_desc_base(%base: !tt.ptr<f16>, %num_records: i32, %offsets: tensor<256xi32, #blocked>, %soffset: tensor<256xi32, #blocked>, %value: tensor<256xf16, #blocked>) {
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f16> -> !amdg.buffer_desc<f16>
    amdg.buffer_store %value, %desc[%offsets] soffset = %soffset : tensor<256xi32, #blocked> : !amdg.buffer_desc<f16> -> tensor<256xf16, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // num_records not known to be a multiple of 8 can cut an 8-byte element, so
  // each dword is checked separately.
  // CHECK-LABEL: @load_f64_partial_bound
  // CHECK: %[[EIGHT:[a-zA-Z0-9_]+]] = arith.constant dense<8> : tensor<64xi32, #blocked>
  // CHECK: %[[VOFF:[a-zA-Z0-9_]+]] = arith.muli %{{.+}}, %[[EIGHT]]
  // CHECK: %[[BYTES:[a-zA-Z0-9_]+]] = arith.extui %[[VOFF]]
  // CHECK: %[[END0:[a-zA-Z0-9_]+]] = arith.addi %[[BYTES]], %[[FOUR:[a-zA-Z0-9_]+]] :
  // CHECK: %[[INB0:[a-zA-Z0-9_]+]] = arith.cmpi ule, %[[END0]], %[[BOUND:[a-zA-Z0-9_]+]] {tt.constancy = dense<1> : tensor<1xi32>}
  // CHECK: %[[ADDR0:[a-zA-Z0-9_]+]] = tt.addptr %{{.+}}, %[[BYTES]] :
  // CHECK: %[[PTR0:[a-zA-Z0-9_]+]] = tt.bitcast %[[ADDR0]] {{.*}}-> tensor<64x!tt.ptr<i32>, #blocked>
  // CHECK: %[[START1:[a-zA-Z0-9_]+]] = arith.addi %[[BYTES]], %[[FOUR]] :
  // CHECK: %[[END1:[a-zA-Z0-9_]+]] = arith.addi %[[START1]], %[[FOUR]] :
  // CHECK: %[[INB1:[a-zA-Z0-9_]+]] = arith.cmpi ule, %[[END1]], %[[BOUND]] {tt.constancy = dense<1> : tensor<1xi32>}
  // CHECK: %[[ADDR1:[a-zA-Z0-9_]+]] = tt.addptr %{{.+}}, %[[START1]] :
  // CHECK: %[[PTR1:[a-zA-Z0-9_]+]] = tt.bitcast %[[ADDR1]] {{.*}}-> tensor<64x!tt.ptr<i32>, #blocked>
  // CHECK: tti.experimental_gsan_tensor_access %[[PTR0]], false, %[[INB0]]
  // CHECK: tti.experimental_gsan_tensor_access %[[PTR1]], false, %[[INB1]]
  // CHECK-NOT: tti.experimental_gsan_tensor_access
  // CHECK: amdg.buffer_load
  tt.func @load_f64_partial_bound(%base: !tt.ptr<f64>, %num_records: i32, %offsets: tensor<64xi32, #blocked>) -> tensor<64xf64, #blocked> {
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f64> -> !amdg.buffer_desc<f64>
    %0 = amdg.buffer_load %desc[%offsets] : !amdg.buffer_desc<f64> -> tensor<64xf64, #blocked>
    tt.return %0 : tensor<64xf64, #blocked>
  }

  // A multiple-of-8 num_records, or a pointer base, never cuts an element, so
  // it is checked whole.
  // CHECK-LABEL: @load_f64_bound_multiple_of_element
  // CHECK-NOT: tt.ptr<i32>
  // CHECK: tti.experimental_gsan_tensor_access %{{.+}}, false, %{{.+}} : tensor<64x!tt.ptr<f64>, #blocked>
  // CHECK-NOT: tti.experimental_gsan_tensor_access
  // CHECK: amdg.buffer_load
  tt.func @load_f64_bound_multiple_of_element(%base: !tt.ptr<f64>, %num_records: i32 {tt.divisibility = 8 : i32}, %offsets: tensor<64xi32, #blocked>) -> tensor<64xf64, #blocked> {
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f64> -> !amdg.buffer_desc<f64>
    %0 = amdg.buffer_load %desc[%offsets] : !amdg.buffer_desc<f64> -> tensor<64xf64, #blocked>
    tt.return %0 : tensor<64xf64, #blocked>
  }

  // CHECK-LABEL: @store_f64_ptr_base
  // CHECK-NOT: tt.ptr<i32>
  // CHECK: tti.experimental_gsan_tensor_access %{{.+}}, true, %{{.+}} : tensor<64x!tt.ptr<f64>, #blocked>
  // CHECK-NOT: tti.experimental_gsan_tensor_access
  // CHECK: amdg.buffer_store
  tt.func @store_f64_ptr_base(%base: !tt.ptr<f64>, %offsets: tensor<64xi32, #blocked>, %value: tensor<64xf64, #blocked>) {
    amdg.buffer_store %value, %base[%offsets] : !tt.ptr<f64> -> tensor<64xf64, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Hints from operands: contiguity 256, divisibility 16, mask constancy 8.
  // Without a user mask, a pointer base's in-bounds mask is constant per run.
  // CHECK-LABEL: @load_store_hints
  // CHECK: %[[EFF:.+]] = arith.andi %{{.+}}, %{{.+}} {tt.constancy = dense<8> : tensor<1xi32>}
  // CHECK: %[[ADDR:.+]] = tt.bitcast %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<256> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], false, %[[EFF]]
  // CHECK: amdg.buffer_load
  // CHECK: %[[INB:.+]] = arith.cmpi ule, %{{.+}}, %{{.+}} {tt.constancy = dense<256> : tensor<1xi32>}
  // CHECK: %[[SADDR:.+]] = tt.bitcast %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<256> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %[[SADDR]], true, %[[INB]]
  tt.func @load_store_hints(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 8 : i32}) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %soffset = arith.constant 64 : i32
    %bound = tt.splat %n : i32 -> tensor<256xi32, #blocked>
    %mask = arith.cmpi slt, %offsets, %bound : tensor<256xi32, #blocked>
    %0 = amdg.buffer_load %base[%offsets], %mask soffset = %soffset : i32 : !tt.ptr<f32> -> tensor<256xf32, #blocked>
    amdg.buffer_store %0, %base[%offsets] : !tt.ptr<f32> -> tensor<256xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Mask constancy needs run start and num_records both multiples of the run
  // length; otherwise it is 1. Contiguity does not depend on the bound.

  // num_records is a multiple of 16 bytes: runs of four f32 are never cut.
  // CHECK-LABEL: @desc_bound_multiple_of_run
  // CHECK: %[[INB:.+]] = arith.cmpi ule, %{{.+}}, %{{.+}} {tt.constancy = dense<4> : tensor<1xi32>}
  // CHECK: %[[ADDR:.+]] = tt.bitcast %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<256> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], false, %[[INB]]
  tt.func @desc_bound_multiple_of_run(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %num_records: i32 {tt.divisibility = 16 : i32}) -> tensor<256xf32, #blocked> {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f32> -> !amdg.buffer_desc<f32>
    %0 = amdg.buffer_load %desc[%offsets] : !amdg.buffer_desc<f32> -> tensor<256xf32, #blocked>
    tt.return %0 : tensor<256xf32, #blocked>
  }

  // num_records may end inside a run of four f32.
  // CHECK-LABEL: @desc_bound_may_cut_run
  // CHECK: %[[INB:.+]] = arith.cmpi ule, %{{.+}}, %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>}
  // CHECK: %[[ADDR:.+]] = tt.bitcast %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<256> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], true, %[[INB]]
  tt.func @desc_bound_may_cut_run(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %num_records: i32, %value: tensor<256xf32, #blocked>) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f32> -> !amdg.buffer_desc<f32>
    amdg.buffer_store %value, %desc[%offsets] : !amdg.buffer_desc<f32> -> tensor<256xf32, #blocked>
    tt.return
  }

  // num_records is a multiple of 16 bytes, but a one-element soffset shifts
  // each run of four f32 off that alignment, so the bound can still cut it.
  // CHECK-LABEL: @desc_bound_unaligned_soffset
  // CHECK: %[[INB:.+]] = arith.cmpi ule, %{{.+}}, %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>}
  // CHECK: %[[ADDR:.+]] = tt.bitcast %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<256> : tensor<1xi32>, tt.divisibility = dense<4> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], false, %[[INB]]
  tt.func @desc_bound_unaligned_soffset(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %num_records: i32 {tt.divisibility = 16 : i32}) -> tensor<256xf32, #blocked> {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %soffset = arith.constant 1 : i32
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<f32> -> !amdg.buffer_desc<f32>
    %0 = amdg.buffer_load %desc[%offsets] soffset = %soffset : i32 : !amdg.buffer_desc<f32> -> tensor<256xf32, #blocked>
    tt.return %0 : tensor<256xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // voffset wraps at 2^32 (elements -2 and -1 are out of bounds), so
  // contiguity is limited to runs of 2.
  // CHECK-LABEL: @wrapping_offsets
  // CHECK: %[[INB:.+]] = arith.cmpi ule, %{{.+}}, %{{.+}} {tt.constancy = dense<2> : tensor<1xi32>}
  // CHECK: %[[ADDR:.+]] = tt.bitcast %{{.+}} {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<2> : tensor<1xi32>, tt.divisibility = dense<8> : tensor<1xi32>}
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], false, %[[INB]]
  tt.func @wrapping_offsets(%base: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<256xf32, #blocked> {
    %range = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %two = arith.constant dense<2> : tensor<256xi32, #blocked>
    %offsets = arith.subi %range, %two : tensor<256xi32, #blocked>
    %0 = amdg.buffer_load %base[%offsets] : !tt.ptr<f32> -> tensor<256xf32, #blocked>
    tt.return %0 : tensor<256xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Buffer atomics become GSan atomics on the reconstructed addresses;
  // dropped lanes' results are selected to zero.
  // CHECK-LABEL: @atomic_rmw
  // CHECK-SAME: (%[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<f32>, %[[OFF:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>, %[[VAL:[a-zA-Z0-9_]+]]: tensor<256xf32, #blocked>, %[[MASK:[a-zA-Z0-9_]+]]: tensor<256xi1, #blocked>)
  // CHECK: %[[INB:.+]] = arith.cmpi ule
  // CHECK: %[[EFF:.+]] = arith.andi %[[MASK]], %[[INB]]
  // CHECK: %[[ADDR:.+]] = tt.bitcast %{{.+}} : tensor<256x!tt.ptr<i8>, #blocked> -> tensor<256x!tt.ptr<f32>, #blocked>
  // CHECK: %[[OLD:.+]] = tti.experimental_gsan_atomic_rmw fadd, acq_rel, gpu, %[[ADDR]], %[[VAL]], %[[EFF]] {foo = 1 : i32} :
  // CHECK-NOT: amdg.buffer_atomic_rmw
  // CHECK: %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : tensor<256xf32, #blocked>
  // CHECK: %[[RESULT:.+]] = arith.select %[[EFF]], %[[OLD]], %[[ZERO]]
  // CHECK: tt.return %[[RESULT]]
  tt.func @atomic_rmw(%base: !tt.ptr<f32>, %offsets: tensor<256xi32, #blocked>, %value: tensor<256xf32, #blocked>, %mask: tensor<256xi1, #blocked>) -> tensor<256xf32, #blocked> {
    %0 = amdg.buffer_atomic_rmw fadd, acq_rel, gpu, %value, %base[%offsets], %mask {foo = 1 : i32} : !tt.ptr<f32> -> tensor<256xf32, #blocked>
    tt.return %0 : tensor<256xf32, #blocked>
  }

  // Buffer CAS has no user mask; the GSan CAS gets the in-bounds mask.
  // CHECK-LABEL: @atomic_cas
  // CHECK-SAME: (%[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<i32>, %[[OFF:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>, %[[CMP:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>, %[[VAL:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>)
  // CHECK: %[[INB:.+]] = arith.cmpi ule
  // CHECK: %[[ADDR:.+]] = tt.bitcast %{{.+}} : tensor<256x!tt.ptr<i8>, #blocked> -> tensor<256x!tt.ptr<i32>, #blocked>
  // CHECK: %[[OLD:.+]] = tti.experimental_gsan_atomic_cas release, cta, %[[ADDR]], %[[CMP]], %[[VAL]], %[[INB]] :
  // CHECK-NOT: amdg.buffer_atomic_cas
  // CHECK: %[[ZERO:.+]] = arith.constant dense<0> : tensor<256xi32, #blocked>
  // CHECK: %[[RESULT:.+]] = arith.select %[[INB]], %[[OLD]], %[[ZERO]]
  // CHECK: tt.return %[[RESULT]]
  tt.func @atomic_cas(%base: !tt.ptr<i32>, %offsets: tensor<256xi32, #blocked>, %cmp: tensor<256xi32, #blocked>, %value: tensor<256xi32, #blocked>) -> tensor<256xi32, #blocked> {
    %0 = amdg.buffer_atomic_cas release, cta, %cmp, %value, %base[%offsets] : !tt.ptr<i32> -> tensor<256xi32, #blocked>
    tt.return %0 : tensor<256xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Buffer atomic loads and stores become GSan atomic loads and stores.
  // CHECK-LABEL: @atomic_load_store
  // CHECK-SAME: (%[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<i32>, %[[NUM:[a-zA-Z0-9_]+]]: i32, %[[OFF:[a-zA-Z0-9_]+]]: tensor<64xi32, #blocked>, %[[SOFF:[a-zA-Z0-9_]+]]: i32, %[[MASK:[a-zA-Z0-9_]+]]: tensor<64xi1, #blocked>)
  // CHECK: %[[LEFF:.+]] = arith.andi %[[MASK]], %{{.+}}
  // CHECK: %[[LADDR:.+]] = tt.bitcast %{{.+}} : tensor<64x!tt.ptr<i8>, #blocked> -> tensor<64x!tt.ptr<i32>, #blocked>
  // CHECK: %[[LOADED:.+]] = tti.experimental_gsan_atomic_load acquire, gpu, %[[LADDR]], %[[LEFF]] :
  // CHECK: %[[ZERO:.+]] = arith.constant dense<0> : tensor<64xi32, #blocked>
  // CHECK: %[[RESULT:.+]] = arith.select %[[LEFF]], %[[LOADED]], %[[ZERO]]
  // CHECK: %[[SINB:.+]] = arith.cmpi ule
  // CHECK: %[[SADDR:.+]] = tt.bitcast %{{.+}} : tensor<64x!tt.ptr<i8>, #blocked> -> tensor<64x!tt.ptr<i32>, #blocked>
  // CHECK: tti.experimental_gsan_atomic_store release, gpu, %[[SADDR]], %[[RESULT]], %[[SINB]] :
  // CHECK-NOT: amdg.buffer_atomic
  tt.func @atomic_load_store(%base: !tt.ptr<i32>, %num_records: i32, %offsets: tensor<64xi32, #blocked>, %soffset: i32, %mask: tensor<64xi1, #blocked>) {
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %0 = amdg.buffer_atomic_load acquire, gpu, %desc[%offsets], %mask soffset = %soffset : i32 : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
    amdg.buffer_atomic_store release, gpu, %0, %desc[%offsets] soffset = %soffset : i32 : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // A descriptor without a visible amdg.make_buffer_desc is rejected.
  tt.func @desc_argument(%desc: !amdg.buffer_desc<i32>, %offsets: tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked> {
    // expected-error@+1 {{GSan cannot find the amdg.make_buffer_desc of the buffer descriptor}}
    %0 = amdg.buffer_load %desc[%offsets] : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
    tt.return %0 : tensor<64xi32, #blocked>
  }

  // A loop-carried descriptor is rejected too.
  tt.func @desc_loop_carried(%base: !tt.ptr<i32>, %num_records: i32, %offsets: tensor<64xi32, #blocked>, %value: tensor<64xi32, #blocked>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %0 = scf.for %i = %c0 to %n step %c1 iter_args(%d = %desc) -> (!amdg.buffer_desc<i32>) : i32 {
      // expected-error@+1 {{GSan cannot find the amdg.make_buffer_desc of the buffer descriptor}}
      amdg.buffer_store %value, %d[%offsets] : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
      scf.yield %d : !amdg.buffer_desc<i32>
    }
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Packed FP4 occupies one byte per element. Both explicit descriptors and
  // pointer-based buffer conversion must check the packed storage addresses.
  // CHECK-LABEL: @packed_fp4_copy
  // CHECK: %[[ONE:.+]] = arith.constant dense<1> : tensor<256xi32, #blocked>
  // CHECK: arith.muli %{{.+}}, %[[ONE]]
  // CHECK: tti.experimental_gsan_tensor_access %{{.+}}, false, %{{.+}} : tensor<256x!tt.ptr<!tt.fp4e2m1x2>, #blocked>
  // CHECK: tti.experimental_gsan_tensor_access %{{.+}}, true, %{{.+}} : tensor<256x!tt.ptr<!tt.fp4e2m1x2>, #blocked>
  tt.func @packed_fp4_copy(%src: !tt.ptr<!tt.fp4e2m1x2>, %dst: !tt.ptr<!tt.fp4e2m1x2>, %num_records: i32) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %desc = amdg.make_buffer_desc %src, %num_records : !tt.ptr<!tt.fp4e2m1x2> -> !amdg.buffer_desc<!tt.fp4e2m1x2>
    %v = amdg.buffer_load %desc[%offsets] : !amdg.buffer_desc<!tt.fp4e2m1x2> -> tensor<256x!tt.fp4e2m1x2, #blocked>
    amdg.buffer_store %v, %dst[%offsets] : !tt.ptr<!tt.fp4e2m1x2> -> tensor<256x!tt.fp4e2m1x2, #blocked>
    tt.return
  }
}

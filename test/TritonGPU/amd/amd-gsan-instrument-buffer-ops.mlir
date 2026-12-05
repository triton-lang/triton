// RUN: triton-opt %s -split-input-file -tritonamdgpu-gsan-instrument-buffer-ops -verify-diagnostics | FileCheck %s

// GSan checks AMD buffer ops on the tensor of global addresses they access.
// Element i of a buffer op accesses the bytes at
//   base + zext(elemBytes * soffset) + zext(elemBytes * offsets[i])
// (each product wraps in i32), and only if the user mask is set and the
// access is within the descriptor bound:
//   zext(soffset bytes) + zext(offset bytes) + size <= zext(num_records),
// where a pointer base has the default bound 2^31 - 2.
// Out-of-bounds lanes are suppressed by the hardware, so they must not be
// checked as accesses, and a check on the scalar base alone would miss most of
// the footprint.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // A load from a pointer base with a scalar soffset and a mask: one read
  // check, before the load, on base + soffset + offsets in bytes, under the
  // user mask and the default bound.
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
  // A store through a descriptor with a tensor soffset and no mask: one write
  // check on the descriptor base, bounded by the descriptor's num_records
  // read as unsigned.
  // CHECK-LABEL: @store_desc_base
  // CHECK-SAME: (%[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<f16>, %[[NUM:[a-zA-Z0-9_]+]]: i32, %[[OFF:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>, %[[SOFF:[a-zA-Z0-9_]+]]: tensor<256xi32, #blocked>
  // CHECK-DAG: %[[TWO:.+]] = arith.constant dense<2> : tensor<256xi32, #blocked>
  // CHECK-DAG: %[[VOFF:.+]] = arith.muli %[[OFF]], %[[TWO]]
  // CHECK-DAG: %[[VOFF64:.+]] = arith.extui %[[VOFF]]
  // CHECK-DAG: %[[SOFFB:.+]] = arith.muli %[[SOFF]], %[[TWO]]
  // CHECK-DAG: %[[SOFF64:.+]] = arith.extui %[[SOFFB]]
  // CHECK-DAG: %[[BYTES:.+]] = arith.addi %[[SOFF64]], %[[VOFF64]]
  // CHECK-DAG: %[[SIZE:.+]] = arith.constant dense<2> : tensor<256xi64, #blocked>
  // CHECK-DAG: %[[END:.+]] = arith.addi %[[BYTES]], %[[SIZE]]
  // CHECK-DAG: %[[NUM64:.+]] = arith.extui %[[NUM]] : i32 to i64
  // CHECK-DAG: %[[BOUND:.+]] = tt.splat %[[NUM64]] : i64 -> tensor<256xi64, #blocked>
  // CHECK-DAG: %[[INB:.+]] = arith.cmpi ule, %[[END]], %[[BOUND]]
  // CHECK-DAG: %[[BASE8:.+]] = tt.bitcast %[[BASE]] : !tt.ptr<f16> -> !tt.ptr<i8>
  // CHECK-DAG: %[[SPLAT:.+]] = tt.splat %[[BASE8]]
  // CHECK-DAG: %[[ADDR8:.+]] = tt.addptr %[[SPLAT]], %[[BYTES]]
  // CHECK-DAG: %[[ADDR:.+]] = tt.bitcast %[[ADDR8]] {{.*}}: tensor<256x!tt.ptr<i8>, #blocked> -> tensor<256x!tt.ptr<f16>, #blocked>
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
  // A bound can cut an 8-byte element after its first dword; the hardware
  // never accesses the second dword. When num_records is not known to be a
  // multiple of 8, each dword is checked separately, so that the dropped
  // second dword is not counted.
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

  // A num_records that is a multiple of 8, or the default bound of a pointer
  // base, never cuts an element, which is checked whole (and can be merged
  // with its neighbors).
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
  // GSan merges a run of checked elements into one access only if the axis
  // analysis proves the address contiguous and aligned and the mask constant
  // over the run (16-byte shadow pools need whole 16-byte accesses). It cannot
  // see through the byte-offset reconstruction, so the facts of the buffer
  // operands become hints: here 256 contiguous elements, 16-byte aligned
  // (base divisibility 16, soffset 64 elements), and a user mask constant in
  // runs of 8. Without a user mask, the in-bounds mask is constant over each
  // contiguous run, since GSan treats the default bound of a pointer base as
  // never cutting a run.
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
  // A merged check counts a whole run when its first element is in bounds, so
  // the in-bounds mask may be claimed constant over a run only if the
  // descriptor bound cannot cut it: both the run's byte offset and
  // num_records must be multiples of the run's byte length. Otherwise the
  // mask constancy hint is 1 and every element is checked on its own, so
  // bytes past num_records, which the hardware drops, are never counted.
  // The address contiguity does not depend on the bound.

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
  // The byte offset field wraps at 2^32: elements -2 and -1 are at byte
  // offsets 2^32 - 8 and 2^32 - 4, past any bound, while elements 0 and 1
  // are in bounds. Offsets that are contiguous as i32 are therefore
  // contiguous addresses only in runs whose byte offset cannot wrap, here
  // runs of two (the offsets are multiples of 2 at each run start). A merged
  // check over a longer run would skip the in-bounds elements or count the
  // dropped ones.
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
  // Buffer atomics become GSan atomics, which perform the user atomic
  // themselves, on the reconstructed addresses. Kind, semantics, scope,
  // value, and result uses are preserved; the mask also drops out-of-bounds
  // lanes. Attributes such as the operand segment sizes are not copied.
  // Dropped (masked-off or out-of-bounds) lanes of a buffer atomic return
  // zero on the hardware, but undefined values from a GSan atomic, so the
  // result is selected.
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

  // Buffer CAS has no user mask, but out-of-bounds lanes still must not
  // access memory, so the GSan CAS gets the in-bounds mask.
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
  // Masked-off and out-of-bounds elements of a buffer atomic load read zero.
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
  // A descriptor whose amdg.make_buffer_desc is not visible (here a function
  // argument) has an unknown base and bound, so it is rejected.
  tt.func @desc_argument(%desc: !amdg.buffer_desc<i32>, %offsets: tensor<64xi32, #blocked>) -> tensor<64xi32, #blocked> {
    // expected-error@+1 {{GSan cannot find the amdg.make_buffer_desc of the buffer descriptor}}
    %0 = amdg.buffer_load %desc[%offsets] : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
    tt.return %0 : tensor<64xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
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
  // CHECK-SAME: (%[[SRC:[a-zA-Z0-9_]+]]: !tt.ptr<!tt.fp4e2m1x2>, %[[DST:[a-zA-Z0-9_]+]]: !tt.ptr<!tt.fp4e2m1x2>
  // CHECK: %[[ONE:.+]] = arith.constant dense<1> : tensor<256xi32, #blocked>
  // CHECK: %[[BYTES32:.+]] = arith.muli %{{.+}}, %[[ONE]]
  // CHECK: %[[BYTES:.+]] = arith.extui %[[BYTES32]]
  // CHECK: %[[SRC8:.+]] = tt.bitcast %[[SRC]] : !tt.ptr<!tt.fp4e2m1x2> -> !tt.ptr<i8>
  // CHECK: %[[SRCS:.+]] = tt.splat %[[SRC8]]
  // CHECK: %[[ADDR8:.+]] = tt.addptr %[[SRCS]], %[[BYTES]]
  // CHECK: %[[ADDR:.+]] = tt.bitcast %[[ADDR8]] {{.*}} -> tensor<256x!tt.ptr<!tt.fp4e2m1x2>, #blocked>
  // CHECK: tti.experimental_gsan_tensor_access %[[ADDR]], false,
  // CHECK: %[[LOADED:.+]] = amdg.buffer_load
  // CHECK: tti.experimental_gsan_tensor_access %{{.+}}, true,
  // CHECK: amdg.buffer_store %[[LOADED]], %[[DST]]
  tt.func @packed_fp4_copy(%src: !tt.ptr<!tt.fp4e2m1x2>, %dst: !tt.ptr<!tt.fp4e2m1x2>, %num_records: i32) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %desc = amdg.make_buffer_desc %src, %num_records : !tt.ptr<!tt.fp4e2m1x2> -> !amdg.buffer_desc<!tt.fp4e2m1x2>
    %v = amdg.buffer_load %desc[%offsets] : !amdg.buffer_desc<!tt.fp4e2m1x2> -> tensor<256x!tt.fp4e2m1x2, #blocked>
    amdg.buffer_store %v, %dst[%offsets] : !tt.ptr<!tt.fp4e2m1x2> -> tensor<256x!tt.fp4e2m1x2, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Replacing a partly bounded i64 buffer atomic with a global i64 atomic
  // changes memory effects. Reject active partial elements even with dynamic
  // bounds, and use the full-width mask for the replacement.
  // CHECK-LABEL: @atomic_i64_dynamic_bound
  // CHECK-SAME: (%[[BASE:[a-zA-Z0-9_]+]]: !tt.ptr<i64>, %[[NUM:[a-zA-Z0-9_]+]]: i32, %[[OFF:[a-zA-Z0-9_]+]]: tensor<64xi32, #blocked>, %[[MASK:[a-zA-Z0-9_]+]]: tensor<64xi1, #blocked>)
  // CHECK: %[[FIRST_END:.+]] = arith.addi %[[BYTES:.+]], %{{.+}} : tensor<64xi64, #blocked>
  // CHECK: %[[NUM64:.+]] = arith.extui %[[NUM]] : i32 to i64
  // CHECK: %[[BOUND:.+]] = tt.splat %[[NUM64]]
  // CHECK: %[[FIRST:.+]] = arith.cmpi ule, %[[FIRST_END]], %[[BOUND]]
  // CHECK: %[[ACTIVE:.+]] = arith.andi %[[MASK]], %[[FIRST]]
  // CHECK: %[[EIGHT:.+]] = arith.constant dense<8> : tensor<64xi64, #blocked>
  // CHECK: %[[FULL_END:.+]] = arith.addi %[[BYTES]], %[[EIGHT]]
  // CHECK: %[[FULL:.+]] = arith.cmpi ule, %[[FULL_END]], %[[BOUND]]
  // CHECK: %[[TRUE:.+]] = arith.constant dense<true> : tensor<64xi1, #blocked>
  // CHECK: %[[INACTIVE:.+]] = arith.xori %[[ACTIVE]], %[[TRUE]]
  // CHECK: %[[SAFE:.+]] = arith.ori %[[INACTIVE]], %[[FULL]]
  // CHECK: tt.assert %[[SAFE]], "GSan on AMD does not support partially in-bounds buffer atomics"
  // CHECK: %[[EFF:.+]] = arith.andi %[[MASK]], %[[FULL]]
  // CHECK: %[[LOADED:.+]] = tti.experimental_gsan_atomic_load acquire, gpu, %{{.+}}, %[[EFF]]
  // CHECK: %[[ZERO:.+]] = arith.constant dense<0> : tensor<64xi64, #blocked>
  // CHECK: %[[RESULT:.+]] = arith.select %[[EFF]], %[[LOADED]], %[[ZERO]]
  // CHECK: tt.assert %{{.+}}, "GSan on AMD does not support partially in-bounds buffer atomics"
  // CHECK: tti.experimental_gsan_atomic_store release, gpu, %{{.+}}, %[[RESULT]],
  // CHECK-NOT: amdg.buffer_atomic
  tt.func @atomic_i64_dynamic_bound(%base: !tt.ptr<i64>, %num_records: i32, %offsets: tensor<64xi32, #blocked>, %mask: tensor<64xi1, #blocked>) {
    %desc = amdg.make_buffer_desc %base, %num_records : !tt.ptr<i64> -> !amdg.buffer_desc<i64>
    %v = amdg.buffer_atomic_load acquire, gpu, %desc[%offsets], %mask : !amdg.buffer_desc<i64> -> tensor<64xi64, #blocked>
    amdg.buffer_atomic_store release, gpu, %v, %desc[%offsets], %mask : !amdg.buffer_desc<i64> -> tensor<64xi64, #blocked>
    tt.return
  }
}

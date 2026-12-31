// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx942 | FileCheck %s
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 | FileCheck %s
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1100 | FileCheck %s
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1170 | FileCheck %s
// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s

// Memory ops whose addresses depend on a value read by amdg.buffer_load keep
// their vector width: the AxisInfo of a buffer_load result carries the
// constancy of its operands.

// The gather address depends on an index read by amdg.buffer_load. The index is
// constant over each thread's 8 elements, so the gather keeps one 8-wide load.
#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_load_index_gather_vec8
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
    // CHECK-NOT: llvm.load {{.*}} -> vector<1xf16>
    // CHECK: llvm.load {{.*}} -> vector<8xf16>
    // CHECK-NOT: llvm.load {{.*}} -> vector<1xf16>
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
  // CHECK-LABEL: buffer_load_index_gather_vec8_i64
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
    // CHECK-NOT: llvm.load {{.*}} -> vector<1xf16>
    // CHECK: llvm.load {{.*}} -> vector<8xf16>
    // CHECK-NOT: llvm.load {{.*}} -> vector<1xf16>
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
  // CHECK-LABEL: buffer_load_index_gather_mask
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
    // CHECK-NOT: llvm.load {{.*}} -> vector<8xf16>
    // CHECK-COUNT-2: llvm.load {{.*}} -> vector<4xf16>
    // CHECK-NOT: llvm.load {{.*}} -> vector<8xf16>
    %10 = tt.load %9 : tensor<256x!tt.ptr<f16>, #blocked0>
    %11 = tt.splat %out : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %12 = tt.addptr %11, %4 : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    tt.store %12, %10 : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.return
  }
}

// -----

// A tensor soffset (only buffer descriptor loads have one) is uniform across
// lanes but here differs between the 8 registers of a thread
// (v[i, j] = idx[i + j]), so the gather is not vectorized.
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_load_index_gather_tensor_soffset
  tt.func @buffer_load_index_gather_tensor_soffset(%idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %n: i32, %src: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %desc = amdg.make_buffer_desc %idx, %n : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %stride = arith.constant dense<1024> : tensor<32x8xi32, #blocked>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %rows = tt.broadcast %1 : tensor<32x1xi32, #blocked> -> tensor<32x8xi32, #blocked>
    %2 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %3 = tt.expand_dims %2 {axis = 0 : i32} : tensor<8xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x8xi32, #blocked>
    %cols = tt.broadcast %3 : tensor<1x8xi32, #blocked> -> tensor<32x8xi32, #blocked>
    %4 = amdg.buffer_load %desc[%rows] soffset = %cols : tensor<32x8xi32, #blocked> : !amdg.buffer_desc<i32> -> tensor<32x8xi32, #blocked>
    %5 = arith.muli %4, %stride : tensor<32x8xi32, #blocked>
    %6 = arith.addi %5, %cols : tensor<32x8xi32, #blocked>
    %7 = tt.splat %src : !tt.ptr<f16> -> tensor<32x8x!tt.ptr<f16>, #blocked>
    %8 = tt.addptr %7, %6 : tensor<32x8x!tt.ptr<f16>, #blocked>, tensor<32x8xi32, #blocked>
    // CHECK-NOT: llvm.load {{.*}} -> vector<{{[248]}}xf16>
    // CHECK-COUNT-8: llvm.load {{.*}} -> vector<1xf16>
    // CHECK-NOT: llvm.load {{.*}} -> vector<{{[248]}}xf16>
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
  // CHECK-LABEL: buffer_load_index_scatter_vec8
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
    // CHECK-NOT: llvm.store {{.*}} : vector<1xf16>
    // CHECK: llvm.store {{.*}} : vector<8xf16>
    // CHECK-NOT: llvm.store {{.*}} : vector<1xf16>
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
  // CHECK-LABEL: buffer_load_index_scatter_add_bf16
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
    // CHECK-NOT: llvm.atomicrmw fadd {{.*}} bf16 {{.*}}
    // CHECK-COUNT-4: llvm.atomicrmw fadd {{.*}} vector<2xbf16>
    // CHECK-NOT: llvm.atomicrmw fadd
    %10 = tt.atomic_rmw fadd, relaxed, gpu, %9, %vals, %true : (tensor<512x!tt.ptr<bf16>, #blocked0>, tensor<512xbf16, #blocked0>, tensor<512xi1, #blocked0>) -> tensor<512xbf16, #blocked0>
    tt.return
  }
}

// -----

// A buffer load and a buffer store through offsets that depend on an index read
// by amdg.buffer_load. Gluon creates such buffer ops with contiguity 1, so their
// vector width comes from AxisInfo: each keeps one 16-byte access.
#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: buffer_load_index_buffer_gather_scatter
  tt.func @buffer_load_index_buffer_gather_scatter(%idx: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %src: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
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
    // CHECK-NOT: rocdl.raw.ptr.buffer.load {{.*}} : i16
    // CHECK: rocdl.raw.ptr.buffer.load {{.*}} : vector<4xi32>
    // CHECK-NOT: rocdl.raw.ptr.buffer.load {{.*}} : i16
    %8 = amdg.buffer_load %src[%7] : !tt.ptr<f16> -> tensor<256xf16, #blocked0>
    // CHECK-NOT: rocdl.raw.ptr.buffer.store {{.*}} : i16
    // CHECK: rocdl.raw.ptr.buffer.store {{.*}} : vector<4xi32>
    // CHECK-NOT: rocdl.raw.ptr.buffer.store {{.*}} : i16
    amdg.buffer_store %8, %out[%7] : !tt.ptr<f16> -> tensor<256xf16, #blocked0>
    tt.return
  }
}

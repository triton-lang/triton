// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --triton-nvidia-gpu-membar --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm="ptx-version=88" -reconcile-unrealized-casts 2>/dev/null | FileCheck %s --check-prefixes=CHECK,OLD-PTX --dump-input-context 20
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --triton-nvidia-gpu-membar --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm="ptx-version=93" -reconcile-unrealized-casts 2>/dev/null | FileCheck %s --check-prefixes=CHECK,OLD-PTX --dump-input-context 20
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv --triton-nvidia-gpu-membar --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm="ptx-version=94" -reconcile-unrealized-casts 2>/dev/null | FileCheck %s --check-prefixes=CHECK,PTX94 --dump-input-context 20
// RUN: split-file %s %t
// RUN: triton-opt %t/scalar-atomics.mlir --allocate-shared-memory-nv='compute-capability=90 ptx-version=83' --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' --convert-nv-gpu-to-llvm | FileCheck %t/scalar-atomics.mlir --implicit-check-not=llvm.cond_br
// RUN: triton-opt %t/scalar-atomics.mlir --allocate-shared-memory-nv='compute-capability=90 ptx-version=83' --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_90 -mattr=+ptx83 | FileCheck %t/scalar-atomics.mlir --check-prefix=PTX
// RUN: triton-opt %t/async-copy-intrinsics.mlir --allocate-shared-memory-nv='compute-capability=80 ptx-version=83' --convert-triton-gpu-to-llvm='compute-capability=80 ptx-version=83' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_80 -mattr=+ptx83 | FileCheck %t/async-copy-intrinsics.mlir --check-prefix=PTX
// RUN: triton-opt %t/masked-store-barrier.mlir --triton-nvidia-gpu-membar='compute-capability=90 ptx-version=83' -tritoninstrument-concurrency-sanitizer -gluon-canonicalize -cse --triton-nvidia-gpu-cluster-barrier-mbar-allocator --tritongpu-global-scratch-memory-allocation --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' -reconcile-unrealized-casts | FileCheck %t/masked-store-barrier.mlir --check-prefix=CONSAN
// RUN: triton-opt %t/masked-store-barrier.mlir --triton-nvidia-gpu-membar='compute-capability=90 ptx-version=83' --triton-nvidia-gpu-cluster-barrier-mbar-allocator --tritongpu-global-scratch-memory-allocation --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' -reconcile-unrealized-casts | FileCheck %t/masked-store-barrier.mlir --check-prefix=NO-CONSAN
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv='compute-capability=89 ptx-version=81' --triton-nvidia-gpu-membar --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm='compute-capability=89 ptx-version=81' -reconcile-unrealized-casts 2>/dev/null | FileCheck %s --check-prefix=SM89

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: llvm.func @test_empty_kernel(%arg0: i32, %arg1: !llvm.ptr<1> {tt.pointee_type = f16}, %arg2: !llvm.ptr<1>, %arg3: !llvm.ptr<1>)
  // Here the 128 comes from the 4 in module attribute multiples 32
  // CHECK: nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 128>
  tt.func @test_empty_kernel(%lb : index, %A : !tt.ptr<f16>) {
    // CHECK:  llvm.return
    tt.return
  }

  // CHECK-LABEL: @native_byte_copy
  tt.func @native_byte_copy(%fp4: !tt.ptr<!tt.fp4e2m1x2>, %e8: !tt.ptr<f8E8M0FNU>, %out4: !tt.ptr<!tt.fp4e2m1x2>, %out8: !tt.ptr<f8E8M0FNU>) {
    // CHECK: ld.global.b8
    %a = tt.load %fp4 : !tt.ptr<!tt.fp4e2m1x2>
    // CHECK: ld.global.b8
    %b = tt.load %e8 : !tt.ptr<f8E8M0FNU>
    // CHECK: st.global.b8
    tt.store %out4, %a : !tt.ptr<!tt.fp4e2m1x2>
    // CHECK: st.global.b8
    tt.store %out8, %b : !tt.ptr<f8E8M0FNU>
    tt.return
  }
} // end module

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: llvm.func @clmul_i32
  tt.func @clmul_i32(%x: i32, %y: i32, %out: !tt.ptr<i32>) {
    // CHECK: llvm.intr.clmul(%arg0, %arg1) : (i32, i32) -> i32
    %product = tt.clmul %x, %y : i32
    tt.store %out, %product : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: llvm.func @clmul_i64
  tt.func @clmul_i64(%x: i64, %y: i64, %out: !tt.ptr<i64>) {
    // CHECK: llvm.intr.clmul(%arg0, %arg1) : (i64, i64) -> i64
    %product = tt.clmul %x, %y : i64
    tt.store %out, %product : !tt.ptr<i64>
    tt.return
  }

  // CHECK-LABEL: llvm.func @umulhi_truncated_input
  tt.func @umulhi_truncated_input(%seed: i64, %out: !tt.ptr<i32>) {
    // CHECK: %[[X:.*]] = llvm.trunc %arg0 : i64 to i32
    %x = arith.trunci %seed : i64 to i32
    // CHECK: llvm.intr.umulh(%[[X]], %[[X]]) : (i32, i32) -> i32
    %high = tt.mulhiui %x, %x : i32
    tt.store %out, %high : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: llvm.func @umulhi_i64
  tt.func @umulhi_i64(%seed: i64, %out: !tt.ptr<i64>) {
    // CHECK: llvm.intr.umulh(%arg0, %arg0) : (i64, i64) -> i64
    %high = tt.mulhiui %seed, %seed : i64
    tt.store %out, %high : !tt.ptr<i64>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_load
  tt.func @basic_load(%a_ptr_init : tensor<256x!tt.ptr<f32>, #blocked0>, %cst : tensor<256xi1, #blocked0>, %cst_0 : tensor<256xf32, #blocked0>) {
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u32 $0, $1;
    // CHECK-SAME: @$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"
    // CHECK: llvm.inline_asm
    %1 = tt.load %a_ptr_init, %cst, %cst_0 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }

  // CHECK-LABEL: masked_scalar_i32_constant_fallbacks
  tt.func @masked_scalar_i32_constant_fallbacks(%ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %mask: i1, %fallback: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %minus_one = arith.constant -1 : i32
    %byte = arith.constant -1 : i8
    %extended = arith.extui %byte : i8 to i32
    %max = arith.maxui %minus_one, %one : i32
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u32 $0, 0x0;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"
    %literal = tt.load %ptr, %mask, %zero : !tt.ptr<i32>
    // CHECK-NOT: nvvm.shfl
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u32 $0, 0xff;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"
    %casted = tt.load %ptr, %mask, %extended : !tt.ptr<i32>
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u32 $0, 0xffffffff;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"
    %computed = tt.load %ptr, %mask, %max : !tt.ptr<i32>
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"
    %dynamic = tt.load %ptr, %mask, %fallback : !tt.ptr<i32>
    %xor = arith.xori %literal, %casted : i32
    %xor2 = arith.xori %xor, %computed : i32
    %value = arith.xori %xor2, %dynamic : i32
    tt.store %out, %value : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: masked_scalar_i64
  tt.func @masked_scalar_i64(%ptr: !tt.ptr<i64>, %out: !tt.ptr<i64>, %mask: i1, %fallback: i64) {
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u64 $0, $1;\0A\09@$3 ld.global.b64 { $0 }, [ $2 + 0 ];", "=l,l,l,b"
    %value = tt.load %ptr, %mask, %fallback : !tt.ptr<i64>
    tt.store %out, %value : !tt.ptr<i64>
    tt.return
  }
}

// -----

#float_load = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func internal @float_load_scalar_f32
  tt.func private @float_load_scalar_f32(%ptr: !tt.ptr<f32>, %mask: i1, %other: f32) -> f32 {
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b32
    // CHECK-SAME: : (!llvm.ptr<1>) -> f32
    %unmasked = tt.load %ptr : !tt.ptr<f32>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b32
    // CHECK-SAME: : (f32, !llvm.ptr<1>, i1) -> f32
    %masked = tt.load %ptr, %mask, %other : !tt.ptr<f32>
    // CHECK-NOT: llvm.bitcast
    %sum = arith.addf %unmasked, %masked : f32
    // CHECK: llvm.return
    tt.return %sum : f32
  }

  // CHECK-LABEL: llvm.func internal @float_load_packed_f32
  tt.func private @float_load_packed_f32(%ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 2 : i32}, %other: f32) -> tensor<256xf32, #float_load> {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #float_load>
    %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #float_load>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<f32>, #float_load>, tensor<256xi32, #float_load>
    %bounds = tt.splat %bound : i32 -> tensor<256xi32, #float_load>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<256xi32, #float_load>
    %fallback = tt.splat %other : f32 -> tensor<256xf32, #float_load>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    %unmasked = tt.load %ptrs : tensor<256x!tt.ptr<f32>, #float_load>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.v2.b32
    // CHECK-SAME: : (f32, f32, !llvm.ptr<1>, i1) -> !llvm.struct<(f32, f32)>
    %masked = tt.load %ptrs, %mask, %fallback : tensor<256x!tt.ptr<f32>, #float_load>
    // CHECK-NOT: llvm.bitcast
    %sum = arith.addf %unmasked, %masked : tensor<256xf32, #float_load>
    // CHECK: llvm.return
    tt.return %sum : tensor<256xf32, #float_load>
  }

  // CHECK-LABEL: llvm.func internal @float_load_scalar_f16
  tt.func private @float_load_scalar_f16(%ptr: !tt.ptr<f16>, %mask: i1, %other: f16) -> f16 {
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b16
    // CHECK-SAME: : (!llvm.ptr<1>) -> f16
    %unmasked = tt.load %ptr : !tt.ptr<f16>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b16
    // CHECK-SAME: : (f16, !llvm.ptr<1>, i1) -> f16
    %masked = tt.load %ptr, %mask, %other : !tt.ptr<f16>
    // CHECK-NOT: llvm.bitcast
    %sum = arith.addf %unmasked, %masked : f16
    // CHECK: llvm.return
    tt.return %sum : f16
  }

  // CHECK-LABEL: llvm.func internal @float_load_packed_f16
  tt.func private @float_load_packed_f16(%ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 2 : i32}, %other: f16) -> tensor<256xf16, #float_load> {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #float_load>
    %base = tt.splat %ptr : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #float_load>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<f16>, #float_load>, tensor<256xi32, #float_load>
    %bounds = tt.splat %bound : i32 -> tensor<256xi32, #float_load>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<256xi32, #float_load>
    %fallback = tt.splat %other : f16 -> tensor<256xf16, #float_load>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> vector<2xf16>
    %unmasked = tt.load %ptrs : tensor<256x!tt.ptr<f16>, #float_load>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b32
    // CHECK-SAME: : (vector<2xf16>, !llvm.ptr<1>, i1) -> vector<2xf16>
    %masked = tt.load %ptrs, %mask, %fallback : tensor<256x!tt.ptr<f16>, #float_load>
    // CHECK-NOT: llvm.bitcast
    %sum = arith.addf %unmasked, %masked : tensor<256xf16, #float_load>
    // CHECK: llvm.return
    tt.return %sum : tensor<256xf16, #float_load>
  }

  // CHECK-LABEL: llvm.func internal @float_load_scalar_bf16
  tt.func private @float_load_scalar_bf16(%ptr: !tt.ptr<bf16>, %mask: i1, %other: bf16) -> bf16 {
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b16
    // CHECK-SAME: : (!llvm.ptr<1>) -> bf16
    %unmasked = tt.load %ptr : !tt.ptr<bf16>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b16
    // CHECK-SAME: : (bf16, !llvm.ptr<1>, i1) -> bf16
    %masked = tt.load %ptr, %mask, %other : !tt.ptr<bf16>
    // CHECK-NOT: llvm.bitcast
    %sum = arith.addf %unmasked, %masked : bf16
    // CHECK: llvm.return
    tt.return %sum : bf16
  }

  // CHECK-LABEL: llvm.func internal @float_load_packed_bf16
  tt.func private @float_load_packed_bf16(%ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 2 : i32}, %other: bf16) -> tensor<256xbf16, #float_load> {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #float_load>
    %base = tt.splat %ptr : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #float_load>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<bf16>, #float_load>, tensor<256xi32, #float_load>
    %bounds = tt.splat %bound : i32 -> tensor<256xi32, #float_load>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<256xi32, #float_load>
    %fallback = tt.splat %other : bf16 -> tensor<256xbf16, #float_load>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> vector<2xbf16>
    %unmasked = tt.load %ptrs : tensor<256x!tt.ptr<bf16>, #float_load>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b32
    // CHECK-SAME: : (vector<2xbf16>, !llvm.ptr<1>, i1) -> vector<2xbf16>
    %masked = tt.load %ptrs, %mask, %fallback : tensor<256x!tt.ptr<bf16>, #float_load>
    // CHECK-NOT: llvm.bitcast
    %sum = arith.addf %unmasked, %masked : tensor<256xbf16, #float_load>
    // CHECK: llvm.return
    tt.return %sum : tensor<256xbf16, #float_load>
  }

}

// -----

#packed_i16 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func internal @packed_i16_load
  tt.func private @packed_i16_load(%ptr: !tt.ptr<i16> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 4 : i32}, %other: i16) -> tensor<512xi16, #packed_i16> {
    %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #packed_i16>
    %base = tt.splat %ptr : !tt.ptr<i16> -> tensor<512x!tt.ptr<i16>, #packed_i16>
    %ptrs = tt.addptr %base, %offsets : tensor<512x!tt.ptr<i16>, #packed_i16>, tensor<512xi32, #packed_i16>
    %bounds = tt.splat %bound : i32 -> tensor<512xi32, #packed_i16>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<512xi32, #packed_i16>
    %fallback = tt.splat %other : i16 -> tensor<512xi16, #packed_i16>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<4xi16>
    %unmasked = tt.load %ptrs : tensor<512x!tt.ptr<i16>, #packed_i16>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.v2.b32
    // CHECK-SAME: : (vector<2xi16>, vector<2xi16>, !llvm.ptr<1>, i1) -> !llvm.struct<(vector<2xi16>, vector<2xi16>)>
    // CHECK-NOT: llvm.bitcast
    %masked = tt.load %ptrs, %mask, %fallback : tensor<512x!tt.ptr<i16>, #packed_i16>
    %sum = arith.xori %unmasked, %masked : tensor<512xi16, #packed_i16>
    // CHECK: llvm.return
    tt.return %sum : tensor<512xi16, #packed_i16>
  }
}

// -----

#packed_i8 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func internal @packed_i8_load
  tt.func private @packed_i8_load(%ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 4 : i32}, %other: i8) -> tensor<512xi8, #packed_i8> {
    %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #packed_i8>
    %base = tt.splat %ptr : !tt.ptr<i8> -> tensor<512x!tt.ptr<i8>, #packed_i8>
    %ptrs = tt.addptr %base, %offsets : tensor<512x!tt.ptr<i8>, #packed_i8>, tensor<512xi32, #packed_i8>
    %bounds = tt.splat %bound : i32 -> tensor<512xi32, #packed_i8>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<512xi32, #packed_i8>
    %fallback = tt.splat %other : i8 -> tensor<512xi8, #packed_i8>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> vector<4xi8>
    %unmasked = tt.load %ptrs : tensor<512x!tt.ptr<i8>, #packed_i8>
    // CHECK-NOT: llvm.bitcast
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b32
    // CHECK-SAME: : (vector<4xi8>, !llvm.ptr<1>, i1) -> vector<4xi8>
    // CHECK-NOT: llvm.bitcast
    %masked = tt.load %ptrs, %mask, %fallback : tensor<512x!tt.ptr<i8>, #packed_i8>
    %sum = arith.xori %unmasked, %masked : tensor<512xi8, #packed_i8>
    // CHECK: llvm.return
    tt.return %sum : tensor<512xi8, #packed_i8>
  }
}

// -----

#two_byte_i8 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func internal @two_byte_i8_load
  tt.func private @two_byte_i8_load(%ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 2 : i32}, %other: i8) -> tensor<256xi8, #two_byte_i8> {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #two_byte_i8>
    %base = tt.splat %ptr : !tt.ptr<i8> -> tensor<256x!tt.ptr<i8>, #two_byte_i8>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<i8>, #two_byte_i8>, tensor<256xi32, #two_byte_i8>
    %bounds = tt.splat %bound : i32 -> tensor<256xi32, #two_byte_i8>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<256xi32, #two_byte_i8>
    %fallback = tt.splat %other : i8 -> tensor<256xi8, #two_byte_i8>
    // CHECK: llvm.load {{.*}} <alignment = 2> : !llvm.ptr<1> -> i16
    // CHECK: llvm.trunc {{.*}} : i16 to i8
    // CHECK: llvm.lshr {{.*}} : i16
    // CHECK: llvm.trunc {{.*}} : i16 to i8
    %unmasked = tt.load %ptrs : tensor<256x!tt.ptr<i8>, #two_byte_i8>
    // CHECK: llvm.bitcast {{.*}} : vector<2xi8> to i16
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b16
    // CHECK-SAME: : (i16, !llvm.ptr<1>, i1) -> i16
    // CHECK-NEXT: llvm.bitcast {{.*}} : i16 to vector<2xi8>
    %masked = tt.load %ptrs, %mask, %fallback : tensor<256x!tt.ptr<i8>, #two_byte_i8>
    %sum = arith.xori %unmasked, %masked : tensor<256xi8, #two_byte_i8>
    // CHECK: llvm.return
    tt.return %sum : tensor<256xi8, #two_byte_i8>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: vectorized_load
  tt.func @vectorized_load(%a_ptr_init : tensor<256x!tt.ptr<f32>, #blocked0>, %cst : tensor<256xi1, #blocked0>, %cst_0 : tensor<256xf32, #blocked0>) {
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b32
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b32
    %1 = tt.load %a_ptr_init, %cst, %cst_0 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: vectorized_load_f16
  tt.func @vectorized_load_f16(%a_ptr_init: tensor<256x!tt.ptr<f16>, #blocked0>, %cst : tensor<256xi1, #blocked0>, %cst_0 : tensor<256xf16, #blocked0>) {
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u16 $0, $1;\0A\09@$3 ld.global.b16 { $0 }, [ $2 + 0 ];", "=c,c,l,b"
    // CHECK: llvm.inline_asm
    // CHECK-SAME: ld.global.b16
    %1 = tt.load %a_ptr_init, %cst, %cst_0 : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.return
  }

  // CHECK-LABEL: masked_multiword_f16
  tt.func @masked_multiword_f16(%ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 8 : i32}, %fallback: f16) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %base = tt.splat %ptr : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked0>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<f16>, #blocked0>, tensor<256xi32, #blocked0>
    %bounds = tt.splat %bound : i32 -> tensor<256xi32, #blocked0>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<256xi32, #blocked0>
    %other = tt.splat %fallback : f16 -> tensor<256xf16, #blocked0>
    // CHECK: llvm.inline_asm
    // CHECK-SAME: @$9 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $8 + 0 ];", "=r,=r,=r,=r,0,1,2,3,l,b"
    %values = tt.load %ptrs, %mask, %other : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.store %ptrs, %values, %mask : tensor<256x!tt.ptr<f16>, #blocked0>
    tt.return
  }
}

// -----

// TODO: masked load with vectorization is pending on TODO
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK-LABEL: masked_load_const_other
  tt.func @masked_load_const_other(%a_ptr_init : tensor<256x!tt.ptr<f32>, #blocked0>, %cst : tensor<256xi1, #blocked0>) {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<256xf32, #blocked0>
    %1 = tt.load %a_ptr_init, %cst, %cst_0 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

// TODO: masked load with vectorization is pending on TODO
#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK-LABEL: masked_load_const_other_vec
  tt.func @masked_load_const_other_vec(%a_ptr_init : tensor<256x!tt.ptr<f32>, #blocked0>, %cst : tensor<256xi1, #blocked0>) {
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<256xf32, #blocked0>
    %1 = tt.load %a_ptr_init, %cst, %cst_0 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#detailed_cache_policy = #ttng.cache_policy<l1 = evict_last, l2_primary = evict_first, l2_secondary = evict_unchanged, l2_fraction = 3.300000e-01 : f32, l2_prefetch_size = 128 : i32>
#store_detailed_cache_policy = #ttng.cache_policy<l1 = evict_last, l2_primary = evict_first, l2_secondary = evict_unchanged, l2_fraction = 3.300000e-01 : f32>
#modifier_l2_cache_policy = #ttng.cache_policy<cache_modifier = cg, l2_primary = evict_last, l2_secondary = evict_unchanged, l2_fraction = 1.000000e+00 : f32>
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: load_with_detailed_cache_policy
  tt.func @load_with_detailed_cache_policy(%ptrs : tensor<128x!tt.ptr<f32>, #blocked0>) {
    // CHECK: createpolicy.fractional.L2::evict_first.b64 $0, {{0\.33.*}};
    // CHECK: ld.global.L1::evict_last.L2::128B.L2::cache_hint.b32
    %value = tt.load %ptrs {cachePolicy = #detailed_cache_policy} : tensor<128x!tt.ptr<f32>, #blocked0>
    tt.return
  }

  // CHECK-LABEL: store_with_detailed_cache_policy
  tt.func @store_with_detailed_cache_policy(%ptrs : tensor<128x!tt.ptr<f32>, #blocked0>, %value : tensor<128xf32, #blocked0>) {
    // CHECK: createpolicy.fractional.L2::evict_first.b64 $0, {{0\.33.*}};
    // CHECK: st.global.L1::evict_last.L2::cache_hint.b32
    tt.store %ptrs, %value {cachePolicy = #store_detailed_cache_policy} : tensor<128x!tt.ptr<f32>, #blocked0>
    tt.return
  }

  // CHECK-LABEL: load_with_cache_modifier_in_policy
  tt.func @load_with_cache_modifier_in_policy(%ptrs : tensor<128x!tt.ptr<f32>, #blocked0>) {
    // CHECK: createpolicy.fractional.L2::evict_last.b64 $0, 1.0;
    // CHECK: ld.global.cg.L2::cache_hint.b32
    %value = tt.load %ptrs {cachePolicy = #modifier_l2_cache_policy} : tensor<128x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: store_with_cache_attr
  tt.func @store_with_cache_attr(%a_ptr_init : tensor<256x!tt.ptr<f32>, #blocked0>, %cst : tensor<256xi1, #blocked0>, %cst_0 : tensor<256xf32, #blocked0>) {
    // The cache policy register is created once (hoisted out of the vectorization loop).
    // CHECK: llvm.inline_asm asm_dialect = att {{.*}} "mov.u64 $0, 0x0;\0A\09createpolicy.fractional.L2::evict_last.b64 $0, 1.0;"
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att {{.*}} "@$3 st.global.L1::evict_last.L2::cache_hint.b32 [ $1 + 0 ], { $0 }, $2;"
    // CHECK-NOT: createpolicy
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att {{.*}} "@$3 st.global.L1::evict_last.L2::cache_hint.b32 [ $1 + 0 ], { $0 }, $2;"
    tt.store %a_ptr_init, %cst_0, %cst {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: load_with_l2_cache_hint
  tt.func @load_with_l2_cache_hint(%a_ptr_init : tensor<256x!tt.ptr<f32>, #blocked0>, %cst : tensor<256xi1, #blocked0>, %cst_0 : tensor<256xf32, #blocked0>) {
    // The cache policy register is created once (hoisted out of the vectorization loop).
    // CHECK: llvm.inline_asm asm_dialect = att {{.*}} "mov.u64 $0, 0x0;\0A\09createpolicy.fractional.L2::evict_first.b64 $0, 1.0;"
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att {{.*}} "mov.u32 $0, $1;\0A\09@$4 ld.global.L1::evict_first.L2::cache_hint.b32 { $0 }, [ $2 + 0 ], $3;"
    // CHECK-NOT: createpolicy
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att {{.*}} "mov.u32 $0, $1;\0A\09@$4 ld.global.L1::evict_first.L2::cache_hint.b32 { $0 }, [ $2 + 0 ], $3;"
      %1 = tt.load %a_ptr_init, %cst, %cst_0 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<256x!tt.ptr<f32>, #blocked0>
      tt.return
  }
}

// -----
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: store_with_l2_cache_hint
  tt.func @store_with_l2_cache_hint(%a_ptr_init : tensor<256x!tt.ptr<f32>, #blocked0>, %cst : tensor<256xi1, #blocked0>, %cst_0 : tensor<256xf32, #blocked0>) {
    // The cache policy register is created once (hoisted out of the vectorization loop).
    // CHECK: llvm.inline_asm asm_dialect = att {{.*}} "mov.u64 $0, 0x0;\0A\09createpolicy.fractional.L2::evict_last.b64 $0, 1.0;"
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att {{.*}} "@$3 st.global.L1::evict_last.L2::cache_hint.b32 [ $1 + 0 ], { $0 }, $2;"
    // CHECK-NOT: createpolicy
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att {{.*}} "@$3 st.global.L1::evict_last.L2::cache_hint.b32 [ $1 + 0 ], { $0 }, $2;"
      tt.store %a_ptr_init, %cst_0, %cst {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<256x!tt.ptr<f32>, #blocked0>
      tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  // CHECK-LABEL: global_load_store_no_vec
  tt.func @global_load_store_no_vec(%arg0: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg3: i32) {
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %6 = tt.addptr %5, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %8 = tt.addptr %7, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Load 4 elements from vector0
    // CHECK-COUNT-4: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> f32

    // Load 4 elements from vector1
    // CHECK-COUNT-4: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> f32
    %9 = tt.load %6 : tensor<256x!tt.ptr<f32>, #blocked0>
    %10 = tt.load %8 : tensor<256x!tt.ptr<f32>, #blocked0>
    %11 = arith.addf %9, %10 : tensor<256xf32, #blocked0>
    %12 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %13 = tt.addptr %12, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Store 4 elements to global
    // CHECK: llvm.store {{.*}} <alignment = 4> : f32, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 4> : f32, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 4> : f32, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 4> : f32, !llvm.ptr<1>
    tt.store %13, %11 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked2d = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 0, parent = #blocked2d}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {

  // CHECK-LABEL: masked_four_byte_fp8
  tt.func @masked_four_byte_fp8(%ptr: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 4 : i32}, %fallback: f8E4M3FN) {
    %offsets = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked0>
    %base = tt.splat %ptr : !tt.ptr<f8E4M3FN> -> tensor<128x!tt.ptr<f8E4M3FN>, #blocked0>
    %ptrs = tt.addptr %base, %offsets : tensor<128x!tt.ptr<f8E4M3FN>, #blocked0>, tensor<128xi32, #blocked0>
    %bounds = tt.splat %bound : i32 -> tensor<128xi32, #blocked0>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<128xi32, #blocked0>
    %other = tt.splat %fallback : f8E4M3FN -> tensor<128xf8E4M3FN, #blocked0>
    // CHECK: llvm.inline_asm
    // CHECK-SAME: @$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,0,l,b"
    // CHECK-SAME: : (vector<4xi8>, !llvm.ptr<1>, i1) -> vector<4xi8>
    %values = tt.load %ptrs, %mask, %other : tensor<128x!tt.ptr<f8E4M3FN>, #blocked0>
    tt.store %ptrs, %values, %mask : tensor<128x!tt.ptr<f8E4M3FN>, #blocked0>
    tt.return
  }

  // CHECK-LABEL: masked_rank_two_fp8
  tt.func @masked_rank_two_fp8(%ptr: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 4 : i32}, %fallback: f8E4M3FN) {
    %columns = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #slice>
    %offsets = tt.expand_dims %columns {axis = 0 : i32} : tensor<128xi32, #slice> -> tensor<1x128xi32, #blocked2d>
    %base = tt.splat %ptr : !tt.ptr<f8E4M3FN> -> tensor<1x128x!tt.ptr<f8E4M3FN>, #blocked2d>
    %ptrs = tt.addptr %base, %offsets : tensor<1x128x!tt.ptr<f8E4M3FN>, #blocked2d>, tensor<1x128xi32, #blocked2d>
    %bounds = tt.splat %bound : i32 -> tensor<1x128xi32, #blocked2d>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<1x128xi32, #blocked2d>
    %other = tt.splat %fallback : f8E4M3FN -> tensor<1x128xf8E4M3FN, #blocked2d>
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u32 $0, $1;
    // CHECK-SAME: ld.global.b32
    %values = tt.load %ptrs, %mask, %other : tensor<1x128x!tt.ptr<f8E4M3FN>, #blocked2d>
    tt.store %ptrs, %values, %mask : tensor<1x128x!tt.ptr<f8E4M3FN>, #blocked2d>
    tt.return
  }

  // CHECK-LABEL: masked_four_byte_i8
  tt.func @masked_four_byte_i8(%ptr: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %bound: i32 {tt.divisibility = 4 : i32}, %fallback: i8) {
    %offsets = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked0>
    %base = tt.splat %ptr : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>, #blocked0>
    %ptrs = tt.addptr %base, %offsets : tensor<128x!tt.ptr<i8>, #blocked0>, tensor<128xi32, #blocked0>
    %bounds = tt.splat %bound : i32 -> tensor<128xi32, #blocked0>
    %mask = arith.cmpi slt, %offsets, %bounds : tensor<128xi32, #blocked0>
    %other = tt.splat %fallback : i8 -> tensor<128xi8, #blocked0>
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"
    // CHECK-SAME: : (vector<4xi8>, !llvm.ptr<1>, i1) -> vector<4xi8>
    %dynamic = tt.load %ptrs, %mask, %other : tensor<128x!tt.ptr<i8>, #blocked0>
    %negative = arith.constant dense<-128> : tensor<128xi8, #blocked0>
    %one = arith.constant dense<1> : tensor<128xi8, #blocked0>
    %splat = arith.maxui %negative, %one : tensor<128xi8, #blocked0>
    // CHECK: llvm.inline_asm
    // CHECK-SAME: mov.u32 $0, 0x80808080;\0A\09@$2 ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l,b"
    // CHECK-SAME: : (!llvm.ptr<1>, i1) -> vector<4xi8>
    %constant = tt.load %ptrs, %mask, %splat : tensor<128x!tt.ptr<i8>, #blocked0>
    %values = arith.xori %dynamic, %constant : tensor<128xi8, #blocked0>
    tt.store %ptrs, %values, %mask : tensor<128x!tt.ptr<i8>, #blocked0>
    tt.return
  }

  // CHECK-LABEL: masked_scalarized_contiguous_load
  tt.func @masked_scalarized_contiguous_load(%arg0: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg1: i32) {
    %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked0>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked0>
    %ptrs = tt.addptr %base, %range : tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xi32, #blocked0>
    %limit = tt.splat %arg1 : i32 -> tensor<128xi32, #blocked0>
    %mask = arith.cmpi slt, %range, %limit : tensor<128xi32, #blocked0>
    %other = arith.constant dense<0.0> : tensor<128xf32, #blocked0>

    // CHECK: ld.global.b32 { ${{.*}} }, [ ${{.*}} + 0 ];
    // CHECK: ld.global.b32 { ${{.*}} }, [ ${{.*}} + 4 ];
    // CHECK: ld.global.b32 { ${{.*}} }, [ ${{.*}} + 8 ];
    // CHECK: ld.global.b32 { ${{.*}} }, [ ${{.*}} + 12 ];
    %0 = tt.load %ptrs, %mask, %other : tensor<128x!tt.ptr<f32>, #blocked0>
    // CHECK: st.global.b32 [ ${{.*}} + 0 ]
    // CHECK: st.global.b32 [ ${{.*}} + 4 ]
    // CHECK: st.global.b32 [ ${{.*}} + 8 ]
    // CHECK: st.global.b32 [ ${{.*}} + 12 ]
    tt.store %ptrs, %0, %mask : tensor<128x!tt.ptr<f32>, #blocked0>
    tt.return
  }

  // CHECK-LABEL: masked_scalarized_pointer_argument
  tt.func @masked_scalarized_pointer_argument(%ptrs: tensor<128x!tt.ptr<f32>, #blocked0> {tt.contiguity = 4 : i32, tt.divisibility = 4 : i32}, %mask: tensor<128xi1, #blocked0>) {
    %other = arith.constant dense<0.0> : tensor<128xf32, #blocked0>
    // CHECK: ld.global.b32 { ${{.*}} }, [ ${{.*}} + 0 ];
    // CHECK: ld.global.b32 { ${{.*}} }, [ ${{.*}} + 4 ];
    // CHECK: ld.global.b32 { ${{.*}} }, [ ${{.*}} + 8 ];
    // CHECK: ld.global.b32 { ${{.*}} }, [ ${{.*}} + 12 ];
    %values = tt.load %ptrs, %mask, %other : tensor<128x!tt.ptr<f32>, #blocked0>
    // CHECK: st.global.b32 [ ${{.*}} + 0 ]
    // CHECK: st.global.b32 [ ${{.*}} + 4 ]
    // CHECK: st.global.b32 [ ${{.*}} + 8 ]
    // CHECK: st.global.b32 [ ${{.*}} + 12 ]
    tt.store %ptrs, %values, %mask : tensor<128x!tt.ptr<f32>, #blocked0>
    tt.return
  }

  // CHECK-LABEL: masked_scalarized_bitcast_load
  tt.func @masked_scalarized_bitcast_load(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: i32) {
    %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked0>
    %base = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked0>
    %ptrs = tt.addptr %base, %range : tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xi32, #blocked0>
    %cast = tt.bitcast %ptrs : tensor<128x!tt.ptr<f32>, #blocked0> -> tensor<128x!tt.ptr<f16>, #blocked0>
    %limit = tt.splat %arg1 : i32 -> tensor<128xi32, #blocked0>
    %mask = arith.cmpi slt, %range, %limit : tensor<128xi32, #blocked0>
    %other = arith.constant dense<0.0> : tensor<128xf16, #blocked0>

    // CHECK: ld.global.b16 { ${{.*}} }, [ ${{.*}} + 0 ];
    // CHECK: ld.global.b16 { ${{.*}} }, [ ${{.*}} + 0 ];
    // CHECK: ld.global.b16 { ${{.*}} }, [ ${{.*}} + 0 ];
    // CHECK: ld.global.b16 { ${{.*}} }, [ ${{.*}} + 0 ];
    %0 = tt.load %cast, %mask, %other : tensor<128x!tt.ptr<f16>, #blocked0>
    // CHECK: st.global.b16 [ ${{.*}} + 0 ]
    // CHECK: st.global.b16 [ ${{.*}} + 0 ]
    // CHECK: st.global.b16 [ ${{.*}} + 0 ]
    // CHECK: st.global.b16 [ ${{.*}} + 0 ]
    tt.store %cast, %0, %mask : tensor<128x!tt.ptr<f16>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  // CHECK-LABEL: global_load_store_vec4
  tt.func @global_load_store_vec4(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32) {
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %6 = tt.addptr %5, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %8 = tt.addptr %7, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Load 4 elements from A with single one vectorized load instruction
    // CHECK: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xf32>

    // Load 4 elements from B with single one vectorized load instruction
    // CHECK: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xf32>

    %9 = tt.load %6 : tensor<256x!tt.ptr<f32>, #blocked0>
    %10 = tt.load %8 : tensor<256x!tt.ptr<f32>, #blocked0>
    %11 = arith.addf %9, %10 : tensor<256xf32, #blocked0>
    %12 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %13 = tt.addptr %12, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Store 4 elements to global with single one vectorized store instruction
    // CHECK: llvm.store {{.*}} <alignment = 16> : vector<4xf32>, !llvm.ptr<1>
    tt.store %13, %11 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#select_layout = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: global_store_selected_pointer_vec4
  tt.func @global_store_selected_pointer_vec4(
      %lhs: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %rhs: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %split: i32 {tt.divisibility = 4 : i32}) {
    %offsets = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #select_layout>
    %a = tt.splat %lhs : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #select_layout>
    %b = tt.splat %rhs : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #select_layout>
    %pa = tt.addptr %a, %offsets : tensor<128x!tt.ptr<f32>, #select_layout>, tensor<128xi32, #select_layout>
    %pb = tt.addptr %b, %offsets : tensor<128x!tt.ptr<f32>, #select_layout>, tensor<128xi32, #select_layout>
    %limit = tt.splat %split : i32 -> tensor<128xi32, #select_layout>
    %cond = arith.cmpi slt, %offsets, %limit : tensor<128xi32, #select_layout>
    %ptrs = arith.select %cond, %pa, %pb : tensor<128xi1, #select_layout>, tensor<128x!tt.ptr<f32>, #select_layout>
    %value = arith.constant dense<1.0> : tensor<128xf32, #select_layout>
    // The selection boundary cannot split a sixteen-byte store.
    // CHECK: llvm.store {{.*}} <alignment = 16> : vector<4xf32>, !llvm.ptr<1>
    tt.store %ptrs, %value : tensor<128x!tt.ptr<f32>, #select_layout>
    tt.return
  }
}

// -----

// This test verifies the vectorization of Load and Store Ops.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
// Note, the %n_elements doesn't have a "tt.divisibility" hint, so Triton assumes it's divisibility is 1, this should effect the mask's alignment and further restrict the load/store ops' vector width to be 1.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  tt.func @vecadd_masked_vec1(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n_elements: i32) {
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked>
    %3 = tt.splat %1 : i32 -> tensor<64xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<64xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %6 = tt.addptr %5, %4 : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %8 = tt.addptr %7, %4 : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    %9 = tt.splat %n_elements : i32 -> tensor<64xi32, #blocked>
    %10 = arith.cmpi "slt", %4, %9 : tensor<64xi32, #blocked>
    // load op has a vector width = 1 due to the %mask's alignment
    // CHECK: ld.global.b32
    %11 = tt.load %6, %10 : tensor<64x!tt.ptr<f32>, #blocked>
    %12 = tt.load %8, %10 : tensor<64x!tt.ptr<f32>, #blocked>
    %13 = arith.addf %11, %12 : tensor<64xf32, #blocked>
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %15 = tt.addptr %14, %4 : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    tt.store %15, %13, %10 : tensor<64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: global_load_store_vec2
    tt.func @global_load_store_vec2(%arg0: !tt.ptr<f32> {tt.divisibility = 8 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 8 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 8 : i32}, %arg3: i32) {
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %6 = tt.addptr %5, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %8 = tt.addptr %7, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Load 8 elements from A with four vectorized load instruction
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>

    // Load 8 elements from B with four vectorized load instruction
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>

    %9 = tt.load %6 : tensor<256x!tt.ptr<f32>, #blocked0>
    %10 = tt.load %8 : tensor<256x!tt.ptr<f32>, #blocked0>
    %11 = arith.addf %9, %10 : tensor<256xf32, #blocked0>
    %12 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %13 = tt.addptr %12, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Store 8 elements to global with four vectorized store instruction
    // CHECK: llvm.store {{.*}} <alignment = 8> : vector<2xf32>, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 8> : vector<2xf32>, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 8> : vector<2xf32>, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 8> : vector<2xf32>, !llvm.ptr<1>
    tt.store %13, %11 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
    // CHECK-LABEL: global_load_store_vec2
    tt.func @global_load_store_vec2(%arg0: !tt.ptr<f32> {tt.divisibility = 8 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 8 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 8 : i32}, %arg3: i32) {
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %6 = tt.addptr %5, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %8 = tt.addptr %7, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Load 8 elements from A with four vectorized load instruction
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>

    // Load 8 elements from B with four vectorized load instruction
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>
    // CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<1> -> vector<2xf32>

    %9 = tt.load %6 : tensor<256x!tt.ptr<f32>, #blocked0>
    %10 = tt.load %8 : tensor<256x!tt.ptr<f32>, #blocked0>
    %11 = arith.addf %9, %10 : tensor<256xf32, #blocked0>
    %12 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %13 = tt.addptr %12, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Store 8 elements to global with four vectorized store instruction
    // CHECK: llvm.store {{.*}} <alignment = 8> : vector<2xf32>, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 8> : vector<2xf32>, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 8> : vector<2xf32>, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 8> : vector<2xf32>, !llvm.ptr<1>
    tt.store %13, %11 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: global_load_store_vec8
    tt.func @global_load_store_vec8(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: i32) {
    %c256_i32 = arith.constant 256 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %3 = tt.splat %1 : i32 -> tensor<256xi32, #blocked0>
    %4 = arith.addi %3, %2 : tensor<256xi32, #blocked0>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %6 = tt.addptr %5, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %8 = tt.addptr %7, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Load 8 elements from A with two vectorized load instruction
    // CHECK: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xf32>
    // CHECK: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xf32>

    // Load 8 elements from B with two vectorized load instruction
    // CHECK: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xf32>
    // CHECK: llvm.load {{.*}} <alignment = 16> : !llvm.ptr<1> -> vector<4xf32>

    %9 = tt.load %6 : tensor<256x!tt.ptr<f32>, #blocked0>
    %10 = tt.load %8 : tensor<256x!tt.ptr<f32>, #blocked0>
    %11 = arith.addf %9, %10 : tensor<256xf32, #blocked0>
    %12 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked0>
    %13 = tt.addptr %12, %4 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>

    // Store 8 elements to global with two vectorized store instruction
    // CHECK: llvm.store {{.*}} <alignment = 16> : vector<4xf32>, !llvm.ptr<1>
    // CHECK: llvm.store {{.*}} <alignment = 16> : vector<4xf32>, !llvm.ptr<1>
    tt.store %13, %11 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

// Slice layout with 2 unique elements, but 8 total elements per thread
#blocked2d = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [2, 1], order = [0, 1]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked2d}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  // CHECK-LABEL: global_load_store_slice
  tt.func @global_load_store_slice(%arg0: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 4 : i32}, %arg3: i32) {
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #slice>
    %3 = tt.splat %1 : i32 -> tensor<128xi32, #slice>
    %4 = arith.addi %3, %2 : tensor<128xi32, #slice>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #slice>
    %6 = tt.addptr %5, %4 : tensor<128x!tt.ptr<f32>, #slice>, tensor<128xi32, #slice>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #slice>
    %8 = tt.addptr %7, %4 : tensor<128x!tt.ptr<f32>, #slice>, tensor<128xi32, #slice>

    // Load 2 element from vector0 without predicate
    // CHECK-NOT: llvm.cond_br
    // CHECK-COUNT-2: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> f32

    // Load 2 elements from vector1 without predicate
    // CHECK-NOT: llvm.cond_br
    // CHECK-COUNT-2: llvm.load {{.*}} <alignment = 4> : !llvm.ptr<1> -> f32
    %9 = tt.load %6 : tensor<128x!tt.ptr<f32>, #slice>
    %10 = tt.load %8 : tensor<128x!tt.ptr<f32>, #slice>
    %11 = arith.addf %9, %10 : tensor<128xf32, #slice>
    %12 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #slice>
    %13 = tt.addptr %12, %4 : tensor<128x!tt.ptr<f32>, #slice>, tensor<128xi32, #slice>

    // Store 2 element to global without predicate
    // CHECK-NOT: llvm.cond_br
    // CHECK-COUNT-2: llvm.store {{.*}} <alignment = 4> : f32, !llvm.ptr<1>
    tt.store %13, %11 : tensor<128x!tt.ptr<f32>, #slice>
    tt.return
  }
}

// TODO: Add a testcase to verify the optimization when ptr of the LoadOp
//       is from an addptr with const idx

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_view_broadcast
  tt.func private @basic_view_broadcast(%arg : tensor<256xf32,#blocked0>) -> tensor<256x4xf32, #blocked2> {
    // CHECK: llvm.mlir.undef
    // CHECK: %[[T0:.*]] = llvm.extractvalue
    // CHECK: %[[T1:.*]] = llvm.extractvalue
    %0 = tt.reshape %arg : tensor<256xf32, #blocked0> -> tensor<256x1xf32,#blocked2>
    // CHECK: llvm.insertvalue %[[T0]]
    // CHECK: llvm.insertvalue %[[T1]]
    // CHECK: llvm.insertvalue %[[T0]]
    // CHECK: llvm.insertvalue %[[T1]]
    // CHECK: llvm.insertvalue %[[T0]]
    // CHECK: llvm.insertvalue %[[T1]]
    // CHECK: llvm.insertvalue %[[T0]]
    // CHECK: llvm.insertvalue %[[T1]]
    %1 = tt.broadcast %0 : tensor<256x1xf32,#blocked2> -> tensor<256x4xf32, #blocked2>
    tt.return %1 : tensor<256x4xf32, #blocked2>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: basic_make_range
  tt.func private @basic_make_range() -> tensor<256xi32, #blocked0> {
    // CHECK: llvm.mlir.undef
    // CHECK: nvvm.read.ptx.sreg.tid.x
    // CHECK: llvm.insertvalue
    // CHECK: llvm.insertvalue
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    tt.return %0 : tensor<256xi32, #blocked0>
  }
}


// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: sliced_layout_make_range
  tt.func private @sliced_layout_make_range() -> tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked0}>> {
    // CHECK: llvm.mlir.undef
    // CHECK: nvvm.read.ptx.sreg.tid.x
    // CHECK: llvm.insertvalue
    // CHECK: llvm.insertvalue
    // CHECK: llvm.insertvalue
    // CHECK: llvm.insertvalue
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked0}>>
    tt.return %0 : tensor<16xi32, #ttg.slice<{dim = 0, parent = #blocked0}>>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_addf
  tt.func private @basic_addf(%arg0 : tensor<256xf32,#blocked0>, %arg1 : tensor<256xf32,#blocked0>) -> tensor<256xf32,#blocked0> {
    // CHECK: llvm.fadd
    // CHECK: llvm.fadd
    %1 = arith.addf %arg0, %arg1 : tensor<256xf32,#blocked0>
    tt.return %1 : tensor<256xf32,#blocked0>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_addi
  tt.func private @basic_addi(%arg0 : tensor<256xi32,#blocked0>, %arg1 : tensor<256xi32,#blocked0>) -> tensor<256xi32,#blocked0> {
    // CHECK: llvm.add
    // CHECK: llvm.add
    %1 = arith.addi %arg0, %arg1 : tensor<256xi32,#blocked0>
    tt.return %1 : tensor<256xi32,#blocked0>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_program_id
  tt.func private @basic_program_id() -> i32 {
    // CHECK: nvvm.read.ptx.sreg.ctaid.x : i32
    %0 = tt.get_program_id x : i32
    tt.return %0 : i32
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_addptr
  tt.func private @basic_addptr(%arg0 : tensor<256x!tt.ptr<f32>,#blocked0>, %arg1 : tensor<256xi32,#blocked0>) -> tensor<256x!tt.ptr<f32>, #blocked0> {
    // CHECK: llvm.getelementptr
    // CHECK: llvm.getelementptr
    %0 = tt.addptr %arg0, %arg1 : tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xi32, #blocked0>
    tt.return %0 : tensor<256x!tt.ptr<f32>, #blocked0>
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: basic_alloc_tensor
  tt.func private @basic_alloc_tensor() -> !ttg.memdesc<16x16xf16, #shared0, #smem, mutable> {
    // CHECK: llvm.insertvalue %arg0, {{.*}}[0] : !llvm.struct<(ptr<3>, i32, i32)>
    %0 = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #shared0, #smem, mutable>
    tt.return %0 : !ttg.memdesc<16x16xf16, #shared0, #smem, mutable>
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: rank_reducing_subview
  tt.func private @rank_reducing_subview() -> !ttg.memdesc<16x32xf32, #shared0, #smem, mutable> {
    // CHECK: %[[STRIDE:.*]] = llvm.mlir.constant(512 : i32) : i32
    // CHECK: %[[BASE:.*]] = llvm.getelementptr %arg0[1536]
    // CHECK: %[[OFFSET:.*]] = llvm.mul %{{.*}}, %[[STRIDE]] : i32
    // CHECK: %[[SUBVIEW:.*]] = llvm.getelementptr %[[BASE]][%[[OFFSET]]]
    // CHECK: llvm.insertvalue %[[SUBVIEW]], {{.*}}[0]
    %index = arith.constant 1 : i32
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x16x32xf32, #shared0, #smem, mutable>
    %sub = ttg.memdesc_subslice %0 [3, 0, 0] : !ttg.memdesc<128x16x32xf32, #shared0, #smem, mutable> -> !ttg.memdesc<3x16x32xf32, #shared0, #smem, mutable, 128x16x32>
    %1 = ttg.memdesc_index %sub[%index] : !ttg.memdesc<3x16x32xf32, #shared0, #smem, mutable, 128x16x32> -> !ttg.memdesc<16x32xf32, #shared0, #smem, mutable>
    tt.return %1 : !ttg.memdesc<16x32xf32, #shared0, #smem, mutable>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_async_wait
  tt.func @basic_async_wait() {
    // CHECK: nvvm.cp.async.wait.group 4
    ttg.async_wait {num = 4: i32}
    tt.return
  }
}

// -----

#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 8], order = [0, 1]}>
#slice1d0 = #ttg.slice<{dim = 0, parent = #blocked1}>
#shared1D = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 8, order = [0]}>
#shared2D = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK-LABEL: basic_insert_slice_async_1d
  tt.func @basic_insert_slice_async_1d(%arg0: !tt.ptr<i64> {tt.divisibility = 16 : i32}) {
    %c0_i32 = arith.constant 0 : i32
    %cst_2 = arith.constant dense<64> : tensor<64xi32, #slice1d0>
    %58 = tt.splat %arg0 : !tt.ptr<i64> -> tensor<64x!tt.ptr<i64>, #slice1d0>
    %24 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #slice1d0>
    %59 = tt.addptr %58, %24 : tensor<64x!tt.ptr<i64>, #slice1d0>, tensor<64xi32, #slice1d0>
    %66 = tt.addptr %59, %cst_2 : tensor<64x!tt.ptr<i64>, #slice1d0>, tensor<64xi32, #slice1d0>
    %71 = ttg.local_alloc : () -> !ttg.memdesc<2x64xi64, #shared1D, #smem, mutable>
    %subview = ttg.memdesc_index %71[%c0_i32] :
      !ttg.memdesc<2x64xi64, #shared1D, #smem, mutable> ->
      !ttg.memdesc<64xi64, #shared1D, #smem, mutable>
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att
    // CHECK-SAME: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    // CHECK: nvvm.cp.async.commit.group
    %73 = ttg.async_copy_global_to_local %66, %subview : tensor<64x!tt.ptr<i64>, #slice1d0> -> !ttg.memdesc<64xi64, #shared1D, #smem, mutable>
    ttg.async_commit_group tokens %73
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared1D = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 8, order = [0]}>
#smem = #ttg.shared_memory
#async_l2_policy = #ttng.cache_policy<l1 = evict_last, l2_primary = evict_last, l2_secondary = evict_unchanged, l2_fraction = 8.200000e-01 : f32, l2_prefetch_size = 256 : i32>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: async_cp_contiguity_hint
  tt.func @async_cp_contiguity_hint(%v: tensor<256x!tt.ptr<f16>, #blocked>, %smem: !ttg.memdesc<256xf16, #shared1D, #smem, mutable>) {
    // CHECK: cp.async.ca.shared.global [ ${{.*}} + 0 ], [ ${{.*}} + 0 ], 0x8, 0x8
    %0 = ttg.async_copy_global_to_local %v, %smem {contiguity = 4 : i32} : tensor<256x!tt.ptr<f16>, #blocked> -> !ttg.memdesc<256xf16, #shared1D, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: async_cp_detailed_cache_policy
  tt.func @async_cp_detailed_cache_policy(%v: tensor<256x!tt.ptr<f16>, #blocked>, %smem: !ttg.memdesc<256xf16, #shared1D, #smem, mutable>) {
    // OLD-PTX-NOT: createpolicy
    // PTX94: createpolicy.fractional.L2::evict_last.b64 $0, {{0\.8.*}};
    // CHECK-NOT: L1::evict_last
    // OLD-PTX: cp.async.ca.shared.global.L2::256B {{.*}}, 0x8, 0x8;
    // PTX94: cp.async.ca.shared.global.L2::256B.L2::cache_hint {{.*}}, 0x8, 0x8, ${{[0-9]+}};
    %0 = ttg.async_copy_global_to_local %v, %smem {cachePolicy = #async_l2_policy, contiguity = 4 : i32} : tensor<256x!tt.ptr<f16>, #blocked> -> !ttg.memdesc<256xf16, #shared1D, #smem, mutable>
    tt.return
  }
}


// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [0]}>
#smem = #ttg.shared_memory
#ca = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>
#cg = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>
#evict_first = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>
#evict_last = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>
#detailed_ca = #ttng.cache_policy<cache_modifier = ca, l2_primary = evict_last, l2_secondary = evict_unchanged, l2_fraction = 5.000000e-01 : f32, l2_prefetch_size = 128 : i32>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: async_cp_ca_16_bytes
  tt.func @async_cp_ca_16_bytes(%src: tensor<256x!tt.ptr<f32>, #blocked>, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>) {
    // CHECK: cp.async.ca.shared.global {{.*}}, 0x10, 0x10;
    %0 = ttg.async_copy_global_to_local %src, %dst {cachePolicy = #ca, contiguity = 4 : i32} : tensor<256x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: async_cp_detailed_ca_16_bytes
  tt.func @async_cp_detailed_ca_16_bytes(%src: tensor<256x!tt.ptr<f32>, #blocked>, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>) {
    // OLD-PTX-NOT: createpolicy
    // PTX94: createpolicy.fractional.L2::evict_last.b64 $0, 0.5;
    // OLD-PTX: cp.async.ca.shared.global.L2::128B {{.*}}, 0x10, 0x10;
    // PTX94: cp.async.ca.shared.global.L2::128B.L2::cache_hint {{.*}}, 0x10, 0x10, ${{[0-9]+}};
    %0 = ttg.async_copy_global_to_local %src, %dst {cachePolicy = #detailed_ca, contiguity = 4 : i32} : tensor<256x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    tt.return
  }

  // Legacy eviction policies use fractional L2 policies with a fraction of 1.0.
  // CHECK-LABEL: async_cp_evict_first_masked_8_bytes
  tt.func @async_cp_evict_first_masked_8_bytes(%src: tensor<256x!tt.ptr<f32>, #blocked>, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>, %valid: i1) {
    // OLD-PTX-NOT: createpolicy
    // PTX94: createpolicy.fractional.L2::evict_first.b64 $0, 1.0;
    // CHECK: llvm.xor
    // OLD-PTX: cp.async.ca.shared.global {{.*}}, 0x8, ${{[0-9]+}};
    // OLD-PTX-SAME: "r,l,b
    // PTX94: cp.async.ca.shared.global.L2::cache_hint {{.*}}, 0x8, ${{[0-9]+}}, ${{[0-9]+}};
    // PTX94-SAME: "r,l,b,l
    %mask = tt.splat %valid : i1 -> tensor<256xi1, #blocked>
    %0 = ttg.async_copy_global_to_local %src, %dst mask %mask {cachePolicy = #evict_first, contiguity = 2 : i32} : tensor<256x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: async_cp_evict_last_16_bytes
  tt.func @async_cp_evict_last_16_bytes(%src: tensor<256x!tt.ptr<f32>, #blocked>, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>) {
    // OLD-PTX-NOT: createpolicy
    // PTX94: createpolicy.fractional.L2::evict_last.b64 $0, 1.0;
    // OLD-PTX: cp.async.cg.shared.global {{.*}}, 0x10, 0x10;
    // PTX94: cp.async.cg.shared.global.L2::cache_hint {{.*}}, 0x10, 0x10, ${{[0-9]+}};
    %0 = ttg.async_copy_global_to_local %src, %dst {cachePolicy = #evict_last, contiguity = 4 : i32} : tensor<256x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: async_cp_cg_16_bytes
  tt.func @async_cp_cg_16_bytes(%src: tensor<256x!tt.ptr<f32>, #blocked>, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>) {
    // CHECK: cp.async.cg.shared.global {{.*}}, 0x10, 0x10;
    %0 = ttg.async_copy_global_to_local %src, %dst {cachePolicy = #cg, contiguity = 4 : i32} : tensor<256x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    tt.return
  }

  // Smaller transfers must use ca because cp.async.cg only supports 16 bytes.
  // CHECK-LABEL: async_cp_cg_8_bytes
  tt.func @async_cp_cg_8_bytes(%src: tensor<256x!tt.ptr<f32>, #blocked>, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>) {
    // CHECK: cp.async.ca.shared.global {{.*}}, 0x8, 0x8;
    %0 = ttg.async_copy_global_to_local %src, %dst {cachePolicy = #cg, contiguity = 2 : i32} : tensor<256x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: async_cp_cg_4_bytes
  tt.func @async_cp_cg_4_bytes(%src: tensor<256x!tt.ptr<f32>, #blocked>, %dst: !ttg.memdesc<256xf32, #shared, #smem, mutable>) {
    // CHECK: cp.async.ca.shared.global {{.*}}, 0x4, 0x4;
    %0 = ttg.async_copy_global_to_local %src, %dst {cachePolicy = #cg} : tensor<256x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#block0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#block1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#block2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#block3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice2d1 = #ttg.slice<{dim = 1, parent=#block2}>
#slice3d0 = #ttg.slice<{dim = 0, parent=#block3}>
#AL = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_insert_slice_async_v4
  tt.func @basic_insert_slice_async_v4(%arg0: !tt.ptr<f32> {tt.divisibility = 32 : i32}) {
    %off0_ = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #slice2d1>
    %off1_ = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #slice3d0>
    %off0 = tt.expand_dims %off0_ {axis = 1 : i32} : tensor<16xi32, #slice2d1> -> tensor<16x1xi32, #block2>
    %off1 = tt.expand_dims %off1_ {axis = 0 : i32} : tensor<64xi32, #slice3d0> -> tensor<1x64xi32, #block3>
    %broadcast_off0_scalar = tt.broadcast %off0 : tensor<16x1xi32, #block2> -> tensor<16x64xi32, #block2>
    %cst_scalar = arith.constant 64 : i32
    %cst = tt.splat %cst_scalar : i32 -> tensor<16x64xi32, #block2>
    %broadcast_off0_ = arith.muli %broadcast_off0_scalar, %cst : tensor<16x64xi32, #block2>
    %broadcast_off1_ = tt.broadcast %off1 : tensor<1x64xi32, #block3> -> tensor<16x64xi32, #block3>
    %broadcast_off0 = ttg.convert_layout %broadcast_off0_ : tensor<16x64xi32, #block2> -> tensor<16x64xi32, #AL>
    %broadcast_off1 = ttg.convert_layout %broadcast_off1_ : tensor<16x64xi32, #block3> -> tensor<16x64xi32, #AL>
    %off = arith.addi %broadcast_off0, %broadcast_off1 : tensor<16x64xi32, #AL>
    %a_init = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x64x!tt.ptr<f32>, #AL>
    %a_ptr = tt.addptr %a_init, %off : tensor<16x64x!tt.ptr<f32>, #AL>, tensor<16x64xi32, #AL>
    %tensor = ttg.local_alloc : () -> !ttg.memdesc<16x64xf32, #A, #smem, mutable>
    %index = arith.constant 1 : i32

    // CHECK-COUNT-2: nvvm.cp.async.shared.global {{.*}}, 16, cache = cg
    // CHECK: nvvm.cp.async.commit.group
    %a = ttg.async_copy_global_to_local %a_ptr, %tensor : tensor<16x64x!tt.ptr<f32>, #AL> -> !ttg.memdesc<16x64xf32, #A, #smem, mutable>
    ttg.async_commit_group
    tt.return
  }
}

// -----

#block0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#block1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#block2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#block3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice2d1 = #ttg.slice<{dim = 1, parent=#block2}>
#slice3d0 = #ttg.slice<{dim = 0, parent=#block3}>
#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_insert_slice_async_v1
  tt.func @basic_insert_slice_async_v1(%arg0: !tt.ptr<f32> {tt.divisibility = 4 : i32}) {
    %off0_ = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #slice2d1>
    %off1_ = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #slice3d0>
    %off0 = tt.expand_dims %off0_ {axis = 1 : i32} : tensor<16xi32, #slice2d1> -> tensor<16x1xi32, #block2>
    %off1 = tt.expand_dims %off1_ {axis = 0 : i32} : tensor<32xi32, #slice3d0> -> tensor<1x32xi32, #block3>
    %broadcast_off0_scalar = tt.broadcast %off0 : tensor<16x1xi32, #block2> -> tensor<16x32xi32, #block2>
    %cst_scalar = arith.constant 32 : i32
    %cst = tt.splat %cst_scalar : i32 -> tensor<16x32xi32, #block2>
    %broadcast_off0_ = arith.muli %broadcast_off0_scalar, %cst : tensor<16x32xi32, #block2>
    %broadcast_off1_ = tt.broadcast %off1 : tensor<1x32xi32, #block3> -> tensor<16x32xi32, #block3>
    %broadcast_off0 = ttg.convert_layout %broadcast_off0_ : tensor<16x32xi32, #block2> -> tensor<16x32xi32, #AL>
    %broadcast_off1 = ttg.convert_layout %broadcast_off1_ : tensor<16x32xi32, #block3> -> tensor<16x32xi32, #AL>
    %off = arith.addi %broadcast_off0, %broadcast_off1 : tensor<16x32xi32, #AL>
    %a_init = tt.splat %arg0 : !tt.ptr<f32> -> tensor<16x32x!tt.ptr<f32>, #AL>
    %a_ptr = tt.addptr %a_init, %off : tensor<16x32x!tt.ptr<f32>, #AL>, tensor<16x32xi32, #AL>
    %tensor = ttg.local_alloc : () -> !ttg.memdesc<16x32xf32, #A, #smem, mutable>
    %index = arith.constant 1 : i32

    // CHECK-COUNT-4: nvvm.cp.async.shared.global {{.*}}, 4, cache = ca
    // CHECK: nvvm.cp.async.commit.group
    %a = ttg.async_copy_global_to_local %a_ptr, %tensor : tensor<16x32x!tt.ptr<f32>, #AL> -> !ttg.memdesc<16x32xf32, #A, #smem, mutable>
    ttg.async_commit_group
    tt.return
  }
}

// -----

#block0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#block2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#block3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice2d1 = #ttg.slice<{dim = 1, parent=#block2}>
#slice3d0 = #ttg.slice<{dim = 0, parent=#block3}>
#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_insert_slice_async_v1_multictas
  tt.func @basic_insert_slice_async_v1_multictas(%arg0: !tt.ptr<f32> {tt.divisibility = 4 : i32}) {
    %off0_ = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #slice2d1>
    %off1_ = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #slice3d0>
    %off0 = tt.expand_dims %off0_ {axis = 1 : i32} : tensor<32xi32, #slice2d1> -> tensor<32x1xi32, #block2>
    %off1 = tt.expand_dims %off1_ {axis = 0 : i32} : tensor<32xi32, #slice3d0> -> tensor<1x32xi32, #block3>
    %broadcast_off0_scalar = tt.broadcast %off0 : tensor<32x1xi32, #block2> -> tensor<32x32xi32, #block2>
    %cst_scalar = arith.constant 32 : i32
    %cst = tt.splat %cst_scalar : i32 -> tensor<32x32xi32, #block2>
    %broadcast_off0_ = arith.muli %broadcast_off0_scalar, %cst : tensor<32x32xi32, #block2>
    %broadcast_off1_ = tt.broadcast %off1 : tensor<1x32xi32, #block3> -> tensor<32x32xi32, #block3>
    %broadcast_off0 = ttg.convert_layout %broadcast_off0_ : tensor<32x32xi32, #block2> -> tensor<32x32xi32, #AL>
    %broadcast_off1 = ttg.convert_layout %broadcast_off1_ : tensor<32x32xi32, #block3> -> tensor<32x32xi32, #AL>
    %off = arith.addi %broadcast_off0, %broadcast_off1 : tensor<32x32xi32, #AL>
    %a_init = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #AL>
    %a_ptr = tt.addptr %a_init, %off : tensor<32x32x!tt.ptr<f32>, #AL>, tensor<32x32xi32, #AL>
    %tensor = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #A, #smem, mutable>
    %index = arith.constant 1 : i32

    // CHECK-COUNT-8: nvvm.cp.async.shared.global {{.*}}, 4, cache = ca
    // CHECK: nvvm.cp.async.commit.group
    %a = ttg.async_copy_global_to_local %a_ptr, %tensor : tensor<32x32x!tt.ptr<f32>, #AL> -> !ttg.memdesc<32x32xf32, #A, #smem, mutable>
    ttg.async_commit_group
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: basic_splat
  tt.func private @basic_splat(%ptr: !tt.ptr<f32>) -> tensor<256x!tt.ptr<f32>,#blocked0> {
    // CHECK: llvm.mlir.undef
    // CHECK: llvm.insertvalue
    // CHECK: llvm.insertvalue
    %0 = tt.splat %ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>,#blocked0>
    tt.return %0 : tensor<256x!tt.ptr<f32>,#blocked0>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: basic_store
  tt.func @basic_store(%ptrs: tensor<256x!tt.ptr<f32>, #blocked0>, %vals: tensor<256xf32, #blocked0>, %mask: tensor<256xi1, #blocked0>) {
    // CHECK: llvm.inline_asm
    // CHECK-SAME: st.global.b32 [ ${{.*}} + 0 ], { ${{.*}} };
    // CHECK: llvm.inline_asm
    // CHECK-SAME: st.global.b32 [ ${{.*}} + 0 ], { ${{.*}} };
    tt.store %ptrs, %vals, %mask : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [16, 2], threadsPerWarp = [2, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  //CHECK-LABEL: @convert_layout_blocked_blocked_shuffle_swap
  tt.func private @convert_layout_blocked_blocked_shuffle_swap(%arg0: tensor<32x32xi32, #blocked0>) -> tensor<32x32xi32, #blocked1> {
    //CHECK-COUNT-32: llvm.select
    //CHECK-COUNT-32: nvvm.shfl.sync
    //CHECK-COUNT-32: llvm.select
    %0 = ttg.convert_layout %arg0 : tensor<32x32xi32, #blocked0> -> tensor<32x32xi32, #blocked1>
    tt.return %0 : tensor<32x32xi32, #blocked1>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [32, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [16, 2], threadsPerWarp = [2, 16], warpsPerCTA = [1, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  //CHECK-LABEL: @convert_layout_blocked_blocked_shuffle_ship
  tt.func private @convert_layout_blocked_blocked_shuffle_ship(%arg0: tensor<32x32xi32, #blocked0>) -> tensor<32x32xi32, #blocked1> {
    //CHECK-COUNT-16: nvvm.shfl.sync
    %0 = ttg.convert_layout %arg0 : tensor<32x32xi32, #blocked0> -> tensor<32x32xi32, #blocked1>
    tt.return %0 : tensor<32x32xi32, #blocked1>
  }
}

// -----

#linear0 = #ttg.linear<{register=[[1, 0], [2, 0], [4, 0]], lane=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], warp=[], block=[]}>
#linear1 = #ttg.linear<{register=[[1, 0], [2, 0], [0, 1]], lane=[[4, 0], [0, 2], [0, 4], [0, 8], [0, 16]], warp=[], block=[]}>
module attributes {"ttg.num-warps" = 1 : i32} {
  //CHECK-LABEL: @convert_layout_shuffle_packed_4xi1
  tt.func private @convert_layout_shuffle_packed_4xi1(%arg0: tensor<8x32xi1, #linear0>) -> tensor<8x32xi1, #linear1> {
    //CHECK: llvm.select
    //CHECK: nvvm.shfl.sync
    //CHECK-COUNT-2: llvm.select
    %0 = ttg.convert_layout %arg0 : tensor<8x32xi1, #linear0> -> tensor<8x32xi1, #linear1>
    tt.return %0 : tensor<8x32xi1, #linear1>
  }
}

// -----

#broadcast_src = #ttg.linear<{register=[[0, 1], [0, 2]], lane=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp=[[32, 0], [64, 0], [0, 0]], block=[]}>
#broadcast_dst = #ttg.linear<{register=[[0, 1], [0, 2], [8, 0]], lane=[[0, 0], [0, 0], [1, 0], [2, 0], [4, 0]], warp=[[32, 0], [64, 0], [16, 0]], block=[]}>
#broadcast_expanded = #ttg.linear<{register=[[0, 1], [0, 2], [4, 0], [8, 0]], lane=[[0, 0], [0, 0], [0, 0], [1, 0], [2, 0]], warp=[[32, 0], [64, 0], [16, 0]], block=[]}>
#register_src = #ttg.linear<{register=[[32, 0]], lane=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp=[[0, 0], [64, 0], [0, 0]], block=[]}>
#register_dst = #ttg.linear<{register=[], lane=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp=[[32, 0], [64, 0], [0, 0]], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // The source repeats its rows in warp ^ 4. Packed columns share a source lane.
  // CHECK-LABEL: @convert_layout_broadcast_warp
  tt.func @convert_layout_broadcast_warp(%arg0: tensor<128x4xf16, #broadcast_src>) {
    // CHECK-NOT: nvvm.bar
    // CHECK-COUNT-4: nvvm.shfl.sync
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<128x4xf16, #broadcast_src> -> tensor<128x4xf16, #broadcast_dst>
    tt.return
  }

  // Two register bits select source lanes, exceeding the shuffle heuristic.
  // CHECK-LABEL: @convert_layout_broadcast_warp_expanded
  tt.func @convert_layout_broadcast_warp_expanded(%arg0: tensor<128x4xf16, #broadcast_src>) {
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: nvvm.barrier
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<128x4xf16, #broadcast_src> -> tensor<128x4xf16, #broadcast_expanded>
    tt.return
  }

  // Reversing the conversion requires values from another warp.
  // CHECK-LABEL: @convert_layout_broadcast_warp_reverse
  tt.func @convert_layout_broadcast_warp_reverse(%arg0: tensor<128x4xf16, #broadcast_dst>) {
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: nvvm.barrier
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<128x4xf16, #broadcast_dst> -> tensor<128x4xf16, #broadcast_src>
    tt.return
  }

  // The source register is warp & 1, so keep the shared-memory fallback.
  // CHECK-LABEL: @convert_layout_warp_dependent_register
  tt.func @convert_layout_warp_dependent_register(%arg0: tensor<128x1xf32, #register_src>) {
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: nvvm.barrier
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<128x1xf32, #register_src> -> tensor<128x1xf32, #register_dst>
    tt.return
  }
}

// -----

#src = #ttg.linear<{register=[[1]], lane=[[2], [4], [8], [16], [32]], warp=[[0]], block=[]}>
#dst = #ttg.linear<{register=[], lane=[[1], [2], [4], [8], [16]], warp=[[32]], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  // CHECK-LABEL: @convert_layout_warp_broadcast_register_select
  tt.func private @convert_layout_warp_broadcast_register_select(%arg0: tensor<64xi32, #src>) -> tensor<64xi32, #dst> {
    // CHECK: %[[PRE_TRUE:.*]] = llvm.mlir.constant(true)
    // CHECK: llvm.select %[[PRE_TRUE]]
    // CHECK-NOT: nvvm.bar
    // CHECK-COUNT-2: nvvm.shfl.sync
    // CHECK: llvm.select
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<64xi32, #src> -> tensor<64xi32, #dst>
    tt.return %0 : tensor<64xi32, #dst>
  }
}

// -----

#src = #ttg.linear<{register=[[1], [2]], lane=[[4], [8], [16], [32], [64]], warp=[[0]], block=[]}>
#dst = #ttg.linear<{register=[[4], [1], [2]], lane=[[0], [8], [16], [32], [0]], warp=[[64]], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  // CHECK-LABEL: @convert_layout_warp_broadcast_packed_permutation
  tt.func private @convert_layout_warp_broadcast_packed_permutation(%arg0: tensor<128xi8, #src>) -> tensor<128xi8, #dst> {
    // CHECK-DAG: %[[POST_TRUE:.*]] = llvm.mlir.constant(true)
    // Packed output still needs byte permutations with a constant predicate.
    // CHECK-NOT: nvvm.bar
    // CHECK-COUNT-2: nvvm.shfl.sync
    // CHECK: llvm.select %[[POST_TRUE]]
    // CHECK: llvm.select %[[POST_TRUE]]
    // CHECK-COUNT-2: nvvm.prmt
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<128xi8, #src> -> tensor<128xi8, #dst>
    tt.return %0 : tensor<128xi8, #dst>
  }
}

// -----

#src = #ttg.linear<{register=[], lane=[[1], [2], [4], [8], [16]], warp=[[32], [0]], block=[[0]]}>
#dst = #ttg.linear<{register=[], lane=[[0], [1], [2], [4], [8]], warp=[[32], [0]], block=[[16]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @convert_layout_cta_broadcast
  tt.func @convert_layout_cta_broadcast(%arg0: tensor<64xi32, #src>) {
    // CHECK: nvg.cluster_id
    // CHECK-NOT: nvvm.bar
    // CHECK: nvvm.shfl.sync idx
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK-NOT: nvvm.bar
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<64xi32, #src> -> tensor<64xi32, #dst>
    tt.return
  }
}

// -----

#src = #ttg.generic_linear<{register=[[32], [64]], lane=[[1], [2], [4], [8], [16]], warp=[[192], [256]], block=[]}>
#dst = #ttg.generic_linear<{register=[[32], [16]], lane=[[1], [2], [4], [8], [64]], warp=[[192], [256]], block=[]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // This register/warp swizzle falls back to shared memory.
  // CHECK-LABEL: @convert_layout_generic_warp_swizzle
  tt.func @convert_layout_generic_warp_swizzle(%arg0: tensor<512xf64, #src>) {
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: nvvm.bar.warp.sync
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: llvm.return
    %0 = ttg.convert_layout %arg0 : tensor<512xf64, #src> -> tensor<512xf64, #dst>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: convert_layout_blocked_blocked
  tt.func private @convert_layout_blocked_blocked(%arg0: tensor<32x32xf32, #blocked0>) -> tensor<32x32xf32, #blocked1> {
    // CHECK-COUNT-8: llvm.store
    // CHECK-: nvvm.barrier
    // CHECK-COUNT-8: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<32x32xf32, #blocked0> -> tensor<32x32xf32, #blocked1>
    tt.return %0 : tensor<32x32xf32, #blocked1>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: convert_layout_blocked_blocked_vec
  tt.func private @convert_layout_blocked_blocked_vec(%arg0: tensor<32x32xf32, #blocked0>) -> tensor<32x32xf32, #blocked1> {
    // CHECK: llvm.store
    // CHECK: llvm.store
    // CHECK: nvvm.barrier
    // CHECK: llvm.load
    // CHECK: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<32x32xf32, #blocked0> -> tensor<32x32xf32, #blocked1>
    tt.return %0 : tensor<32x32xf32, #blocked1>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 2], warpsPerCTA = [1, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {

// CHECK-LABEL: convert_layout_ptr_element
tt.func private @convert_layout_ptr_element(%arg0: tensor<16x16x!tt.ptr<i32>, #blocked0>) -> tensor<16x16x!tt.ptr<i32>, #blocked2> {
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.inttoptr
  %0 = ttg.convert_layout %arg0 : tensor<16x16x!tt.ptr<i32>, #blocked0> -> tensor<16x16x!tt.ptr<i32>, #blocked2>
  tt.return %0 : tensor<16x16x!tt.ptr<i32>, #blocked2>
}

}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: convert_layout_blocked_blocked_multi_rep
  tt.func @convert_layout_blocked_blocked_multi_rep(%arg0: tensor<32x32xf32, #blocked0>) {
    // CHECK: llvm.mlir.addressof @global_smem
    // CHECK: llvm.store {{.*}} vector<4xi32>
    // CHECK: nvvm.bar.warp.sync
    // CHECK: nvvm.ldmatrix %{{.*}} : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32, i32, i32)>
    // CHECK: nvvm.bar.warp.sync
    // CHECK: llvm.store {{.*}} vector<4xi32>
    // CHECK: nvvm.bar.warp.sync
    // CHECK: nvvm.ldmatrix %{{.*}} : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32, i32, i32)>
    %0 = ttg.convert_layout %arg0 : tensor<32x32xf32, #blocked0> -> tensor<32x32xf32, #blocked1>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase=1, maxPhase=1, order = [1, 0]}>
#mma0 = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma0, kWidth=2}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma0, kWidth=2}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_dot_ldmatrix
  tt.func @convert_dot_ldmatrix(%A: tensor<16x16xf16, #blocked0>, %B: tensor<16x16xf16, #blocked0>) {
    %AA = ttg.local_alloc %A : (tensor<16x16xf16, #blocked0>) -> !ttg.memdesc<16x16xf16, #shared0, #smem>
    %BB = ttg.local_alloc %B : (tensor<16x16xf16, #blocked0>) -> !ttg.memdesc<16x16xf16, #shared0, #smem>
    // CHECK: nvvm.ldmatrix %{{.*}}, num = 4, layout = <row>, shape = <m = 8, n = 8>, element_type = <b16> : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32, i32, i32)>
    // CHECK: nvvm.ldmatrix %{{.*}}, num = 4, layout = <col>, shape = <m = 8, n = 8>, element_type = <b16> : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32, i32, i32)>
    // CHECK-NOT: nvvm.ldmatrix
    %AA_DOT = ttg.local_load %AA : !ttg.memdesc<16x16xf16, #shared0, #smem> -> tensor<16x16xf16, #dot_operand_a>
    %BB_DOT = ttg.local_load %BB : !ttg.memdesc<16x16xf16, #shared0, #smem> -> tensor<16x16xf16, #dot_operand_b>
    %cst0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma0>

    // CHECK-COUNT-2: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 16>{{.*}}layout_a = row{{.*}}layout_b = col : (vector<2xf16>, vector<2xf16>, f32) -> !llvm.struct<(f32, f32, f32, f32)>
    %D = tt.dot %AA_DOT, %BB_DOT, %cst0 : tensor<16x16xf16, #dot_operand_a> * tensor<16x16xf16, #dot_operand_b> -> tensor<16x16xf32, #mma0>

    tt.return
  }
}

// -----

#src = #ttg.linear<{register=[[1], [2], [4], [32]], lane=[[0], [8], [16], [64], [128]], warp=[[256]], block=[]}>
#dst = #ttg.linear<{register=[[1], [128], [256], [32]], lane=[[2], [4], [0], [8], [16]], warp=[[64]], block=[]}>
// Common register basis 32 lets both rounds reuse the same 512 bytes.
// CHECK: ttg.shared = 512 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  // CHECK-LABEL: convert_ldmatrix_broadcast_lane
  tt.func @convert_ldmatrix_broadcast_lane(%arg: tensor<512xf16, #src>) {
    // The store offset uses consecutive thread bits 1 through 5.
    // CHECK: %[[MASK:.*]] = llvm.mlir.constant(62 : i32)
    // CHECK: %[[BITS:.*]] = llvm.and %{{.*}}, %[[MASK]] : i32
    // CHECK: llvm.shl %[[BITS]],
    // CHECK: st.relaxed.cta.shared::cta.v4.b32
    // CHECK-COUNT-2: nvvm.ldmatrix {{.*}}num = 4
    %0 = ttg.convert_layout %arg : tensor<512xf16, #src> -> tensor<512xf16, #dst>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared0 = #ttg.swizzled_shared<{vec = 8, perPhase=1, maxPhase=8, order = [1, 0]}>
#mma0 = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma0, kWidth=2}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma0, kWidth=2}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_dot
  tt.func @convert_dot_ldmatrix_swizzle(%A: tensor<16x16xf16, #blocked0>, %B: tensor<16x16xf16, #blocked0>) {
    %AA = ttg.local_alloc %A : (tensor<16x16xf16, #blocked0>) -> !ttg.memdesc<16x16xf16, #shared0, #smem>
    %BB = ttg.local_alloc %B : (tensor<16x16xf16, #blocked0>) -> !ttg.memdesc<16x16xf16, #shared0, #smem>
    // CHECK: nvvm.ldmatrix %{{.*}}, num = 4, layout = <row>, shape = <m = 8, n = 8>, element_type = <b16> : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32, i32, i32)>
    // CHECK: nvvm.ldmatrix %{{.*}}, num = 4, layout = <col>, shape = <m = 8, n = 8>, element_type = <b16> : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32, i32, i32)>
    // CHECK-NOT: nvvm.ldmatrix
    %AA_DOT = ttg.local_load %AA : !ttg.memdesc<16x16xf16, #shared0, #smem> -> tensor<16x16xf16, #dot_operand_a>
    %BB_DOT = ttg.local_load %BB : !ttg.memdesc<16x16xf16, #shared0, #smem> -> tensor<16x16xf16, #dot_operand_b>
    %cst0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma0>

    // CHECK-COUNT-2: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 16>{{.*}}layout_a = row{{.*}}layout_b = col : (vector<2xf16>, vector<2xf16>, f32)
    %D = tt.dot %AA_DOT, %BB_DOT, %cst0 : tensor<16x16xf16, #dot_operand_a> * tensor<16x16xf16, #dot_operand_b> -> tensor<16x16xf32, #mma0>

    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase=1, maxPhase=8, order = [1, 0]}>
#mma0 = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma0, kWidth=2}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma0, kWidth=2}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_dot
  tt.func @convert_dot(%A: tensor<16x16xf16, #blocked0>, %B: tensor<16x16xf16, #blocked0>) {
    %AA = ttg.local_alloc %A : (tensor<16x16xf16, #blocked0>) -> !ttg.memdesc<16x16xf16, #shared0, #smem>
    %BB = ttg.local_alloc %B : (tensor<16x16xf16, #blocked0>) -> !ttg.memdesc<16x16xf16, #shared0, #smem>
    // CHECK-NOT: nvvm.ldmatrix
    %AA_DOT = ttg.local_load %AA : !ttg.memdesc<16x16xf16, #shared0, #smem> -> tensor<16x16xf16, #dot_operand_a>
    %BB_DOT = ttg.local_load %BB : !ttg.memdesc<16x16xf16, #shared0, #smem> -> tensor<16x16xf16, #dot_operand_b>
    %cst0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma0>

    // CHECK-COUNT-2: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 16>{{.*}}layout_a = row{{.*}}layout_b = col : (vector<2xf16>, vector<2xf16>, f32)
    %D = tt.dot %AA_DOT, %BB_DOT, %cst0 : tensor<16x16xf16, #dot_operand_a> * tensor<16x16xf16, #dot_operand_b> -> tensor<16x16xf32, #mma0>

    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared0 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#mma0 = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma0, kWidth=2}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma0, kWidth=2}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_dot_mmav3_shared
  tt.func @convert_dot_mmav3_shared(%A: tensor<64x64xf16, #blocked0>, %B: tensor<64x64xf16, #blocked0>) {
    %AA = ttg.local_alloc %A : (tensor<64x64xf16, #blocked0>) -> !ttg.memdesc<64x64xf16, #shared0, #smem>
    %BB = ttg.local_alloc %B : (tensor<64x64xf16, #blocked0>) -> !ttg.memdesc<64x64xf16, #shared0, #smem>
    // CHECK-COUNT-32: nvvm.ldmatrix %{{.*}} : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32, i32, i32)>
    %AA_DOT = ttg.local_load %AA : !ttg.memdesc<64x64xf16, #shared0, #smem> -> tensor<64x64xf16, #dot_operand_a>
    %BB_DOT = ttg.local_load %BB : !ttg.memdesc<64x64xf16, #shared0, #smem> -> tensor<64x64xf16, #dot_operand_b>
    %cst0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma0>

    %D = tt.dot %AA_DOT, %BB_DOT, %cst0 : tensor<64x64xf16, #dot_operand_a> * tensor<64x64xf16, #dot_operand_b> -> tensor<64x64xf32, #mma0>

    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared0 = #ttg.swizzled_shared<{vec = 16, perPhase=1, maxPhase=8, order = [1, 0]}>
#mma0 = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma0, kWidth=4}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma0, kWidth=4}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_dot_fp8
  tt.func @convert_dot_fp8(%A: tensor<8x32xf8E5M2, #blocked0>, %B: tensor<32x16xf8E5M2, #blocked0>) {
    %AA = ttg.local_alloc %A : (tensor<8x32xf8E5M2, #blocked0>) -> !ttg.memdesc<8x32xf8E5M2, #shared0, #smem>
    %BB = ttg.local_alloc %B : (tensor<32x16xf8E5M2, #blocked0>) -> !ttg.memdesc<32x16xf8E5M2, #shared0, #smem>
    // CHECK: nvvm.ldmatrix %{{.*}}, num = 2, layout = <row>, shape = <m = 8, n = 8>, element_type = <b16> : (!llvm.ptr<3>) -> !llvm.struct<(i32, i32)>
    // CHECK-NOT: nvvm.ldmatrix
    %AA_DOT = ttg.local_load %AA : !ttg.memdesc<8x32xf8E5M2, #shared0, #smem> -> tensor<8x32xf8E5M2, #dot_operand_a>
    %BB_DOT = ttg.local_load %BB : !ttg.memdesc<32x16xf8E5M2, #shared0, #smem> -> tensor<32x16xf8E5M2, #dot_operand_b>
    %cst0 = arith.constant dense<0.000000e+00> : tensor<8x16xf32, #mma0>

    // CHECK-COUNT-2: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}layout_a = row{{.*}}layout_b = col{{.*}}multiplicand_a_ptx_type = e5m2{{.*}}multiplicand_b_ptx_type = e5m2 : (i32, i32, f32)
    %D = tt.dot %AA_DOT, %BB_DOT, %cst0 : tensor<8x32xf8E5M2, #dot_operand_a> * tensor<32x16xf8E5M2, #dot_operand_b> -> tensor<8x16xf32, #mma0>

    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: convert_layout_transpose
  tt.func private @convert_layout_transpose(%arg0: tensor<128x128xf8E5M2, #blocked>) -> tensor<128x128xf8E5M2, #blocked1> {
    // CHECK-COUNT-128: llvm.store {{.*}} vector<1xi8>
    // CHECK: nvvm.barrier
    // CHECK-COUNT-32: llvm.load {{.*}} vector<4xi8>
    %0 = ttg.convert_layout %arg0 : tensor<128x128xf8E5M2, #blocked> -> tensor<128x128xf8E5M2, #blocked1>
    tt.return %0 : tensor<128x128xf8E5M2, #blocked1>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: convert_layout_mmav2_block
  tt.func private @convert_layout_mmav2_blocked(%arg0: tensor<32x16xf32, #mma>) -> tensor<32x16xf32, #blocked0> {
    // CHECK: llvm.store
    // CHECK: llvm.store
    // CHECK: nvvm.barrier
    // CHECK: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<32x16xf32, #mma> -> tensor<32x16xf32, #blocked0>
    tt.return %0 : tensor<32x16xf32, #blocked0>
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot1 = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_layout_mmav2_dot_reg
  tt.func @convert_layout_mmav2_dot_reg(%arg0: tensor<16x16xf16, #mma>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<16x16xf16, #mma> -> tensor<16x16xf16, #dot1>
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot1 = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_layout_mmav2_dot_reg
  tt.func @convert_layout_mmav2_dot_reg(%arg0: tensor<1x16xf16, #mma>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<1x16xf16, #mma> -> tensor<1x16xf16, #dot1>
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#slice = #ttg.slice<{dim = 0, parent = #mma}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_slice_mmav2_blocked_reg
  tt.func @convert_layout_slice_mmav2_blocked_reg(%arg0: tensor<1xf16, #slice>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<1xf16, #slice> -> tensor<1xf16, #blocked>
    tt.return
  }
}

// -----

#mma0 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#mma1 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_mmav3_mmav3_0
  tt.func @convert_layout_mmav3_mmav3_0(%arg0: tensor<64x64xf16, #mma0>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf16, #mma0> -> tensor<64x64xf16, #mma1>
    tt.return
  }
}

// -----

#mma0 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#mma1 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_mmav3_mmav3_1
  tt.func @convert_layout_mmav3_mmav3_1(%arg0: tensor<64x64xf16, #mma1>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf16, #mma1> -> tensor<64x64xf16, #mma0>
    tt.return
  }
}

// -----

#mma0 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#mma1 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_mmav3_mmav3_2
  tt.func @convert_layout_mmav3_mmav3_2(%arg0: tensor<16x16xf16, #mma1>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<16x16xf16, #mma1> -> tensor<16x16xf16, #mma0>
    tt.return
  }
}

// -----

#mma0 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#mma1 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_mmav3_mmav3_3
  tt.func @convert_layout_mmav3_mmav3_3(%arg0: tensor<1x64xf16, #mma1>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<1x64xf16, #mma1> -> tensor<1x64xf16, #mma0>
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot1 = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_layout_mmav2_dot_reg
  tt.func @convert_layout_mmav2_dot_reg(%arg0: tensor<16x16xf16, #mma>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<16x16xf16, #mma> -> tensor<16x16xf16, #dot1>
    tt.return
  }
}

// -----

#mma0 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#mma1 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_mmav3_mmav3_0
  tt.func @convert_layout_mmav3_mmav3_0(%arg0: tensor<64x64xf16, #mma0>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf16, #mma0> -> tensor<64x64xf16, #mma1>
    tt.return
  }
}

// -----

#mma0 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#mma1 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_mmav3_mmav3_1
  tt.func @convert_layout_mmav3_mmav3_1(%arg0: tensor<64x64xf16, #mma1>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<64x64xf16, #mma1> -> tensor<64x64xf16, #mma0>
    tt.return
  }
}

// -----

#mma0 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#mma1 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_mmav3_mmav3_2
  tt.func @convert_layout_mmav3_mmav3_2(%arg0: tensor<16x16xf16, #mma1>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<16x16xf16, #mma1> -> tensor<16x16xf16, #mma0>
    tt.return
  }
}

// -----

#mma0 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#mma1 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: convert_layout_mmav3_mmav3_3
  tt.func @convert_layout_mmav3_mmav3_3(%arg0: tensor<1x64xf16, #mma1>) {
    // CHECK-NOT: llvm.store
    // CHECK-NOT: llvm.load
    %0 = ttg.convert_layout %arg0 : tensor<1x64xf16, #mma1> -> tensor<1x64xf16, #mma0>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 256, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: convert_layout_mmav3_transpose
  tt.func @convert_layout_mmav3_transpose(%arg0: tensor<128x256xf8E5M2, #mma>) {
    // CHECK-COUNT-8: llvm.store {{.*}} : vector<4xi32>
    // CHECK: nvvm.barrier
    %0 = ttg.convert_layout %arg0 : tensor<128x256xf8E5M2, #mma> -> tensor<128x256xf8E5M2, #blocked>
    tt.return
  }
}

// -----
#blocked0 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared0 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK: llvm.mlir.global external @global_smem
  // CHECK-LABEL: convert_layout_blocked_shared
  tt.func @convert_layout_blocked_shared(%arg0: tensor<128x32xf32, #blocked0>) {
    // CHECK: llvm.store
    // CHECK-SAME: !llvm.ptr<3>
    // CHECK: llvm.store
    // CHECK-SAME: !llvm.ptr<3>
    %0 = ttg.local_alloc %arg0 : (tensor<128x32xf32, #blocked0>) -> !ttg.memdesc<128x32xf32, #shared0, #smem>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_blocked1d_to_slice0
  tt.func private @convert_blocked1d_to_slice0(%src:tensor<32xi32, #blocked0>) -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> {
    // CHECK: llvm.store {{.*}} : vector<1xi32>
    // CHECK: nvvm.bar.warp.sync
    // CHECK-COUNT-1: llvm.load {{.*}} -> vector<4xi32>
    %cvt = ttg.convert_layout %src : tensor<32xi32, #blocked0> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    tt.return %cvt : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_blocked1d_to_slice1
  tt.func private @convert_blocked1d_to_slice1(%src:tensor<32xi32, #blocked0>) -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> {
    // CHECK-COUNT-2: llvm.load {{.*}} -> vector<4xi32>
    %cvt = ttg.convert_layout %src : tensor<32xi32, #blocked0> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    tt.return %cvt : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: convert_blocked_to_blocked_ptr
  tt.func private @convert_blocked_to_blocked_ptr(%src:tensor<32x!tt.ptr<f32>, #blocked0>) -> tensor<32x!tt.ptr<f32>, #blocked1> {
    // CHECK: llvm.ptrtoint
    // CHECK: llvm.store
    // CHECK: nvvm.bar.warp.sync
    // CHECK: llvm.inttoptr
    // CHECK-COUNT-4: llvm.insertvalue
    %cvt = ttg.convert_layout %src : tensor<32x!tt.ptr<f32>, #blocked0> -> tensor<32x!tt.ptr<f32>, #blocked1>
    tt.return %cvt : tensor<32x!tt.ptr<f32>, #blocked1>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0], CGALayout = [[0]]}>
#blocked1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0], CGALayout = [[0]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32} {
  // Broadcast-only CGA bases should not force a cluster barrier.
  // CHECK-LABEL: convert_blocked_to_blocked_broadcast_cga
  tt.func private @convert_blocked_to_blocked_broadcast_cga(%src: tensor<32xf32, #blocked0>) -> tensor<32xf32, #blocked1> {
    // CHECK: llvm.store
    // CHECK: nvvm.bar.warp.sync
    // CHECK: llvm.load
    // CHECK-NOT: nvvm.cluster.arrive
    // CHECK-NOT: nvvm.cluster.wait
    // CHECK: llvm.return
    %cvt = ttg.convert_layout %src : tensor<32xf32, #blocked0> -> tensor<32xf32, #blocked1>
    tt.return %cvt : tensor<32xf32, #blocked1>
  }
}

// -----

#src = #ttg.linear<{register = [[1]], lane = [[0], [0], [0], [0], [0]], warp = [], block = [[0]]}>
#dst = #ttg.linear<{register = [], lane = [[0], [0], [0], [0], [0]], warp = [], block = [[1]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: convert_layout_loads_local_replica
  // CHECK: llvm.store
  // CHECK: nvg.cluster_id
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.load
  // CHECK-NOT: nvvm.cluster.arrive
  // CHECK-NOT: nvvm.cluster.wait
  tt.func private @convert_layout_loads_local_replica(%arg0: tensor<2xf32, #src>) -> tensor<2xf32, #dst> {
    %0 = ttg.convert_layout %arg0 : tensor<2xf32, #src> -> tensor<2xf32, #dst>
    tt.return %0 : tensor<2xf32, #dst>
  }
}

// -----

// Regression test for https://github.com/triton-lang/triton/issues/5745
#linear = #ttg.linear<{register = [[0, 1], [0, 2]], lane = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], warp = [[1, 0], [2, 0], [4, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 2]], lane = [[0, 0], [0, 0], [0, 0], [0, 0], [1, 0]], warp = [[2, 0], [4, 0], [0, 1]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK-LABEL: linear_layout_with_multiple_iterations
  tt.func @linear_layout_with_multiple_iterations(%src: tensor<8x4xbf16, #linear>) {
    %cvt = ttg.convert_layout %src : tensor<8x4xbf16, #linear> -> tensor<8x4xbf16, #linear1>
    // CHECK: %[[PACKED_HALVES:.*]] = llvm.shufflevector {{.*}} [0, 1, 2, 3] : vector<2xi16>
    // CHECK: %[[WORD:.*]] = llvm.bitcast %[[PACKED_HALVES]] : vector<4xi16> to i64
    // CHECK-COUNT-1: llvm.store %[[WORD]], {{.*}} atomic syncscope("block") monotonic {{.*}} : i64, !llvm.ptr<3>
    // CHECK: nvvm.barrier
    // CHECK-COUNT: llvm.load{{.*}}->vector<2xi16>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=2}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma, kWidth=2}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @matmul_kernel_dot_operand_layout(%ptr:!tt.ptr<f32> {tt.divisibility = 16 : i32},
  %a:!ttg.memdesc<128x32xf16, #shared, #smem>, %b:!ttg.memdesc<32x256xf16, #shared, #smem>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x256xf32, #mma>
    // CHECK: nvvm.ldmatrix
    %a_mat = ttg.local_load %a : !ttg.memdesc<128x32xf16, #shared, #smem> -> tensor<128x32xf16, #dot_operand_a>
    %b_mat = ttg.local_load %b : !ttg.memdesc<32x256xf16, #shared, #smem> -> tensor<32x256xf16, #dot_operand_b>

    %28 = tt.dot %a_mat, %b_mat, %cst : tensor<128x32xf16, #dot_operand_a> * tensor<32x256xf16, #dot_operand_b> -> tensor<128x256xf32, #mma>
    %38 = ttg.convert_layout %28 : tensor<128x256xf32, #mma> -> tensor<128x256xf32, #blocked>

    %30 = tt.splat %ptr : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked>
    %36 = tt.broadcast %30 : tensor<128x1x!tt.ptr<f32>, #blocked> -> tensor<128x256x!tt.ptr<f32>, #blocked>
    tt.store %36, %38 : tensor<128x256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#blocked}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @matmul_fmadot(%ptr:!tt.ptr<f32> {tt.divisibility = 16 : i32},
  %a:!ttg.memdesc<32x16xf32, #shared, #smem>, %b:!ttg.memdesc<16x32xf32, #shared, #smem>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    // CHECK: llvm.intr.fmuladd
    %a_mat = ttg.local_load %a : !ttg.memdesc<32x16xf32, #shared, #smem> -> tensor<32x16xf32, #dot_operand_a>
    %b_mat = ttg.local_load %b : !ttg.memdesc<16x32xf32, #shared, #smem> -> tensor<16x32xf32, #dot_operand_b>

    %28 = tt.dot %a_mat, %b_mat, %cst, inputPrecision = ieee : tensor<32x16xf32, #dot_operand_a> * tensor<16x32xf32, #dot_operand_b> -> tensor<32x32xf32, #blocked>
    %30 = tt.splat %ptr : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %36 = tt.broadcast %30 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.store %36, %28 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#blocked}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:70", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: matmul_fmadot_integer
  tt.func @matmul_fmadot_integer(%ptr:!tt.ptr<i32> {tt.divisibility = 16 : i32},
  %a:!ttg.memdesc<32x16xi32, #shared, #smem>, %b:!ttg.memdesc<16x32xi32, #shared, #smem>) {
    %cst = arith.constant dense<0> : tensor<32x32xi32, #blocked>
    // CHECK-NOT: llvm.intr.fmuladd
    // CHECK: llvm.mul
    // CHECK: llvm.add
    %a_mat = ttg.local_load %a : !ttg.memdesc<32x16xi32, #shared, #smem> -> tensor<32x16xi32, #dot_operand_a>
    %b_mat = ttg.local_load %b : !ttg.memdesc<16x32xi32, #shared, #smem> -> tensor<16x32xi32, #dot_operand_b>

    %28 = tt.dot %a_mat, %b_mat, %cst, inputPrecision = ieee : tensor<32x16xi32, #dot_operand_a> * tensor<16x32xi32, #dot_operand_b> -> tensor<32x32xi32, #blocked>
    %30 = tt.splat %ptr : !tt.ptr<i32> -> tensor<32x1x!tt.ptr<i32>, #blocked>
    %36 = tt.broadcast %30 : tensor<32x1x!tt.ptr<i32>, #blocked> -> tensor<32x32x!tt.ptr<i32>, #blocked>
    tt.store %36, %28 : tensor<32x32x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor=2, warpsPerCTA=[2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=1}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma, kWidth=1}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: matmul_tf32dot
  tt.func @matmul_tf32dot(%ptr:!tt.ptr<f32> {tt.divisibility = 16 : i32},
  %a:!ttg.memdesc<32x16xf32, #shared, #smem>, %b:!ttg.memdesc<16x32xf32, #shared, #smem>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    // CHECK: nvvm.ldmatrix
    // CHECK-SAME: (i32, i32, i32, i32)
    // CHECK: nvvm.ldmatrix
    // CHECK-SAME: (i32, i32, i32, i32)
    %a_mat = ttg.local_load %a : !ttg.memdesc<32x16xf32, #shared, #smem> -> tensor<32x16xf32, #dot_operand_a>
    %b_mat = ttg.local_load %b : !ttg.memdesc<16x32xf32, #shared, #smem> -> tensor<16x32xf32, #dot_operand_b>

    // CHECK-COUNT-4: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 8>{{.*}}layout_a = row{{.*}}layout_b = col{{.*}}multiplicand_a_ptx_type = tf32{{.*}}multiplicand_b_ptx_type = tf32 : (i32, i32, f32)
    %28 = tt.dot %a_mat, %b_mat, %cst, inputPrecision = tf32 : tensor<32x16xf32, #dot_operand_a> * tensor<16x32xf32, #dot_operand_b> -> tensor<32x32xf32, #mma>
    %38 = ttg.convert_layout %28 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>

    %30 = tt.splat %ptr : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %36 = tt.broadcast %30 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.store %36, %38 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor=2, warpsPerCTA=[1, 1], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=4}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma, kWidth=4}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: matmul_signed_i8dot
  tt.func @matmul_signed_i8dot(%a: tensor<16x32xi8, #dot_operand_a>,
                               %b: tensor<32x8xi8, #dot_operand_b>,
                               %c: tensor<16x8xi32, #mma>) {
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}int_overflow = wrapped{{.*}}layout_a = row{{.*}}layout_b = col{{.*}}multiplicand_a_ptx_type = s8{{.*}}multiplicand_b_ptx_type = s8 : (i32, i32, i32) -> !llvm.struct<(i32, i32, i32, i32)>
    %d = tt.dot %a, %b, %c : tensor<16x32xi8, #dot_operand_a> * tensor<32x8xi8, #dot_operand_b> -> tensor<16x8xi32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor=2, warpsPerCTA=[1, 1], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=4}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma, kWidth=4}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: matmul_mixed_signed_i8dot
  tt.func @matmul_mixed_signed_i8dot(%a: tensor<16x32xi8, #dot_operand_a>,
                                     %b: tensor<32x8xi8, #dot_operand_b>,
                                     %c: tensor<16x8xi32, #mma>) {
    // CHECK-NOT: satfinite
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}int_overflow = wrapped{{.*}}layout_a = row{{.*}}layout_b = col{{.*}}multiplicand_a_ptx_type = s8{{.*}}multiplicand_b_ptx_type = s8 : (i32, i32, i32)
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}int_overflow = wrapped{{.*}}layout_a = row{{.*}}layout_b = col{{.*}}multiplicand_a_ptx_type = s8{{.*}}multiplicand_b_ptx_type = u8 : (i32, i32, i32)
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}int_overflow = wrapped{{.*}}layout_a = row{{.*}}layout_b = col{{.*}}multiplicand_a_ptx_type = u8{{.*}}multiplicand_b_ptx_type = s8 : (i32, i32, i32)
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}int_overflow = wrapped{{.*}}layout_a = row{{.*}}layout_b = col{{.*}}multiplicand_a_ptx_type = u8{{.*}}multiplicand_b_ptx_type = u8 : (i32, i32, i32)
    // CHECK-NOT: satfinite
    %d0 = tti.dot_i8 %a, %b, %c, aSigned = true, bSigned = true : tensor<16x32xi8, #dot_operand_a> * tensor<32x8xi8, #dot_operand_b> -> tensor<16x8xi32, #mma>
    %d1 = tti.dot_i8 %a, %b, %d0, aSigned = true, bSigned = false : tensor<16x32xi8, #dot_operand_a> * tensor<32x8xi8, #dot_operand_b> -> tensor<16x8xi32, #mma>
    %d2 = tti.dot_i8 %a, %b, %d1, aSigned = false, bSigned = true : tensor<16x32xi8, #dot_operand_a> * tensor<32x8xi8, #dot_operand_b> -> tensor<16x8xi32, #mma>
    %d3 = tti.dot_i8 %a, %b, %d2, aSigned = false, bSigned = false : tensor<16x32xi8, #dot_operand_a> * tensor<32x8xi8, #dot_operand_b> -> tensor<16x8xi32, #mma>
    tt.return
  }

  // CHECK-LABEL: matmul_i8_k16_tiles
  tt.func @matmul_i8_k16_tiles(%a: tensor<32x16xi8, #dot_operand_a>,
                               %b: tensor<16x16xi8, #dot_operand_b>,
                               %c: tensor<32x16xi32, #mma>) {
    // CHECK: %[[A0:[0-9]+]] = llvm.bitcast {{.*}} : vector<4xi8> to i32
    // CHECK: %[[A1:[0-9]+]] = llvm.bitcast {{.*}} : vector<4xi8> to i32
    // CHECK: %[[A2:[0-9]+]] = llvm.bitcast {{.*}} : vector<4xi8> to i32
    // CHECK: %[[A3:[0-9]+]] = llvm.bitcast {{.*}} : vector<4xi8> to i32
    // CHECK: %[[B0:[0-9]+]] = llvm.bitcast {{.*}} : vector<4xi8> to i32
    // CHECK: %[[B1:[0-9]+]] = llvm.bitcast {{.*}} : vector<4xi8> to i32
    // CHECK: nvvm.mma.sync A[%[[A0]], %[[A1]]] B[%[[B0]]] {{.*}}k = 16>
    // CHECK: nvvm.mma.sync A[%[[A0]], %[[A1]]] B[%[[B1]]] {{.*}}k = 16>
    // CHECK: nvvm.mma.sync A[%[[A2]], %[[A3]]] B[%[[B0]]] {{.*}}k = 16>
    // CHECK: nvvm.mma.sync A[%[[A2]], %[[A3]]] B[%[[B1]]] {{.*}}k = 16>
    %d = tti.dot_i8 %a, %b, %c, aSigned = true, bSigned = true : tensor<32x16xi8, #dot_operand_a> * tensor<16x16xi8, #dot_operand_b> -> tensor<32x16xi32, #mma>
    tt.return
  }

  // CHECK-LABEL: matmul_signed_i16_k16
  tt.func @matmul_signed_i16_k16(%a: tensor<16x16xi16, #dot_operand_a>,
                                 %b: tensor<16x8xi16, #dot_operand_b>,
                                 %c: tensor<16x8xi32, #mma>) {
    // CHECK: nvvm.mma.sync {{.*}}k = 16>{{.*}}int_overflow = wrapped{{.*}}multiplicand_a_ptx_type = u8{{.*}}multiplicand_b_ptx_type = u8
    // CHECK: nvvm.mma.sync {{.*}}k = 16>{{.*}}int_overflow = wrapped{{.*}}multiplicand_a_ptx_type = u8{{.*}}multiplicand_b_ptx_type = s8
    // CHECK: nvvm.mma.sync {{.*}}k = 16>{{.*}}int_overflow = wrapped{{.*}}multiplicand_a_ptx_type = s8{{.*}}multiplicand_b_ptx_type = u8
    // CHECK: nvvm.mma.sync {{.*}}k = 16>{{.*}}int_overflow = wrapped{{.*}}multiplicand_a_ptx_type = s8{{.*}}multiplicand_b_ptx_type = s8
    // CHECK-NOT: nvvm.mma.sync
    %d = tti.dot_i16 %a, %b, %c : tensor<16x16xi16, #dot_operand_a> * tensor<16x8xi16, #dot_operand_b> -> tensor<16x8xi32, #mma>
    tt.return
  }

  // CHECK-LABEL: matmul_signed_i16_k32
  tt.func @matmul_signed_i16_k32(%a: tensor<16x32xi16, #dot_operand_a>,
                                 %b: tensor<32x8xi16, #dot_operand_b>,
                                 %c: tensor<16x8xi32, #mma>) {
    // CHECK: nvvm.mma.sync {{.*}}k = 32>{{.*}}int_overflow = wrapped{{.*}}multiplicand_a_ptx_type = u8{{.*}}multiplicand_b_ptx_type = u8
    // CHECK: nvvm.mma.sync {{.*}}k = 32>{{.*}}int_overflow = wrapped{{.*}}multiplicand_a_ptx_type = u8{{.*}}multiplicand_b_ptx_type = s8
    // CHECK: nvvm.mma.sync {{.*}}k = 32>{{.*}}int_overflow = wrapped{{.*}}multiplicand_a_ptx_type = s8{{.*}}multiplicand_b_ptx_type = u8
    // CHECK: nvvm.mma.sync {{.*}}k = 32>{{.*}}int_overflow = wrapped{{.*}}multiplicand_a_ptx_type = s8{{.*}}multiplicand_b_ptx_type = s8
    // CHECK-NOT: nvvm.mma.sync
    %d = tti.dot_i16 %a, %b, %c : tensor<16x32xi16, #dot_operand_a> * tensor<32x8xi16, #dot_operand_b> -> tensor<16x8xi32, #mma>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:80"} {
  // CHECK-LABEL: atomic_add_f32
  tt.func @atomic_add_f32(%arg0 : tensor<256x!tt.ptr<f32>, #blocked0>, %arg1 : tensor<256xi1, #blocked0>, %arg2 : tensor<256xf32, #blocked0>) {
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "mov.u32 $0, 0x0;
    // CHECK-SAME: @$3 atom.global.gpu.relaxed.add.f32
    // CHECK: llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "mov.u32 $0, 0x0;
    // CHECK-SAME: @$3 atom.global.gpu.relaxed.add.f32
    %0 = tt.atomic_rmw fadd, relaxed, gpu, %arg0, %arg2, %arg1 : (tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xf32, #blocked0>, tensor<256xi1, #blocked0>) -> tensor<256xf32, #blocked0>
    tt.store %arg0, %0 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:80"} {
  // CHECK-LABEL: atomic_add_f32_scalar
  tt.func @atomic_add_f32_scalar(%arg0 : !tt.ptr<f32>, %arg1 : i1, %arg2 : f32) {
    // CHECK: llvm.icmp "eq"
    // CHECK-NOT: llvm.cond_br
    // CHECK: llvm.inline_asm
    // CHECK-SAME: @$3 atom.global.gpu.relaxed.add.f32
    // CHECK-NOT: llvm.cond_br
    // CHECK: llvm.return
    %0 = tt.atomic_rmw fadd, relaxed, gpu, %arg0, %arg2, %arg1 : (!tt.ptr<f32>, f32, i1) -> f32
    tt.store %arg0, %0 : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: module
// CHECK-SAME: ttg.shared = 0 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @atomic_rmw_scalar_single_warp
  tt.func private @atomic_rmw_scalar_single_warp(%ptr: !tt.ptr<f32>, %val: f32, %mask: i1) -> f32 {
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK: atom.global.gpu.relaxed.add.f32
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK: nvvm.shfl.sync idx
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK: llvm.return
    %old = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %val, %mask : (!tt.ptr<f32>, f32, i1) -> f32
    tt.return %old : f32
  }

  // CHECK-LABEL: @atomic_cas_i64_single_warp
  tt.func private @atomic_cas_i64_single_warp(%ptr: !tt.ptr<i64>, %cmp: i64, %val: i64) -> i64 {
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK: atom.global.relaxed.gpu.cas.b64
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK-COUNT-2: nvvm.shfl.sync idx
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK: llvm.return
    %old = tt.atomic_cas relaxed, gpu, %ptr, %cmp, %val : (!tt.ptr<i64>, i64, i64) -> i64
    tt.return %old : i64
  }

  // CHECK-LABEL: @atomic_acquire_scalar_single_warp
  tt.func private @atomic_acquire_scalar_single_warp(%ptr: !tt.ptr<i32>, %val: i32) -> i32 {
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK: atom.global.gpu.acquire.add.u32
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK: nvvm.shfl.sync idx
    // CHECK-NOT: {{st.shared|llvm.load}}
    // CHECK: nvvm.barrier
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier}}
    // CHECK: llvm.return
    %old = tt.atomic_rmw add, acquire, gpu, %ptr, %val : (!tt.ptr<i32>, i32) -> i32
    tt.return %old : i32
  }

  // CHECK-LABEL: @atomic_rmw_bf16_single_warp
  tt.func private @atomic_rmw_bf16_single_warp(%ptr: !tt.ptr<bf16>, %val: bf16, %mask: i1) -> bf16 {
    // CHECK-NOT: {{llvm.store|llvm.load|nvvm.barrier}}
    // CHECK: llvm.atomicrmw fadd {{.*}} syncscope("block") monotonic
    // CHECK-NOT: {{llvm.store|llvm.load|nvvm.barrier}}
    // CHECK: nvvm.shfl.sync idx
    // CHECK-NOT: {{llvm.store|llvm.load|nvvm.barrier}}
    // CHECK: llvm.return
    %old = tt.atomic_rmw fadd, relaxed, cta, %ptr, %val, %mask : (!tt.ptr<bf16>, bf16, i1) -> bf16
    tt.return %old : bf16
  }
}

// -----

#warpScalar = #ttg.linear<{register = [], lane = [[0], [0], [0], [0], [0]], warp = [[1], [2]], block = [[4]]}>
#partialLanes = #ttg.linear<{register = [], lane = [[0], [1], [0], [2], [0]], warp = [[4], [8]], block = [[16]]}>
// CHECK-LABEL: module
// CHECK-SAME: ttg.shared = 0 : i32
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Each warp and CTA owns different elements; only lanes need a broadcast.
  // CHECK-LABEL: @atomic_rmw_warp_scalar
  tt.func private @atomic_rmw_warp_scalar(%ptr: tensor<8x!tt.ptr<i32>, #warpScalar>, %val: tensor<8xi32, #warpScalar>) -> tensor<8xi32, #warpScalar> {
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier|nvvm.cluster}}
    // CHECK: atom.global.gpu.relaxed.add.u32
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier|nvvm.cluster}}
    // CHECK: nvvm.shfl.sync idx
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier|nvvm.cluster}}
    // CHECK: llvm.return
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %val : (tensor<8x!tt.ptr<i32>, #warpScalar>, tensor<8xi32, #warpScalar>) -> tensor<8xi32, #warpScalar>
    tt.return %old : tensor<8xi32, #warpScalar>
  }

  // The source lane clears the noncontiguous free bits 0, 2, and 4.
  // CHECK-LABEL: @atomic_rmw_partial_lane_broadcast
  tt.func private @atomic_rmw_partial_lane_broadcast(%ptr: tensor<32x!tt.ptr<i32>, #partialLanes>, %val: tensor<32xi32, #partialLanes>) -> tensor<32xi32, #partialLanes> {
    // CHECK-DAG: [[KEEP_BITS:%.*]] = llvm.mlir.constant(-22 : i32)
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier|nvvm.cluster}}
    // CHECK: atom.global.gpu.relaxed.add.u32
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier|nvvm.cluster}}
    // CHECK: [[SOURCE_LANE:%.*]] = llvm.and {{.*}}, [[KEEP_BITS]]
    // CHECK: nvvm.shfl.sync idx {{.*}}, [[SOURCE_LANE]],
    // CHECK-NOT: {{st.shared|llvm.load|nvvm.barrier|nvvm.cluster}}
    // CHECK: llvm.return
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %val : (tensor<32x!tt.ptr<i32>, #partialLanes>, tensor<32xi32, #partialLanes>) -> tensor<32xi32, #partialLanes>
    tt.return %old : tensor<32xi32, #partialLanes>
  }
}

// -----

#replicatedWarps = #ttg.linear<{register = [], lane = [[1], [2], [4], [8], [16]], warp = [[0], [0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // Replication across warps requires shared memory.
  // CHECK-LABEL: @atomic_rmw_warp_broadcast
  tt.func private @atomic_rmw_warp_broadcast(%ptr: tensor<32x!tt.ptr<i32>, #replicatedWarps>, %val: tensor<32xi32, #replicatedWarps>) -> tensor<32xi32, #replicatedWarps> {
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: atom.global.gpu.relaxed.add.u32
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: st.shared
    // CHECK: nvvm.barrier
    // CHECK: llvm.load
    // CHECK-NOT: nvvm.shfl.sync
    // CHECK: llvm.return
    %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %val : (tensor<32x!tt.ptr<i32>, #replicatedWarps>, tensor<32xi32, #replicatedWarps>) -> tensor<32xi32, #replicatedWarps>
    tt.return %old : tensor<32xi32, #replicatedWarps>
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:80"} {
  // CHECK-LABEL: atomic_add_f32
  tt.func @atomic_add_f32_sys_scope(%arg0 : tensor<256x!tt.ptr<f32>, #blocked0>, %arg1 : tensor<256xi1, #blocked0>, %arg2 : tensor<256xf32, #blocked0>) {
    // CHECK: llvm.inline_asm
    // CHECK-SAME: red.global.sys.relaxed.add.f32
    // CHECK: llvm.inline_asm
    // CHECK-SAME: red.global.sys.relaxed.add.f32
    %0 = tt.atomic_rmw fadd, relaxed, sys, %arg0, %arg2, %arg1 : (tensor<256x!tt.ptr<f32>, #blocked0>, tensor<256xf32, #blocked0>, tensor<256xi1, #blocked0>) -> tensor<256xf32, #blocked0>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:80"} {
  // CHECK-LABEL: atomic_semantics_dead_result
  tt.func @atomic_semantics_dead_result(%ptr : !tt.ptr<f32>, %mask : i1, %val : f32) {
    // CHECK-NOT: nvvm.barrier
    // CHECK: red.global.gpu.relaxed.add.f32
    %0 = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %val, %mask : (!tt.ptr<f32>, f32, i1) -> f32
    // CHECK: nvvm.barrier
    // CHECK: red.global.gpu.release.add.f32
    %1 = tt.atomic_rmw fadd, release, gpu, %ptr, %val, %mask : (!tt.ptr<f32>, f32, i1) -> f32
    // CHECK: atom.global.gpu.acquire.add.f32
    %2 = tt.atomic_rmw fadd, acquire, gpu, %ptr, %val, %mask : (!tt.ptr<f32>, f32, i1) -> f32
    // CHECK-COUNT-2: nvvm.barrier
    // CHECK: atom.global.gpu.acq_rel.add.f32
    %3 = tt.atomic_rmw fadd, acq_rel, gpu, %ptr, %val, %mask : (!tt.ptr<f32>, f32, i1) -> f32
    // CHECK: nvvm.barrier
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: atomic_semantics_multi_cta
  tt.func @atomic_semantics_multi_cta(%ptr : !tt.ptr<f32>, %mask : i1, %val : f32) {
    // CHECK-NOT: nvvm.barrier
    // CHECK: nvvm.cluster.arrive
    // CHECK-NEXT: nvvm.cluster.wait
    // CHECK: atom.global.gpu.acq_rel.add.f32
    // CHECK: nvvm.cluster.arrive
    // CHECK-NEXT: nvvm.cluster.wait
    // CHECK-NOT: nvvm.barrier
    %old = tt.atomic_rmw fadd, acq_rel, gpu, %ptr, %val, %mask : (!tt.ptr<f32>, f32, i1) -> f32
    tt.return
  }
}

// -----

#blockedLocalBroadcast = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1]]}>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: atomic_acquire_with_cta_local_result_broadcast
  tt.func @atomic_acquire_with_cta_local_result_broadcast(%ptrs : tensor<32x!tt.ptr<f32>, #blockedLocalBroadcast>, %vals : tensor<32xf32, #blockedLocalBroadcast>) {
    // CHECK: atom.global.gpu.acquire.add.f32
    // CHECK: st.shared::cta
    // CHECK: nvvm.barrier
    // CHECK: llvm.load
    // CHECK: nvvm.cluster.arrive
    // CHECK-NEXT: nvvm.cluster.wait
    %old = tt.atomic_rmw fadd, acquire, gpu, %ptrs, %vals {allocation.offset = 0 : i32} : (tensor<32x!tt.ptr<f32>, #blockedLocalBroadcast>, tensor<32xf32, #blockedLocalBroadcast>) -> tensor<32xf32, #blockedLocalBroadcast>
    tt.store %ptrs, %old : tensor<32x!tt.ptr<f32>, #blockedLocalBroadcast>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:90", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // Atomic ordering barriers must not introduce a nested warp specialization.
  // CHECK-LABEL: atomic_release_multi_cta_warp_specialize
  // CHECK: mbarrier.arrive.release.cluster.shared::cluster.b64
  // CHECK: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64
  // CHECK: red.global.sys.release.add.u32
  tt.func @atomic_release_multi_cta_warp_specialize(%ptr : !tt.ptr<i32>, %mask : i1, %val : i32) {
    ttg.warp_specialize()
    default {
      %old = tt.atomic_rmw add, release, sys, %ptr, %val, %mask : (!tt.ptr<i32>, i32, i1) -> i32
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:80"} {
  // CHECK-LABEL: atomic_add_use_result_broadcasting
  tt.func @atomic_add_use_result_broadcasting(%arg0 : tensor<16x!tt.ptr<f32>, #blocked0>, %arg1 : tensor<16xi1, #blocked0>, %arg2 : tensor<16xf32, #blocked0>) {
    // CHECK: atom.global.sys.acquire.add.f32
    %0 = tt.atomic_rmw fadd, acquire, sys, %arg0, %arg2, %arg1 : (tensor<16x!tt.ptr<f32>, #blocked0>, tensor<16xf32, #blocked0>, tensor<16xi1, #blocked0>) -> tensor<16xf32, #blocked0>
    // CHECK: st.shared
    // CHECK: nvvm.barrier
    // CHECK: llvm.load
    // CHECK-NOT: nvvm.barrier
    // CHECK: llvm.return
    tt.store %arg0, %0 : tensor<16x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:80"} {
  // CHECK-LABEL: atomic_add_use_result_no_broadcasting
  tt.func @atomic_add_use_result_no_broadcasting(%arg0 : tensor<128x!tt.ptr<f32>, #blocked0>, %arg1 : tensor<128xi1, #blocked0>, %arg2 : tensor<128xf32, #blocked0>) {
    // CHECK: atom.global.sys.relaxed.add.f32
    %0 = tt.atomic_rmw fadd, relaxed, sys, %arg0, %arg2, %arg1 : (tensor<128x!tt.ptr<f32>, #blocked0>, tensor<128xf32, #blocked0>, tensor<128xi1, #blocked0>) -> tensor<128xf32, #blocked0>
    // CHECK-NOT: st.shared
    // CHECK-NOT: nvvm.barrier
    // CHECK-NOT: llvm.load
    tt.store %arg0, %0 : tensor<128x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @atomic_add_f16_nomask(%dest_ptrs: tensor<256x!tt.ptr<f16>, #blocked> {tt.divisibility = 16 : i32, tt.contiguity = 16 : i32}, %data: tensor<256xf16, #blocked>) {
    // CHECK-LABEL: atomic_add_f16_nomask
    // CHECK: atom.global.gpu.acq_rel.add.noftz.f16x2
    // CHECK: atom.global.gpu.acq_rel.add.noftz.f16x2
    %0 = tt.atomic_rmw fadd, acq_rel, gpu, %dest_ptrs, %data : (tensor<256x!tt.ptr<f16>, #blocked>, tensor<256xf16, #blocked>) -> tensor<256xf16, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @atomic_add_f16_withmask(%dest_ptrs: tensor<256x!tt.ptr<f16>, #blocked> {tt.divisibility = 16 : i32, tt.contiguity = 16 : i32}, %data: tensor<256xf16, #blocked>, %mask: tensor<256xi1, #blocked>) {
    // CHECK-LABEL: atomic_add_f16_withmask
    // CHECK: atom.global.gpu.acq_rel.add.noftz.f16
    // CHECK: atom.global.gpu.acq_rel.add.noftz.f16
    // CHECK: atom.global.gpu.acq_rel.add.noftz.f16
    // CHECK: atom.global.gpu.acq_rel.add.noftz.f16
    %0 = tt.atomic_rmw fadd, acq_rel, gpu, %dest_ptrs, %data, %mask : (tensor<256x!tt.ptr<f16>, #blocked>, tensor<256xf16, #blocked>, tensor<256xi1, #blocked>) -> tensor<256xf16, #blocked>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: store_f32
  tt.func @store_f32(%arg0 : tensor<256x!tt.ptr<f32>, #blocked0>, %arg1 : tensor<256xf32, #blocked0>) {
    // CHECK-COUNT-2: llvm.store {{.*}} <alignment = 4> : f32, !llvm.ptr<1>
    tt.store %arg0, %arg1 : tensor<256x!tt.ptr<f32>, #blocked0>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: store_f32_scalar
  tt.func @store_f32_scalar(%arg0 : !tt.ptr<f32>, %arg1 : f32) {
    // CHECK: llvm.icmp "eq"
    // CHECK: llvm.inline_asm
    // CHECK-SAME: @$2 st.global.b32
    tt.store %arg0, %arg1 : !tt.ptr<f32>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
// CHECK-LABEL: test_get_program_id
tt.func @test_get_program_id(%a: tensor<32x!tt.ptr<i32>, #blocked0>) {
  %blockidx = tt.get_program_id x: i32
  %blockidy = tt.get_program_id y: i32
  %blockidz = tt.get_program_id z: i32
  // CHECK: ctaid.x
  // CHECK: ctaid.y
  // CHECK: ctaid.z
  %v0 = arith.addi %blockidx, %blockidy : i32
  %v1 = arith.addi %v0, %blockidz : i32
  %0 = tt.splat %v1 : i32 -> tensor<32xi32, #blocked0>
  tt.store %a, %0 : tensor<32x!tt.ptr<i32>, #blocked0>

  tt.return
}

}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0], [0]]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
// CHECK-LABEL: test_get_program_id
tt.func @test_get_program_id(%a: tensor<32x!tt.ptr<i32>, #blocked0>) {
  %blockidx = tt.get_program_id x: i32
  %blockidy = tt.get_program_id y: i32
  %blockidz = tt.get_program_id z : i32
  // CHECK-DAG: [[CLUSTER_WIDTH:%.*]] = llvm.mlir.constant(4 : i32) : i32
  // CHECK-DAG: [[CTA_X:%.*]] = nvvm.read.ptx.sreg.ctaid.x : i32
  // CHECK: llvm.udiv [[CTA_X]], [[CLUSTER_WIDTH]] : i32
  // CHECK: ctaid.y
  // CHECK: ctaid.z
  %v0 = arith.addi %blockidx, %blockidy : i32
  %v1 = arith.addi %v0, %blockidz : i32
  %0 = tt.splat %v1 : i32 -> tensor<32xi32, #blocked0>
  tt.store %a, %0 : tensor<32x!tt.ptr<i32>, #blocked0>

  tt.return
}

}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: test_get_num_program
  tt.func @test_get_num_program(%a: tensor<32x!tt.ptr<i32>, #blocked0>) {
    %blockdimx = tt.get_num_programs x : i32
    %blockdimy = tt.get_num_programs y : i32
    %blockdimz = tt.get_num_programs z : i32
    // CHECK: nctaid.x
    // CHECK: nctaid.y
    // CHECK: nctaid.z
    %v0 = arith.addi %blockdimx, %blockdimy : i32
    %v1 = arith.addi %v0, %blockdimz : i32
    %0 = tt.splat %v1 : i32 -> tensor<32xi32, #blocked0>
    tt.store %a, %0 : tensor<32x!tt.ptr<i32>, #blocked0>

    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0], [0]]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @test_get_num_program_cluster(
  tt.func @test_get_num_program_cluster(%a: tensor<32x!tt.ptr<i32>, #blocked0>) {
    %blockdimx = tt.get_num_programs x : i32
    %blockdimy = tt.get_num_programs y : i32
    %blockdimz = tt.get_num_programs z : i32
    // CHECK-DAG: [[NUM_CTAS:%.*]] = llvm.mlir.constant(4 : i32) : i32
    // CHECK-DAG: [[GRID_X:%.*]] = nvvm.read.ptx.sreg.nctaid.x : i32
    // CHECK: llvm.udiv [[GRID_X]], [[NUM_CTAS]] : i32
    // CHECK: nvvm.read.ptx.sreg.nctaid.y : i32
    // CHECK: nvvm.read.ptx.sreg.nctaid.z : i32
    %v0 = arith.addi %blockdimx, %blockdimy : i32
    %v1 = arith.addi %v0, %blockdimz : i32
    %0 = tt.splat %v1 : i32 -> tensor<32xi32, #blocked0>
    tt.store %a, %0 : tensor<32x!tt.ptr<i32>, #blocked0>

    tt.return
  }
}

// -----
#blocked0 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: test_index_cache
  tt.func private @test_index_cache() -> (tensor<256xi32, #blocked0>, tensor<256xi32, #blocked0>) {
    // CHECK: nvvm.read.ptx.sreg.tid.x
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked0>
    tt.return %0, %1 : tensor<256xi32, #blocked0>, tensor<256xi32, #blocked0>
  }
}

// -----
#blocked0 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared0 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK-LABEL: test_base_index_cache
  tt.func @test_base_index_cache(%arg0: tensor<128x32xf32, #blocked0>) {
    // CHECK: nvvm.read.ptx.sreg.tid.x
    %0 = ttg.local_alloc %arg0 : (tensor<128x32xf32, #blocked0>) -> !ttg.memdesc<128x32xf32, #shared0, #smem>
    %1 = ttg.local_alloc %arg0 : (tensor<128x32xf32, #blocked0>) -> !ttg.memdesc<128x32xf32, #shared0, #smem>
    tt.return
  }
}

// -----
#blocked0 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#shared0 = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK-LABEL: test_index_cache_different_block
  tt.func @test_index_cache_different_block(%arg0: tensor<128x32xf32, #blocked0>, %arg1: i1) {
    // CHECK: nvvm.read.ptx.sreg.tid.x
    %0 = ttg.local_alloc %arg0 : (tensor<128x32xf32, #blocked0>) -> !ttg.memdesc<128x32xf32, #shared0, #smem>
    cf.cond_br %arg1, ^bb1, ^bb2
    ^bb1:  // pred: ^bb0
      %1 = ttg.local_alloc %arg0 : (tensor<128x32xf32, #blocked0>) -> !ttg.memdesc<128x32xf32, #shared0, #smem>
      cf.br ^bb2
    ^bb2:  // 2 preds: ^bb0, ^bb1
      tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor=2, warpsPerCTA=[2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [1, 4], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=1}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma, kWidth=1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: matmul_tf32_cst_b
  tt.func @matmul_tf32_cst_b(%ptr:!tt.ptr<f32> {tt.divisibility = 16 : i32},
  %a: tensor<32x16xf32, #dot_operand_a>, %c: tensor<32x32xf32, #mma>) {
  // CHECK: %[[CST:.+]] = llvm.mlir.constant(1.000000e+00 : f32) : f32
  // CHECK: %[[V:.+]] = llvm.insertelement %[[CST]], {{.*}} : vector<1xf32>
  // CHECK: llvm.bitcast %[[V]] : vector<1xf32> to i32
  // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 8>{{.*}}layout_a = row{{.*}}layout_b = col{{.*}}multiplicand_a_ptx_type = tf32{{.*}}multiplicand_b_ptx_type = tf32 : (i32, i32, f32)
    %b_mat = arith.constant dense<1.000000e+00> : tensor<16x32xf32, #dot_operand_b>
    %28 = tt.dot %a, %b_mat, %c, inputPrecision = tf32 : tensor<32x16xf32, #dot_operand_a> * tensor<16x32xf32, #dot_operand_b> -> tensor<32x32xf32, #mma>
    %38 = ttg.convert_layout %28 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    %30 = tt.splat %ptr : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %36 = tt.broadcast %30 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.store %36, %38 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: matmul_f16_cst_operands
  tt.func public @matmul_f16_cst_operands(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
  // CHECK-DAG: %[[C0:.+]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK-DAG: %[[C1:.+]] = llvm.mlir.constant(1 : i32) : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
  // CHECK: %[[U:.+]] = llvm.mlir.undef : vector<2xf16>
  // CHECK: %[[V0:.+]] = llvm.insertelement %{{.*}}, %[[U]][%[[C0]] : i32] : vector<2xf16>
  // CHECK: %[[V1:.+]] = llvm.insertelement %{{.*}}, %[[V0]][%[[C1]] : i32] : vector<2xf16>
  // CHECK: nvvm.mma.sync A[%[[V1]],
  // CHECK-SAME: shape = <m = 16, n = 8, k = 16>{{.*}} : (vector<2xf16>,
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    %cst_1 = arith.constant dense<1.000000e+00> : tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
    %cst_2 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %0 = tt.dot %cst_0, %cst_1, %cst : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x32xf32, #mma>
    %1 = ttg.convert_layout %0 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %4 = arith.muli %3, %cst_2 : tensor<32x1xi32, #blocked>
    %5 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %6 = tt.addptr %5, %4 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %8 = tt.expand_dims %7 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %9 = tt.broadcast %6 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %10 = tt.broadcast %8 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %11 = tt.addptr %9, %10 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %12 = arith.truncf %1 : tensor<32x32xf32, #blocked> to tensor<32x32xf16, #blocked>
    tt.store %11, %12 : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: @signed_i1_to_f16(
  // CHECK-SAME: %[[INPUT:[^:]+]]: i1
  // CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(-1.000000e+00 : f16) : f16
  // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0.000000e+00 : f16) : f16
  // CHECK: %[[RESULT:.*]] = llvm.select %[[INPUT]], %[[ONE]], %[[ZERO]] : i1, f16
  // CHECK: llvm.return %[[RESULT]] : f16
  tt.func private @signed_i1_to_f16(%input: i1) -> f16 {
    %result = arith.sitofp %input : i1 to f16
    tt.return %result : f16
  }

  // CHECK-LABEL: @unsigned_i1_to_f16(
  // CHECK-SAME: %[[INPUT:[^:]+]]: i1
  // CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(1.000000e+00 : f16) : f16
  // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0.000000e+00 : f16) : f16
  // CHECK: %[[RESULT:.*]] = llvm.select %[[INPUT]], %[[ONE]], %[[ZERO]] : i1, f16
  // CHECK: llvm.return %[[RESULT]] : f16
  tt.func private @unsigned_i1_to_f16(%input: i1) -> f16 {
    %result = arith.uitofp %input : i1 to f16
    tt.return %result : f16
  }

  // CHECK-LABEL: @signed_i1_to_bf16(
  // CHECK-SAME: %[[INPUT:[^:]+]]: i1
  // CHECK: %[[RESULT:.*]] = llvm.sitofp %[[INPUT]] : i1 to bf16
  // CHECK: llvm.return %[[RESULT]] : bf16
  tt.func private @signed_i1_to_bf16(%input: i1) -> bf16 {
    %result = arith.sitofp %input : i1 to bf16
    tt.return %result : bf16
  }

  // CHECK-LABEL: @unsigned_i1_to_bf16(
  // CHECK-SAME: %[[INPUT:[^:]+]]: i1
  // CHECK: %[[RESULT:.*]] = llvm.uitofp %[[INPUT]] : i1 to bf16
  // CHECK: llvm.return %[[RESULT]] : bf16
  tt.func private @unsigned_i1_to_bf16(%input: i1) -> bf16 {
    %result = arith.uitofp %input : i1 to bf16
    tt.return %result : bf16
  }

  // CHECK-LABEL: @i32_to_f16_bf16(
  // CHECK-DAG: llvm.sitofp {{.*}} : i32 to f16
  // CHECK-DAG: llvm.uitofp nneg {{.*}} : i32 to f16
  // CHECK-DAG: llvm.sitofp {{.*}} : i32 to bf16
  // CHECK-DAG: llvm.uitofp {{.*}} : i32 to bf16
  tt.func private @i32_to_f16_bf16(%input: i32) -> (f16, f16, bf16, bf16) {
    %signed_f16 = arith.sitofp %input : i32 to f16
    %unsigned_f16 = arith.uitofp %input nneg : i32 to f16
    %signed_bf16 = arith.sitofp %input : i32 to bf16
    %unsigned_bf16 = arith.uitofp %input : i32 to bf16
    tt.return %signed_f16, %unsigned_f16, %signed_bf16, %unsigned_bf16 : f16, f16, bf16, bf16
  }
}

// -----
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: test_s8_to_bf16_conversion
  tt.func private @test_s8_to_bf16_conversion(%in: tensor<32xi8, #blocked>) -> tensor<32xbf16, #blocked> {
    // Keep the scalar cast on SM80 to avoid extra register use.
    // CHECK-NOT: llvm.inline_asm
    // CHECK: llvm.sitofp {{.*}} : i8 to bf16
    // CHECK-NOT: llvm.sitofp
    %out = arith.sitofp %in : tensor<32xi8, #blocked> to tensor<32xbf16, #blocked>
    tt.return %out : tensor<32xbf16, #blocked>
  }
}

// -----
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: test_s8_to_bf16_vectorized_conversion
  tt.func private @test_s8_to_bf16_vectorized_conversion(%in: tensor<16x16xi8, #mma>) -> tensor<16x16xbf16, #mma> {
    // Eight elements per thread are converted in two vectors of four.
    // CHECK-NOT: llvm.inline_asm
    // CHECK: llvm.sitofp {{.*}} : vector<4xi8> to vector<4xf32>
    // CHECK: llvm.shufflevector {{.*}} [1, 3, 5, 7] : vector<8xi16>
    // CHECK: llvm.sitofp {{.*}} : vector<4xi8> to vector<4xf32>
    // CHECK: llvm.shufflevector {{.*}} [1, 3, 5, 7] : vector<8xi16>
    // CHECK-NOT: llvm.inline_asm
    %out = arith.sitofp %in : tensor<16x16xi8, #mma> to tensor<16x16xbf16, #mma>
    tt.return %out : tensor<16x16xbf16, #mma>
  }
}

// -----

// CHECK-LABEL: sum_reduction
//       CHECK:  %[[M:.+]] = llvm.mlir.constant(-1 : i32) : i32
//       CHECK:   nvvm.redux.sync  add %{{.*}}, %[[M]]
//       CHECK:   nvvm.barrier
//       CHECK:   nvvm.redux.sync  add %{{.*}}, %[[M]]
//       CHECK:   llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @sum_reduction(%arg0: tensor<1x1024xi32, #blocked>) -> tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>> {
    %11 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%arg2: i32, %arg3: i32):
      %15 = arith.addi %arg2, %arg3 : i32
      tt.reduce.return %15 : i32
    }) : (tensor<1x1024xi32, #blocked>) -> tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return %11 : tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }
}

// -----

// Four 64-bit records come before the validity bytes to keep the records aligned.
// CHECK-LABEL: @reduce_interwarp_tuple
// CHECK: llvm.getelementptr {{.*}}[32]
// CHECK: llvm.store {{.*}} atomic syncscope("block") monotonic <alignment = 8> : i64, !llvm.ptr<3>
// CHECK-NOT: nvvm.barrier
// CHECK: llvm.store {{.*}} atomic syncscope("block") monotonic <alignment = 1> : i8, !llvm.ptr<3>
// CHECK: nvvm.barrier
// CHECK-NOT: nvvm.barrier
// CHECK: llvm.load {{.*}} <alignment = 8> : !llvm.ptr<3> -> vector<4xi16>
// CHECK-NOT: nvvm.barrier
// CHECK: llvm.load {{.*}} !llvm.ptr<3> -> i8
// CHECK-NOT: nvvm.barrier
// CHECK: llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
!mask = tensor<128xi1, #blocked>
!coord = tensor<128xi16, #blocked>
!value = tensor<128xi32, #blocked>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @reduce_interwarp_tuple(%valid: !mask, %row: !coord, %value: !value, %col: !coord) -> (i1, i16, i32, i16) {
    %result:4 = "tt.reduce"(%valid, %row, %value, %col) <{axis = 0 : i32}> ({
    ^bb0(%a: i1, %ra: i16, %x: i32, %ca: i16, %b: i1, %rb: i16, %y: i32, %cb: i16):
      %any = arith.ori %a, %b : i1
      %r = arith.select %a, %ra, %rb : i16
      %first = arith.select %a, %x, %y : i32
      %c = arith.select %a, %ca, %cb : i16
      tt.reduce.return %any, %r, %first, %c : i1, i16, i32, i16
    }) : (!mask, !coord, !value, !coord) -> (i1, i16, i32, i16)
    tt.return %result#0, %result#1, %result#2, %result#3 : i1, i16, i32, i16
  }

  // CHECK-LABEL: @reduce_three_i64
  // CHECK: st.relaxed.cta.shared::cta.v2.b64
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.store {{.*}} atomic syncscope("block") monotonic <alignment = 8> : i64, !llvm.ptr<3>
  // CHECK: nvvm.barrier
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.load {{.*}} !llvm.ptr<3> -> vector<2xi64>
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.load {{.*}} !llvm.ptr<3> -> i64
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.return
  tt.func private @reduce_three_i64(%x: tensor<128xi64, #blocked>, %y: tensor<128xi64, #blocked>, %z: tensor<128xi64, #blocked>) -> (i64, i64, i64) {
    %result:3 = "tt.reduce"(%x, %y, %z) <{axis = 0 : i32}> ({
    ^bb0(%x0: i64, %y0: i64, %z0: i64, %x1: i64, %y1: i64, %z1: i64):
      %sx = arith.addi %x0, %x1 : i64
      %sy = arith.addi %y0, %y1 : i64
      %sz = arith.addi %z0, %z1 : i64
      tt.reduce.return %sx, %sy, %sz : i64, i64, i64
    }) : (tensor<128xi64, #blocked>, tensor<128xi64, #blocked>, tensor<128xi64, #blocked>) -> (i64, i64, i64)
    tt.return %result#0, %result#1, %result#2 : i64, i64, i64
  }

  // With no common register bits, all 128 bits are available for tuple fields.
  // CHECK-LABEL: @reduce_eight_i16
  // CHECK: st.relaxed.cta.shared::cta.v4.b32
  // CHECK: nvvm.barrier
  // CHECK: llvm.load {{.*}} !llvm.ptr<3> -> vector<4xi32>
  tt.func private @reduce_eight_i16(%a: !coord, %b: !coord, %c: !coord, %d: !coord,
                                    %e: !coord, %f: !coord, %g: !coord, %h: !coord)
      -> (i16, i16, i16, i16, i16, i16, i16, i16) {
    %r:8 = "tt.reduce"(%a, %b, %c, %d, %e, %f, %g, %h) <{axis = 0 : i32}> ({
    ^bb0(%a0: i16, %b0: i16, %c0: i16, %d0: i16, %e0: i16, %f0: i16, %g0: i16, %h0: i16,
         %a1: i16, %b1: i16, %c1: i16, %d1: i16, %e1: i16, %f1: i16, %g1: i16, %h1: i16):
      tt.reduce.return %a0, %b0, %c0, %d0, %e0, %f0, %g0, %h0 : i16, i16, i16, i16, i16, i16, i16, i16
    }) : (!coord, !coord, !coord, !coord, !coord, !coord, !coord, !coord) -> (i16, i16, i16, i16, i16, i16, i16, i16)
    tt.return %r#0, %r#1, %r#2, %r#3, %r#4, %r#5, %r#6, %r#7 : i16, i16, i16, i16, i16, i16, i16, i16
  }
}

// -----

// warp axis bases: 1 (plus 1 not along the axis), block axis bases: 0, zero lane bases: 0: one conversion
// CHECK-LABEL: reduce_across_warps_1_axis_basis
//   CHECK-NOT:   nvvm.shfl.sync
//       CHECK:   nvvm.barrier
// CHECK-COUNT-2: llvm.load {{.*}} !llvm.ptr<3> -> vector<4xi32>
//   CHECK-NOT:   nvvm.barrier
//   CHECK-NOT:   nvvm.shfl.sync
//       CHECK:   llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @reduce_across_warps_1_axis_basis(%arg0: tensor<2x256xi32, #blocked>) -> tensor<256xi32, #ttg.slice<{dim = 0, parent = #blocked}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.addi %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<2x256xi32, #blocked>) -> tensor<256xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return %0 : tensor<256xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
  }
}

// -----

// warp axis bases: 2, block axis bases: 0, zero lane bases: 0: one conversion
// CHECK-LABEL: reduce_across_warps_2_axis_bases
//   CHECK-NOT:   nvvm.shfl.sync
//       CHECK:   nvvm.barrier
// CHECK-COUNT-4: llvm.load {{.*}} !llvm.ptr<3> -> vector<4xi32>
//   CHECK-NOT:   nvvm.barrier
//   CHECK-NOT:   nvvm.shfl.sync
//       CHECK:   llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @reduce_across_warps_2_axis_bases(%arg0: tensor<4x128xi32, #blocked>) -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.addi %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<4x128xi32, #blocked>) -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return %0 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
  }
}

// -----

// warp axis bases: 2, block axis bases: 0, zero lane bases: 1 (after the reduction within warps): one conversion
// CHECK-LABEL: reduce_across_warps_2_axis_bases_1_zero_lane
// CHECK-COUNT-4: nvvm.shfl.sync
//       CHECK:   nvvm.barrier
// CHECK-COUNT-2: llvm.load {{.*}} !llvm.ptr<3> -> vector<4xi32>
//   CHECK-NOT:   nvvm.barrier
// CHECK-COUNT-4: nvvm.shfl.sync
//   CHECK-NOT:   nvvm.barrier
//   CHECK-NOT:   nvvm.shfl.sync
//       CHECK:   llvm.return
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @reduce_across_warps_2_axis_bases_1_zero_lane(%arg0: tensor<64x8xi32, #blocked>) -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.addi %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<64x8xi32, #blocked>) -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return %0 : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }
}

// -----

// warp axis bases: 3, block axis bases: 0, zero lane bases: 2: two conversions
// CHECK-LABEL: reduce_across_warps_3_axis_bases
//       CHECK:   nvvm.barrier
//       CHECK:   nvvm.shfl.sync
//       CHECK:   nvvm.barrier
//       CHECK:   nvvm.barrier
//       CHECK:   llvm.return
#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @reduce_across_warps_3_axis_bases(%arg0: tensor<32x32xi32, #blocked>) -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.addi %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<32x32xi32, #blocked>) -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return %0 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }
}

// -----

// warp axis bases: 1, block axis bases: 1, zero lane bases: 0: one conversion
// CHECK-LABEL: reduce_across_ctas_2_axis_bases
//   CHECK-NOT:   nvvm.shfl.sync
//       CHECK:   nvvm.cluster.arrive
//       CHECK:   nvvm.cluster.wait
// CHECK-COUNT-4: llvm.load {{.*}} !llvm.ptr<7> -> vector<4xi32>
//   CHECK-NOT:   llvm.load {{.*}} !llvm.ptr<7>
//   CHECK-NOT:   nvvm.shfl.sync
//       CHECK:   llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [2, 1], order = [1, 0], CGALayout = [[1, 0]]}>
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @reduce_across_ctas_2_axis_bases(%arg0: tensor<4x128xi32, #blocked>) -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %c = arith.addi %a, %b : i32
      tt.reduce.return %c : i32
    }) : (tensor<4x128xi32, #blocked>) -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    tt.return %0 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
  }
}

// -----

// CHECK-LABEL: sum_reduction_commuted
//       CHECK:  %[[M:.+]] = llvm.mlir.constant(-1 : i32) : i32
//       CHECK:   nvvm.redux.sync  add %{{.*}}, %[[M]]
//       CHECK:   nvvm.barrier
//       CHECK:   nvvm.redux.sync  add %{{.*}}, %[[M]]
//       CHECK:   llvm.return
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @sum_reduction_commuted(%arg0: tensor<1x1024xi32, #blocked>) -> tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>> {
    %11 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%arg2: i32, %arg3: i32):
      %15 = arith.addi %arg3, %arg2 : i32
      tt.reduce.return %15 : i32
    }) : (tensor<1x1024xi32, #blocked>) -> tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return %11 : tensor<1xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
  }
}

// -----
// CHECK-LABEL: @reduce_vec8_axisonly
// CHECK-COUNT-7: llvm.fadd {{.*}} : f16
// CHECK-NOT: llvm.fadd {{.*}} : vector<2xf16>
// CHECK: llvm.return
#blocked_vec8_axisonly = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @reduce_vec8_axisonly(%arg0: tensor<1x8xf16, #blocked_vec8_axisonly>) -> tensor<1xf16, #ttg.slice<{dim = 1, parent = #blocked_vec8_axisonly}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%a: f16, %b: f16):
      %c = arith.addf %a, %b : f16
      tt.reduce.return %c : f16
    }) : (tensor<1x8xf16, #blocked_vec8_axisonly>) -> tensor<1xf16, #ttg.slice<{dim = 1, parent = #blocked_vec8_axisonly}>>
    tt.return %0 : tensor<1xf16, #ttg.slice<{dim = 1, parent = #blocked_vec8_axisonly}>>
  }
}

// -----
// CHECK-LABEL: @reduce_vec8_firstbasis_nonaxis
// CHECK-COUNT-14: llvm.fadd {{.*}} : f16
// CHECK-NOT: llvm.fadd {{.*}} : vector<2xf16>
// CHECK: llvm.return
#blocked_vec8_firstbasis_nonaxis = #ttg.blocked<{sizePerThread = [2, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @reduce_vec8_firstbasis_nonaxis(%arg0: tensor<64x8xf16, #blocked_vec8_firstbasis_nonaxis>) -> tensor<64xf16, #ttg.slice<{dim = 1, parent = #blocked_vec8_firstbasis_nonaxis}>> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%a: f16, %b: f16):
      %c = arith.addf %a, %b : f16
      tt.reduce.return %c : f16
    }) : (tensor<64x8xf16, #blocked_vec8_firstbasis_nonaxis>) -> tensor<64xf16, #ttg.slice<{dim = 1, parent = #blocked_vec8_firstbasis_nonaxis}>>
    tt.return %0 : tensor<64xf16, #ttg.slice<{dim = 1, parent = #blocked_vec8_firstbasis_nonaxis}>>
  }
}

// -----
#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 2], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  // CHECK-LABEL: reduce_bools
  tt.func public @reduce_bools(%arg: tensor<256x2xi1, #blocked>) {
    // CHECK: llvm.mlir.addressof @global_smem
    %24 = "tt.reduce"(%arg) <{axis = 1 : i32}> ({
    ^bb0(%arg4: i1, %arg5: i1):
      %48 = arith.ori %arg4, %arg5 : i1
      tt.reduce.return %48 : i1
    }) : (tensor<256x2xi1, #blocked>) -> tensor<256xi1, #slice>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: inline_asm
  tt.func public @inline_asm(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %1 = tt.splat %arg0 : !tt.ptr<i8> -> tensor<512x!tt.ptr<i8>, #blocked>
    %2 = tt.addptr %1, %0 : tensor<512x!tt.ptr<i8>, #blocked>, tensor<512xi32, #blocked>
    %3 = tt.load %2 : tensor<512x!tt.ptr<i8>, #blocked>
// CHECK: %{{.*}} = llvm.inline_asm asm_dialect = att "shl.b32 $0, $0, 3;", "=r,r" %{{.*}} : (vector<4xi8>) -> vector<4xi8>
    %4 = tt.elementwise_inline_asm "shl.b32 $0, $0, 3;" {constraints = "=r,r", packed_element = 4 : i32, pure = true} %3 : tensor<512xi8, #blocked> -> tensor<512xi8, #blocked>
    %5 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<512x!tt.ptr<i8>, #blocked>
    %6 = tt.addptr %5, %0 : tensor<512x!tt.ptr<i8>, #blocked>, tensor<512xi32, #blocked>
    tt.store %6, %4 : tensor<512x!tt.ptr<i8>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: inline_asm_pack_16bit
  tt.func public @inline_asm_pack_16bit(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    %0 = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %1 = tt.splat %arg0 : !tt.ptr<i8> -> tensor<512x!tt.ptr<i8>, #blocked>
    %2 = tt.addptr %1, %0 : tensor<512x!tt.ptr<i8>, #blocked>, tensor<512xi32, #blocked>
    %3 = tt.load %2 : tensor<512x!tt.ptr<i8>, #blocked>
// CHECK: %{{.*}} = llvm.inline_asm asm_dialect = att "shl.b16 $0, $0, 3;", "=h,h" %{{.*}} : (vector<2xi8>) -> vector<2xi8>
    %4 = tt.elementwise_inline_asm "shl.b16 $0, $0, 3;" {constraints = "=h,h", packed_element = 2 : i32, pure = true} %3 : tensor<512xi8, #blocked> -> tensor<512xi8, #blocked>
    %5 = tt.splat %arg1 : !tt.ptr<i8> -> tensor<512x!tt.ptr<i8>, #blocked>
    %6 = tt.addptr %5, %0 : tensor<512x!tt.ptr<i8>, #blocked>, tensor<512xi32, #blocked>
    tt.store %6, %4 : tensor<512x!tt.ptr<i8>, #blocked>
    tt.return
  }
}

// -----

//  CHECK-LABEL: reduce_slice
//  CHECK-NOT: st.shared
//  CHECK-NOT: ld.shared
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [4, 4, 2], warpsPerCTA = [2, 4, 2], order = [2, 0, 1]}>
#sliced2 = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reduce_slice() {
    %cst = arith.constant dense<true> : tensor<4x1xi1, #sliced2>
    %0 = "tt.reduce"(%cst) <{axis = 1 : i32}> ({
    ^bb0(%arg0: i1, %arg1: i1):
      %1 = arith.ori %arg0, %arg1 : i1
      tt.reduce.return %1 : i1
    }) : (tensor<4x1xi1, #sliced2>) -> tensor<4xi1, #ttg.slice<{dim = 1, parent = #sliced2}>>
    tt.return
  }
}

// -----

//  CHECK-LABEL: reduce_md_slice
//  CHECK: llvm.store {{.*}} atomic syncscope("block") monotonic {{.*}} : i64, !llvm.ptr<3>
//  CHECK: llvm.load {{.*}} vector<2xi32>
#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 32], warpsPerCTA = [1, 2, 2], order = [2, 1, 0]}>
#sliced = #ttg.slice<{dim = 2, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @reduce_md_slice(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<2x128xf32, #ttg.slice<{dim = 2, parent = #blocked}>>
    %0 = "tt.reduce"(%cst) <{axis = 1 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %18 = arith.maxnumf %arg1, %arg2 : f32
      tt.reduce.return %18 : f32
    }) {allocation.offset = 0 : i32} : (tensor<2x128xf32, #sliced>) -> tensor<2xf32, #ttg.slice<{dim = 1, parent = #sliced}>>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared0 = #ttg.swizzled_shared<{vec = 8, perPhase=1, maxPhase=8, order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [1, 1], instrShape = [16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=2}>
#dot_operand_b = #ttg.dot_op<{opIdx=1, parent=#mma, kWidth=2}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @i16_mma_layout(%f16_inp: tensor<16x16xf16, #blocked0>, %i16_inp: tensor<16x16xi16, #blocked0>) {
    // CHECK-LABEL: @i16_mma_layout

    %f16_shared = ttg.local_alloc %f16_inp : (tensor<16x16xf16, #blocked0>) -> !ttg.memdesc<16x16xf16, #shared0, #smem>
    %i16_shared = ttg.local_alloc %i16_inp : (tensor<16x16xi16, #blocked0>) -> !ttg.memdesc<16x16xi16, #shared0, #smem>

    // CHECK: nvvm.ldmatrix
    // CHECK: nvvm.ldmatrix

    %f16_dot = ttg.local_load %f16_shared : !ttg.memdesc<16x16xf16, #shared0, #smem> -> tensor<16x16xf16, #dot_operand_a>
    %i16_dot = ttg.local_load %i16_shared : !ttg.memdesc<16x16xi16, #shared0, #smem> -> tensor<16x16xi16, #dot_operand_b>

    // CHECK: llvm.sitofp %{{.*}} : i16 to f16

    %converted_i16 = arith.sitofp %i16_dot : tensor<16x16xi16, #dot_operand_b> to tensor<16x16xf16, #dot_operand_b>
    %cst0 = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #mma>

    // CHECK-COUNT-2: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 16>{{.*}}layout_a = row{{.*}}layout_b = col : (vector<2xf16>, vector<2xf16>, f32)

    %out = tt.dot %f16_dot, %converted_i16, %cst0 : tensor<16x16xf16, #dot_operand_a> * tensor<16x16xf16, #dot_operand_b> -> tensor<16x16xf32, #mma>

    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [8, 8]}>
#shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 2, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {ttg.global_scratch_memory_alignment = 1 : i32, ttg.global_scratch_memory_size = 0 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 4096 : i32, ttg.target = "cuda:80", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 1 : i32} {
  tt.func public @f64_mma_cvt() {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<16x16xf64, #shared, #smem, mutable>
    %1 = ttg.local_alloc {allocation.offset = 2048 : i32} : () -> !ttg.memdesc<16x16xf64, #shared1, #smem, mutable>

    %cst = arith.constant dense<0.000000e+00> : tensor<16x16xf64, #mma>

    %2 = ttg.local_load %0 : !ttg.memdesc<16x16xf64, #shared, #smem, mutable> -> tensor<16x16xf64, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>

    %3 = ttg.local_load %1 : !ttg.memdesc<16x16xf64, #shared1, #smem, mutable> -> tensor<16x16xf64, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>

    // CHECK-COUNT-2: nvvm.mma.sync {{.*}}shape = <m = 8, n = 8, k = 4>{{.*}}layout_a = row{{.*}}layout_b = col : (f64, f64, f64) -> !llvm.struct<(f64, f64)>

    %out = tt.dot %2, %3, %cst, inputPrecision = tf32 : tensor<16x16xf64, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<16x16xf64, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<16x16xf64, #mma>

    tt.return
  }
}


// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.target" = "cuda:75", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: convert_single_element
  // CHECK-NOT: llvm.store
  // CHECK-NOT: llvm.load
  // CHECK: llvm.return
  tt.func public @convert_single_element() {
    %cst = arith.constant dense<1.000000e+03> : tensor<1xf32, #blocked1>
    %0 = ttg.convert_layout %cst : tensor<1xf32, #blocked1> -> tensor<1xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.target" = "cuda:75", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: convert_single_element_and_add
  // CHECK-NOT: llvm.store
  // CHECK-NOT: llvm.load
  // CHECK: llvm.fadd
  // CHECK: llvm.return
  tt.func private @convert_single_element_and_add() -> tensor<1xf32, #blocked> {
    %cst = arith.constant dense<1.000000e+03> : tensor<1xf32, #blocked1>
    %cst2 = arith.constant dense<1.000000e+03> : tensor<1xf32, #blocked>
    %0 = ttg.convert_layout %cst : tensor<1xf32, #blocked1> -> tensor<1xf32, #blocked>
    %1 = arith.addf %0, %cst2 : tensor<1xf32, #blocked>
    tt.return %1 : tensor<1xf32, #blocked>
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @vectorize_shmem_load
  // CHECK: llvm.load
  // CHECK-SAME: <alignment = 8> : !llvm.ptr<3> -> vector<2xi32>
  // CHECK-NOT: llvm.load
  tt.func private @vectorize_shmem_load(%shmem : !ttg.memdesc<16x16xi8, #shared, #smem>) -> tensor<16x16xi8, #blocked> {
    %0 = ttg.local_load %shmem : !ttg.memdesc<16x16xi8, #shared, #smem> -> tensor<16x16xi8, #blocked>
    tt.return %0 : tensor<16x16xi8, #blocked>
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 4], warpsPerCTA = [8, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @vectorize_shmem_store
  // CHECK-COUNT-4:  llvm.store {{.*}} <alignment = 16> : vector<4xi32>, !llvm.ptr<3>
  tt.func public @vectorize_shmem_store(%block : tensor<64x64xi32, #blocked>) {
    %0 = ttg.local_alloc %block : (tensor<64x64xi32, #blocked>) -> !ttg.memdesc<64x64xi32, #shared, #smem>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: abs_is_int_min_poison
  // CHECK: %{{.*}} = "llvm.intr.abs"(%{{.*}}) <{is_int_min_poison = false}> : (i32) -> i32
  tt.func private @abs_is_int_min_poison(%arg0 : tensor<256xi32, #blocked0>) -> tensor<256xi32, #blocked0> {
    %abs = math.absi %arg0 : tensor<256xi32, #blocked0>
    tt.return %abs : tensor<256xi32, #blocked0>
  }
}

// -----
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 32], warpsPerCTA = [1, 8], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_load_bf16
  // CHECK: llvm.extractelement {{.*}} : vector<8xbf16>
  tt.func private @test_local_load_bf16() -> tensor<1x2048xf32, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %19 = ttg.local_alloc : () -> !ttg.memdesc<1x1x2048xbf16, #shared, #smem, mutable>
    %22 = ttg.memdesc_index %19[%c0_i32] : !ttg.memdesc<1x1x2048xbf16, #shared, #smem, mutable> -> !ttg.memdesc<1x2048xbf16, #shared, #smem, mutable>
    %39 = ttg.local_load %22 : !ttg.memdesc<1x2048xbf16, #shared, #smem, mutable> -> tensor<1x2048xbf16, #blocked>
    %40 = arith.extf %39 : tensor<1x2048xbf16, #blocked> to tensor<1x2048xf32, #blocked>
    tt.return %40 : tensor<1x2048xf32, #blocked>
  }
}

// -----
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_store
  // CHECK: llvm.store
  tt.func public @test_local_store(%arg0: tensor<1xf32, #blocked>) {
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    ttg.local_store %arg0, %0 : tensor<1xf32, #blocked> -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#reg = #ttg.linear<{register = [], lane = [[0], [0], [0], [0], [0]], warp = [], block = [[1]]}>
#shared = #ttg.shared_linear<{offset = [[1]], block = [[0]]}, alignment = 4>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: local_load_uses_local_cta
  // CHECK: nvg.cluster_id
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.load
  tt.func private @local_load_uses_local_cta(%arg0: !ttg.memdesc<2xf32, #shared, #smem>) -> tensor<2xf32, #reg> {
    %0 = ttg.local_load %arg0 : !ttg.memdesc<2xf32, #shared, #smem> -> tensor<2xf32, #reg>
    tt.return %0 : tensor<2xf32, #reg>
  }
}

// -----

#reg = #ttg.linear<{register = [], lane = [[0], [0], [0], [0], [0]], warp = [], block = [[1]]}>
#shared = #ttg.shared_linear<{offset = [[1]], block = [[0]]}, alignment = 4>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: local_store_populates_both_ctas
  // CHECK: nvg.cluster_id
  // CHECK: llvm.store
  // CHECK: %[[PEER:.*]] = nvvm.mapa
  // CHECK: llvm.store {{.*}}, %[[PEER]] atomic syncscope("cluster") monotonic {{.*}} : i32, !llvm.ptr<7>
  tt.func public @local_store_populates_both_ctas(%arg0: tensor<2xf32, #reg>, %arg1: !ttg.memdesc<2xf32, #shared, #smem, mutable>) {
    ttg.local_store %arg0, %arg1 : tensor<2xf32, #reg> -> !ttg.memdesc<2xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_store_subview
  // CHECK: llvm.store
  tt.func public @test_local_store_subview(%arg0: tensor<1xf32, #blocked>) {
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1x1xf32, #shared, #smem, mutable>
    %sv = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<1x1xf32, #shared, #smem, mutable> -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    ttg.local_store %arg0, %sv : tensor<1xf32, #blocked> -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_atomic_scatter_add
  // CHECK: llvm.inline_asm has_side_effects asm_dialect = att
  // CHECK-SAME: atom.shared.cta.relaxed.add.u32
  // CHECK-SAME: "=r,r,r,b"
  tt.func public @test_local_atomic_scatter_add(%arg0: tensor<1xi32, #blocked>, %arg1: tensor<1xi32, #blocked>) {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw add, %0[%arg0], %arg1 {axis = 0 : i32} : (!ttg.memdesc<1xi32, #shared, #smem, mutable>, tensor<1xi32, #blocked>, tensor<1xi32, #blocked>) -> tensor<1xi32, #blocked>
    %2 = ttg.local_alloc {allocation.offset = 4 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %1, %2 : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_atomic_inc_masked
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.inline_asm has_side_effects asm_dialect = att
  // CHECK-SAME: atom.shared.cta.relaxed.inc.u32
  // CHECK-SAME: "=r,r,b"
  tt.func public @test_local_atomic_inc_masked(%arg0: tensor<1xi32, #blocked>, %mask: tensor<1xi1, #blocked>) {
    %c1 = arith.constant dense<1> : tensor<1xi32, #blocked>
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw add, %0[%arg0], %c1, %mask {axis = 0 : i32} : (!ttg.memdesc<1xi32, #shared, #smem, mutable>, tensor<1xi32, #blocked>, tensor<1xi32, #blocked>, tensor<1xi1, #blocked>) -> tensor<1xi32, #blocked>
    %2 = ttg.local_alloc {allocation.offset = 4 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %1, %2 : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_atomic_scatter_add_i32_masked
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.inline_asm has_side_effects asm_dialect = att
  // CHECK-SAME: atom.shared.cta.relaxed.add.u32
  // CHECK-SAME: "=r,r,r,b"
  tt.func public @test_local_atomic_scatter_add_i32_masked(%arg0: tensor<1xi32, #blocked>, %arg1: tensor<1xi32, #blocked>, %mask: tensor<1xi1, #blocked>) {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw add, %0[%arg0], %arg1, %mask {axis = 0 : i32} : (!ttg.memdesc<1xi32, #shared, #smem, mutable>, tensor<1xi32, #blocked>, tensor<1xi32, #blocked>, tensor<1xi1, #blocked>) -> tensor<1xi32, #blocked>
    %2 = ttg.local_alloc {allocation.offset = 4 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %1, %2 : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_atomic_scatter_rmw_max_i32
  // CHECK: llvm.inline_asm has_side_effects asm_dialect = att
  // CHECK-SAME: atom.shared.cta.relaxed.max.s32
  // CHECK-SAME: "=r,r,r,b"
  tt.func public @test_local_atomic_scatter_rmw_max_i32(%arg0: tensor<1xi32, #blocked>, %arg1: tensor<1xi32, #blocked>, %mask: tensor<1xi1, #blocked>) {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw max, %0[%arg0], %arg1, %mask {axis = 0 : i32} : (!ttg.memdesc<1xi32, #shared, #smem, mutable>, tensor<1xi32, #blocked>, tensor<1xi32, #blocked>, tensor<1xi1, #blocked>) -> tensor<1xi32, #blocked>
    %2 = ttg.local_alloc {allocation.offset = 4 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %1, %2 : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_atomic_scatter_add_f32_masked
  // CHECK: llvm.inline_asm has_side_effects asm_dialect = att
  // CHECK-SAME: atom.shared.cta.relaxed.add.f32
  // CHECK-SAME: "=r,r,r,b"
  tt.func public @test_local_atomic_scatter_add_f32_masked(%arg0: tensor<1xi32, #blocked>, %arg1: tensor<1xf32, #blocked>, %mask: tensor<1xi1, #blocked>) {
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw fadd, %0[%arg0], %arg1, %mask {axis = 0 : i32} : (!ttg.memdesc<1xf32, #shared, #smem, mutable>, tensor<1xf32, #blocked>, tensor<1xi32, #blocked>, tensor<1xi1, #blocked>) -> tensor<1xf32, #blocked>
    %2 = ttg.local_alloc {allocation.offset = 4 : i32} : () -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    ttg.local_store %1, %2 : tensor<1xf32, #blocked> -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_local_atomic_inc_dead
  // CHECK: llvm.inline_asm has_side_effects asm_dialect = att
  // CHECK-SAME: red.shared.cta.relaxed.inc.u32
  // CHECK-SAME: "r,b"
  tt.func public @test_local_atomic_inc_dead(%arg0: tensor<1xi32, #blocked>) {
    %c1 = arith.constant dense<1> : tensor<1xi32, #blocked>
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw add, %0[%arg0], %c1 {axis = 0 : i32} : (!ttg.memdesc<1xi32, #shared, #smem, mutable>, tensor<1xi32, #blocked>, tensor<1xi32, #blocked>) -> tensor<1xi32, #blocked>
    tt.return
  }

  // CHECK-LABEL: test_local_atomic_add_dead
  // CHECK: llvm.inline_asm has_side_effects asm_dialect = att
  // CHECK-SAME: red.shared.cta.relaxed.add.u32
  // CHECK-SAME: "r,r,b"
  tt.func public @test_local_atomic_add_dead(%arg0: tensor<1xi32, #blocked>) {
    %c2 = arith.constant dense<2> : tensor<1xi32, #blocked>
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %1 = ttg.local_atomic_scatter_rmw add, %0[%arg0], %c2 {axis = 0 : i32} : (!ttg.memdesc<1xi32, #shared, #smem, mutable>, tensor<1xi32, #blocked>, tensor<1xi32, #blocked>) -> tensor<1xi32, #blocked>
    tt.return
  }
}

// -----

#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: print_ptr
  // CHECK: llvm.call @vprintf(%{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr) -> i32
  tt.func @print_ptr(%arg0 : tensor<256x!tt.ptr<i32>, #blocked0>) {
    tt.print "ptr: " {hex = false, isSigned = array<i32: 0>} : %arg0 : tensor<256x!tt.ptr<i32>, #blocked0>
    tt.return
  }
}

// -----
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Test that %u format specifier is used if isSigned is false
  // CHECK: llvm.mlir.global internal constant @printfFormat_0("{{.*}}int32 tensor: %u{{.*}}")
  // CHECK-LABEL: print_int32_tensor_issigned_off
  // CHECK: llvm.call @vprintf(%{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr) -> i32
  tt.func @print_int32_tensor_issigned_off(%arg0 : i32) {
    tt.print "int32 tensor: " {hex = false, isSigned = array<i32: 0>} : %arg0 : i32
    tt.return
  }
}

// -----
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Test that %i format specifier is used if isSigned is true
  // CHECK: llvm.mlir.global internal constant @printfFormat_0("{{.*}}int32 tensor: %i{{.*}}")
  // CHECK-LABEL: print_int32_tensor_issigned_on
  // CHECK: llvm.call @vprintf(%{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr) -> i32
  tt.func @print_int32_tensor_issigned_on(%arg0 : i32) {
    tt.print "int32 tensor: " {hex = false, isSigned = array<i32: 1>} : %arg0 : i32
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func private @int32_to_bf16(%arg0: tensor<256xi32, #blocked>) -> tensor<256xbf16, #blocked> {
    // CHECK-LABEL: @int32_to_bf16
    // CHECK: llvm.sitofp %{{.*}} : i32 to bf16
    %a = arith.sitofp %arg0 : tensor<256xi32, #blocked> to tensor<256xbf16, #blocked>
    tt.return %a : tensor<256xbf16, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func private @bf16_to_int32(%arg0: tensor<256xbf16, #blocked>) -> tensor<256xi32, #blocked> {
    // CHECK-LABEL: @bf16_to_int32
    // CHECK: llvm.fptosi %{{.*}} : bf16 to i32
    %a = arith.fptosi %arg0 : tensor<256xbf16, #blocked> to tensor<256xi32, #blocked>
    tt.return %a : tensor<256xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
// CHECK-DAG: llvm.mlir.global internal constant @assertFunc_0("unknown\00") {addr_space = 0 : i32}
// CHECK-DAG: llvm.mlir.global internal constant @assertFile_0("inner_call\00") {addr_space = 0 : i32}
// CHECK-DAG: llvm.mlir.global internal constant @assertMessage_0("assert text\00") {addr_space = 0 : i32}
// CHECK: llvm.call @__assertfail
// CHECK: nvvm.barrier
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @add_kernel(%arg0: tensor<1xi1, #blocked>) {
    tt.assert %arg0, "assert text" : tensor<1xi1, #blocked> loc(#loc5)
    tt.return
  }
}
#loc1 = loc("outer_call":33:8)
#loc2 = loc("top_func":47:8)
#loc3 = loc("inner_call":29:28)
#loc4 = loc(callsite(#loc3 at #loc1))
#loc5 = loc(callsite(#loc4 at #loc2))

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @log1pf_scan(%39: tensor<32x16xf32, #blocked>) {
    // CHECK: log1pf_scan
    // non-speculatable ops will introduce a cond_br; extern_elementwise with pure = true should be considered speculatable.
    // CHECK-NOT: llvm.cond_br
    %40 = "tt.scan"(%39) <{axis = 1 : i32, reverse = false}> ({
    ^bb0(%arg5: f32, %arg6: f32):
      %43 = tt.extern_elementwise %arg5 {libname = "", libpath = "", pure = true, symbol = "__nv_log1pf"} : (f32) -> f32
      %44 = arith.addf %43, %43 : f32
      tt.scan.return %44 : f32
    }) : (tensor<32x16xf32, #blocked>) -> tensor<32x16xf32, #blocked>
    tt.return
  }
}

// -----

// CHECK: inline_asm_pack
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // check specifically for the case where asm has two results, pack > 1, and the result bitwidth is < 32
  tt.func private @inline_asm_pack(%80: tensor<64x64xi8, #blocked>) -> (tensor<64x64xbf16, #blocked>, tensor<64x64xbf16, #blocked>) {
    // CHECK: llvm.inline_asm asm_dialect {{.*}} (vector<4xi8>) -> !llvm.struct<(vector<2xbf16>, vector<2xbf16>, vector<2xbf16>, vector<2xbf16>)>
    %83:2 = tt.elementwise_inline_asm "" {constraints = "=r,=r,=r,=r,r", packed_element = 4 : i32, pure = true} %80 : tensor<64x64xi8, #blocked> -> tensor<64x64xbf16, #blocked>, tensor<64x64xbf16, #blocked>
    tt.return %83#0, %83#1 : tensor<64x64xbf16, #blocked>, tensor<64x64xbf16, #blocked>
  }
}

// -----

#gather_thread_local_src = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#gather_thread_local_idx = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {

tt.func private @gather_thread_local(%idx: tensor<32x1xi32, #gather_thread_local_idx>, %src: tensor<32x2xf32, #gather_thread_local_src>) -> tensor<32x1xf32, #gather_thread_local_idx> {
  // CHECK-LABEL: gather_thread_local
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.select
  // CHECK-NOT: nvvm.shfl.sync
  // CHECK-NOT: nvvm.barrier
  // CHECK: llvm.return
  %0 = tt.gather %src[%idx] {axis = 1 : i32} : (tensor<32x2xf32, #gather_thread_local_src>, tensor<32x1xi32, #gather_thread_local_idx>) -> tensor<32x1xf32, #gather_thread_local_idx>
  tt.return %0 : tensor<32x1xf32, #gather_thread_local_idx>
}

}

// -----

#gather_warp_local_1d = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {

tt.func private @gather_warp_local_indices_across_warps(%idx: tensor<128xi32, #gather_warp_local_1d>, %src: tensor<32xf32, #gather_warp_local_1d>) -> tensor<128xf32, #gather_warp_local_1d> {
  // CHECK-LABEL: gather_warp_local_indices_across_warps
  // CHECK: nvvm.shfl.sync idx
  %0 = tt.gather %src[%idx] {axis = 0 : i32} : (tensor<32xf32, #gather_warp_local_1d>, tensor<128xi32, #gather_warp_local_1d>) -> tensor<128xf32, #gather_warp_local_1d>
  tt.return %0 : tensor<128xf32, #gather_warp_local_1d>
}

}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {

tt.func private @gather_in_shared(%arg0: tensor<16x4xi32, #blocked1>, %arg1: tensor<8x4xf32, #blocked>) -> tensor<16x4xf32, #blocked1> {
  // CHECK-LABEL: gather_in_shared
  // CHECK-SAME: [[SMEM:%arg[0-9]+]]: !llvm.ptr<3>
  // CHECK: store
  // CHECK-NEXT: nvvm.barrier

  // CHECK: [[I0:%.*]] = llvm.extractvalue %arg0[0]

  // CHECK: [[IDX:%.*]] = llvm.add {{.*}}, [[I0]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM]][[[IDX]]]
  // CHECK: llvm.load [[PTR]]
  // CHECK: llvm.load
  // CHECK-NOT: llvm.load
  // CHECK: return

  %0 = tt.gather %arg1[%arg0] {axis = 0 : i32} : (tensor<8x4xf32, #blocked>, tensor<16x4xi32, #blocked1>) -> tensor<16x4xf32, #blocked1>
  tt.return %0 : tensor<16x4xf32, #blocked1>
}

}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, warpsPerCTA = [4, 1], instrShape = [8, 8]}>
#dot = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=1}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {

tt.func private @gather_in_shared_dot_input(%arg0: tensor<16x4xi32, #blocked>, %arg1: tensor<8x4xf32, #dot>) -> tensor<16x4xf32, #blocked> {
  // CHECK-LABEL: gather_in_shared_dot_input
  // CHECK-SAME: [[SMEM:%arg[0-9]+]]: !llvm.ptr<3>

  // CHECK: [[S0:%.*]] = llvm.extractvalue %arg1[0]

  // CHECK: insertelement [[S0]]
  // CHECK: nvvm.barrier

  // CHECK: [[I0:%.*]] = llvm.extractvalue %arg0[0]

  // CHECK: [[IDX:%.*]] = llvm.add {{.*}}, [[I0]]
  // CHECK-NEXT: [[PTR:%.*]] = llvm.getelementptr [[SMEM]][[[IDX]]]
  // CHECK: llvm.load [[PTR]]
  // CHECK: llvm.load
  // CHECK-NOT: llvm.load
  // CHECK: return

  %0 = tt.gather %arg1[%arg0] {axis = 0 : i32} : (tensor<8x4xf32, #dot>, tensor<16x4xi32, #blocked>) -> tensor<16x4xf32, #blocked>
  tt.return %0 : tensor<16x4xf32, #blocked>
}

}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 3072 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {

  tt.func private @ampere_s8_to_fp16_conversion_opIdx1(%1 : tensor<16x32xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>) -> tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> {
    // CHECK-LABEL: ampere_s8_to_fp16_conversion_opIdx1
    // CHECK: llvm.sitofp %{{.*}} : i8 to f16
    %2 = arith.sitofp %1 : tensor<16x32xi8, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> to tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    tt.return %2 : tensor<16x32xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
}

}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 3072 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func private @ampere_s8_to_fp16_conversion_opIdx0(%1 : tensor<32x16xi8, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>) -> tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> {
    // CHECK-LABEL: @ampere_s8_to_fp16_conversion_opIdx0
    // CHECK: llvm.sitofp %{{.*}} : i8 to f16
    %2 = arith.sitofp %1 : tensor<32x16xi8, #ttg.dot_op<{opIdx = 0 , parent = #mma, kWidth = 4}>> to tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    tt.return %2 : tensor<32x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
}

}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-warps" = 8 : i32, ttg.target = "cuda:120"} {
  // CHECK-LABEL: mmav2_e5m2_e5m2_fp16
  tt.func public @mmav2_e5m2_e5m2_fp16(%arg0: tensor<32x32xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %arg1: tensor<32x32xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %arg2: tensor<32x32xf16, #mma>) {
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}multiplicand_a_ptx_type = e5m2{{.*}}multiplicand_b_ptx_type = e5m2 : (i32, i32, vector<2xf16>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)>
    %0 = tt.dot %arg0, %arg1, %arg2 {maxNumImpreciseAcc = 1073741824 : i32} : tensor<32x32xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<32x32xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<32x32xf16, #mma>
    tt.return
  }

  // CHECK-LABEL: mmav2_e5m2_e4m3_fp16
  tt.func public @mmav2_e5m2_e4m3_fp16(%arg0: tensor<32x32xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %arg1: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %arg2: tensor<32x32xf16, #mma>) {
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}multiplicand_a_ptx_type = e5m2{{.*}}multiplicand_b_ptx_type = e4m3 : (i32, i32, vector<2xf16>)
    %0 = tt.dot %arg0, %arg1, %arg2 {maxNumImpreciseAcc = 1073741824 : i32} : tensor<32x32xf8E5M2, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<32x32xf16, #mma>
    tt.return
  }

  // CHECK-LABEL: mmav2_e4m3_e5m2_fp16
  tt.func public @mmav2_e4m3_e5m2_fp16(%arg0: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %arg1: tensor<32x32xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %arg2: tensor<32x32xf16, #mma>) {
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}multiplicand_a_ptx_type = e4m3{{.*}}multiplicand_b_ptx_type = e5m2 : (i32, i32, vector<2xf16>)
    %0 = tt.dot %arg0, %arg1, %arg2 {maxNumImpreciseAcc = 1073741824 : i32} : tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<32x32xf8E5M2, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<32x32xf16, #mma>
    tt.return
  }

  // CHECK-LABEL: mmav2_e4m3_e4m3_fp16
  tt.func public @mmav2_e4m3_e4m3_fp16(%arg0: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %arg1: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %arg2: tensor<32x32xf16, #mma>) {
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 32>{{.*}}multiplicand_a_ptx_type = e4m3{{.*}}multiplicand_b_ptx_type = e4m3 : (i32, i32, vector<2xf16>)
    %0 = tt.dot %arg0, %arg1, %arg2 {maxNumImpreciseAcc = 1073741824 : i32} : tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<32x32xf16, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 16], threadsPerWarp = [4, 4, 2], warpsPerCTA = [8, 1, 1], order = [2, 1, 0]}>
#linear = #ttg.linear<{register = [[0, 0], [0, 0], [0, 0], [0, 0]], lane = [[0, 0], [0, 1], [0, 2], [1, 0], [2, 0]], warp = [[4, 0], [8, 0], [16, 0]], block = []}>
#linear1 = #ttg.linear<{register = [], lane = [[0, 0], [0, 1], [0, 2], [1, 0], [2, 0]], warp = [[4, 0], [8, 0], [16, 0]], block = []}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {

// CHECK-LABEL: expand_dims_linear_layout
tt.func private @expand_dims_linear_layout() -> tensor<1x4xi32, #linear> {
  %0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 0, parent = #linear}>>
  %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<4xi32, #ttg.slice<{dim = 0, parent = #linear}>> -> tensor<1x4xi32, #linear>
  // CHECK: return %{{.*}} : !llvm.struct<(i32)>
  tt.return %1 : tensor<1x4xi32, #linear>
}

// CHECK-LABEL: llvm.func internal @reshape_linear_layout_broadcasting
// CHECK-SAME: (%[[ARG0:.*]]: !llvm.struct<(bf16)>
tt.func private @reshape_linear_layout_broadcasting(%arg0: tensor<32x4xbf16, #linear>) -> tensor<32x4x1xbf16, #blocked> {
  %0 = ttg.convert_layout %arg0 : tensor<32x4xbf16, #linear> -> tensor<32x4xbf16, #linear1>
  %1 = tt.reshape %0 : tensor<32x4xbf16, #linear1> -> tensor<32x4x1xbf16, #blocked>
  // CHECK: llvm.return %[[ARG0]] : !llvm.struct<(bf16)>
  tt.return %1 : tensor<32x4x1xbf16, #blocked>
}

}


// -----

#linear1 = #ttg.linear<{register = [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [16, 0, 0, 0], [32, 0, 0, 0], [64, 0, 0, 0]], lane = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]], warp = [[4, 0, 0, 0], [8, 0, 0, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 0, 1], [0, 1, 0], [16, 0, 0], [32, 0, 0], [64, 0, 0]], lane = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]], warp = [[4, 0, 0], [8, 0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: split_linear
tt.func private @split_linear(%arg : tensor<128x2x2x2xf32, #linear1>) -> (tensor<128x2x2xf32, #linear2>, tensor<128x2x2xf32, #linear2>) {
  // CHECK: %[[E0:.+]] = llvm.extractvalue %{{.*}}[0]
  // CHECK: %[[E1:.+]] = llvm.extractvalue %{{.*}}[1]
  // CHECK: %[[E2:.+]] = llvm.extractvalue %{{.*}}[2]
  // CHECK: %[[E3:.+]] = llvm.extractvalue %{{.*}}[3]
  // CHECK: llvm.insertvalue %[[E0]], %{{.*}}[0]
  // CHECK: llvm.insertvalue %[[E2]], %{{.*}}[1]
  // CHECK: llvm.insertvalue %[[E1]], %{{.*}}[0]
  // CHECK: llvm.insertvalue %[[E3]], %{{.*}}[1]
  %outLHS, %outRHS = tt.split %arg : tensor<128x2x2x2xf32, #linear1> -> tensor<128x2x2xf32, #linear2>
  tt.return %outLHS, %outRHS : tensor<128x2x2xf32, #linear2>, tensor<128x2x2xf32, #linear2>
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 64, 2], threadsPerWarp = [32, 1, 1], warpsPerCTA = [4, 1, 1], order = [0, 1, 2]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: split_stride
  tt.func private @split_stride(%arg0: tensor<128x64x2xf32, #blocked>) -> (tensor<128x64xf32, #blocked1>, tensor<128x64xf32, #blocked1>) {
  // CHECK: %[[E0:.+]] = llvm.extractvalue %{{.*}}[0]
  // CHECK: %[[E1:.+]] = llvm.extractvalue %{{.*}}[1]
  // CHECK: %[[E64:.+]] = llvm.extractvalue %{{.*}}[64]
  // CHECK: %[[E65:.+]] = llvm.extractvalue %{{.*}}[65]
  // CHECK: llvm.insertvalue %[[E0]], %{{.*}}[0]
  // CHECK: llvm.insertvalue %[[E1]], %{{.*}}[1]
  // CHECK: llvm.insertvalue %[[E64]], %{{.*}}[0]
  // CHECK: llvm.insertvalue %[[E65]], %{{.*}}[1]
    %outLHS, %outRHS = tt.split %arg0 : tensor<128x64x2xf32, #blocked> -> tensor<128x64xf32, #blocked1>
    tt.return %outLHS, %outRHS : tensor<128x64xf32, #blocked1>, tensor<128x64xf32, #blocked1>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 64, 2], threadsPerWarp = [32, 1, 1], warpsPerCTA = [4, 1, 1], order = [0, 1, 2]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: join_stride
  tt.func private @join_stride(%arg0: tensor<128x64xf32, #blocked1>, %arg1: tensor<128x64xf32, #blocked1>) -> tensor<128x64x2xf32, #blocked> {
  // CHECK: %[[A0:.+]] = llvm.extractvalue %{{.*}}[0]
  // CHECK: %[[A1:.+]] = llvm.extractvalue %{{.*}}[1]
  // CHECK: %[[B0:.+]] = llvm.extractvalue %{{.*}}[0]
  // CHECK: %[[B1:.+]] = llvm.extractvalue %{{.*}}[1]
  // CHECK: llvm.insertvalue %[[A0]], %{{.*}}[0]
  // CHECK: llvm.insertvalue %[[A1]], %{{.*}}[1]
  // CHECK: llvm.insertvalue %[[B0]], %{{.*}}[64]
  // CHECK: llvm.insertvalue %[[B1]], %{{.*}}[65]
    %r = tt.join %arg0, %arg1 : tensor<128x64xf32, #blocked1> -> tensor<128x64x2xf32, #blocked>
    tt.return %r : tensor<128x64x2xf32, #blocked>
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {

// CHECK-LABEL: @reinterpret_tensor_descriptor
tt.func private @reinterpret_tensor_descriptor(%arg0: !tt.ptr<i8, "descriptor">) -> !tt.tensordesc<128x64xf16, #shared> {
  // CHECK-NEXT: llvm.return %arg0 : !llvm.ptr
  %0 = ttng.reinterpret_tensor_descriptor %arg0 : !tt.ptr<i8, "descriptor"> to !tt.tensordesc<128x64xf16, #shared>
  tt.return %0 : !tt.tensordesc<128x64xf16, #shared>
}

}

// -----

#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>

module attributes {"ttg.num-warps" = 4 : i32} {

// CHECK-LABEL: @partition_axis_info
tt.func @partition_axis_info(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>) {
  ttg.warp_specialize(%arg0)
  default {
    ttg.warp_yield
  }
  partition0(%arg2: !tt.ptr<i32>) num_warps(2) {
    %splatted = tt.splat %arg2 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #blocked2>
    %input = tt.load %splatted : tensor<256x!tt.ptr<i32>, #blocked2>
    ttg.warp_return
  } : (!tt.ptr<i32>) -> ()
  tt.return
}

}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: test_call_without_smem
  tt.func public @test_call_without_smem() attributes {allocation.offset = 0 : i32} {
    %cst = arith.constant dense<0.000000e+00> : tensor<1xf32, #blocked>
    %0 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    ttg.local_store %cst, %0 : tensor<1xf32, #blocked> -> !ttg.memdesc<1xf32, #shared, #smem, mutable>
    // CHECK: llvm.call @call_no_smem_usage(%{{.+}}, %{{.+}}, %{{.+}}) : (!llvm.ptr<3>, !llvm.ptr<1>, !llvm.ptr<1>) -> ()
    tt.call @call_no_smem_usage() : () -> ()
    tt.return
  }
  // CHECK: llvm.func internal @call_no_smem_usage(%arg0: !llvm.ptr<3>, %arg1: !llvm.ptr<1>, %arg2: !llvm.ptr<1>)
  tt.func private @call_no_smem_usage() {
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func internal @call_smem_leaf(
  // CHECK-SAME: ws_num_warps = 4 : i32
  tt.func private @call_smem_leaf() attributes {noinline = true} {
    %inner = ttg.local_alloc : () -> !ttg.memdesc<16xi32, #shared, #smem, mutable>
    ttg.local_dealloc %inner : !ttg.memdesc<16xi32, #shared, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: llvm.func internal @call_smem_nested(
  // CHECK-SAME: %[[NESTED_PARENT_SMEM:.*]]: !llvm.ptr<3>
  tt.func private @call_smem_nested() attributes {noinline = true} {
    %inner = ttg.local_alloc : () -> !ttg.memdesc<16xi32, #shared, #smem, mutable>
    // CHECK: %[[NESTED_CALLEE_SMEM:.*]] = llvm.getelementptr %[[NESTED_PARENT_SMEM]][128] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
    // CHECK-NEXT: llvm.call @call_smem_leaf(%[[NESTED_CALLEE_SMEM]],
    tt.call @call_smem_leaf() : () -> ()
    ttg.local_dealloc %inner : !ttg.memdesc<16xi32, #shared, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: llvm.func @test_nested_calls_with_smem(
  tt.func public @test_nested_calls_with_smem() {
    %outer = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: %[[ENTRY_SMEM:.*]] = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
    // CHECK-NEXT: %[[ENTRY_CALLEE_SMEM:.*]] = llvm.getelementptr %[[ENTRY_SMEM]][512] : (!llvm.ptr<3>) -> !llvm.ptr<3>, i8
    // CHECK-NEXT: llvm.call @call_smem_nested(%[[ENTRY_CALLEE_SMEM]],
    tt.call @call_smem_nested() : () -> ()
    ttg.local_dealloc %outer : !ttg.memdesc<128xi32, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 1, order = [1, 0]}>

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {

// CHECK-LABEL: @memdesc_reinterpret
tt.func private @memdesc_reinterpret(%arg0: !ttg.memdesc<4x1024xi64, #shared0, #ttg.shared_memory, mutable>) -> !ttg.memdesc<4x1x2048xi32, #shared1, #ttg.shared_memory, mutable> {
  // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  // CHECK-DAG: [[S0:%.*]] = llvm.mlir.undef
  // CHECK: [[BASE_PTR:%.*]] = llvm.extractvalue %arg0[0]
  // CHECK: [[S1:%.*]] = llvm.insertvalue [[BASE_PTR]], [[S0]][0]
  // CHECK: [[S2:%.*]] = llvm.insertvalue [[C0]], [[S1]][1]
  // CHECK: [[S3:%.*]] = llvm.insertvalue [[C0]], [[S2]][2]
  // CHECK: [[S4:%.*]] = llvm.insertvalue [[C0]], [[S3]][3]
  %0 = ttg.memdesc_reinterpret %arg0 : !ttg.memdesc<4x1024xi64, #shared0, #ttg.shared_memory, mutable> -> !ttg.memdesc<4x1x2048xi32, #shared1, #ttg.shared_memory, mutable>
  tt.return %0 : !ttg.memdesc<4x1x2048xi32, #shared1, #ttg.shared_memory, mutable>
}

}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: load_br
  tt.func private @load_br(%arg0: tensor<16x4x!tt.ptr<i8>, #blocked>) -> tensor<16x4xi8, #blocked> {
    // CHECK: llvm.br
    cf.br ^bb1(%arg0 : tensor<16x4x!tt.ptr<i8>, #blocked>)
    ^bb1(%arg1: tensor<16x4x!tt.ptr<i8>, #blocked>):
    // CHECK: llvm.load {{.*}} <alignment = 1> : !llvm.ptr<1> -> i8
      %0 = tt.load %arg1 : tensor<16x4x!tt.ptr<i8>, #blocked>
      tt.return %0 : tensor<16x4xi8, #blocked>
  }
}

// -----


#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-warps" = 2 : i32, ttg.target = "cuda:90"} {
// CHECK: llvm.mlir.global internal constant @tensor_constant_0([0 : i32, 1 : i32, {{.*}}, 15 : i32]) {addr_space = 0 : i32} : !llvm.array<16 x i32>

// CHECK-LABEL: @arith_constant_array
tt.func private @arith_constant_array() -> tensor<16xi32, #blocked> {
  %0 = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : tensor<16xi32, #blocked>
  // CHECK: [[ADDR:%.*]] = llvm.mlir.addressof @tensor_constant_0
  // CHECK: nvvm.read.ptx.sreg.tid.x
  // CHECK: [[OFFSET:%.*]] = llvm.getelementptr [[ADDR]]
  // CHECK: [[VALUE:%.*]] = llvm.load [[OFFSET]]
  // CHECK: llvm.insertvalue [[VALUE]], %{{.*}}[0]
  tt.return %0 : tensor<16xi32, #blocked>
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:75", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: fp16_to_fp32
  tt.func private @fp16_to_fp32(%arg0 : tensor<256xf16, #blocked>) -> tensor<256xf32, #blocked> {
    // CHECK: llvm.fpext %{{.*}} : f16 to f32
    %0 = tt.fp_to_fp %arg0 : tensor<256xf16, #blocked> -> tensor<256xf32, #blocked>
    tt.return %0 : tensor<256xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:75", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: precise_math
  tt.func private @precise_math(%arg0 : tensor<256xf32, #blocked>, %arg1 : tensor<256xf32, #blocked>) -> (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) {
    // CHECK: llvm.fdiv {{.*}} : f32
    %0 = tt.precise_divf %arg0, %arg1 : tensor<256xf32, #blocked>
    // CHECK: llvm.intr.sqrt(%{{.*}}) : (f32) -> f32
    %1 = tt.precise_sqrt %arg0 : tensor<256xf32, #blocked>
    tt.return %0, %1 : tensor<256xf32, #blocked>, tensor<256xf32, #blocked>
  }

  // CHECK-LABEL: approx_div
  tt.func private @approx_div(%arg0 : tensor<256xf32, #blocked>, %arg1 : tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked> {
    // CHECK: llvm.fdiv %{{.*}}, %{{.*}} fastmath<afn> : f32
    %0 = tt.approx_divf %arg0, %arg1 : tensor<256xf32, #blocked>
    tt.return %0 : tensor<256xf32, #blocked>
  }

  // CHECK-LABEL: approx_sqrt_f32
  tt.func private @approx_sqrt_f32(%arg0 : tensor<256xf32, #blocked>) -> (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) {
    // CHECK: llvm.intr.sqrt(%{{.*}}) fastmath<afn> : (f32) -> f32
    %0 = math.sqrt %arg0 : tensor<256xf32, #blocked>
    // CHECK: nvvm.rsqrt %{{.*}} : f32
    %1 = math.rsqrt %arg0 : tensor<256xf32, #blocked>
    tt.return %0, %1 : tensor<256xf32, #blocked>, tensor<256xf32, #blocked>
  }

  // CHECK-LABEL: approx_sqrt_f64
  tt.func private @approx_sqrt_f64(%arg0 : tensor<256xf64, #blocked>) -> (tensor<256xf64, #blocked>, tensor<256xf64, #blocked>) {
    // CHECK: llvm.intr.sqrt(%{{.*}}) fastmath<afn> : (f64) -> f64
    %0 = math.sqrt %arg0 : tensor<256xf64, #blocked>
    // CHECK: nvvm.rsqrt %{{.*}} : f64
    %1 = math.rsqrt %arg0 : tensor<256xf64, #blocked>
    tt.return %0, %1 : tensor<256xf64, #blocked>, tensor<256xf64, #blocked>
  }
}

// -----

// We had a bug where DotOp lowering treated any input where shape[1] == 1 as an
// outer product and rejected it. This was incorrect in 3D tensors, since
// the dimension to look at would have been shape[2].

#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [32, 1, 1], instrShape = [1, 16, 8]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: batched_dot_3d
  tt.func public @batched_dot_3d(
    %arg0: tensor<32x1x32xf16, #dot_operand_a>,
    %arg1: tensor<32x32x32xf16, #dot_operand_b>
  ) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x1x32xf32, #mma>
    // CHECK: nvvm.mma.sync {{.*}}shape = <m = 16, n = 8, k = 16>{{.*}}layout_a = row{{.*}}layout_b = col : (vector<2xf16>, vector<2xf16>, f32)
    %result = tt.dot %arg0, %arg1, %cst, inputPrecision = tf32 :
      tensor<32x1x32xf16, #dot_operand_a> * tensor<32x32x32xf16, #dot_operand_b> -> tensor<32x1x32xf32, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:80"} {
  // CHECK-LABEL: @histogram_one_bin_four_warps
  // CHECK: %[[MASK:.+]] = llvm.mlir.constant(-1 : i32)
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: ballot
  // CHECK: ctpop
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: llvm.store {{.*}}!llvm.ptr<3>
  // CHECK: nvvm.barrier
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: nvvm.redux.sync add %{{.*}}, %[[MASK]]
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: llvm.return
  tt.func private @histogram_one_bin_four_warps(%src: tensor<128xi32, #blocked>, %mask: tensor<128xi1, #blocked>) -> tensor<1xi32, #blocked> {
    %hist = tt.histogram %src, %mask : tensor<128xi32, #blocked> -> tensor<1xi32, #blocked>
    tt.return %hist : tensor<1xi32, #blocked>
  }

  // CHECK-LABEL: @histogram_two_bins_four_warps
  // CHECK-NOT: ballot
  // CHECK: llvm.atomicrmw add
  // CHECK-NOT: ballot
  // CHECK: llvm.return
  tt.func private @histogram_two_bins_four_warps(%src: tensor<128xi32, #blocked>, %mask: tensor<128xi1, #blocked>) -> tensor<2xi32, #blocked> {
    %hist = tt.histogram %src, %mask : tensor<128xi32, #blocked> -> tensor<2xi32, #blocked>
    tt.return %hist : tensor<2xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#histResult = #ttg.linear<{register = [], lane = [[0], [0], [1], [0], [0]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:80"} {
  // CHECK-LABEL: @histogram_one_warp_nondefault_result
  // CHECK-NOT: {{llvm.atomicrmw|nvvm.barrier|llvm.load|llvm.store}}
  // CHECK: ballot
  // CHECK: ctpop
  // CHECK-NOT: {{llvm.atomicrmw|nvvm.barrier|llvm.load|llvm.store}}
  // CHECK: llvm.select
  // CHECK-NOT: {{llvm.atomicrmw|nvvm.barrier|llvm.load|llvm.store}}
  // CHECK: llvm.return
  tt.func private @histogram_one_warp_nondefault_result(%src: tensor<64xi32, #blocked>, %mask: tensor<64xi1, #blocked>) -> tensor<2xi32, #histResult> {
    %hist = tt.histogram %src, %mask : tensor<64xi32, #blocked> -> tensor<2xi32, #histResult>
    tt.return %hist : tensor<2xi32, #histResult>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
// CHECK-LABEL: module
// CHECK-SAME: ttg.shared = 128 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @histogram_two_bins_two_warps
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: ballot
  // CHECK: ctpop
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: llvm.store {{.*}}!llvm.ptr<3>
  // CHECK: nvvm.barrier
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: nvvm.shfl.sync bfly
  // CHECK: llvm.add
  // CHECK-NOT: llvm.atomicrmw
  // CHECK: llvm.return
  tt.func @histogram_two_bins_two_warps(%src: tensor<64xi32, #blocked>, %mask: tensor<64xi1, #blocked>, %out_ptr: tensor<2x!tt.ptr<i32>, #blocked>) {
    %hist = tt.histogram %src, %mask : tensor<64xi32, #blocked> -> tensor<2xi32, #blocked>
    tt.store %out_ptr, %hist : tensor<2x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----

#histBroadcast = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0], CGALayout = [[0], [0]]}>
// CHECK-LABEL: module
// CHECK-SAME: ttg.shared = 0 : i32
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // Replicated inputs let each CTA count independently without scratch.
  // CHECK-LABEL: @histogram_small_replicated_input
  // CHECK-NOT: {{llvm.atomicrmw|barrier|nvvm.cluster.arrive|nvvm.cluster.wait|nvvm.mapa}}
  // CHECK: ballot
  // CHECK: ctpop
  // CHECK-NOT: {{llvm.atomicrmw|barrier|nvvm.cluster.arrive|nvvm.cluster.wait|nvvm.mapa}}
  // CHECK: llvm.return
  tt.func @histogram_small_replicated_input(%src: tensor<128xi32, #histBroadcast>, %out_ptr: tensor<2x!tt.ptr<i32>, #histBroadcast>) {
    %hist = tt.histogram %src : tensor<128xi32, #histBroadcast> -> tensor<2xi32, #histBroadcast>
    tt.store %out_ptr, %hist : tensor<2x!tt.ptr<i32>, #histBroadcast>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @histogram_four_bins_one_warp
  // CHECK: llvm.icmp "ult"
  // CHECK: llvm.atomicrmw add
  // CHECK-NOT: ballot
  // CHECK-NOT: ctpop
  tt.func @histogram_four_bins_one_warp(%src: tensor<128xi32, #blocked>, %mask: tensor<128xi1, #blocked>, %out_ptr: tensor<4x!tt.ptr<i32>, #blocked>) {
    %hist = tt.histogram %src, %mask : tensor<128xi32, #blocked> -> tensor<4xi32, #blocked>
    tt.store %out_ptr, %hist : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----

#histSplit = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0], CGALayout = [[1], [2]]}>
#histBroadcast = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0], CGALayout = [[0], [0]]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // Small cross-CTA histograms still combine shared-memory atomic counts.
  // CHECK-LABEL: @histogram_small_split_input
  // CHECK-NOT: ballot
  // CHECK: llvm.atomicrmw add {{.*}} : !llvm.ptr<3>, i32
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK-COUNT-4: nvvm.mapa
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.return
  tt.func @histogram_small_split_input(%src: tensor<128xi32, #histSplit>, %out_ptr: tensor<2x!tt.ptr<i32>, #histBroadcast>) {
    %hist = tt.histogram %src : tensor<128xi32, #histSplit> -> tensor<2xi32, #histBroadcast>
    tt.store %out_ptr, %hist : tensor<2x!tt.ptr<i32>, #histBroadcast>
    tt.return
  }
}

// -----

#histPartial = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0], [1]]}>
#histSplit = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1], [2]]}>
#histBroadcast = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0], [0]]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  // A split input requires all four partial counts even when result bins have
  // distinct CTA owners. Atomic updates remain in CTA-local shared memory.
  // CHECK-LABEL: @histogram_split_input_split_result
  // CHECK: llvm.store {{.*}} : vector<4xi32>, !llvm.ptr<3>
  // CHECK: llvm.atomicrmw add {{.*}} : !llvm.ptr<3>, i32
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK-COUNT-4: nvvm.mapa
  // CHECK: llvm.add
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.return
  tt.func @histogram_split_input_split_result(%src: tensor<512xi32, #histSplit>, %out_ptr: tensor<512x!tt.ptr<i32>, #histSplit>) {
    %hist = tt.histogram %src : tensor<512xi32, #histSplit> -> tensor<512xi32, #histSplit>
    tt.store %out_ptr, %hist : tensor<512x!tt.ptr<i32>, #histSplit>
    tt.return
  }

  // Replicating the result does not eliminate aggregation of a split input.
  // CHECK-LABEL: @histogram_split_input_replicated_result
  // CHECK: llvm.atomicrmw add {{.*}} : !llvm.ptr<3>, i32
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK-COUNT-4: nvvm.mapa
  // CHECK: llvm.add
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.return
  tt.func @histogram_split_input_replicated_result(%src: tensor<512xi32, #histSplit>, %out_ptr: tensor<128x!tt.ptr<i32>, #histBroadcast>) {
    %hist = tt.histogram %src : tensor<512xi32, #histSplit> -> tensor<128xi32, #histBroadcast>
    tt.store %out_ptr, %hist : tensor<128x!tt.ptr<i32>, #histBroadcast>
    tt.return
  }

  // Each CTA sees the full input, so it can read its result bins locally.
  // CHECK-LABEL: @histogram_replicated_input_split_result
  // CHECK: llvm.atomicrmw add {{.*}} : !llvm.ptr<3>, i32
  // CHECK-NOT: nvvm.cluster.arrive
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3>
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.return
  tt.func @histogram_replicated_input_split_result(%src: tensor<512xi32, #histBroadcast>, %out_ptr: tensor<512x!tt.ptr<i32>, #histSplit>) {
    %hist = tt.histogram %src : tensor<512xi32, #histBroadcast> -> tensor<512xi32, #histSplit>
    tt.store %out_ptr, %hist : tensor<512x!tt.ptr<i32>, #histSplit>
    tt.return
  }

  // CTA bit 0 broadcasts the input. Only CTAs 0 and 2 accumulate counts;
  // loading the zero partial histograms from CTAs 1 and 3 is unnecessary.
  // CHECK-LABEL: @histogram_skips_replicated_ctas
  // CHECK-DAG: %[[MASK:.*]] = llvm.mlir.constant(1 : i32)
  // CHECK-DAG: %[[CTA0:.*]] = llvm.mlir.constant(0 : i32)
  // CHECK-DAG: %[[CTA2:.*]] = llvm.mlir.constant(2 : i32)
  // CHECK: %[[CTA:.*]] = nvg.cluster_id
  // CHECK: %[[MASKED:.*]] = llvm.and %[[CTA]], %[[MASK]]
  // CHECK: %[[PRED:.*]] = llvm.icmp "eq" %[[MASKED]], %{{.*}} : i32
  // CHECK: %[[UPDATE:.*]] = llvm.and %{{.*}}, %[[PRED]] : i1
  // CHECK: llvm.cond_br %[[UPDATE]]
  // CHECK: llvm.atomicrmw add {{.*}} : !llvm.ptr<3>, i32
  // CHECK: nvvm.cluster.arrive
  // CHECK-NEXT: nvvm.cluster.wait
  // CHECK-NEXT: llvm.getelementptr
  // CHECK: %[[PTR0:.*]] = nvvm.mapa %{{.*}}, %[[CTA0]]
  // CHECK-NEXT: llvm.load %[[PTR0]]
  // CHECK: llvm.add
  // CHECK: %[[PTR2:.*]] = nvvm.mapa %{{.*}}, %[[CTA2]]
  // CHECK-NEXT: llvm.load %[[PTR2]]
  // CHECK: llvm.add
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.return
  tt.func @histogram_skips_replicated_ctas(%src: tensor<256xi32, #histPartial>, %out_ptr: tensor<512x!tt.ptr<i32>, #histSplit>) {
    %hist = tt.histogram %src : tensor<256xi32, #histPartial> -> tensor<512xi32, #histSplit>
    tt.store %out_ptr, %hist : tensor<512x!tt.ptr<i32>, #histSplit>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.profile_scratch_memory_alignment = 128 : i32, ttg.profile_scratch_memory_size = 2304 : i32} {
  // CHECK-LABEL: @profile_scratch_ptr_uses_i64
  // CHECK-DAG: %[[NUM_CTAS:.*]] = llvm.mlir.constant(4 : i64) : i64
  // CHECK-DAG: %[[PROFILE_SIZE:.*]] = llvm.mlir.constant(2304 : i64) : i64
  // CHECK: %[[CLUSTER_Z:.*]] = nvvm.read.ptx.sreg.ctaid.z : i32
  // CHECK: %[[NCLUSTER_Y:.*]] = nvvm.read.ptx.sreg.nctaid.y : i32
  // CHECK: %[[CLUSTER_Z_I64:.*]] = llvm.zext %[[CLUSTER_Z]] : i32 to i64
  // CHECK: %[[NCLUSTER_Y_I64:.*]] = llvm.zext %[[NCLUSTER_Y]] : i32 to i64
  // CHECK: %[[LINEAR_Z:.*]] = llvm.mul %[[CLUSTER_Z_I64]], %[[NCLUSTER_Y_I64]] : i64
  // CHECK: %[[CTA_OFFSET:.*]] = llvm.mul %{{.*}}, %[[NUM_CTAS]] : i64
  // CHECK: %[[BYTE_OFFSET:.*]] = llvm.mul %{{.*}}, %[[PROFILE_SIZE]] : i64
  // CHECK: %[[TOTAL_OFFSET:.*]] = llvm.add %[[BYTE_OFFSET]], %{{.*}} : i64
  // CHECK: llvm.getelementptr %arg1[%[[TOTAL_OFFSET]]] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i8
  tt.func @profile_scratch_ptr_uses_i64() {
    %0 = ttg.global_scratch_alloc {alignment = 128 : i32, third_party_allocation, nbytes = 2304 : i32, ttg.global_scratch_memory_offset = 0 : i32} : !tt.ptr<i32>
    %zero = arith.constant 0 : i32
    tt.store %0, %zero : !tt.ptr<i32>
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 1, 1], instrShape = [1, 8, 8]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // FP64 fragments already have the MMA register order, including across batches.
  // CHECK-LABEL: llvm.func @mma_fp64_large_k_batched(
  // CHECK-DAG: %[[A0:.*]] = llvm.extractvalue %arg0[0]
  // CHECK-DAG: %[[A8:.*]] = llvm.extractvalue %arg0[8]
  // CHECK-DAG: %[[AV0:.*]] = llvm.insertelement %[[A0]], {{.*}} : vector<1xf64>
  // CHECK-DAG: %[[AV8:.*]] = llvm.insertelement %[[A8]], {{.*}} : vector<1xf64>
  // CHECK-DAG: %[[B0:.*]] = llvm.extractvalue %arg1[0]
  // CHECK-DAG: %[[B8:.*]] = llvm.extractvalue %arg1[8]
  // CHECK-DAG: %[[BV0:.*]] = llvm.insertelement %[[B0]], {{.*}} : vector<1xf64>
  // CHECK-DAG: %[[BV8:.*]] = llvm.insertelement %[[B8]], {{.*}} : vector<1xf64>
  // CHECK: %[[AS0:.*]] = llvm.bitcast %[[AV0]] : vector<1xf64> to f64
  // CHECK: %[[BS0:.*]] = llvm.bitcast %[[BV0]] : vector<1xf64> to f64
  // CHECK: nvvm.mma.sync A[%[[AS0]]] B[%[[BS0]]] C[
  // CHECK: %[[AS8:.*]] = llvm.bitcast %[[AV8]] : vector<1xf64> to f64
  // CHECK: %[[BS8:.*]] = llvm.bitcast %[[BV8]] : vector<1xf64> to f64
  // CHECK: nvvm.mma.sync A[%[[AS8]]] B[%[[BS8]]] C[
  tt.func @mma_fp64_large_k_batched(%a: tensor<2x16x16xf64, #a>, %b: tensor<2x16x16xf64, #b>) {
    %c = arith.constant dense<0.0> : tensor<2x16x16xf64, #mma>
    %d = tt.dot %a, %b, %c : tensor<2x16x16xf64, #a> * tensor<2x16x16xf64, #b> -> tensor<2x16x16xf64, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @threadwise_inline_asm
  tt.func @threadwise_inline_asm(%x: tensor<256xi32, #blocked>, %bias: i32) {
    %mem = ttg.local_alloc %x : (tensor<256xi32, #blocked>) -> !ttg.memdesc<256xi32, #shared, #ttg.shared_memory, mutable>
    // CHECK: llvm.inline_asm has_side_effects
    // CHECK-SAME: "add.u32 $0, $5, $4; add.u32 $1, $6, $4; ld.shared.u32 $2, [$3];"
    // CHECK-SAME: "=&r,=&r,=&r,r,r,r,r"
    // CHECK-SAME: (i32, i32, i32, i32) -> !llvm.struct<(i32, i32, i32)>
    %y, %scalar = ttg.inline_asm "add.u32 $0, $5, $4; add.u32 $1, $6, $4; ld.shared.u32 $2, [$3];" {constraints = "=&r,=&r,=&r,r,r,r,r", pure = false} %mem, %bias, %x : (!ttg.memdesc<256xi32, #shared, #ttg.shared_memory, mutable>, i32, tensor<256xi32, #blocked>) -> (tensor<256xi32, #blocked>, i32)
    // CHECK-NOT: llvm.inline_asm
    // CHECK: llvm.return
    tt.return
  }

  // CHECK-LABEL: @threadwise_inline_asm_no_results
  tt.func @threadwise_inline_asm_no_results() {
    // CHECK: llvm.inline_asm has_side_effects {{.*}}"bar.sync 0;", "" : () -> !llvm.void
    ttg.inline_asm "bar.sync 0;" {constraints = "", pure = false} : () -> ()
    // CHECK-NOT: llvm.inline_asm
    // CHECK: llvm.return
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  // A one-warp caller must issue both 16x64 messages from its outlined helper.
  // CHECK-LABEL: llvm.func internal @outlined_single_warp_tma
  // CHECK-SAME: ws_num_warps = 1 : i32
  // CHECK-COUNT-2: cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes
  // CHECK-NOT: cp.async.bulk.tensor
  // CHECK: llvm.return
  tt.func private @outlined_single_warp_tma(%desc: !tt.tensordesc<16x128xf16, #shared>, %dst: !ttg.memdesc<16x128xf16, #shared, #smem, mutable>, %bar: !ttg.memdesc<1xi64, #barrier, #smem, mutable>, %x: i32, %pred: i1) attributes {noinline = true, "ttg.num-warps" = 1 : i32} {
    ttng.async_tma_copy_global_to_local %desc[%x, %x] %dst, %bar, %pred : !tt.tensordesc<16x128xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x128xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.target" = "cuda:80", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // SM89-LABEL: @fp32_to_fp8e5_rtne
  // SM89-NOT: llvm.fptrunc.round
  // SM89: nvvm.convert.f32x2.to.f8x2 {{.*}} rnd = <rn> sat = <satfinite> : vector<2xi8>(f8E5M2)
  // CHECK-LABEL: @fp32_to_fp8e5_rtne
  // CHECK-NOT: llvm.fpext
  // CHECK-NOT: llvm.fcmp
  // CHECK: llvm.add
  // CHECK: llvm.and
  // CHECK: llvm.or
  // CHECK: nvvm.convert.f32x2.to.f16x2 {{.*}} rnd = <rz> : vector<2xf16>
  // CHECK: llvm.inline_asm {{.*}}"set.nan.f16x2.f16x2 $0, $1, $1;", "=r,r"
  // CHECK: llvm.call_intrinsic "llvm.minimumnum"
  // CHECK: llvm.lshr
  // CHECK: llvm.add
  // CHECK: llvm.intr.copysign
  // CHECK: nvvm.convert.f32x2.to.f16x2 {{.*}} rnd = <rz> : vector<2xf16>
  // CHECK: llvm.shufflevector {{.*}} [1, 3, 5, 7] : vector<8xi8>
  // CHECK-NOT: llvm.fpext
  // CHECK-NOT: llvm.fcmp
  // CHECK: llvm.return
  tt.func private @fp32_to_fp8e5_rtne(%in: tensor<128xf32, #blocked>) -> tensor<128xf8E5M2, #blocked> {
    %out = tt.fp_to_fp %in, rounding = rtne : tensor<128xf32, #blocked> -> tensor<128xf8E5M2, #blocked>
    tt.return %out : tensor<128xf8E5M2, #blocked>
  }

  // CHECK-LABEL: @fp16_to_fp8e5_rtne
  // CHECK-NOT: llvm.fpext
  // CHECK: llvm.inline_asm {{.*}}"set.nan.f16x2.f16x2 $0, $1, $1;", "=r,r"
  // CHECK: llvm.call_intrinsic "llvm.minimumnum"
  // CHECK: llvm.lshr
  // CHECK: llvm.and
  // CHECK: llvm.add
  // CHECK: llvm.add
  // CHECK: llvm.intr.copysign
  // CHECK: llvm.shufflevector {{.*}} [1, 3, 5, 7] : vector<8xi8>
  // CHECK: llvm.return
  tt.func private @fp16_to_fp8e5_rtne(%in: tensor<128xf16, #blocked>) -> tensor<128xf8E5M2, #blocked> {
    %out = tt.fp_to_fp %in, rounding = rtne : tensor<128xf16, #blocked> -> tensor<128xf8E5M2, #blocked>
    tt.return %out : tensor<128xf8E5M2, #blocked>
  }

  // CHECK-LABEL: @fp32_to_fp8e5_rtz
  // CHECK: llvm.call_intrinsic "llvm.fptrunc.round"{{.*}} -> f16
  // CHECK: llvm.shufflevector {{.*}} [1, 3, 5, 7] : vector<8xi8>
  // CHECK-NOT: llvm.inline_asm
  // CHECK: llvm.return
  tt.func private @fp32_to_fp8e5_rtz(%in: tensor<128xf32, #blocked>) -> tensor<128xf8E5M2, #blocked> {
    %out = tt.fp_to_fp %in, rounding = rtz : tensor<128xf32, #blocked> -> tensor<128xf8E5M2, #blocked>
    tt.return %out : tensor<128xf8E5M2, #blocked>
  }

  // CHECK-LABEL: @fp8e5_to_fp16
  // CHECK: llvm.shufflevector {{.*}} [4, 0, 4, 1, 4, 2, 4, 3] : vector<4xi8>
  // CHECK: llvm.bitcast {{.*}} : vector<8xi8> to vector<4xf16>
  // CHECK-NOT: llvm.inline_asm
  // CHECK: llvm.return
  tt.func private @fp8e5_to_fp16(%in: tensor<128xf8E5M2, #blocked>) -> tensor<128xf16, #blocked> {
    %out = tt.fp_to_fp %in : tensor<128xf8E5M2, #blocked> -> tensor<128xf16, #blocked>
    tt.return %out : tensor<128xf16, #blocked>
  }

  // SM89-LABEL: @fp8e5_to_bf16
  // SM89-NOT: llvm.inline_asm
  // SM89: nvvm.convert.f8x2.to.f16x2 {{.*}} : vector<2xi8>(f8E5M2) -> vector<2xf16>
  // SM89: llvm.fpext {{.*}} : f16 to f32
  // SM89: llvm.call_intrinsic "llvm.fptrunc.round"{{.*}} -> bf16
  // SM89-NOT: llvm.inline_asm
  // SM89: llvm.return
  // CHECK-LABEL: @fp8e5_to_bf16
  // CHECK-NOT: llvm.inline_asm
  // CHECK: llvm.shufflevector {{.*}} [4, 0, 4, 1, 4, 2, 4, 3] : vector<4xi8>
  // CHECK: llvm.fpext {{.*}} : vector<4xf16> to vector<4xf32>
  // CHECK: llvm.shufflevector {{.*}} [1, 3, 5, 7] : vector<8xi16>
  // CHECK-NOT: llvm.inline_asm
  // CHECK: llvm.return
  tt.func private @fp8e5_to_bf16(%in: tensor<128xf8E5M2, #blocked>) -> tensor<128xbf16, #blocked> {
    %out = tt.fp_to_fp %in : tensor<128xf8E5M2, #blocked> -> tensor<128xbf16, #blocked>
    tt.return %out : tensor<128xbf16, #blocked>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @extern_tf32
  // CHECK: %[[RN_BITS:.*]] = llvm.call @llvm.nvvm.f2tf32.rn(%arg0) : (f32) -> i32
  // CHECK: llvm.bitcast %[[RN_BITS]] : i32 to f32
  // CHECK: %[[RNA_BITS:.*]] = llvm.call @llvm.nvvm.f2tf32.rna(%arg0) : (f32) -> i32
  // CHECK: llvm.bitcast %[[RNA_BITS]] : i32 to f32
  // CHECK: llvm.call @llvm.nvvm.f2tf32.rn(%arg0) : (f32) -> i32
  tt.func private @extern_tf32(%arg: f32) -> (f32, f32, i32) {
    %rn = tt.extern_elementwise %arg {libname = "", libpath = "", pure = true, symbol = "llvm.nvvm.f2tf32.rn"} : (f32) -> f32
    %rna = tt.extern_elementwise %arg {libname = "", libpath = "", pure = true, symbol = "llvm.nvvm.f2tf32.rna"} : (f32) -> f32
    %bits = tt.extern_elementwise %arg {libname = "", libpath = "", pure = true, symbol = "llvm.nvvm.f2tf32.rn"} : (f32) -> i32
    tt.return %rn, %rna, %bits : f32, f32, i32
  }

  // CHECK-LABEL: @extern_exp2_ftz
  // CHECK: %[[EXP2:.*]] = llvm.call @llvm.nvvm.ex2.approx.ftz.f32(%arg0) : (f32) -> f32
  // CHECK: llvm.return %[[EXP2]] : f32
  tt.func private @extern_exp2_ftz(%arg: f32) -> f32 {
    %result = tt.extern_elementwise %arg {libname = "", libpath = "", pure = true, symbol = "llvm.nvvm.ex2.approx.ftz.f32"} : (f32) -> f32
    tt.return %result : f32
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @shared_memory_pointers
  tt.func @shared_memory_pointers(%ptrs: tensor<256x!tt.ptr<i32>, #blocked>, %out: tensor<256x!tt.ptr<i32>, #blocked>) {
    %offsets = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %half = arith.constant dense<128> : tensor<256xi32, #blocked>
    %indices = arith.xori %offsets, %half : tensor<256xi32, #blocked>
    // CHECK: llvm.ptrtoint
    %alloc = ttg.local_alloc %ptrs : (tensor<256x!tt.ptr<i32>, #blocked>) -> !ttg.memdesc<256x!tt.ptr<i32>, #shared, #smem, mutable>
    // CHECK: llvm.store {{.*}} : vector<2xi64>, !llvm.ptr<3>
    // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xi64>
    // CHECK: llvm.inttoptr {{.*}} : i64 to !llvm.ptr<1>
    %loaded = ttg.local_load %alloc : !ttg.memdesc<256x!tt.ptr<i32>, #shared, #smem, mutable> -> tensor<256x!tt.ptr<i32>, #blocked>
    %values = tt.load %loaded : tensor<256x!tt.ptr<i32>, #blocked>
    ttg.local_store %loaded, %alloc : tensor<256x!tt.ptr<i32>, #blocked> -> !ttg.memdesc<256x!tt.ptr<i32>, #shared, #smem, mutable>
    // CHECK: llvm.store {{.*}} : vector<2xi64>, !llvm.ptr<3>
    // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i64
    // CHECK: llvm.inttoptr {{.*}} : i64 to !llvm.ptr<1>
    %gathered = ttg.local_gather %alloc[%indices] {axis = 0 : i32} : !ttg.memdesc<256x!tt.ptr<i32>, #shared, #smem, mutable>, tensor<256xi32, #blocked> -> tensor<256x!tt.ptr<i32>, #blocked>
    %other = tt.load %gathered : tensor<256x!tt.ptr<i32>, #blocked>
    // CHECK: llvm.ptrtoint {{.*}} : !llvm.ptr<1> to i64
    // CHECK: llvm.store {{.*}} atomic syncscope("block") monotonic {{.*}} : i64, !llvm.ptr<3>
    ttg.local_scatter %alloc[%indices], %gathered {axis = 0 : i32} : !ttg.memdesc<256x!tt.ptr<i32>, #shared, #smem, mutable>, tensor<256xi32, #blocked>, tensor<256x!tt.ptr<i32>, #blocked>
    %sum = arith.addi %values, %other : tensor<256xi32, #blocked>
    tt.store %out, %sum : tensor<256x!tt.ptr<i32>, #blocked>
    tt.return
  }
}

// -----

#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#dst = #ttg.linear<{register = [], lane = [[2], [1], [4], [8], [16]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:80"} {
  // CHECK-LABEL: @shuffle_i1_preserves_extension
  tt.func private @shuffle_i1_preserves_extension(%arg: tensor<32xi1, #src>) -> tensor<32xi1, #dst> {
    // CHECK: llvm.zext %{{.*}} : i1 to i32
    // CHECK: nvvm.shfl.sync
    // CHECK: llvm.trunc %{{.*}} overflow<nuw> : i32 to i1
    %0 = ttg.convert_layout %arg : tensor<32xi1, #src> -> tensor<32xi1, #dst>
    tt.return %0 : tensor<32xi1, #dst>
  }
  // CHECK-LABEL: @shuffle_i16_preserves_extension
  tt.func private @shuffle_i16_preserves_extension(%arg: tensor<32xi16, #src>) -> tensor<32xi16, #dst> {
    // CHECK: llvm.zext %{{.*}} : i16 to i32
    // CHECK: nvvm.shfl.sync
    // CHECK: llvm.trunc %{{.*}} overflow<nuw> : i32 to i16
    %0 = ttg.convert_layout %arg : tensor<32xi16, #src> -> tensor<32xi16, #dst>
    tt.return %0 : tensor<32xi16, #dst>
  }
  // CHECK-LABEL: @shuffle_f16_preserves_extension
  tt.func private @shuffle_f16_preserves_extension(%arg: tensor<32xf16, #src>) -> tensor<32xf16, #dst> {
    // CHECK: llvm.zext %{{.*}} : i16 to i32
    // CHECK: nvvm.shfl.sync
    // CHECK: llvm.trunc %{{.*}} overflow<nuw> : i32 to i16
    %0 = ttg.convert_layout %arg : tensor<32xf16, #src> -> tensor<32xf16, #dst>
    tt.return %0 : tensor<32xf16, #dst>
  }
}

// -----

#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#dst = #ttg.linear<{register = [], lane = [[1], [2], [4], [8], [32]], warp = [[16]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:80"} {
  // CHECK-LABEL: @shared_i1_preserves_extension
  tt.func private @shared_i1_preserves_extension(%arg: tensor<64xi1, #src>) -> tensor<64xi1, #dst> {
    // CHECK: llvm.zext %{{.*}} : i1 to i8
    // CHECK: llvm.store
    // CHECK: llvm.load
    // CHECK: llvm.trunc %{{.*}} overflow<nuw> : i8 to i1
    %0 = ttg.convert_layout %arg : tensor<64xi1, #src> -> tensor<64xi1, #dst>
    tt.return %0 : tensor<64xi1, #dst>
  }
}

// -----

#src = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#dst = #ttg.linear<{register = [[4], [2]], lane = [[1], [8], [16], [32], [64]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:80"} {
  // CHECK-LABEL: @packed_shuffle_i1_preserves_extension
  tt.func private @packed_shuffle_i1_preserves_extension(%arg: tensor<128xi1, #src>) -> tensor<128xi1, #dst> {
    // CHECK: llvm.zext %{{.*}} : i1 to i{{16|32}}
    // CHECK: llvm.trunc %{{.*}} overflow<nuw> : i16 to i1
    %0 = ttg.convert_layout %arg : tensor<128xi1, #src> -> tensor<128xi1, #dst>
    tt.return %0 : tensor<128xi1, #dst>
  }
  // CHECK-LABEL: @packed_shuffle_i8_preserves_extension
  tt.func private @packed_shuffle_i8_preserves_extension(%arg: tensor<128xi8, #src>) -> tensor<128xi8, #dst> {
    // CHECK: llvm.zext %{{.*}} : i8 to i{{16|32}}
    // CHECK: llvm.trunc %{{.*}} overflow<nuw> : i16 to i8
    %0 = ttg.convert_layout %arg : tensor<128xi8, #src> -> tensor<128xi8, #dst>
    tt.return %0 : tensor<128xi8, #dst>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @memory_ops_in_warp_scope
  // CHECK: %[[WARP:.*]] = ttg.warp_id{{$}}
  // CHECK: %[[MASKED:.*]] = llvm.and %[[WARP]],
  // CHECK: %[[OWNER:.*]] = llvm.icmp "eq" %[[MASKED]],
  // CHECK: llvm.cond_br %[[OWNER]],
  // CHECK: %[[PLAIN:.*]] = llvm.inline_asm {{.*}}@$2 ld.global.b32
  // CHECK: nvvm.shfl.sync idx %{{.*}}, %[[PLAIN]],
  // CHECK: %[[LOAD:.*]] = llvm.inline_asm {{.*}}@$2 ld.relaxed.gpu.global.b32
  // CHECK: nvvm.shfl.sync idx %{{.*}}, %[[LOAD]],
  // CHECK: %[[ADD:.*]] = llvm.inline_asm {{.*}}@$3 atom.global.gpu.relaxed.add.u32
  // CHECK: nvvm.shfl.sync idx %{{.*}}, %[[ADD]],
  // CHECK: %[[CAS:.*]] = llvm.inline_asm {{.*}}@$4 atom.global.acq_rel.gpu.cas.b32
  // CHECK: nvvm.shfl.sync idx %{{.*}}, %[[CAS]],
  // CHECK: llvm.inline_asm {{.*}}@$2 st.relaxed.gpu.global.b32
  // CHECK: llvm.inline_asm {{.*}}@$2 st.global.b32
  tt.func public @memory_ops_in_warp_scope(%ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %src: !tt.ptr<i32>) {
    %owner = ttg.thread_predicate <3>
    cf.cond_br %owner, ^owner, ^done
  ^owner:
    ttg.warp_scope {
      %v = tt.load %src : !tt.ptr<i32>
      %addend = tt.atomic_load relaxed, gpu, %out : (!tt.ptr<i32>) -> i32
      %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %addend : (!tt.ptr<i32>, i32) -> i32
      %prev = tt.atomic_cas acq_rel, gpu, %ptr, %old, %v : (!tt.ptr<i32>, i32, i32) -> i32
      tt.atomic_store relaxed, gpu, %ptr, %prev : !tt.ptr<i32>
      tt.store %out, %prev : !tt.ptr<i32>
      ttg.warp_scope_yield
    }
    cf.br ^done
  ^done:
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @store_in_warp_scope_two_ctas
  // CHECK: llvm.cond_br
  // CHECK: nvg.cluster_id
  // CHECK: llvm.inline_asm {{.*}}@$2 st.global.b32
  tt.func public @store_in_warp_scope_two_ctas(%out: !tt.ptr<i32>, %v: i32) {
    %owner = ttg.thread_predicate <3>
    cf.cond_br %owner, ^owner, ^done
  ^owner:
    ttg.warp_scope {
      tt.store %out, %v : !tt.ptr<i32>
      ttg.warp_scope_yield
    }
    cf.br ^done
  ^done:
    tt.return
  }
}

// -----

#arg_tma_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func @arg_ptr_alignment(
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr<1> {llvm.align = 16 : i64
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr<1> {llvm.align = 64 : i32
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr<1> {llvm.align = 32 : i64
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr<1> {tt.pointee_type = i32}
  // CHECK-SAME: %{{[^:]+}}: i32
  // CHECK-SAME: %{{[^:]+}}: i64
  // CHECK-SAME: llvm.align = 64 : i32
  // CHECK-SAME: llvm.byval = !llvm.array<128 x i8>
  tt.func public @arg_ptr_alignment(
      %ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32},
      %aligned: !tt.ptr<i32> {llvm.align = 64 : i32, tt.divisibility = 16 : i32},
      %weaker: !tt.ptr<i32> {llvm.align = 16 : i32, tt.divisibility = 32 : i32},
      %plain: !tt.ptr<i32>,
      %n: i32 {tt.divisibility = 16 : i32},
      %stride: i64 {tt.divisibility = 32 : i32},
      %desc: !tt.tensordesc<16x64xf16, #arg_tma_shared> {tt.divisibility = 128 : i32}) {
    // CHECK-NOT: llvm.intr.assume
    // CHECK: llvm.return
    tt.return
  }
}

// -----

#arg_divisibility_layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#arg_divisibility_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func internal @device_arg_ptr_alignment(
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr<1> {llvm.align = 32 : i64
  // CHECK-SAME: %{{[^:]+}}: !llvm.struct<(i32)>
  // CHECK-SAME: %{{[^:]+}}: !llvm.struct<(ptr<3>, i32)>
  tt.func private @device_arg_ptr_alignment(
      %ptr: !tt.ptr<i32> {tt.divisibility = 32 : i64},
      %values: tensor<128xi32, #arg_divisibility_layout> {tt.divisibility = 16 : i32},
      %storage: !ttg.memdesc<16xi32, #arg_divisibility_shared, #ttg.shared_memory, mutable> {tt.divisibility = 16 : i32}) {
    // CHECK-NOT: llvm.intr.assume
    // CHECK: llvm.return
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func internal @unproven_arg_alignment(
  // CHECK-NOT: llvm.align
  // CHECK-NOT: llvm.intr.assume
  // CHECK: llvm.return
  // A byte-offset pointer and an unused poison pointer passed to a noinline function.
  tt.func private @unproven_arg_alignment(
      %one: !tt.ptr<i32> {tt.divisibility = 1 : i64},
      %poison: !tt.ptr<i32> {tt.divisibility = 4611686018427387904 : i64}) {
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: llvm.func internal @inferred_arg_ptr_alignment(
  // CHECK-SAME: %{{[^:]+}}: !llvm.ptr<1> {llvm.align = 4 : i64
  tt.func private @inferred_arg_ptr_alignment(%ptr: !tt.ptr<i32>) attributes {noinline = true} {
    tt.return
  }

  tt.func public @call_with_different_alignments(%ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %one = arith.constant 1 : i32
    %offset = tt.addptr %ptr, %one : !tt.ptr<i32>, i32
    tt.call @inferred_arg_ptr_alignment(%ptr) : (!tt.ptr<i32>) -> ()
    tt.call @inferred_arg_ptr_alignment(%offset) : (!tt.ptr<i32>) -> ()
    tt.return
  }
}

// -----

//--- masked-store-barrier.mlir

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:90", ttg.tensor_memory_size = 0 : i32} {
  // CONSAN-LABEL: @consan_masked_store_barrier
  // NO-CONSAN-LABEL: @consan_masked_store_barrier
  tt.func public @consan_masked_store_barrier(%masked: !tt.ptr<i32>, %unmasked: !tt.ptr<i32>, %value: i32, %mask: i1, %branch: i1) {
    cf.cond_br %branch, ^masked_store, ^join
  ^masked_store:
    // CONSAN: st.global.b32{{.*}}, %arg0,
    // CONSAN-NEXT: nvvm.barrier
    // CONSAN-NEXT: llvm.br
    // NO-CONSAN-NOT: nvvm.barrier
    // NO-CONSAN: st.global.b32{{.*}}, %arg0,
    // NO-CONSAN-NEXT: llvm.br
    tt.store %masked, %value, %mask : !tt.ptr<i32>
    cf.br ^join
  ^join:
    // CONSAN: st.global.b32{{.*}}, %arg1,
    // CONSAN-NOT: nvvm.barrier
    // CONSAN: llvm.return
    // NO-CONSAN-NOT: nvvm.barrier
    // NO-CONSAN: st.global.b32{{.*}}, %arg1,
    // NO-CONSAN-NOT: nvvm.barrier
    // NO-CONSAN: llvm.return
    tt.store %unmasked, %value : !tt.ptr<i32>
    tt.return
  }
}

// -----

//--- async-copy-intrinsics.mlir

#async_blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#async_shared = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [0]}>
#async_smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @async_copy_ca_4
  // CHECK: nvvm.cp.async.shared.global {{.*}}, 4, cache = ca
  // CHECK-NOT: llvm.inline_asm
  // CHECK: llvm.return
  // PTX-LABEL: .visible .entry async_copy_ca_4(
  // PTX: cp.async.ca.shared.global [{{.*}}], [{{.*}}], 4;
  tt.func public @async_copy_ca_4(%src: tensor<512x!tt.ptr<f32>, #async_blocked>, %dst: !ttg.memdesc<512xf32, #async_shared, #async_smem, mutable>) {
    %token = ttg.async_copy_global_to_local %src, %dst {contiguity = 1 : i32} : tensor<512x!tt.ptr<f32>, #async_blocked> -> !ttg.memdesc<512xf32, #async_shared, #async_smem, mutable>
    ttg.async_commit_group tokens %token
    ttg.async_wait {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @async_copy_ca_8
  // CHECK: nvvm.cp.async.shared.global {{.*}}, 8, cache = ca
  // CHECK-NOT: llvm.inline_asm
  // CHECK: llvm.return
  // PTX-LABEL: .visible .entry async_copy_ca_8(
  // PTX: cp.async.ca.shared.global [{{.*}}], [{{.*}}], 8;
  tt.func public @async_copy_ca_8(%src: tensor<512x!tt.ptr<f32>, #async_blocked>, %dst: !ttg.memdesc<512xf32, #async_shared, #async_smem, mutable>) {
    %token = ttg.async_copy_global_to_local %src, %dst {contiguity = 2 : i32} : tensor<512x!tt.ptr<f32>, #async_blocked> -> !ttg.memdesc<512xf32, #async_shared, #async_smem, mutable>
    ttg.async_commit_group tokens %token
    ttg.async_wait {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @async_copy_cg_16
  // CHECK: nvvm.cp.async.shared.global {{.*}}, 16, cache = cg
  // CHECK-NOT: llvm.inline_asm
  // CHECK: llvm.return
  // PTX-LABEL: .visible .entry async_copy_cg_16(
  // PTX: cp.async.cg.shared.global [{{.*}}], [{{.*}}], 16;
  tt.func public @async_copy_cg_16(%src: tensor<512x!tt.ptr<f32>, #async_blocked>, %dst: !ttg.memdesc<512xf32, #async_shared, #async_smem, mutable>) {
    %token = ttg.async_copy_global_to_local %src, %dst {contiguity = 4 : i32} : tensor<512x!tt.ptr<f32>, #async_blocked> -> !ttg.memdesc<512xf32, #async_shared, #async_smem, mutable>
    ttg.async_commit_group tokens %token
    ttg.async_wait {num = 0 : i32}
    tt.return
  }

  // CHECK-LABEL: @async_copy_ca_16
  // CHECK: nvvm.cp.async.shared.global {{.*}}, 16, cache = ca
  // CHECK-NOT: llvm.inline_asm
  // CHECK: llvm.return
  // PTX-LABEL: .visible .entry async_copy_ca_16(
  // PTX: cp.async.ca.shared.global [{{.*}}], [{{.*}}], 16;
  tt.func public @async_copy_ca_16(%src: tensor<512x!tt.ptr<f32>, #async_blocked>, %dst: !ttg.memdesc<512xf32, #async_shared, #async_smem, mutable>) {
    %token = ttg.async_copy_global_to_local %src, %dst {contiguity = 4 : i32, cachePolicy = #tt.cache_policy<cache_modifier = ca, eviction_policy = evict_normal>} : tensor<512x!tt.ptr<f32>, #async_blocked> -> !ttg.memdesc<512xf32, #async_shared, #async_smem, mutable>
    ttg.async_commit_group tokens %token
    ttg.async_wait {num = 0 : i32}
    tt.return
  }

}

// -----
//--- scalar-atomics.mlir
#atomic_blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#atomic_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @scalar_atomic_integer_ops
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.atomicrmw _and {{.*}} syncscope("block") monotonic
  // CHECK: llvm.atomicrmw _or {{.*}} syncscope("device") acquire
  // CHECK: llvm.atomicrmw _xor {{.*}} release
  // CHECK: llvm.atomicrmw add {{.*}} syncscope("block") acq_rel
  // CHECK: llvm.atomicrmw max {{.*}} syncscope("device") monotonic
  // CHECK: llvm.atomicrmw min {{.*}} syncscope("device") monotonic
  // CHECK: llvm.atomicrmw umax {{.*}} syncscope("device") monotonic
  // CHECK: llvm.atomicrmw umin {{.*}} syncscope("device") monotonic
  // CHECK: llvm.atomicrmw xchg {{.*}} syncscope("device") monotonic
  // PTX-LABEL: .visible .entry scalar_atomic_integer_ops(
  // PTX: atom.relaxed.cta.global.and.b32
  // PTX: atom.acquire.gpu.global.or.b32
  // PTX: atom.release.sys.global.xor.b32
  // PTX: atom.acq_rel.cta.global.add.u32
  // PTX: atom.relaxed.gpu.global.max.s32
  // PTX: atom.relaxed.gpu.global.min.s32
  // PTX: atom.relaxed.gpu.global.max.u32
  // PTX: atom.relaxed.gpu.global.min.u32
  // PTX: atom.relaxed.gpu.global.exch.b32
  tt.func public @scalar_atomic_integer_ops(%ptr: tensor<32x!tt.ptr<i32>, #atomic_blocked>, %out: tensor<32x!tt.ptr<i32>, #atomic_blocked>, %val: tensor<32xi32, #atomic_blocked>) {
    %a = tt.atomic_rmw and, relaxed, cta, %ptr, %val : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    %b = tt.atomic_rmw or, acquire, gpu, %ptr, %a : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    %c = tt.atomic_rmw xor, release, sys, %ptr, %b : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    %d = tt.atomic_rmw add, acq_rel, cta, %ptr, %c : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    %e = tt.atomic_rmw max, relaxed, gpu, %ptr, %d : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    %f = tt.atomic_rmw min, relaxed, gpu, %ptr, %e : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    %g = tt.atomic_rmw umax, relaxed, gpu, %ptr, %f : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    %h = tt.atomic_rmw umin, relaxed, gpu, %ptr, %g : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    %i = tt.atomic_rmw exch, relaxed, gpu, %ptr, %h : (tensor<32x!tt.ptr<i32>, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xi32, #atomic_blocked>
    tt.store %out, %i : tensor<32x!tt.ptr<i32>, #atomic_blocked>
    tt.return
  }

  // CHECK-LABEL: @scalar_atomic_cas_semantics
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.cmpxchg {{.*}} syncscope("block") monotonic monotonic
  // CHECK: llvm.cmpxchg {{.*}} syncscope("device") acquire acquire
  // CHECK: llvm.cmpxchg {{.*}} release monotonic
  // CHECK: llvm.cmpxchg {{.*}} syncscope("device") acq_rel acquire
  // PTX-LABEL: .visible .entry scalar_atomic_cas_semantics(
  // PTX: atom.relaxed.cta.global.cas.b64
  // PTX: atom.acquire.gpu.global.cas.b64
  // PTX: atom.release.sys.global.cas.b64
  // PTX: atom.acq_rel.gpu.global.cas.b64
  tt.func public @scalar_atomic_cas_semantics(%ptr: tensor<32x!tt.ptr<i64>, #atomic_blocked>, %out: tensor<32x!tt.ptr<i64>, #atomic_blocked>, %cmp: tensor<32xi64, #atomic_blocked>, %val: tensor<32xi64, #atomic_blocked>) {
    %a = tt.atomic_cas relaxed, cta, %ptr, %cmp, %val : (tensor<32x!tt.ptr<i64>, #atomic_blocked>, tensor<32xi64, #atomic_blocked>, tensor<32xi64, #atomic_blocked>) -> tensor<32xi64, #atomic_blocked>
    %b = tt.atomic_cas acquire, gpu, %ptr, %a, %val : (tensor<32x!tt.ptr<i64>, #atomic_blocked>, tensor<32xi64, #atomic_blocked>, tensor<32xi64, #atomic_blocked>) -> tensor<32xi64, #atomic_blocked>
    %c = tt.atomic_cas release, sys, %ptr, %b, %val : (tensor<32x!tt.ptr<i64>, #atomic_blocked>, tensor<32xi64, #atomic_blocked>, tensor<32xi64, #atomic_blocked>) -> tensor<32xi64, #atomic_blocked>
    %d = tt.atomic_cas acq_rel, gpu, %ptr, %c, %val : (tensor<32x!tt.ptr<i64>, #atomic_blocked>, tensor<32xi64, #atomic_blocked>, tensor<32xi64, #atomic_blocked>) -> tensor<32xi64, #atomic_blocked>
    tt.store %out, %d : tensor<32x!tt.ptr<i64>, #atomic_blocked>
    tt.return
  }

  // LLVM widens an i16 cmpxchg; keep the access limited to two bytes.
  // CHECK-LABEL: @scalar_atomic_cas_i16
  // CHECK-NOT: llvm.cond_br
  // CHECK: atom.global.acquire.gpu.cas.b16
  // CHECK-NOT: llvm.cmpxchg
  // PTX-LABEL: .visible .entry scalar_atomic_cas_i16(
  // PTX: atom.global.acquire.gpu.cas.b16
  tt.func public @scalar_atomic_cas_i16(%ptr: tensor<32x!tt.ptr<i16>, #atomic_blocked>, %out: tensor<32x!tt.ptr<i16>, #atomic_blocked>, %cmp: tensor<32xi16, #atomic_blocked>, %val: tensor<32xi16, #atomic_blocked>) {
    %old = tt.atomic_cas acquire, gpu, %ptr, %cmp, %val : (tensor<32x!tt.ptr<i16>, #atomic_blocked>, tensor<32xi16, #atomic_blocked>, tensor<32xi16, #atomic_blocked>) -> tensor<32xi16, #atomic_blocked>
    tt.store %out, %old : tensor<32x!tt.ptr<i16>, #atomic_blocked>
    tt.return
  }

  // CHECK-LABEL: @scalar_atomic_float_ops
  // CHECK-NOT: llvm.cond_br
  // CHECK: atom.global.gpu.relaxed.add.noftz.f16
  // CHECK: llvm.atomicrmw fadd {{.*}} syncscope("device") monotonic{{.*}} : !llvm.ptr<1>, f32
  // CHECK: llvm.atomicrmw xchg {{.*}} syncscope("device") monotonic{{.*}} : !llvm.ptr<1>, f32
  // CHECK: llvm.atomicrmw fadd {{.*}} syncscope("device") monotonic{{.*}} : !llvm.ptr<1>, f64
  // CHECK: llvm.atomicrmw xchg {{.*}} syncscope("device") monotonic{{.*}} : !llvm.ptr<1>, f64
  // PTX-LABEL: .visible .entry scalar_atomic_float_ops(
  // PTX: atom.global.gpu.relaxed.add.noftz.f16
  // PTX: atom.global.gpu.relaxed.add.noftz.bf16
  // PTX: atom.relaxed.gpu.global.add.f32
  // PTX: atom.relaxed.gpu.global.exch.b32
  // PTX: atom.relaxed.gpu.global.add.f64
  // PTX: atom.relaxed.gpu.global.exch.b64
  tt.func public @scalar_atomic_float_ops(%p16: tensor<32x!tt.ptr<f16>, #atomic_blocked>, %pb16: tensor<32x!tt.ptr<bf16>, #atomic_blocked>, %p32: tensor<32x!tt.ptr<f32>, #atomic_blocked>, %p64: tensor<32x!tt.ptr<f64>, #atomic_blocked>, %v32: tensor<32xf32, #atomic_blocked>, %v64: tensor<32xf64, #atomic_blocked>) {
    %v16 = arith.constant dense<0x7E00> : tensor<32xf16, #atomic_blocked>
    %vb16 = arith.constant dense<0x7FC0> : tensor<32xbf16, #atomic_blocked>
    %a = tt.atomic_rmw fadd, relaxed, gpu, %p16, %v16 : (tensor<32x!tt.ptr<f16>, #atomic_blocked>, tensor<32xf16, #atomic_blocked>) -> tensor<32xf16, #atomic_blocked>
    tt.store %p16, %a : tensor<32x!tt.ptr<f16>, #atomic_blocked>
    %b = tt.atomic_rmw fadd, relaxed, gpu, %pb16, %vb16 : (tensor<32x!tt.ptr<bf16>, #atomic_blocked>, tensor<32xbf16, #atomic_blocked>) -> tensor<32xbf16, #atomic_blocked>
    tt.store %pb16, %b : tensor<32x!tt.ptr<bf16>, #atomic_blocked>
    %c = tt.atomic_rmw fadd, relaxed, gpu, %p32, %v32 : (tensor<32x!tt.ptr<f32>, #atomic_blocked>, tensor<32xf32, #atomic_blocked>) -> tensor<32xf32, #atomic_blocked>
    %d = tt.atomic_rmw exch, relaxed, gpu, %p32, %c : (tensor<32x!tt.ptr<f32>, #atomic_blocked>, tensor<32xf32, #atomic_blocked>) -> tensor<32xf32, #atomic_blocked>
    tt.store %p32, %d : tensor<32x!tt.ptr<f32>, #atomic_blocked>
    %e = tt.atomic_rmw fadd, relaxed, gpu, %p64, %v64 : (tensor<32x!tt.ptr<f64>, #atomic_blocked>, tensor<32xf64, #atomic_blocked>) -> tensor<32xf64, #atomic_blocked>
    %f = tt.atomic_rmw exch, relaxed, gpu, %p64, %e : (tensor<32x!tt.ptr<f64>, #atomic_blocked>, tensor<32xf64, #atomic_blocked>) -> tensor<32xf64, #atomic_blocked>
    tt.store %p64, %f : tensor<32x!tt.ptr<f64>, #atomic_blocked>
    tt.return
  }

  // CHECK-LABEL: @shared_atomic_fadd_nan
  // CHECK: atom.shared.cta.relaxed.add.noftz.f16
  // PTX-LABEL: .visible .entry shared_atomic_fadd_nan(
  // PTX: atom.shared.cta.relaxed.add.noftz.f16
  tt.func public @shared_atomic_fadd_nan(%out: tensor<32x!tt.ptr<f16>, #atomic_blocked>) {
    %init = arith.constant dense<0.0> : tensor<1xf16, #atomic_blocked>
    %smem = ttg.local_alloc %init : (tensor<1xf16, #atomic_blocked>) -> !ttg.memdesc<1xf16, #atomic_shared, #ttg.shared_memory, mutable>
    %idx = arith.constant dense<0> : tensor<32xi32, #atomic_blocked>
    %nan = arith.constant dense<0x7E00> : tensor<32xf16, #atomic_blocked>
    %old = ttg.local_atomic_scatter_rmw fadd, %smem[%idx], %nan {axis = 0 : i32} : (!ttg.memdesc<1xf16, #atomic_shared, #ttg.shared_memory, mutable>, tensor<32xf16, #atomic_blocked>, tensor<32xi32, #atomic_blocked>) -> tensor<32xf16, #atomic_blocked>
    tt.store %out, %old : tensor<32x!tt.ptr<f16>, #atomic_blocked>
    tt.return
  }

  // CHECK-LABEL: @global_load_volatile_scalar
  // CHECK: llvm.inline_asm has_side_effects {{.*}}ld.volatile.global.b32
  // PTX-LABEL: .visible .entry global_load_volatile_scalar(
  // PTX: ld.volatile.global.b32
  tt.func public @global_load_volatile_scalar(%src: !tt.ptr<i32>) {
    %value = tt.load %src {isVolatile = true} : !tt.ptr<i32>
    tt.return
  }
}

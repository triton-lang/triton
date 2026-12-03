// RUN: split-file %s %t
// RUN: triton-opt %t/success.mlir -split-input-file -symbol-dce -tritoninstrument-fp-sanitizer | FileCheck %t/success.mlir
// RUN: triton-opt %t/barrier-casts.mlir -split-input-file -tritoninstrument-fp-sanitizer -canonicalize | FileCheck %t/barrier-casts.mlir
// RUN: triton-opt %t/canonicalize.mlir -canonicalize | FileCheck %t/canonicalize.mlir
// RUN: not triton-opt %t/unsupported.mlir -tritoninstrument-fp-sanitizer 2>&1 | FileCheck %t/unsupported.mlir --check-prefix=FPSANERR

//--- success.mlir

// CHECK-LABEL: @loop_payload
tt.func public @loop_payload(%x: f32, %y: f32, %n: i32) -> (f32, f32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // The comparison still needs the second accumulator as a float.
  // CHECK: %[[INIT:.*]] = tti.experimental_fpsan_embed %arg0
  // CHECK: %[[LOOP:.*]]:2 = scf.for
  // CHECK-SAME: iter_args(%[[I:.*]] = %[[INIT]], %[[F:.*]] = %arg1) -> (i32, f32)
  // CHECK: arith.cmpf ogt, %[[F]]
  // CHECK: %[[SUM:.*]] = arith.addi %[[I]],
  // CHECK: %[[NEXT:.*]] = arith.muli %[[SUM]], %[[I]]
  // CHECK: scf.yield %[[NEXT]], {{.*}} : i32, f32
  // CHECK: tti.experimental_fpsan_unembed %[[LOOP]]#0
  %out:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %x, %b = %y) -> (f32, f32) : i32 {
    %pred = arith.cmpf ogt, %b, %x : f32
    %v = arith.select %pred, %x, %y : f32
    %sum = arith.addf %a, %v : f32
    %a1 = arith.mulf %sum, %a : f32
    %b1 = arith.addf %b, %v : f32
    scf.yield %a1, %b1 : f32, f32
  }
  tt.return %out#0, %out#1 : f32, f32
}

// -----

// CHECK-LABEL: @reduce_payload
tt.func public @reduce_payload(%arg: tensor<128xf32>) -> f32 {
  // CHECK: %[[PAYLOAD:.*]] = tti.experimental_fpsan_embed %arg0
  // CHECK: %[[R:.*]] = "tt.reduce"(%[[PAYLOAD]])
  // CHECK: ^bb0(%[[A:.*]]: i32, %[[B:.*]]: i32):
  // CHECK-NEXT: %[[SUM:.*]] = arith.addi %[[A]], %[[B]] : i32
  // CHECK-NEXT: tt.reduce.return %[[SUM]] : i32
  // CHECK: tti.experimental_fpsan_unembed %[[R]] : (i32) -> f32
  %r = "tt.reduce"(%arg) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %sum = arith.addf %a, %b : f32
    tt.reduce.return %sum : f32
  }) : (tensor<128xf32>) -> f32
  tt.return %r : f32
}

// -----

// CHECK-LABEL: @reduce_float_observer
tt.func public @reduce_float_observer(%arg: tensor<128xf32>) -> f32 {
  // The comparison observes the floating value. Keep the original boundary.
  // CHECK: "tt.reduce"(%arg0)
  // CHECK: ^bb0(%[[A:.*]]: f32, %[[B:.*]]: f32):
  // CHECK: arith.cmpf
  %r = "tt.reduce"(%arg) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %pred = arith.cmpf ogt, %a, %b : f32
    %selected = arith.select %pred, %a, %b : f32
    %sum = arith.addf %selected, %b : f32
    tt.reduce.return %sum : f32
  }) : (tensor<128xf32>) -> f32
  tt.return %r : f32
}

// -----

// CHECK-LABEL: @fpsan_barrier_mul_add
tt.func public @fpsan_barrier_mul_add(%a: f32, %b: f32, %c: f32) -> f32 {
  // CHECK-DAG: %[[SHIFT:.*]] = arith.constant 16 : i32
  // CHECK-DAG: %[[TAG:.*]] = arith.constant 1151905845 : i32
  // CHECK: %[[AB:.*]] = arith.muli
  // CHECK: %[[TAGGED:.*]] = arith.xori %[[AB]], %[[TAG]]
  // CHECK: arith.shrui %[[TAGGED]], %[[SHIFT]]
  // CHECK: arith.xori
  // CHECK: arith.muli
  // CHECK: arith.shrui
  // CHECK: arith.xori
  // CHECK: arith.muli
  // CHECK: arith.shrui
  // CHECK: %[[BARRIER:.*]] = arith.xori
  // CHECK: arith.addi %[[BARRIER]],
  // CHECK-NOT: tt.fpsan_barrier
  // CHECK: tt.return
  %ab = arith.mulf %a, %b : f32
  %barrier = tt.fpsan_barrier %ab : f32
  %result = arith.addf %barrier, %c : f32
  tt.return %result : f32
}

// -----

// CHECK-LABEL: @fpsan_barrier_f64
tt.func public @fpsan_barrier_f64(%x: f64) -> f64 {
  // CHECK-DAG: arith.constant -8577902394587172811 : i64
  // CHECK-DAG: arith.constant 32 : i64
  // CHECK: tti.experimental_fpsan_embed {{.*}} : (f64) -> i64
  // CHECK: arith.shrui
  // CHECK: arith.muli
  // CHECK: arith.shrui
  // CHECK: arith.muli
  // CHECK: arith.shrui
  // CHECK: tti.experimental_fpsan_unembed {{.*}} : (i64) -> f64
  // CHECK-NOT: tt.fpsan_barrier
  // CHECK: tt.return
  %result = tt.fpsan_barrier %x : f64
  tt.return %result : f64
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @fpsan_barrier_f16
  tt.func public @fpsan_barrier_f16(%x: tensor<128xf16, #blocked>) -> tensor<128xf16, #blocked> {
    // CHECK-DAG: arith.constant dense<-20427> : tensor<128xi16, #blocked>
    // CHECK-DAG: arith.constant dense<8> : tensor<128xi16, #blocked>
    // CHECK: tti.experimental_fpsan_embed {{.*}} : (tensor<128xf16, #blocked>) -> tensor<128xi16, #blocked>
    // CHECK: arith.shrui
    // CHECK: arith.muli
    // CHECK: arith.shrui
    // CHECK: arith.muli
    // CHECK: arith.shrui
    // CHECK: tti.experimental_fpsan_unembed {{.*}} : (tensor<128xi16, #blocked>) -> tensor<128xf16, #blocked>
    // CHECK-NOT: tt.fpsan_barrier
    // CHECK: tt.return
    %result = tt.fpsan_barrier %x : tensor<128xf16, #blocked>
    tt.return %result : tensor<128xf16, #blocked>
  }
}

// -----

// CHECK-LABEL: @fpsan_homomorphic_cast
tt.func @fpsan_homomorphic_cast(%x: f32) -> f16 {
  // CHECK: %[[PAYLOAD:.*]] = tti.experimental_fpsan_embed %arg0 : (f32) -> i32
  // CHECK-NEXT: %[[LOW:.*]] = arith.trunci %[[PAYLOAD]] : i32 to i16
  // CHECK-NEXT: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[LOW]] : (i16) -> f16
  // CHECK-NEXT: tt.return %[[OUT]]
  %result = tt.fpsan_homomorphic_cast %x : f32 -> f16
  tt.return %result : f16
}

// -----

// CHECK-LABEL: @fpsan_homomorphic_same_width
tt.func @fpsan_homomorphic_same_width(%x: f16) -> bf16 {
  // CHECK: %[[PAYLOAD:.*]] = tti.experimental_fpsan_embed %arg0 : (f16) -> i16
  // CHECK-NEXT: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[PAYLOAD]] : (i16) -> bf16
  // CHECK-NEXT: tt.return %[[OUT]]
  %result = tt.fpsan_homomorphic_cast %x : f16 -> bf16
  tt.return %result : bf16
}

// -----

module {
  // CHECK-LABEL: @call_arithmetic
  tt.func public @call_arithmetic(%x: f32, %y: f32) -> f32 {
    // CHECK: tt.call @arithmetic
    %result = tt.call @arithmetic(%x, %y) : (f32, f32) -> f32
    tt.return %result : f32
  }
  // CHECK-LABEL: tt.func private @arithmetic
  // CHECK-SAME: noinline = true
  tt.func private @arithmetic(%x: f32, %y: f32) -> f32 attributes {noinline = true} {
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.addi
    // CHECK: tti.experimental_fpsan_unembed
    %result = arith.addf %x, %y : f32
    tt.return %result : f32
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [64, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @dot_emulation
  tt.func public @dot_emulation() -> tensor<16x16xf32, #blocked> {
    // CHECK: scf.for
    // CHECK-NOT: tt.dot
    // CHECK-NOT: ttg.convert_layout
    // CHECK: tt.return
    %cst = arith.constant 1.000000e+00 : f16
    %zero = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #blocked>
    %a = tt.splat %cst : f16 -> tensor<16x16xf16, #dot_operand_a>
    %b = tt.splat %cst : f16 -> tensor<16x16xf16, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<16x16xf16, #dot_operand_a> * tensor<16x16xf16, #dot_operand_b> -> tensor<16x16xf32, #blocked>
    tt.return %out : tensor<16x16xf32, #blocked>
  }
}

// -----

#packed = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#fp4 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @packed_arith_fpsan_ue8m0_multiple_fp4
  tt.func public @packed_arith_fpsan_ue8m0_multiple_fp4(
      %scale: tensor<128x4xf8E8M0FNU, #packed>,
      %a: tensor<128x2xi8, #fp4>,
      %b: tensor<128x2xi8, #fp4>,
      %addend: tensor<128x4xf8E4M3FN, #packed>) -> tensor<128x4xf8E4M3FN, #packed> {
    // CHECK: arith.muli
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.addi
    // CHECK: arith.muli
    // CHECK: arith.addi
    // CHECK-NOT: ttng.packed_arith
    %product = ttng.packed_arith mul %a, %b : (tensor<128x2xi8, #fp4>, tensor<128x2xi8, #fp4>) -> tensor<128x4xf8E4M3FN, #packed>
    %scaled = ttng.packed_arith add %scale, %product : (tensor<128x4xf8E8M0FNU, #packed>, tensor<128x4xf8E4M3FN, #packed>) -> tensor<128x4xf8E4M3FN, #packed>
    %result = ttng.packed_arith fma %scale, %a, %scaled : (tensor<128x4xf8E8M0FNU, #packed>, tensor<128x2xi8, #fp4>, tensor<128x4xf8E4M3FN, #packed>) -> tensor<128x4xf8E4M3FN, #packed>
    tt.return %result : tensor<128x4xf8E4M3FN, #packed>
  }
}

// -----

#packed = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @packed_arith_fpsan_x2
  tt.func public @packed_arith_fpsan_x2(
      %f32a: tensor<128x4xf32, #packed>,
      %f32b: tensor<128x4xf32, #packed>,
      %f32c: tensor<128x4xf32, #packed>,
      %f16a: tensor<128x4xf16, #packed>,
      %f16b: tensor<128x4xf16, #packed>) -> tensor<128x4xf16, #packed> {
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.addi
    // CHECK: arith.subi
    // CHECK: arith.muli
    // CHECK: arith.addi
    // CHECK: arith.extsi
    // CHECK: arith.minsi
    // CHECK: arith.maxsi
    // CHECK-NOT: ttng.packed_arith
    %add = ttng.packed_arith add %f32a, %f32b : (tensor<128x4xf32, #packed>, tensor<128x4xf32, #packed>) -> tensor<128x4xf32, #packed>
    %sub = ttng.packed_arith sub %add, %f32b : (tensor<128x4xf32, #packed>, tensor<128x4xf32, #packed>) -> tensor<128x4xf32, #packed>
    %mul = ttng.packed_arith mul %sub, %f32b : (tensor<128x4xf32, #packed>, tensor<128x4xf32, #packed>) -> tensor<128x4xf32, #packed>
    %fma = ttng.packed_arith fma %mul, %f32b, %f32c : (tensor<128x4xf32, #packed>, tensor<128x4xf32, #packed>, tensor<128x4xf32, #packed>) -> tensor<128x4xf32, #packed>
    %up = ttng.packed_arith add %f16a, %fma : (tensor<128x4xf16, #packed>, tensor<128x4xf32, #packed>) -> tensor<128x4xf32, #packed>
    %down = ttng.packed_arith sub %up, %f32c : (tensor<128x4xf32, #packed>, tensor<128x4xf32, #packed>) -> tensor<128x4xf16, #packed>
    %min = ttng.packed_arith min %down, %f16b : (tensor<128x4xf16, #packed>, tensor<128x4xf16, #packed>) -> tensor<128x4xf16, #packed>
    %max = ttng.packed_arith max %min, %f16b : (tensor<128x4xf16, #packed>, tensor<128x4xf16, #packed>) -> tensor<128x4xf16, #packed>
    tt.return %max : tensor<128x4xf16, #packed>
  }
}

// -----

#packed = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#fp4 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @packed_arith_fpsan_x4
  tt.func public @packed_arith_fpsan_x4(
      %fp4: tensor<128x2xi8, #fp4>,
      %e4m3: tensor<128x4xf8E4M3FN, #packed>,
      %e5m2: tensor<128x4xf8E5M2, #packed>) -> tensor<128x4xf8E4M3FN, #packed> {
    // CHECK: arith.andi
    // CHECK: arith.shrui
    // CHECK: tt.join
    // CHECK: tt.reshape
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.addi
    // CHECK: arith.muli
    // CHECK: arith.addi
    // CHECK-NOT: ttng.packed_arith
    %add = ttng.packed_arith add %fp4, %e4m3 : (tensor<128x2xi8, #fp4>, tensor<128x4xf8E4M3FN, #packed>) -> tensor<128x4xf8E4M3FN, #packed>
    %mul = ttng.packed_arith mul %e5m2, %fp4 : (tensor<128x4xf8E5M2, #packed>, tensor<128x2xi8, #fp4>) -> tensor<128x4xf8E4M3FN, #packed>
    %fma = ttng.packed_arith fma %fp4, %e5m2, %add : (tensor<128x2xi8, #fp4>, tensor<128x4xf8E5M2, #packed>, tensor<128x4xf8E4M3FN, #packed>) -> tensor<128x4xf8E4M3FN, #packed>
    %out = ttng.packed_arith add %mul, %fma : (tensor<128x4xf8E4M3FN, #packed>, tensor<128x4xf8E4M3FN, #packed>) -> tensor<128x4xf8E4M3FN, #packed>
    tt.return %out : tensor<128x4xf8E4M3FN, #packed>
  }
}

// -----

#result = #ttg.blocked<{sizePerThread = [4, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#fp4 = #ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @packed_arith_fpsan_fp4_axis0
  tt.func public @packed_arith_fpsan_fp4_axis0(
      %fp4: tensor<2x256xi8, #fp4>,
      %f8: tensor<4x256xf8E4M3FN, #result>) -> tensor<4x256xf8E4M3FN, #result> {
    // CHECK: tt.join
    // CHECK: tt.trans
    // CHECK: tt.reshape
    // CHECK: arith.addi
    // CHECK-NOT: ttng.packed_arith
    %out = ttng.packed_arith add %fp4, %f8 : (tensor<2x256xi8, #fp4>, tensor<4x256xf8E4M3FN, #result>) -> tensor<4x256xf8E4M3FN, #result>
    tt.return %out : tensor<4x256xf8E4M3FN, #result>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_i8_k16
  tt.func public @dot_i8_k16(%a: tensor<32x16xf16, #dot_operand_a>,
                             %b: tensor<16x32xf16, #dot_operand_b>) -> tensor<32x32xf32, #blocked> {
    // The operands keep their true K extent all the way to the byte dots.
    // CHECK: tt.load {{.*}}tensor<32x16x!tt.ptr<i16>
    // CHECK: tt.load {{.*}}tensor<16x32x!tt.ptr<i16>
    // CHECK: tti.dot_i16 {{.*}}tensor<{{[0-9]+}}x16xi16, {{.*}} * tensor<16x{{[0-9]+}}xi16,
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #blocked>
    %out = tt.dot %a, %b, %zero : tensor<32x16xf16, #dot_operand_a> * tensor<16x32xf16, #dot_operand_b> -> tensor<32x32xf32, #blocked>
    tt.return %out : tensor<32x32xf32, #blocked>
  }

  // CHECK-LABEL: @dot_i8_decomposition
  tt.func public @dot_i8_decomposition() -> tensor<32x32xf32, #blocked> {
    // CHECK: scf.for
    // CHECK: tti.dot_i16
    // CHECK-NOT: tti.dot_i16
    %one = arith.constant 1.000000e+00 : f16
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %a = tt.splat %one : f16 -> tensor<32x32xf16, #dot_operand_a>
    %b = tt.splat %one : f16 -> tensor<32x32xf16, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<32x32xf16, #dot_operand_a> * tensor<32x32xf16, #dot_operand_b> -> tensor<32x32xf32, #blocked>
    tt.return %out : tensor<32x32xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread=[1], threadsPerWarp=[32], warpsPerCTA=[1], order=[0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:103"} {
  // CHECK-LABEL: @compact_payload_math
  tt.func public @compact_payload_math(%a: tensor<128xf32, #blocked>,
                                      %b: tensor<128xf32, #blocked>) -> tensor<128xf16, #blocked> {
    // CHECK-DAG: tt.elementwise_inline_asm {{.*}}mad.lo.u32{{.*}}prmt.b32
    // CHECK-DAG: tt.elementwise_inline_asm {{.*}}brev.b32{{.*}}mad.lo.u32
    // CHECK: arith.muli
    // CHECK: tt.elementwise_inline_asm {{.*}}prmt.b32{{.*}}lop3.b32
    // CHECK: arith.trunci
    %e = math.exp2 %a : tensor<128xf32, #blocked>
    %d = arith.divf %e, %b : tensor<128xf32, #blocked>
    %h = arith.truncf %d : tensor<128xf32, #blocked> to tensor<128xf16, #blocked>
    tt.return %h : tensor<128xf16, #blocked>
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor=2, warpsPerCTA=[2, 2, 1], instrShape=[1, 16, 8]}>
#a = #ttg.dot_op<{opIdx=0, parent=#mma, kWidth=2}>
#b = #ttg.dot_op<{opIdx=1, parent=#mma, kWidth=2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:103"} {
  // CHECK-LABEL: @batched_register_dot
  tt.func public @batched_register_dot(%a: tensor<4x8x16xbf16, #a>,
                                       %b: tensor<4x16x4xbf16, #b>,
                                       %c: tensor<4x8x4xf32, #mma>) -> tensor<4x8x4xf32, #mma> {
    // CHECK-NOT: global_scratch_alloc
    // CHECK: tti.dot_i16 {{.*}}tensor<4x8x16xi16, {{.*}} * tensor<4x16x4xi16,
    // CHECK-NOT: global_scratch_alloc
    // CHECK: tt.return
    %d = tt.dot %a, %b, %c : tensor<4x8x16xbf16, #a> * tensor<4x16x4xbf16, #b> -> tensor<4x8x4xf32, #mma>
    tt.return %d : tensor<4x8x4xf32, #mma>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_i8_to_i16_decomposition
  tt.func public @dot_i8_to_i16_decomposition() -> tensor<16x8xf16, #blocked> {
    // CHECK: tti.dot_i8 {{.*}} aSigned = true, bSigned = true
    // CHECK-NOT: tti.dot_i8
    %one = arith.constant 1.000000e+00 : f8E4M3FN
    %zero = arith.constant dense<0.000000e+00> : tensor<16x8xf16, #blocked>
    %a = tt.splat %one : f8E4M3FN -> tensor<16x32xf8E4M3FN, #dot_operand_a>
    %b = tt.splat %one : f8E4M3FN -> tensor<32x8xf8E4M3FN, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<16x32xf8E4M3FN, #dot_operand_a> * tensor<32x8xf8E4M3FN, #dot_operand_b> -> tensor<16x8xf16, #blocked>
    tt.return %out : tensor<16x8xf16, #blocked>
  }

  // CHECK-LABEL: @dot_i8_to_i32_decomposition
  tt.func public @dot_i8_to_i32_decomposition() -> tensor<16x8xf32, #blocked> {
    // CHECK: tti.dot_i8 {{.*}} aSigned = true, bSigned = true
    // CHECK-NOT: tti.dot_i8
    %one = arith.constant 1.000000e+00 : f8E4M3FN
    %zero = arith.constant dense<0.000000e+00> : tensor<16x8xf32, #blocked>
    %a = tt.splat %one : f8E4M3FN -> tensor<16x32xf8E4M3FN, #dot_operand_a>
    %b = tt.splat %one : f8E4M3FN -> tensor<32x8xf8E4M3FN, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<16x32xf8E4M3FN, #dot_operand_a> * tensor<32x8xf8E4M3FN, #dot_operand_b> -> tensor<16x8xf32, #blocked>
    tt.return %out : tensor<16x8xf32, #blocked>
  }

  // CHECK-LABEL: @dot_i16_to_i16_decomposition
  tt.func public @dot_i16_to_i16_decomposition() -> tensor<16x8xf16, #blocked> {
    // CHECK: tti.dot_i8 {{.*}} aSigned = false, bSigned = false
    // CHECK: tti.dot_i8 {{.*}} aSigned = false, bSigned = true
    // CHECK: tti.dot_i8 {{.*}} aSigned = true, bSigned = false
    // CHECK-NOT: tti.dot_i8
    %one = arith.constant 1.000000e+00 : f16
    %zero = arith.constant dense<0.000000e+00> : tensor<16x8xf16, #blocked>
    %a = tt.splat %one : f16 -> tensor<16x32xf16, #dot_operand_a>
    %b = tt.splat %one : f16 -> tensor<32x8xf16, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<16x32xf16, #dot_operand_a> * tensor<32x8xf16, #dot_operand_b> -> tensor<16x8xf16, #blocked>
    tt.return %out : tensor<16x8xf16, #blocked>
  }

  // CHECK-LABEL: @dot_i16_to_i32_decomposition
  tt.func public @dot_i16_to_i32_decomposition() -> tensor<16x8xf32, #blocked> {
    // CHECK: tti.dot_i16
    // CHECK-NOT: tti.dot_i16
    %one = arith.constant 1.000000e+00 : f16
    %zero = arith.constant dense<0.000000e+00> : tensor<16x8xf32, #blocked>
    %a = tt.splat %one : f16 -> tensor<16x32xf16, #dot_operand_a>
    %b = tt.splat %one : f16 -> tensor<32x8xf16, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<16x32xf16, #dot_operand_a> * tensor<32x8xf16, #dot_operand_b> -> tensor<16x8xf32, #blocked>
    tt.return %out : tensor<16x8xf32, #blocked>
  }

  // CHECK-LABEL: @dot_i32_to_i32_decomposition
  tt.func public @dot_i32_to_i32_decomposition() -> tensor<16x8xf32, #blocked> {
    // CHECK-COUNT-10: tti.dot_i8
    // CHECK-NOT: tti.dot_i8
    %one = arith.constant 1.000000e+00 : f32
    %zero = arith.constant dense<0.000000e+00> : tensor<16x8xf32, #blocked>
    %a = tt.splat %one : f32 -> tensor<16x32xf32, #dot_operand_a>
    %b = tt.splat %one : f32 -> tensor<32x8xf32, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<16x32xf32, #dot_operand_a> * tensor<32x8xf32, #dot_operand_b> -> tensor<16x8xf32, #blocked>
    tt.return %out : tensor<16x8xf32, #blocked>
  }

  // CHECK-LABEL: @dot_i64_to_i64_decomposition
  tt.func public @dot_i64_to_i64_decomposition() -> tensor<16x8xf64, #blocked> {
    // CHECK-COUNT-36: tti.dot_i8
    // CHECK-NOT: tti.dot_i8
    // CHECK: arith.extsi {{.*}} : tensor<{{.*}}xi32, #{{.*}}> to tensor<{{.*}}xi64, #{{.*}}>
    // CHECK-NOT: tti.dot_i8
    %one = arith.constant 1.000000e+00 : f64
    %zero = arith.constant dense<0.000000e+00> : tensor<16x8xf64, #blocked>
    %a = tt.splat %one : f64 -> tensor<16x32xf64, #dot_operand_a>
    %b = tt.splat %one : f64 -> tensor<32x8xf64, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<16x32xf64, #dot_operand_a> * tensor<32x8xf64, #dot_operand_b> -> tensor<16x8xf64, #blocked>
    tt.return %out : tensor<16x8xf64, #blocked>
  }

  // CHECK-LABEL: @dot_i8_single_warp_tile
  tt.func public @dot_i8_single_warp_tile() -> tensor<64x64xf32, #blocked> {
    // CHECK: tensor<32x32x!tt.ptr<i32>
    %one = arith.constant 1.000000e+00 : f8E4M3FN
    %zero = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    %a = tt.splat %one : f8E4M3FN -> tensor<64x32xf8E4M3FN, #dot_operand_a>
    %b = tt.splat %one : f8E4M3FN -> tensor<32x64xf8E4M3FN, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<64x32xf8E4M3FN, #dot_operand_a> * tensor<32x64xf8E4M3FN, #dot_operand_b> -> tensor<64x64xf32, #blocked>
    tt.return %out : tensor<64x64xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_f64_i8_decomposition
  tt.func public @dot_f64_i8_decomposition() -> tensor<32x32xf64, #blocked> {
    // CHECK-COUNT-72: tti.dot_i8
    // CHECK-NOT: tti.dot_i8
    // CHECK: arith.extsi {{.*}} : tensor<{{.*}}xi32, #{{.*}}> to tensor<{{.*}}xi64, #{{.*}}>
    // CHECK-NOT: tti.dot_i8
    %one = arith.constant 1.000000e+00 : f64
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf64, #blocked>
    %a = tt.splat %one : f64 -> tensor<32x32xf64, #dot_operand_a>
    %b = tt.splat %one : f64 -> tensor<32x32xf64, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<32x32xf64, #dot_operand_a> * tensor<32x32xf64, #dot_operand_b> -> tensor<32x32xf64, #blocked>
    tt.return %out : tensor<32x32xf64, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_f64_fma_fallback
  tt.func public @dot_f64_fma_fallback() -> tensor<8x8xf64, #blocked> {
    // CHECK: scf.for
    // CHECK-NOT: tt.dot
    %one = arith.constant 1.000000e+00 : f64
    %zero = arith.constant dense<0.000000e+00> : tensor<8x8xf64, #blocked>
    %a = tt.splat %one : f64 -> tensor<8x4xf64, #dot_operand_a>
    %b = tt.splat %one : f64 -> tensor<4x8xf64, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<8x4xf64, #dot_operand_a> * tensor<4x8xf64, #dot_operand_b> -> tensor<8x8xf64, #blocked>
    tt.return %out : tensor<8x8xf64, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 32, 1], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
#dot_operand_a = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_operand_b = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @rank3_dot_emulation
  tt.func public @rank3_dot_emulation() -> tensor<2x16x16xf32, #blocked> {
    // CHECK: scf.for
    // CHECK: scf.for
    // CHECK-NOT: tt.dot
    // CHECK: ttg.convert_layout
    %one = arith.constant 1.000000e+00 : f16
    %zero = arith.constant dense<0.000000e+00> : tensor<2x16x16xf32, #blocked>
    %a = tt.splat %one : f16 -> tensor<2x16x16xf16, #dot_operand_a>
    %b = tt.splat %one : f16 -> tensor<2x16x16xf16, #dot_operand_b>
    %out = tt.dot %a, %b, %zero : tensor<2x16x16xf16, #dot_operand_a> * tensor<2x16x16xf16, #dot_operand_b> -> tensor<2x16x16xf32, #blocked>
    tt.return %out : tensor<2x16x16xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 2], warpsPerCTA = [4, 1], order = [0, 1]}>
#dot_A = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_B = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @dot_scaled_emulation
  tt.func public @dot_scaled_emulation() -> tensor<16x16xf32, #blocked> {
    // CHECK: ttg.barrier global_read|global_write
    // CHECK: scf.for
    // CHECK: ttg.barrier global_read|global_write
    // CHECK-NOT: ttg.dot_scaled
    // CHECK-NOT: tt.dot
    // CHECK-NOT: ttg.convert_layout
    // CHECK: tt.return
     %cst = arith.constant 1.000000e+00 : f16
     %zero = arith.constant dense<0.000000e+00> : tensor<16x16xf32, #blocked>
     %a = tt.splat %cst : f16 -> tensor<16x16xf16, #dot_A>
     %b = tt.splat %cst : f16 -> tensor<16x16xf16, #dot_B>
     %out = tt.dot_scaled %a, %b, %zero lhs = fp16 rhs = fp16 {fastMath = false} : tensor<16x16xf16, #dot_A> * tensor<16x16xf16, #dot_B> -> tensor<16x16xf32, #blocked>
     tt.return %out : tensor<16x16xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_A = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_B = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_scaled_i8_decomposition
  tt.func public @dot_scaled_i8_decomposition() -> tensor<32x32xf32, #blocked> {
    // CHECK: scf.for
    // CHECK: tti.dot_i16
    // CHECK-NOT: tti.dot_i16
    // CHECK-NOT: ttg.dot_scaled
    %one = arith.constant 1.000000e+00 : f16
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %a = tt.splat %one : f16 -> tensor<32x64xf16, #dot_A>
    %b = tt.splat %one : f16 -> tensor<64x32xf16, #dot_B>
    %out = tt.dot_scaled %a, %b, %zero lhs = fp16 rhs = fp16 {fastMath = false} : tensor<32x64xf16, #dot_A> * tensor<64x32xf16, #dot_B> -> tensor<32x32xf32, #blocked>
    tt.return %out : tensor<32x32xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_A = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_B = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.target" = "cuda:107", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @dot_scaled_e8m0_i8_decomposition
  tt.func public @dot_scaled_e8m0_i8_decomposition(
      %a: tensor<32x32xi8, #dot_A>, %scale_a: tensor<32x2xi8, #blocked>,
      %b: tensor<32x32xi8, #dot_B>, %scale_b: tensor<32x2xi8, #blocked>) -> tensor<32x32xf32, #blocked> {
    // CHECK: arith.constant dense<64> : tensor<{{.*}}xi16,
    // CHECK: %[[SCALE_BITS:.*]] = arith.maxui {{.*}} : tensor<{{.*}}xi16,
    // CHECK-NEXT: %[[SCALE:.*]] = tt.bitcast %[[SCALE_BITS]] : {{.*}} -> tensor<{{.*}}xbf16,
    // CHECK-NEXT: {{.*}}tti.experimental_fpsan_embed %[[SCALE]]
    // CHECK: arith.maxui
    // CHECK: tti.dot_i16
    // CHECK: tt.return
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %out = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %zero lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<32x32xi8, #dot_A>, tensor<32x2xi8, #blocked> * tensor<32x32xi8, #dot_B>, tensor<32x2xi8, #blocked> -> tensor<32x32xf32, #blocked>
    tt.return %out : tensor<32x32xf32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot_A = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dot_B = #ttg.dot_op<{opIdx = 1, parent = #blocked}>
module attributes {"ttg.target" = "hip:gfx1250", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // AMD group-16 integer scales still use E8M0.
  // CHECK-LABEL: @dot_scaled_e8m0_group16_amd
  tt.func public @dot_scaled_e8m0_group16_amd(
      %a: tensor<32x32xi8, #dot_A>, %scale_a: tensor<32x4xi8, #blocked>,
      %b: tensor<32x32xi8, #dot_B>, %scale_b: tensor<32x4xi8, #blocked>) -> tensor<32x32xf32, #blocked> {
    // CHECK: arith.constant dense<64> : tensor<{{.*}}xi16,
    // CHECK: %[[SCALE_BITS:.*]] = arith.maxui {{.*}} : tensor<{{.*}}xi16,
    // CHECK-NEXT: %[[SCALE:.*]] = tt.bitcast %[[SCALE_BITS]] : {{.*}} -> tensor<{{.*}}xbf16,
    // CHECK-NEXT: {{.*}}tti.experimental_fpsan_embed %[[SCALE]]
    // CHECK: arith.maxui
    // CHECK-NOT: tti.dot_i8
    // CHECK: tt.return
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %out = tt.dot_scaled %a scale %scale_a, %b scale %scale_b, %zero lhs = e2m1 rhs = e2m1 {fastMath = false} : tensor<32x32xi8, #dot_A>, tensor<32x4xi8, #blocked> * tensor<32x32xi8, #dot_B>, tensor<32x4xi8, #blocked> -> tensor<32x32xf32, #blocked>
    tt.return %out : tensor<32x32xf32, #blocked>
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 32, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @warp_group_dot_emulation
  tt.func public @warp_group_dot_emulation() -> tensor<64x32xf32, #mma> {
    // CHECK: ttg.local_load
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: tt.store
    // CHECK: ttg.barrier global_read|global_write
    // CHECK: scf.for
    // CHECK-COUNT-40: tti.dot_i8
    // CHECK-NOT: tti.dot_i8
    // CHECK: ttg.barrier global_read|global_write
    // CHECK: %[[RAW:.*]] = tt.load
    // CHECK: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[RAW]]
    // CHECK-NOT: ttng.warp_group_dot {{.*}} :
    // CHECK: ttng.warp_group_dot_wait %[[OUT]]
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x32xf32, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %c = arith.constant dense<0.000000e+00> : tensor<64x32xf32, #mma>
    %true = arith.constant true
    %d = ttng.warp_group_dot %a, %b, %c, %true {inputPrecision = 1 : i32, isAsync = true} : !ttg.memdesc<64x32xf32, #shared, #smem, mutable> * !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<64x32xf32, #mma>
    %wait = ttng.warp_group_dot_wait %d {pendings = 0 : i32} : tensor<64x32xf32, #mma>
    tt.return %wait : tensor<64x32xf32, #mma>
  }
}

// -----

#tmem_linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tmem_scratch_payloads
  tt.func public @tmem_scratch_payloads(%arg0: tensor<128x64xf32, #tmem_linear>) -> tensor<128x64xf32, #tmem_linear> {
    // CHECK: %[[PAYLOAD:.*]] = tti.experimental_fpsan_embed %arg0
    // CHECK: tt.store {{.*}}, %[[PAYLOAD]]
    // CHECK: %[[RAW:.*]] = tt.load
    // CHECK: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[RAW]]
    // CHECK: tt.return %[[OUT]]
    // CHECK-NOT: ttng.tmem_store
    // CHECK-NOT: ttng.tmem_load
    %true = arith.constant true
    %tmem = ttng.tmem_alloc : () -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.tmem_store %arg0, %tmem, %true : tensor<128x64xf32, #tmem_linear> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %out = ttng.tmem_load %tmem : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #tmem_linear>
    tt.return %out : tensor<128x64xf32, #tmem_linear>
  }
}

// -----

#tmem_split_parent = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 0, 1]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#tmem_split = #ttg.slice<{dim = 2, parent = #tmem_split_parent}>
#tmem_f8 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tmem_scratch_sliced_payloads
  tt.func public @tmem_scratch_sliced_payloads(%arg0: tensor<128x64xf32, #tmem_split>) {
    // CHECK: arith.constant dense<-1212696649>
    // CHECK: tt.store
    // CHECK-NOT: ttng.tmem_store
    %true = arith.constant true
    %tmem = ttng.tmem_alloc : () -> !ttg.memdesc<128x64xf8E4M3FN, #tmem_f8, #ttng.tensor_memory, mutable>
    %fp8 = tt.fp_to_fp %arg0, rounding = rtne : tensor<128x64xf32, #tmem_split> -> tensor<128x64xf8E4M3FN, #tmem_split>
    ttng.tmem_store %fp8, %tmem, %true : tensor<128x64xf8E4M3FN, #tmem_split> -> !ttg.memdesc<128x64xf8E4M3FN, #tmem_f8, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @binary_ops
  tt.func public @binary_ops(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.addi
    // CHECK: arith.subi
    // CHECK: arith.muli
    // CHECK-NOT: arith.addf
    // CHECK-NOT: arith.subf
    // CHECK-NOT: arith.mulf
    %add = arith.addf %a, %b : tensor<4xf32>
    %sub = arith.subf %a, %b : tensor<4xf32>
    %mul = arith.mulf %a, %b : tensor<4xf32>
    %sum = arith.addf %add, %sub : tensor<4xf32>
    %out = arith.mulf %sum, %mul : tensor<4xf32>
    tt.return %out : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @clamp_none
  tt.func public @clamp_none(%x: tensor<4xf32>, %lo: tensor<4xf32>, %hi: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK: %[[X:.*]] = tti.experimental_fpsan_embed %arg0 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[LO:.*]] = tti.experimental_fpsan_embed %arg1 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[LOWER_BOUNDED:.*]] = arith.maxsi %[[X]], %[[LO]] : tensor<4xi32>
    // CHECK: %[[HI:.*]] = tti.experimental_fpsan_embed %arg2 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[CLAMPED:.*]] = arith.minsi %[[LOWER_BOUNDED]], %[[HI]] : tensor<4xi32>
    // CHECK: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[CLAMPED]] : (tensor<4xi32>) -> tensor<4xf32>
    // CHECK-NOT: tt.clampf
    // CHECK: tt.return %[[OUT]] : tensor<4xf32>
    %out = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<4xf32>
    tt.return %out : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @clamp_all
  tt.func public @clamp_all(%x: tensor<4xf32>, %lo: tensor<4xf32>, %hi: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK: %[[X:.*]] = tti.experimental_fpsan_embed %arg0 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[LO:.*]] = tti.experimental_fpsan_embed %arg1 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[LOWER_BOUNDED:.*]] = arith.maxsi %[[X]], %[[LO]] : tensor<4xi32>
    // CHECK: %[[HI:.*]] = tti.experimental_fpsan_embed %arg2 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[CLAMPED:.*]] = arith.minsi %[[LOWER_BOUNDED]], %[[HI]] : tensor<4xi32>
    // CHECK: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[CLAMPED]] : (tensor<4xi32>) -> tensor<4xf32>
    // CHECK-NOT: tt.clampf
    // CHECK: tt.return %[[OUT]] : tensor<4xf32>
    %out = tt.clampf %x, %lo, %hi, propagateNan = all : tensor<4xf32>
    tt.return %out : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @neg_op
  tt.func public @neg_op(%a: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK-DAG: %[[A:.*]] = tti.experimental_fpsan_embed %arg0 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<4xi32>
    // CHECK: %[[NEG:.*]] = arith.subi %[[ZERO]], %[[A]] : tensor<4xi32>
    // CHECK: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[NEG]] : (tensor<4xi32>) -> tensor<4xf32>
    // CHECK-NOT: arith.negf
    %neg = arith.negf %a : tensor<4xf32>
    tt.return %neg : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // The mask maps INT_MIN (negative zero) to zero after integer abs.
  // CHECK-LABEL: @absf
  tt.func public @absf(%x: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK: %[[MASK:.*]] = arith.constant dense<2147483647> : tensor<4xi32>
    // CHECK: %[[X:.*]] = tti.experimental_fpsan_embed %arg0 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[ABS:.*]] = math.absi %[[X]] : tensor<4xi32>
    // CHECK: %[[PAYLOAD:.*]] = arith.andi %[[ABS]], %[[MASK]] : tensor<4xi32>
    // CHECK: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[PAYLOAD]] : (tensor<4xi32>) -> tensor<4xf32>
    // CHECK-NOT: math.absf
    // CHECK: tt.return %[[OUT]] : tensor<4xf32>
    %out = math.absf %x : tensor<4xf32>
    tt.return %out : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @chained_ops
  tt.func public @chained_ops(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK: %[[A:.*]] = tti.experimental_fpsan_embed %arg0 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[B:.*]] = tti.experimental_fpsan_embed %arg1 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[SUM0:.*]] = arith.addi %[[A]], %[[B]] : tensor<4xi32>
    // CHECK: %[[C:.*]] = tti.experimental_fpsan_embed %arg2 : (tensor<4xf32>) -> tensor<4xi32>
    // CHECK: %[[SUM1:.*]] = arith.addi %[[SUM0]], %[[C]] : tensor<4xi32>
    // CHECK: %[[OUT:.*]] = tti.experimental_fpsan_unembed %[[SUM1]] : (tensor<4xi32>) -> tensor<4xf32>
    // CHECK: tt.return %[[OUT]] : tensor<4xf32>
    %sum0 = arith.addf %a, %b : tensor<4xf32>
    %sum1 = arith.addf %sum0, %c : tensor<4xf32>
    tt.return %sum1 : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @div_rem_ops
  tt.func public @div_rem_ops(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.muli
    // CHECK-NOT: arith.divf
    // CHECK-NOT: arith.remf
    %div = arith.divf %a, %b : tensor<4xf32>
    %rem = arith.remf %a, %b : tensor<4xf32>
    %out = arith.addf %div, %rem : tensor<4xf32>
    tt.return %out : tensor<4xf32>
  }
}

// -----

module {
  // CHECK-LABEL: @approx_div
  tt.func public @approx_div(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.muli
    // CHECK: tti.experimental_fpsan_unembed
    // CHECK-NOT: tt.approx_divf
    // CHECK: tt.return
    %result = tt.approx_divf %a, %b : tensor<4xf32>
    tt.return %result : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @fma_op
  tt.func public @fma_op(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK: arith.muli
    // CHECK: arith.addi
    // CHECK-NOT: math.fma
    %fma = math.fma %a, %b, %c : tensor<4xf32>
    tt.return %fma : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @unary_ops
  tt.func public @unary_ops(%a: tensor<4xf32>) -> tensor<4xf32> {
    // CHECK-DAG: arith.constant dense<314159>
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.muli
    // CHECK: arith.xori
    // CHECK: arith.xori
    // CHECK-NOT: math.log
    // CHECK-NOT: math.sqrt
    %l = math.log %a : tensor<4xf32>
    %s = math.sqrt %l : tensor<4xf32>
    tt.return %s : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @trig_ops
  tt.func public @trig_ops(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    // CHECK-NOT: scf.for
    // CHECK-NOT: math.cos
    // CHECK-NOT: math.sin
    // CHECK: tt.return
    %c = math.cos %x : tensor<4xf32>
    %s = math.sin %x : tensor<4xf32>
    tt.return %c, %s : tensor<4xf32>, tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @exp_ops
  tt.func public @exp_ops(%a: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    // CHECK-DAG: arith.constant dense<648190581>
    // CHECK-DAG: arith.constant dense<1>
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.muli
    // CHECK-NOT: scf.for
    // CHECK-NOT: math.exp
    // CHECK-NOT: math.exp2
    %0 = math.exp %a : tensor<4xf32>
    %1 = math.exp2 %a : tensor<4xf32>
    tt.return %0, %1 : tensor<4xf32>, tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @exp2_all_widths
  tt.func public @exp2_all_widths(%a8: f8E4M3FN, %a16: f16, %ab16: bf16, %a32: f32, %a64: f64) -> (f8E4M3FN, f16, bf16, f32, f64) {
    // CHECK-NOT: scf.for
    // CHECK-NOT: math.exp2
    %r8 = math.exp2 %a8 : f8E4M3FN
    %r16 = math.exp2 %a16 : f16
    %rb16 = math.exp2 %ab16 : bf16
    %r32 = math.exp2 %a32 : f32
    %r64 = math.exp2 %a64 : f64
    // CHECK: tt.return
    tt.return %r8, %r16, %rb16, %r32, %r64 : f8E4M3FN, f16, bf16, f32, f64
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @cast_extf
  tt.func public @cast_extf(%a: tensor<4xf16>) -> tensor<4xf32> {
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.extsi
    // CHECK-NOT: arith.extf
    %0 = arith.extf %a : tensor<4xf16> to tensor<4xf32>
    tt.return %0 : tensor<4xf32>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @cast_truncf
  tt.func public @cast_truncf(%a: tensor<4xf32>) -> tensor<4xf16> {
    // CHECK-DAG: %[[MULTIPLIER:.*]] = arith.constant dense<230100407>
    // CHECK: %[[PAYLOAD:.*]] = tti.experimental_fpsan_embed
    // CHECK: %[[LOW:.*]] = arith.trunci %[[PAYLOAD]]
    // CHECK: %[[CANONICAL:.*]] = arith.extsi %[[LOW]]
    // CHECK: %[[RESIDUAL:.*]] = arith.xori %[[PAYLOAD]], %[[CANONICAL]]
    // CHECK: %[[PRODUCT:.*]] = arith.muli %[[RESIDUAL]], %[[MULTIPLIER]]
    // CHECK: %[[HIGH_WIDE:.*]] = arith.shrui %[[PRODUCT]]
    // CHECK: %[[HIGH:.*]] = arith.trunci %[[HIGH_WIDE]]
    // CHECK: %[[DIFFUSION:.*]] = arith.shrui %[[HIGH]]
    // CHECK: %[[MIXED:.*]] = arith.xori %[[HIGH]], %[[DIFFUSION]]
    // CHECK: %[[NARROWED:.*]] = arith.xori %[[LOW]], %[[MIXED]]
    // CHECK: tti.experimental_fpsan_unembed %[[NARROWED]]
    // CHECK-NOT: arith.truncf
    %0 = arith.truncf %a : tensor<4xf32> to tensor<4xf16>
    tt.return %0 : tensor<4xf16>
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @cast_fp_to_fp
  tt.func public @cast_fp_to_fp(%a: tensor<4xf8E4M3FN>) -> tensor<4xf16> {
    // CHECK: tti.experimental_fpsan_embed
    // CHECK: arith.extsi
    // CHECK-NOT: tt.fp_to_fp
    %0 = tt.fp_to_fp %a : tensor<4xf8E4M3FN> -> tensor<4xf16>
    tt.return %0 : tensor<4xf16>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @cast_fp4_to_fp
  tt.func public @cast_fp4_to_fp(%a: tensor<16x8xi8, #blocked>) -> tensor<16x16xf16, #blocked> {
    // CHECK: arith.andi
    // CHECK: arith.shrui
    // CHECK: tt.join
    // CHECK: tt.reshape
    // CHECK-NOT: tt.trans
    // CHECK-NOT: ttg.fp4_to_fp
    %0 = ttg.fp4_to_fp %a {axis = 1 : i32} : tensor<16x8xi8, #blocked> -> tensor<16x16xf16, #blocked>
    tt.return %0 : tensor<16x16xf16, #blocked>
  }
}

// -----

// CHECK-LABEL: @extern_unary_fallback
tt.func public @extern_unary_fallback(%a: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.xori
  // CHECK-NOT: tt.extern_elementwise
  %0 = tt.extern_elementwise %a {libname = "", libpath = "", pure = true, symbol = "__nv_tanf"} : (tensor<4xf32>) -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @extern_exp_known
tt.func public @extern_exp_known(%a: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK-DAG: arith.constant dense<648190581>
  // CHECK-DAG: arith.constant dense<1>
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.muli
  // CHECK-NOT: scf.for
  // CHECK-NOT: tt.extern_elementwise
  %0 = tt.extern_elementwise %a {libname = "", libpath = "", pure = true, symbol = "__nv_expf"} : (tensor<4xf32>) -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @extern_unary_known
tt.func public @extern_unary_known(%a: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.muli
  // CHECK: arith.xori
  // CHECK: arith.muli
  // CHECK-NOT: tt.extern_elementwise
  %0 = tt.extern_elementwise %a {libname = "", libpath = "", pure = true, symbol = "__nv_logf"} : (tensor<4xf32>) -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @extern_binary_fallback
tt.func public @extern_binary_fallback(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.addi
  // CHECK: arith.xori
  // CHECK-NOT: tt.extern_elementwise
  %0 = tt.extern_elementwise %a, %b {libname = "", libpath = "", pure = true, symbol = "__nv_atan2f"} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @extern_binary_known
tt.func public @extern_binary_known(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: tti.experimental_fpsan_embed
  // CHECK-NOT: arith.xori
  // CHECK: tti.experimental_fpsan_unembed
  // CHECK-NOT: tt.extern_elementwise
  %0 = tt.extern_elementwise %a, %b {libname = "", libpath = "", pure = true, symbol = "__nv_fdiv_rn"} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @extern_ternary_known
tt.func public @extern_ternary_known(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: %[[A:.*]] = tti.experimental_fpsan_embed
  // CHECK: %[[B:.*]] = tti.experimental_fpsan_embed
  // CHECK: %[[C:.*]] = tti.experimental_fpsan_embed
  // CHECK: %[[MUL:.*]] = arith.muli %[[A]], %[[B]]
  // CHECK: %[[SUM:.*]] = arith.addi %[[MUL]], %[[C]]
  // CHECK: tti.experimental_fpsan_unembed %[[SUM]]
  // CHECK-NOT: arith.xori
  // CHECK-NOT: tt.extern_elementwise
  %0 = tt.extern_elementwise %a, %b, %c {libname = "", libpath = "", pure = true, symbol = "__nv_fmaf"} : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @extern_ternary_fallback
tt.func public @extern_ternary_fallback(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.addi
  // CHECK: arith.xori
  // CHECK-NOT: tt.extern_elementwise
  %0 = tt.extern_elementwise %a, %b, %c {libname = "", libpath = "", pure = true, symbol = "__nv_norm3df"} : (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @extern_mixed
tt.func public @extern_mixed(%a: tensor<4xf32>, %b: tensor<4xi32>) -> tensor<4xf32> {
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.addi
  // CHECK: arith.xori
  // CHECK-NOT: tt.extern_elementwise
  %0 = tt.extern_elementwise %a, %b {libname = "", libpath = "", pure = true, symbol = "__nv_ldexpf"} : (tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @extern_tf32_rna
tt.func public @extern_tf32_rna(%a: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK-NOT: tt.extern_elementwise
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.xori
  // CHECK: tti.experimental_fpsan_unembed
  // CHECK-NOT: tt.extern_elementwise
  // CHECK: tt.return
  %result = tt.extern_elementwise %a {libname = "", libpath = "", pure = true, symbol = "llvm.nvvm.f2tf32.rna"} : (tensor<4xf32>) -> tensor<4xf32>
  tt.return %result : tensor<4xf32>
}

// -----

// CHECK-LABEL: @inline_asm_unary
tt.func public @inline_asm_unary(%a: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: arith.constant dense<-2010648817> : tensor<4xi32>
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.xori
  // CHECK-NOT: tt.elementwise_inline_asm
  %0 = tt.elementwise_inline_asm "ex2.approx.ftz.f32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = true} %a : tensor<4xf32> -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @inline_asm_unary_different_asm
tt.func public @inline_asm_unary_different_asm(%a: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: arith.constant dense<-88535098> : tensor<4xi32>
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.xori
  // CHECK-NOT: tt.elementwise_inline_asm
  %0 = tt.elementwise_inline_asm "cvt.rn.tf32.f32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = true} %a : tensor<4xf32> -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @inline_asm_ue8m0_to_bf16
tt.func public @inline_asm_ue8m0_to_bf16(%scale: tensor<4xi8>) -> tensor<4xbf16> {
  // CHECK: %[[TAG:.*]] = arith.constant dense<-23530> : tensor<4xi16>
  // CHECK: %[[SCALE:.*]] = arith.extsi %arg0 : tensor<4xi8> to tensor<4xi16>
  // CHECK: %[[PAYLOAD:.*]] = arith.xori %[[SCALE]], %[[TAG]] : tensor<4xi16>
  // CHECK: %[[RESULT:.*]] = tti.experimental_fpsan_unembed %[[PAYLOAD]]
  // CHECK-NOT: tt.elementwise_inline_asm
  // CHECK: tt.return %[[RESULT]]
  %decoded = tt.elementwise_inline_asm "cvt.rn.bf16x2.ue8m0x2 $0, $1;" {constraints = "=r,h", packed_element = 2 : i32, pure = true} %scale : tensor<4xi8> -> tensor<4xbf16>
  tt.return %decoded : tensor<4xbf16>
}

// -----

// CHECK-LABEL: @inline_asm_binary
tt.func public @inline_asm_binary(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: arith.constant dense<1604722435> : tensor<4xi32>
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.addi
  // CHECK: arith.xori
  // CHECK-NOT: tt.elementwise_inline_asm
  %0 = tt.elementwise_inline_asm "add.f32 $0, $1, $2;" {constraints = "=r,r,r", packed_element = 1 : i32, pure = true} %a, %b : tensor<4xf32>, tensor<4xf32> -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @inline_asm_mixed
tt.func public @inline_asm_mixed(%a: tensor<4xf32>, %b: tensor<4xi32>) -> tensor<4xf32> {
  // CHECK: arith.constant dense<1352527917> : tensor<4xi32>
  // CHECK: tti.experimental_fpsan_embed
  // CHECK: arith.addi
  // CHECK: arith.xori
  // CHECK-NOT: tt.elementwise_inline_asm
  %0 = tt.elementwise_inline_asm "shf.l.wrap.b32 $0, $1, $2, $2;" {constraints = "=r,r,r", packed_element = 1 : i32, pure = true} %a, %b : tensor<4xf32>, tensor<4xi32> -> tensor<4xf32>
  tt.return %0 : tensor<4xf32>
}

// -----

// CHECK-LABEL: @inline_asm_multi_result
tt.func public @inline_asm_multi_result(%a: tensor<4xi64>) -> (tensor<4xf32>, tensor<4xf32>) {
  // CHECK-DAG: arith.constant dense<2041845833> : tensor<4xi32>
  // CHECK-DAG: arith.constant dense<2041845832> : tensor<4xi32>
  // CHECK: arith.xori
  // CHECK: arith.xori
  // CHECK-NOT: tt.elementwise_inline_asm
  %0:2 = tt.elementwise_inline_asm "mov.b64 { $0, $1 }, $2;" {constraints = "=r,=r,l", packed_element = 1 : i32, pure = true} %a : tensor<4xi64> -> tensor<4xf32>, tensor<4xf32>
  tt.return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
}

//--- canonicalize.mlir

module {
  // CHECK-LABEL: @embed_mask
  tt.func public @embed_mask(%mask: tensor<4xi1>, %bits: tensor<4xi32>, %x: tensor<4xf32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %negzero = arith.constant dense<-0.0> : tensor<4xf32>
    %f = tti.experimental_fpsan_unembed %bits : (tensor<4xi32>) -> tensor<4xf32>
    // CHECK: %[[Z:.*]] = tti.experimental_fpsan_embed %{{.*}} : (tensor<4xf32>)
    // CHECK: arith.select %arg0, %arg1, %[[Z]] : tensor<4xi1>, tensor<4xi32>
    %a = arith.select %mask, %f, %negzero : tensor<4xi1>, tensor<4xf32>
    %ea = tti.experimental_fpsan_embed %a : (tensor<4xf32>) -> tensor<4xi32>
    // Keep a single mix when the other arm needs per-element work.
    // CHECK: %[[SEL:.*]] = arith.select %arg0, %arg2, {{.*}} : tensor<4xi1>, tensor<4xf32>
    // CHECK: tti.experimental_fpsan_embed %[[SEL]]
    %b = arith.select %mask, %x, %negzero : tensor<4xi1>, tensor<4xf32>
    %eb = tti.experimental_fpsan_embed %b : (tensor<4xf32>) -> tensor<4xi32>
    tt.return %ea, %eb : tensor<4xi32>, tensor<4xi32>
  }

  // CHECK-LABEL: @embed_compact_broadcast
  tt.func public @embed_compact_broadcast(%arg: tensor<1x32xf32>) -> tensor<64x32xi32> {
    // CHECK: %[[SMALL:.*]] = tti.experimental_fpsan_embed %arg0 : (tensor<1x32xf32>) -> tensor<1x32xi32>
    // CHECK-NEXT: tt.broadcast %[[SMALL]] : tensor<1x32xi32> -> tensor<64x32xi32>
    %b = tt.broadcast %arg : tensor<1x32xf32> -> tensor<64x32xf32>
    %e = tti.experimental_fpsan_embed %b : (tensor<64x32xf32>) -> tensor<64x32xi32>
    tt.return %e : tensor<64x32xi32>
  }

  // CHECK-LABEL: @fold_fpsan_embedding_roundtrips
  tt.func public @fold_fpsan_embedding_roundtrips(%arg0: tensor<4xi32>, %arg1: tensor<4xf32>) -> (tensor<4xi32>, tensor<4xf32>) {
    // CHECK-NOT: tti.experimental_fpsan
    // CHECK: tt.return %arg0, %arg1
    %0 = tti.experimental_fpsan_unembed %arg0 : (tensor<4xi32>) -> tensor<4xf32>
    %1 = tti.experimental_fpsan_embed %0 : (tensor<4xf32>) -> tensor<4xi32>
    %2 = tti.experimental_fpsan_embed %arg1 : (tensor<4xf32>) -> tensor<4xi32>
    %3 = tti.experimental_fpsan_unembed %2 : (tensor<4xi32>) -> tensor<4xf32>
    tt.return %1, %3 : tensor<4xi32>, tensor<4xf32>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @split_payload
  tt.func public @split_payload(%arg0: tensor<16x2xi32>) -> (tensor<16xi32>, tensor<16xf32>) {
    // CHECK: %[[L:.*]], %[[R:.*]] = tt.split %arg0 : tensor<16x2xi32> -> tensor<16xi32>
    // CHECK-NEXT: %[[RIGHT:.*]] = tti.experimental_fpsan_unembed %[[R]]
    // CHECK-NEXT: tt.return %[[L]], %[[RIGHT]]
    %x = tti.experimental_fpsan_unembed %arg0 : (tensor<16x2xi32>) -> tensor<16x2xf32>
    %left, %right = tt.split %x : tensor<16x2xf32> -> tensor<16xf32>
    %bits = tti.experimental_fpsan_embed %left : (tensor<16xf32>) -> tensor<16xi32>
    tt.return %bits, %right : tensor<16xi32>, tensor<16xf32>
  }

  // CHECK-LABEL: @push_unembed_through_views
  tt.func public @push_unembed_through_views(
      %arg0: tensor<16x16xi32, #blocked>,
      %arg1: tensor<2x4xi32>,
      %arg2: tensor<8xi32>,
      %arg3: tensor<1x4xi32>,
      %arg4: tensor<4xi32>) ->
      (tensor<16x16xf32, #blocked1>, tensor<4x2xf32>, tensor<2x4xf32>,
       tensor<2x4xf32>, tensor<1x4xf32>) {
    // CHECK: %[[CVT:.*]] = ttg.convert_layout %arg0 : tensor<16x16xi32, #blocked> -> tensor<16x16xi32, #blocked1>
    // CHECK: %[[CVT_OUT:.*]] = tti.experimental_fpsan_unembed %[[CVT]] : (tensor<16x16xi32, #blocked1>) -> tensor<16x16xf32, #blocked1>
    // CHECK: %[[TRANS:.*]] = tt.trans %arg1 {order = array<i32: 1, 0>} : tensor<2x4xi32> -> tensor<4x2xi32>
    // CHECK: %[[TRANS_OUT:.*]] = tti.experimental_fpsan_unembed %[[TRANS]] : (tensor<4x2xi32>) -> tensor<4x2xf32>
    // CHECK: %[[RESHAPE:.*]] = tt.reshape %arg2 : tensor<8xi32> -> tensor<2x4xi32>
    // CHECK: %[[RESHAPE_OUT:.*]] = tti.experimental_fpsan_unembed %[[RESHAPE]] : (tensor<2x4xi32>) -> tensor<2x4xf32>
    // CHECK: %[[BCAST:.*]] = tt.broadcast %arg3 : tensor<1x4xi32> -> tensor<2x4xi32>
    // CHECK: %[[BCAST_OUT:.*]] = tti.experimental_fpsan_unembed %[[BCAST]] : (tensor<2x4xi32>) -> tensor<2x4xf32>
    // CHECK: %[[EXPAND:.*]] = tt.expand_dims %arg4 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    // CHECK: %[[EXPAND_OUT:.*]] = tti.experimental_fpsan_unembed %[[EXPAND]] : (tensor<1x4xi32>) -> tensor<1x4xf32>
    %0 = tti.experimental_fpsan_unembed %arg0 : (tensor<16x16xi32, #blocked>) -> tensor<16x16xf32, #blocked>
    %1 = ttg.convert_layout %0 : tensor<16x16xf32, #blocked> -> tensor<16x16xf32, #blocked1>
    %2 = tti.experimental_fpsan_unembed %arg1 : (tensor<2x4xi32>) -> tensor<2x4xf32>
    %3 = tt.trans %2 {order = array<i32: 1, 0>} : tensor<2x4xf32> -> tensor<4x2xf32>
    %4 = tti.experimental_fpsan_unembed %arg2 : (tensor<8xi32>) -> tensor<8xf32>
    %5 = tt.reshape %4 : tensor<8xf32> -> tensor<2x4xf32>
    %6 = tti.experimental_fpsan_unembed %arg3 : (tensor<1x4xi32>) -> tensor<1x4xf32>
    %7 = tt.broadcast %6 : tensor<1x4xf32> -> tensor<2x4xf32>
    %8 = tti.experimental_fpsan_unembed %arg4 : (tensor<4xi32>) -> tensor<4xf32>
    %9 = tt.expand_dims %8 {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
    tt.return %1, %3, %5, %7, %9 : tensor<16x16xf32, #blocked1>, tensor<4x2xf32>,
                                          tensor<2x4xf32>, tensor<2x4xf32>, tensor<1x4xf32>
  }
}

//--- unsupported.mlir

module {
  tt.func public @dot_no_encoding(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // FPSANERR: error: 'tt.dot' op unsupported by fpsan
    %out = tt.dot %a, %b, %c : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
    tt.return %out : tensor<16x16xf32>
  }
}

//--- barrier-casts.mlir

// Each function checks cast(barrier(x)), barrier(cast(x)), and
// cast(barrier(widen(cast(x)))) on a payload with nonzero discarded bits.

// CHECK-LABEL: @barrier_cast_32_to_16
tt.func @barrier_cast_32_to_16() -> (i16, i16, i16) {
  // CHECK-DAG: %[[AFTER:.*]] = arith.constant 25440 : i16
  // CHECK-DAG: %[[BEFORE:.*]] = arith.constant -9870 : i16
  // CHECK-DAG: %[[ROUNDTRIP:.*]] = arith.constant -13583 : i16
  // CHECK: tt.return %[[AFTER]], %[[BEFORE]], %[[ROUNDTRIP]]
  %bits = arith.constant -1985229329 : i32
  %x = tti.experimental_fpsan_unembed %bits : (i32) -> f32
  %wide_barrier = tt.fpsan_barrier %x : f32
  %after = tt.fpsan_homomorphic_cast %wide_barrier : f32 -> f16
  %narrow = tt.fpsan_homomorphic_cast %x : f32 -> f16
  %before = tt.fpsan_barrier %narrow : f16
  %wide = arith.extf %narrow : f16 to f32
  %roundtrip_barrier = tt.fpsan_barrier %wide : f32
  %roundtrip = tt.fpsan_homomorphic_cast %roundtrip_barrier : f32 -> f16
  %a = tti.experimental_fpsan_embed %after : (f16) -> i16
  %b = tti.experimental_fpsan_embed %before : (f16) -> i16
  %c = tti.experimental_fpsan_embed %roundtrip : (f16) -> i16
  tt.return %a, %b, %c : i16, i16, i16
}

// -----

// CHECK-LABEL: @barrier_cast_64_to_32
tt.func @barrier_cast_64_to_32() -> (i32, i32, i32) {
  // CHECK-DAG: %[[AFTER:.*]] = arith.constant -1005981811 : i32
  // CHECK-DAG: %[[BEFORE:.*]] = arith.constant 1407673184 : i32
  // CHECK-DAG: %[[ROUNDTRIP:.*]] = arith.constant 1266292691 : i32
  // CHECK: tt.return %[[AFTER]], %[[BEFORE]], %[[ROUNDTRIP]]
  %bits = arith.constant 81985529216486895 : i64
  %x = tti.experimental_fpsan_unembed %bits : (i64) -> f64
  %wide_barrier = tt.fpsan_barrier %x : f64
  %after = tt.fpsan_homomorphic_cast %wide_barrier : f64 -> f32
  %narrow = tt.fpsan_homomorphic_cast %x : f64 -> f32
  %before = tt.fpsan_barrier %narrow : f32
  %wide = arith.extf %narrow : f32 to f64
  %roundtrip_barrier = tt.fpsan_barrier %wide : f64
  %roundtrip = tt.fpsan_homomorphic_cast %roundtrip_barrier : f64 -> f32
  %a = tti.experimental_fpsan_embed %after : (f32) -> i32
  %b = tti.experimental_fpsan_embed %before : (f32) -> i32
  %c = tti.experimental_fpsan_embed %roundtrip : (f32) -> i32
  tt.return %a, %b, %c : i32, i32, i32
}

// -----

// CHECK-LABEL: @barrier_cast_16_to_8
tt.func @barrier_cast_16_to_8() -> (i8, i8, i8) {
  // CHECK-DAG: %[[AFTER:.*]] = arith.constant 114 : i8
  // CHECK-DAG: %[[BEFORE:.*]] = arith.constant 79 : i8
  // CHECK-DAG: %[[ROUNDTRIP:.*]] = arith.constant -14 : i8
  // CHECK: tt.return %[[AFTER]], %[[BEFORE]], %[[ROUNDTRIP]]
  %bits = arith.constant -12817 : i16
  %x = tti.experimental_fpsan_unembed %bits : (i16) -> f16
  %wide_barrier = tt.fpsan_barrier %x : f16
  %after = tt.fpsan_homomorphic_cast %wide_barrier : f16 -> f8E5M2
  %narrow = tt.fpsan_homomorphic_cast %x : f16 -> f8E5M2
  %before = tt.fpsan_barrier %narrow : f8E5M2
  %wide = tt.fp_to_fp %narrow : f8E5M2 -> f16
  %roundtrip_barrier = tt.fpsan_barrier %wide : f16
  %roundtrip = tt.fpsan_homomorphic_cast %roundtrip_barrier : f16 -> f8E5M2
  %a = tti.experimental_fpsan_embed %after : (f8E5M2) -> i8
  %b = tti.experimental_fpsan_embed %before : (f8E5M2) -> i8
  %c = tti.experimental_fpsan_embed %roundtrip : (f8E5M2) -> i8
  tt.return %a, %b, %c : i8, i8, i8
}

// -----

// CHECK-LABEL: @barrier_cast_64_to_8
tt.func @barrier_cast_64_to_8() -> (i8, i8, i8) {
  // CHECK-DAG: %[[AFTER:.*]] = arith.constant -115 : i8
  // CHECK-DAG: %[[BEFORE:.*]] = arith.constant 79 : i8
  // CHECK-DAG: %[[ROUNDTRIP:.*]] = arith.constant 1 : i8
  // CHECK: tt.return %[[AFTER]], %[[BEFORE]], %[[ROUNDTRIP]]
  %bits = arith.constant 81985529216486895 : i64
  %x = tti.experimental_fpsan_unembed %bits : (i64) -> f64
  %wide_barrier = tt.fpsan_barrier %x : f64
  %after = tt.fpsan_homomorphic_cast %wide_barrier : f64 -> f8E5M2
  %narrow = tt.fpsan_homomorphic_cast %x : f64 -> f8E5M2
  %before = tt.fpsan_barrier %narrow : f8E5M2
  %wide = tt.fp_to_fp %narrow : f8E5M2 -> f64
  %roundtrip_barrier = tt.fpsan_barrier %wide : f64
  %roundtrip = tt.fpsan_homomorphic_cast %roundtrip_barrier : f64 -> f8E5M2
  %a = tti.experimental_fpsan_embed %after : (f8E5M2) -> i8
  %b = tti.experimental_fpsan_embed %before : (f8E5M2) -> i8
  %c = tti.experimental_fpsan_embed %roundtrip : (f8E5M2) -> i8
  tt.return %a, %b, %c : i8, i8, i8
}

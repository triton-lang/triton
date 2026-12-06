// RUN: triton-opt %s -split-input-file -allow-unregistered-dialect -triton-test-loop-peeling -canonicalize | FileCheck %s

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @simple_loop_i32
// CHECK: (%[[LB:.*]]: i32, %[[UB:.*]]: i32, %[[STEP:.*]]: i32) -> f32
// CHECK-DAG: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK: %[[COND:.*]] = arith.cmpi slt, %[[LB]], %[[UB]]
// CHECK: %[[DIST:.*]] = arith.subi %[[UB]], %[[LB]]
// CHECK: %[[MORE_THAN_ONE:.*]] = arith.cmpi ugt, %[[DIST]], %[[STEP]]
// CHECK: %[[SHORTEN:.*]] = arith.andi %[[COND]], %[[MORE_THAN_ONE]]
// CHECK: %[[CANDIDATE_UB:.*]] = arith.subi %[[UB]], %[[STEP]]
// CHECK: %[[NUB:.*]] = arith.select %[[SHORTEN]], %[[CANDIDATE_UB]], %[[LB]]
// CHECK: %[[FOR:.*]] = scf.for %[[IV:.*]] = %[[LB]] to %[[NUB]] step %[[STEP]]
// CHECK: scf.yield
// CHECK: %[[RANGE_M1:.*]] = arith.subi {{%.*}}, %[[ONE]]
// CHECK: %[[ITERS_M1:.*]] = arith.divui %[[RANGE_M1]], %[[STEP]]
// CHECK: %[[DELTA:.*]] = arith.muli %[[ITERS_M1]], %[[STEP]]
// CHECK: %[[LAST_IV:.*]] = arith.addi %[[DELTA]], %[[LB]]
// CHECK: %[[IF:.*]] = scf.if %[[COND]]
// CHECK:   %[[DEF:.*]] = "def"(%[[LAST_IV]]) : (i32) -> f32
// CHECK:   %[[RES:.*]] = arith.addf %[[FOR]], %[[DEF]] : f32
// CHECK:   scf.yield %[[RES]] : f32
// CHECK: else
// CHECK:   scf.yield %[[FOR]] : f32
// CHECK: tt.return %[[IF]] : f32
tt.func @simple_loop_i32(%lb : i32, %ub : i32, %step : i32) -> f32 {
  %init = arith.constant 0.00e+00 : f32
  %loop = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (f32) : i32 {
    %a = "def"(%iv) : (i32) -> f32
    %res = arith.addf %acc, %a : f32
    scf.yield %res : f32
  } {__test_peel_epilogue}

  tt.return %loop#0 : f32
}
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @simple_loop_i32
// CHECK: (%[[LB:.*]]: i32, %[[UB:.*]]: i32, %[[STEP:.*]]: i32) -> f32
// CHECK-DAG: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK: %[[COND:.*]] = arith.cmpi slt, %[[LB]], %[[UB]]
// CHECK: %[[DIST:.*]] = arith.subi %[[UB]], %[[LB]]
// CHECK: %[[MORE_THAN_ONE:.*]] = arith.cmpi ugt, %[[DIST]], %[[STEP]]
// CHECK: %[[SHORTEN:.*]] = arith.andi %[[COND]], %[[MORE_THAN_ONE]]
// CHECK: %[[CANDIDATE_UB:.*]] = arith.subi %[[UB]], %[[STEP]]
// CHECK: %[[NUB:.*]] = arith.select %[[SHORTEN]], %[[CANDIDATE_UB]], %[[LB]]
// CHECK: %[[FOR:.*]] = scf.for %[[IV:.*]] = %[[LB]] to %[[NUB]] step %[[STEP]]
// CHECK: scf.yield
// CHECK: %[[RANGE_M1:.*]] = arith.subi {{%.*}}, %[[ONE]]
// CHECK: %[[ITERS_M1:.*]] = arith.divui %[[RANGE_M1]], %[[STEP]]
// CHECK: %[[DELTA:.*]] = arith.muli %[[ITERS_M1]], %[[STEP]]
// CHECK: %[[LAST_IV:.*]] = arith.addi %[[DELTA]], %[[LB]]
// CHECK: %[[IF:.*]] = scf.if %[[COND]]
// CHECK:   %[[DEF:.*]] = "def"(%[[LAST_IV]]) : (i32) -> f32
// CHECK:   %[[RES:.*]] = arith.addf %[[FOR]], %[[DEF]] : f32
// CHECK:   scf.yield %[[RES]] : f32
// CHECK: else
// CHECK:   scf.yield %[[FOR]] : f32
// CHECK: tt.return %[[IF]] : f32
tt.func @simple_loop_i32(%lb : i32, %ub : i32, %step : i32) -> f32 {
  %init = arith.constant 0.00e+00 : f32
  %loop = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (f32) : i32 {
    %a = "def"(%iv) : (i32) -> f32
    %res = arith.addf %acc, %a : f32
    scf.yield %res : f32
  } {__test_peel_epilogue}

  tt.return %loop#0 : f32
}
}
// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @peel_i32_ub_step_underflow
// CHECK-NOT: scf.for
// CHECK: %[[EXPECTED:.*]] = arith.constant -2000000000 : i32
// CHECK: tt.return %[[EXPECTED]] : i32
// CHECK-NOT: scf.for
tt.func @peel_i32_ub_step_underflow() -> i32 {
  %lb = arith.constant -2000000000 : i32
  %ub = arith.constant -1800000000 : i32
  %step = arith.constant 500000000 : i32
  %zero = arith.constant 0 : i32
  %loop = scf.for %iv = %lb to %ub step %step iter_args(%acc = %zero) -> (i32) : i32 {
    %sum = arith.addi %acc, %iv : i32
    scf.yield %sum : i32
  } {__test_peel_epilogue}
  tt.return %loop#0 : i32
}
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @peel_i32_last_iv_overflow
// CHECK-DAG: %[[LAST_IV:.*]] = arith.constant 900000004 : i32
// CHECK: "def"(%[[LAST_IV]]) : (i32) -> i32
tt.func @peel_i32_last_iv_overflow() -> i32 {
  %lb = arith.constant -1500000000 : i32
  %ub = arith.constant 1500000000 : i32
  %step = arith.constant 600000001 : i32
  %zero = arith.constant 0 : i32
  %loop = scf.for %iv = %lb to %ub step %step iter_args(%acc = %zero) -> (i32) : i32 {
    %value = "def"(%iv) : (i32) -> i32
    %sum = arith.addi %acc, %value : i32
    scf.yield %sum : i32
  } {__test_peel_epilogue}
  tt.return %loop#0 : i32
}
}

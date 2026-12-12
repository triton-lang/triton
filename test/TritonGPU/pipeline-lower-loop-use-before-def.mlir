// RUN: not --crash triton-opt %s -allow-unregistered-dialect -tritongpu-test-pipeline-lower-loop 2>&1 | FileCheck %s

// A user in the same iteration scheduled one stage before the load it uses is
// an invalid schedule and must still be rejected. Only users that read the
// value through the loop-carried iter_arg run one iteration later (see
// @no_async_copy_for_loop_carried_use_in_earlier_stage in
// pipeline-lower-loop.mlir).

// CHECK: Op used before defined

#A = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
tt.func @same_iteration_use_in_earlier_stage(%lb : index, %ub : index, %step : index,
                 %a_ptr_init : tensor<128x32x!tt.ptr<f16>, #A> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[1, 16]> : tensor<2xi32>}) -> () {
  scf.for %iv = %lb to %ub step %step : index {
    %a = tt.load %a_ptr_init {loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x32x!tt.ptr<f16>, #A>
    "use"(%a) {loop.cluster = 1 : i32, loop.stage = 0 : i32} : (tensor<128x32xf16, #A>) -> ()
  } {tt.scheduled_max_stage = 1 : i32}
  tt.return
}
}

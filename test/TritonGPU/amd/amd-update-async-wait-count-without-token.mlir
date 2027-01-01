// The instruction counts in the comments describe CHECK, the knob-off path:
// UpdateAsyncWaitCount counts ordinary async instructions and rewrites
// ttg.async_wait to amdg.async_wait. STAGED preserves every ttg.async_wait
// commit-group count for LLVM's staged asyncmark lowering, while TDM waits
// lower to the same intrinsic counts in both modes.
// RUN: env TRITON_HIP_USE_STAGED_ASYNC_MARKS=0 triton-opt %s -split-input-file --tritonamdgpu-update-async-wait-count=gfx-arch=gfx1250 | FileCheck %s
// RUN: env TRITON_HIP_USE_STAGED_ASYNC_MARKS=1 triton-opt %s -split-input-file --tritonamdgpu-update-async-wait-count=gfx-arch=gfx1250 | FileCheck %s --check-prefix=STAGED

// The number in SSA symbolic names represents the number of generated async load operation at assembly level a ttg.async_copy_global_to_local will generate, which is counted by this pass.
// For example `ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst ..` will generate two global_load_async_to_lds_b128 assembly instruction

#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {

  // CHECK-LABEL: simple_waitcnt
  // STAGED-LABEL: simple_waitcnt
  tt.func public @simple_waitcnt(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    // Emit 1 instruction
    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    // Emits 2 instructions
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group

    // CHECK: amdg.async_wait {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {num = 0 : i32}
    ttg.async_wait {num = 0 : i32}
    // 1 outstanding commit group (2nd): 2 instructions
    // CHECK: amdg.async_wait {{.*}}num_inst = 2
    // STAGED: ttg.async_wait {num = 1 : i32}
    ttg.async_wait {num = 1 : i32}
    // 2 outstanding commit groups: 2 + 1 = 3 instructions
    // CHECK: amdg.async_wait {{.*}}num_inst = 3
    // STAGED: ttg.async_wait {num = 2 : i32}
    ttg.async_wait {num = 2 : i32}
    // Only 2 commit groups exist, stop at function boundary
    // CHECK: amdg.async_wait {{.*}}num_inst = 3
    // STAGED: ttg.async_wait {num = 3 : i32}
    ttg.async_wait {num = 3 : i32}

    tt.return
  }

  // CHECK-LABEL: simple_waitcnt_non_committed_async_ops
  // STAGED-LABEL: simple_waitcnt_non_committed_async_ops
  tt.func public @simple_waitcnt_non_committed_async_ops(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    // Emit 1 instruction
    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>

    // No commit groups found, walk to function boundary: 1 instruction
    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 0 : i32}
    ttg.async_wait {num = 0 : i32}
    // -1 means wait on all — immediate stop → conservative 0
    // CHECK: amdg.async_wait {{.*}}num_inst = 0
    // STAGED: ttg.async_wait {num = -1 : i32}
    ttg.async_wait {num = -1 : i32}

    tt.return
  }

  // CHECK-LABEL: wait_if_without_else
  // STAGED-LABEL: wait_if_without_else
  tt.func public @wait_if_without_else(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    // Ensure we look into then but also skip the if if no else is present

    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    scf.if %cond {
      ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      ttg.async_commit_group
    }
    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 1 : i32}
    ttg.async_wait {num = 1: i32}

    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    scf.if %cond {
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      ttg.async_commit_group
      scf.yield
    }
    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 1 : i32}
    ttg.async_wait {num = 1: i32}

    // CHECK: amdg.async_wait {{.*}}num_inst = 3
    // STAGED: ttg.async_wait {num = 2 : i32}
    ttg.async_wait {num = 2: i32}


    tt.return
  }

  // CHECK-LABEL wait_if_with_else
  // STAGED-LABEL wait_if_with_else
  tt.func public @wait_if_with_else(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    scf.if %cond {
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      scf.yield
    } else {
      ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      scf.yield
    }
    ttg.async_commit_group
    // Ensure we use the branch with less instructions (then)
    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 1 : i32}
    ttg.async_wait {num = 1: i32}
    // Check we do not loop in an if but instead continue upwards
    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 2 : i32}
    ttg.async_wait {num = 2: i32}

    scf.if %cond {
      ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      scf.yield
    } else {
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      scf.yield
    }
    ttg.async_commit_group
    // Ensure we use the branch with less instructions (else)
    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 1 : i32}
    ttg.async_wait {num = 1: i32}

    tt.return
  }

  // CHECK-LABEL: check_wait_nested_ifs
  // STAGED-LABEL: check_wait_nested_ifs
  tt.func public @check_wait_nested_ifs(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {
    scf.if %cond {
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      scf.if %cond {
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
        scf.yield
      } else {
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
        scf.yield
      }
      ttg.async_commit_group
      scf.yield
    } else {
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      scf.if %cond {
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
        scf.yield
      } else {
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
        scf.yield
      }
      ttg.async_commit_group
      scf.yield
    }
    // The shortest path (else->then) contains 2 async ops -> instruction count 2
    // CHECK: amdg.async_wait {{.*}}num_inst = 2
    // STAGED: ttg.async_wait {num = 1 : i32}
    ttg.async_wait {num = 1: i32}

    tt.return
  }

  //CHECK-LABEL: for_without_async_ops
  //STAGED-LABEL: for_without_async_ops
  tt.func public @for_without_async_ops(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32

    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group

    scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 iter_args() -> () : i32 {
      // CHECK: amdg.async_wait {{.*}}num_inst = 1
      // STAGED: ttg.async_wait {num = 1 : i32}
      ttg.async_wait {num = 1: i32}
      scf.yield
    }
    // CHECK: amdg.async_wait {{.*}}num_inst = 1
    // STAGED: ttg.async_wait {num = 1 : i32}
    ttg.async_wait {num = 1: i32}

    tt.return
  }

  //CHECK-LABEL: for_with_async_ops
  //STAGED-LABEL: for_with_async_ops
  tt.func public @for_with_async_ops(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32

    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    // 3 outstanding commit groups, each ptr2Inst emits 2 instr → 6
    // CHECK: amdg.async_wait {{.*}}num_inst = 6
    // STAGED: ttg.async_wait {num = 3 : i32}
    ttg.async_wait {num = 3: i32}

    scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 : i32 {
      // The minimum it waits are 3 loop iteration with 1 instructions per iteration. Note the prologue would lead to 6
      // CHECK: amdg.async_wait {{.*}}num_inst = 3
      // STAGED: ttg.async_wait {num = 3 : i32}
      ttg.async_wait {num = 3: i32}
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      ttg.async_commit_group
      scf.yield
    }
    // The minimum it waits are 3 loop iteration with 1 instructions per iteration. Note the prologue would lead to 6
    // CHECK: amdg.async_wait {{.*}}num_inst = 3
    // STAGED: ttg.async_wait {num = 3 : i32}
    ttg.async_wait {num = 3: i32}

    tt.return
  }

  //CHECK-LABEL: for_nested_control_flow
  //STAGED-LABEL: for_nested_control_flow
  tt.func public @for_nested_control_flow(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32

    // Prologue: 2 instructions per commit group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group

    // The loop has 3 commits group which produce 2,1,1 (in program order) async instructions
    scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 : i32 {
      // 2 full loop iterations => 8
      // CHECK: amdg.async_wait {{.*}}num_inst = 8
      // STAGED: ttg.async_wait {num = 6 : i32}
      ttg.async_wait {num = 6: i32}

      ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      ttg.async_commit_group

      // Wait on 1 full loop iteration (4) + the commit group above (2)
      // CHECK: amdg.async_wait {{.*}}num_inst = 6
      // STAGED: ttg.async_wait {num = 4 : i32}
      ttg.async_wait {num = 4: i32}

      scf.if %cond {
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      } else {
        ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      }
      ttg.async_commit_group

      scf.if %cond {
        ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      } else {
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      }
      ttg.async_commit_group

      // Wait on 1 full loop iteration (4) + the commit group above (1)
      // CHECK: amdg.async_wait {{.*}}num_inst = 5
      // STAGED: ttg.async_wait {num = 4 : i32}
      ttg.async_wait {num = 4: i32}

      scf.yield
    }
    // 2 Full loop iterations (2 * 4)
    // CHECK: amdg.async_wait {{.*}}num_inst = 8
    // STAGED: ttg.async_wait {num = 6 : i32}
    ttg.async_wait {num = 6: i32}

    tt.return
  }

  // CHECK-LABEL: while_without_async_ops
  // STAGED-LABEL: while_without_async_ops
  tt.func public @while_without_async_ops(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32

    // Check we are not getting stuck in loops with no async ops
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    %69 = scf.while (%arg10 = %cond) : (i1) -> (i1) {
      // CHECK: amdg.async_wait {{.*}}num_inst = 2
      // STAGED: ttg.async_wait {num = 1 : i32}
      ttg.async_wait {num = 1: i32}
      scf.condition(%arg10) %arg10 : i1
    } do {
    ^bb0(%arg12: i1):
      // CHECK: amdg.async_wait {{.*}}num_inst = 2
      // STAGED: ttg.async_wait {num = 1 : i32}
      ttg.async_wait {num = 1: i32}
      scf.yield %arg12 : i1
    }
    // CHECK: amdg.async_wait {{.*}}num_inst = 2
    // STAGED: ttg.async_wait {num = 1 : i32}
    ttg.async_wait {num = 1: i32}

    tt.return
  }

  // CHECK-LABEL: while_async_op_in_before_block
  // STAGED-LABEL: while_async_op_in_before_block
  tt.func public @while_async_op_in_before_block(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {

    // Check we are following control flow and count inside the before block
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    // CHECK: amdg.async_wait {{.*}}num_inst = 6
    // STAGED: ttg.async_wait {num = 3 : i32}
    ttg.async_wait {num = 3: i32}

    %70 = scf.while (%arg10 = %cond) : (i1) -> (i1) {
      // Count before block 3 times
      // CHECK: amdg.async_wait {{.*}}num_inst = 3
      // STAGED: ttg.async_wait {num = 3 : i32}
      ttg.async_wait {num = 3: i32}
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      ttg.async_commit_group
      scf.condition(%arg10) %arg10 : i1
    } do {
    ^bb0(%arg12: i1):
      // Count before block 3 times
      // CHECK: amdg.async_wait {{.*}}num_inst = 3
      // STAGED: ttg.async_wait {num = 3 : i32}
      ttg.async_wait {num = 3: i32}
      scf.yield %arg12 : i1
    }
    // Count before block 3 times
    // CHECK: amdg.async_wait {{.*}}num_inst = 3
    // STAGED: ttg.async_wait {num = 3 : i32}
    ttg.async_wait {num = 3: i32}

    tt.return
  }

  // CHECK-LABEL: while_async_op_in_after_block
  // STAGED-LABEL: while_async_op_in_after_block
  tt.func public @while_async_op_in_after_block(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {

    // Check we are following control flow and count inside the after block
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    // CHECK: amdg.async_wait {{.*}}num_inst = 6
    // STAGED: ttg.async_wait {num = 3 : i32}
    ttg.async_wait {num = 3: i32}

    %71 = scf.while (%arg10 = %cond) : (i1) -> (i1) {
      // Count after block 3 times
      // CHECK: amdg.async_wait {{.*}}num_inst = 3
      // STAGED: ttg.async_wait {num = 3 : i32}
      ttg.async_wait {num = 3: i32}
      scf.condition(%arg10) %arg10 : i1
    } do {
    ^bb0(%arg12: i1):
      ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
      ttg.async_commit_group
      // Count after block 4 times
      // CHECK: amdg.async_wait {{.*}}num_inst = 4
      // STAGED: ttg.async_wait {num = 4 : i32}
      ttg.async_wait {num = 4: i32} // 4 because we moved the wait after the next prefetch
      scf.yield %arg12 : i1
    }
    // Count after block 3 times
    // CHECK: amdg.async_wait {{.*}}num_inst = 3
    // STAGED: ttg.async_wait {num = 3 : i32}
    ttg.async_wait {num = 3: i32}

    tt.return
  }

  //CHECK-LABEL: nested_loops_and_if
  //STAGED-LABEL: nested_loops_and_if
  tt.func public @nested_loops_and_if(
        %cond: i1,
        %arg0: i32,
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked>  {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {

    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32

    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
    ttg.async_commit_group
    // CHECK: amdg.async_wait {{.*}}num_inst = 6
    // STAGED: ttg.async_wait {num = 6 : i32}
    ttg.async_wait {num = 6: i32}

    %70 = scf.while (%arg10 = %cond) : (i1) -> (i1) {
      // Escape while and count prologue = 6
      // CHECK: amdg.async_wait {{.*}}num_inst = 6
      // STAGED: ttg.async_wait {num = 6 : i32}
      ttg.async_wait {num = 6: i32}
      ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      ttg.async_commit_group
      // 2 Instructions
      scf.condition(%arg10) %arg10 : i1
    } do {
    ^bb0(%arg12: i1):
      // 1 commit group in Before-block + 5 commits groups in prologue = 7
      // CHECK: amdg.async_wait {{.*}}num_inst = 7
      // STAGED: ttg.async_wait {num = 6 : i32}
      ttg.async_wait {num = 6: i32}
      ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
      ttg.async_commit_group
      // 2 Instructions

      scf.for %arg14 = %c0_i32 to %arg0 step %c1_i32 : i32 {
        ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
        // 2 Instructions
        ttg.async_commit_group
        // 1 commit group(2) to escape for, 1 commits group(2) in rest of while after block, 1 commit group (2) in while before block and 3 commits group in prologue = 9
        // CHECK: amdg.async_wait {{.*}}num_inst = 9
        // STAGED: ttg.async_wait {num = 6 : i32}
        ttg.async_wait {num = 6: i32}

        scf.if %cond {
          ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
          ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>

          // Same as above but we also have to count the 2 async_copies above = 9+3
          // CHECK: amdg.async_wait {{.*}}num_inst = 12
          // STAGED: ttg.async_wait {num = 6 : i32}
          ttg.async_wait {num = 6: i32}
        } else {
          ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
        }
        // 2 Instructions (else)
        ttg.async_commit_group

        scf.if %cond {
          ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
          ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
          // 3 Instructions
          ttg.async_commit_group
          // 1 commit group (3) in this block, 2 commits group in the rest of the for body (2+2), 1 commits group(2) in rest of while after block, 1 commit group (2) in while before block, 1 commit group (1) in epilogue = 12
          // CHECK: amdg.async_wait {{.*}}num_inst = 12
          // STAGED: ttg.async_wait {num = 6 : i32}
          ttg.async_wait {num = 6: i32}
        }
        // Same as above but skips the if (first commit group(3)) and instead counts one more in the prologue (1) = 10
        // CHECK: amdg.async_wait {{.*}}num_inst = 10
        // STAGED: ttg.async_wait {num = 6 : i32}
        ttg.async_wait {num = 6: i32}
        scf.for %arg15 = %c0_i32 to %arg0 step %c1_i32 : i32 {
          ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
          // 1 Instruction
          ttg.async_commit_group
          ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
          // 2 Instructions
          ttg.async_commit_group
          // Just staying in the loop is the lowest path (3 per iteration and we do 3 iterations)
          // CHECK: amdg.async_wait {{.*}}num_inst = 9
          // STAGED: ttg.async_wait {num = 6 : i32}
          ttg.async_wait {num = 6: i32}
          scf.yield
        }
        // Just stay in the inner loop for the lowest path
        // CHECK: amdg.async_wait {{.*}}num_inst = 9
        // STAGED: ttg.async_wait {num = 6 : i32}
        ttg.async_wait {num = 6: i32}
        scf.yield
      }
      scf.yield %arg12 : i1
    }
    // While before-body (2) + 5 prologue groups = 7
    // CHECK: amdg.async_wait {{.*}}num_inst = 7
    // STAGED: ttg.async_wait {num = 6 : i32}
    ttg.async_wait {num = 6: i32}

    tt.return
  }

  // CHECK-LABEL: async_wait_with_execute_regions
  // STAGED-LABEL: async_wait_with_execute_regions
  tt.func public @async_wait_with_execute_regions(
        %memDesc1Inst: !ttg.memdesc<64x16xf16, #shared, #smem, mutable>,
        %ptr1Inst: tensor<64x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>},
        %memDesc2Inst: !ttg.memdesc<128x16xf16, #shared, #smem, mutable>,
        %ptr2Inst: tensor<128x16x!tt.ptr<f16>, #blocked> {tt.divisibility = dense<[16, 16]> : tensor<2xi32>, tt.contiguity = dense<[16, 16]> : tensor<2xi32>}) {

    scf.execute_region {
      scf.execute_region {
        // Emits 1 instruction
        ttg.async_copy_global_to_local %ptr1Inst, %memDesc1Inst : tensor<64x16x!tt.ptr<f16>, #blocked> -> <64x16xf16, #shared, #smem, mutable>
        ttg.async_commit_group
        scf.yield
      } {triton.warp_pipeline.stage = "stage0"}

      scf.execute_region {
        // Emits 2 instructions
        ttg.async_copy_global_to_local %ptr2Inst, %memDesc2Inst : tensor<128x16x!tt.ptr<f16>, #blocked> -> <128x16xf16, #shared, #smem, mutable>
        ttg.async_commit_group

        scf.yield
      } {triton.warp_pipeline.stage = "stage1"}

      // Wait for both execute regions
      // CHECK: amdg.async_wait {{.*}}num_inst = 3
      // STAGED: ttg.async_wait {num = 2 : i32}
      ttg.async_wait {num = 2 : i32}

      // Check that we only traverse each execute region once
      // CHECK: amdg.async_wait {{.*}}num_inst = 3
      // STAGED: ttg.async_wait {num = 6 : i32}
      ttg.async_wait {num = 6 : i32}

      // Wait only for the second execute region
      // CHECK: amdg.async_wait {{.*}}num_inst = 2
      // STAGED: ttg.async_wait {num = 1 : i32}
      ttg.async_wait {num = 1 : i32}

      scf.yield
    }

    // Wait for both nested execute regions
    // CHECK: amdg.async_wait {{.*}}num_inst = 3
    // STAGED: ttg.async_wait {num = 2 : i32}
    ttg.async_wait {num = 2 : i32}

    tt.return
  }

}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#idx_i32_parent = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#idx_i16_parent = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_gather_scatter_multiple_instructions
  // STAGED-LABEL: tdm_gather_scatter_multiple_instructions
  tt.func public @tdm_gather_scatter_multiple_instructions(
    %memDesc: !ttg.memdesc<256x128xf16, #shared, #smem, mutable>,
    %tensorDesc: !tt.tensordesc<64x128xf16>,
    %row_indices_i32: tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_i32_parent}>>,
    %row_indices_i16: tensor<256xi16, #ttg.slice<{dim = 0, parent = #idx_i16_parent}>>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32

    %memDesc_i32 = ttg.memdesc_subslice %memDesc [0, 0] : !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128>

    // Gather with i32 indices: sizePerThread=16, 4 warps, maxPerInstr=8 => 2 instructions
    amdg.async_tdm_gather %tensorDesc[%row_indices_i32] to %memDesc_i32 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_i32_parent}>>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128> -> !tt.tensordesc<64x128xf16>
    // Scatter with i32 indices: 2 instructions
    amdg.async_tdm_scatter %tensorDesc[%row_indices_i32] from %memDesc_i32 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #idx_i32_parent}>>, !ttg.memdesc<64x128xf16, #shared, #smem, mutable, 256x128> -> !tt.tensordesc<64x128xf16>
    // Gather with i16 indices: sizePerThread=64, 4 warps, maxPerInstr=16 => 4 instructions
    amdg.async_tdm_gather %tensorDesc[%row_indices_i16] to %memDesc : tensor<256xi16, #ttg.slice<{dim = 0, parent = #idx_i16_parent}>>, !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    // Scatter with i16 indices: 4 instructions
    amdg.async_tdm_scatter %tensorDesc[%row_indices_i16] from %memDesc : tensor<256xi16, #ttg.slice<{dim = 0, parent = #idx_i16_parent}>>, !ttg.memdesc<256x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>

    // i32 ops emit 2 instructions each, i16 ops emit 4 each => total 12 instructions
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 0
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 0
    amdg.async_tdm_wait {num = 0 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 4
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 4
    amdg.async_tdm_wait {num = 1 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 8
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 8
    amdg.async_tdm_wait {num = 2 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 10
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 10
    amdg.async_tdm_wait {num = 3 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 12
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 12
    amdg.async_tdm_wait {num = 4 : i32}

    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: tdm_load_store_single_instruction
  // STAGED-LABEL: tdm_load_store_single_instruction
  tt.func public @tdm_load_store_single_instruction(
    %memDesc: !ttg.memdesc<64x128xf16, #shared, #smem, mutable>,
    %tensorDesc: !tt.tensordesc<64x128xf16>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32

    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<64x128xf16> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable>
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc : !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>
    %1 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<64x128xf16> -> !ttg.memdesc<64x128xf16, #shared, #smem, mutable>
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc : !ttg.memdesc<64x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<64x128xf16>

    // CHECK: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 0 : i32, ttg.num_tdm_ops
    amdg.async_tdm_wait {num = 0 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {count = 1 : i32, may_complete_global_writes = false
    // STAGED: amdg.async_tdm_intrinsic_wait {count = 1 : i32, may_complete_global_writes = false
    amdg.async_tdm_wait {num = 1 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 2
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 2
    amdg.async_tdm_wait {num = 2 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 3
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 3
    amdg.async_tdm_wait {num = 3 : i32}
    // CHECK: amdg.async_tdm_intrinsic_wait {{.*}}count = 4
    // STAGED: amdg.async_tdm_intrinsic_wait {{.*}}count = 4
    amdg.async_tdm_wait {num = 4 : i32}

    tt.return
  }
}

// RUN: triton-opt %s -split-input-file -tritoninstrument-global-sanitizer --convert-scf-to-cf --allocate-amdgpu-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s
// RUN: triton-opt %s -split-input-file -tritoninstrument-global-sanitizer --convert-scf-to-cf --allocate-amdgpu-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx1250 | FileCheck %s --check-prefix=NO-NV

// No NVIDIA-only constructs anywhere in the output.  The only inline asm is
// empty (it keeps global_smem allocated).
// NO-NV-NOT: nvg.
// NO-NV-NOT: llvm.inline_asm {{.*}} operand_attrs = [] "{{[^"]}}

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // Runtime argument buffers are private-memory allocas in the entry block,
  // and global_smem stays referenced without other LDS uses.
  // CHECK-LABEL: llvm.func @load_store
  // CHECK: [[BUF:%[a-zA-Z0-9_.]+]] = llvm.alloca %{{.*}} x !llvm.struct<(array<1 x i64>, array<1 x i8>)> : (i32) -> !llvm.ptr<5>
  // CHECK: [[SMEM:%[a-zA-Z0-9_.]+]] = llvm.mlir.addressof @global_smem
  // CHECK: [[SMEM_INT:%[a-zA-Z0-9_.]+]] = llvm.ptrtoint [[SMEM]]
  // CHECK: llvm.inline_asm has_side_effects {{.*}} "", "s" [[SMEM_INT]]
  // CHECK: llvm.call @__triton_gsan_init(
  // CHECK: llvm.call @__triton_gsan_load_tensor(
  // CHECK: [[GENERIC:%[a-zA-Z0-9_.]+]] = llvm.addrspacecast [[BUF]] : !llvm.ptr<5> to !llvm.ptr
  // CHECK: llvm.call @__triton_gsan_store_tensor(%{{.*}}, [[GENERIC]],
  // CHECK: llvm.call @__triton_gsan_kernel_exit(
  tt.func public @load_store(%ptrs: tensor<128x!tt.ptr<f32>, #blocked>, %mask: tensor<128xi1, #blocked>,
                      %other: tensor<128xf32, #blocked>, %vals: tensor<128xf32, #blocked>) {
    %loaded = tt.load %ptrs, %mask, %other : tensor<128x!tt.ptr<f32>, #blocked>
    tt.store %ptrs, %vals, %mask : tensor<128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // Begin, the user RMW, and end run one lane at a time over a ballot of
  // masked lanes; the zero-seeded carried value is the RMW result.
  // CHECK-LABEL: llvm.func @atomic_rmw
  // CHECK: [[MASK:%[a-zA-Z0-9_.]+]] = llvm.extractvalue %arg2[0]
  // CHECK: [[SEED:%[a-zA-Z0-9_.]+]] = llvm.mlir.zero : i32
  // CHECK: llvm.br ^[[HEADER:[a-zA-Z0-9_.]+]]([[MASK]], [[SEED]] : i1, i32)
  // CHECK: ^[[HEADER]](%[[PENDING:[a-zA-Z0-9_.]+]]: i1
  // CHECK: [[BALLOT:%[a-zA-Z0-9_.]+]] = rocdl.ballot %[[PENDING]] : i32
  // CHECK: llvm.cond_br %{{.*}}, ^{{[a-zA-Z0-9_.]+}}, ^[[EXIT:[a-zA-Z0-9_.]+]](
  // CHECK: "llvm.intr.cttz"([[BALLOT]])
  // CHECK: llvm.cond_br %{{.*}}, ^[[CRIT:[a-zA-Z0-9_.]+]], ^[[HEADER]](
  // CHECK: ^[[CRIT]]:
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar(
  // CHECK: [[OLD:%[a-zA-Z0-9_.]+]] = llvm.atomicrmw add %{{.*}}, %{{.*}} syncscope("agent") release
  // CHECK: ^{{[a-zA-Z0-9_.]+}}([[MERGED:%[a-zA-Z0-9_.]+]]: i32):
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar(
  // CHECK: [[DONE:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(false) : i1
  // CHECK: llvm.br ^[[HEADER]]([[DONE]], [[MERGED]] : i1, i32)
  // CHECK: ^[[EXIT]]([[RESULT:%[a-zA-Z0-9_.]+]]: i32):
  // CHECK: llvm.insertvalue [[RESULT]]
  tt.func public @atomic_rmw(%ptrs: tensor<128x!tt.ptr<i32>, #blocked>, %vals: tensor<128xi32, #blocked>, %mask: tensor<128xi1, #blocked>) {
    %0 = tt.atomic_rmw add, release, gpu, %ptrs, %vals, %mask : (tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // Float max/min RMWs lower to LLVM's floating-point atomics.
  // CHECK-LABEL: llvm.func @atomic_rmw_float_max_min
  tt.func public @atomic_rmw_float_max_min(%ptrs: tensor<128x!tt.ptr<f32>, #blocked>, %vals: tensor<128xf32, #blocked>, %mask: tensor<128xi1, #blocked>) {
    // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar(
    // CHECK: llvm.atomicrmw fmax %{{.*}}, %{{.*}} syncscope("agent") monotonic {{.*}}: !llvm.ptr<1>, f32
    %0 = tt.atomic_rmw max, relaxed, gpu, %ptrs, %vals, %mask : (tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xf32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xf32, #blocked>
    // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar(
    // CHECK: llvm.atomicrmw fmin %{{.*}}, %{{.*}} syncscope("agent") monotonic {{.*}}: !llvm.ptr<1>, f32
    %1 = tt.atomic_rmw min, relaxed, gpu, %ptrs, %vals, %mask : (tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xf32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xf32, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // Float CAS is performed on the integer bits (LLVM cmpxchg needs an integer
  // type). A failed CAS still reads, so acquire is kept on failure.
  // CHECK-LABEL: llvm.func @atomic_cas
  // CHECK: rocdl.ballot
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar(
  // CHECK: [[PAIR:%[a-zA-Z0-9_.]+]] = llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} syncscope("workgroup") acq_rel acquire
  // CHECK: llvm.extractvalue [[PAIR]][0]
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar(
  tt.func public @atomic_cas(%ptr: !tt.ptr<f32>, %cmp: f32, %val: f32) {
    %0 = tt.atomic_cas acq_rel, cta, %ptr, %cmp, %val : (!tt.ptr<f32>, f32, f32) -> f32
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // A masked GSan CAS (from an AMD buffer CAS, whose out-of-bounds lanes the
  // hardware suppresses) runs the check and the CAS only in lanes whose mask
  // is set: only they start pending.
  // CHECK-LABEL: llvm.func @masked_atomic_cas
  // CHECK: [[MASK:%[a-zA-Z0-9_.]+]] = llvm.extractvalue %arg3[0]
  // CHECK: llvm.br ^{{[a-zA-Z0-9_.]+}}([[MASK]],
  // CHECK: llvm.cmpxchg
  tt.func public @masked_atomic_cas(%ptrs: tensor<128x!tt.ptr<i32>, #blocked>, %cmp: tensor<128xi32, #blocked>, %vals: tensor<128xi32, #blocked>, %mask: tensor<128xi1, #blocked>) {
    %0 = tti.experimental_gsan_atomic_cas acq_rel, gpu, %ptrs, %cmp, %vals, %mask : (tensor<128x!tt.ptr<i32>, #blocked>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // Atomic load, store, and poll checks also hold runtime locks between begin
  // and end, so each is lane-serialized with the user access inside.
  // CHECK-LABEL: llvm.func @atomic_load_store_poll
  // CHECK: rocdl.ballot
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar(
  // CHECK: llvm.load %{{.*}} atomic syncscope("agent") monotonic
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar(
  // CHECK: rocdl.ballot
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar(
  // CHECK: llvm.store %{{.*}}, %{{.*}} atomic syncscope("agent") monotonic
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar(
  // CHECK: rocdl.ballot
  // CHECK: llvm.call @__triton_gsan_atomic_begin_scalar(
  // CHECK: llvm.call @__triton_gsan_atomic_end_scalar(
  tt.func public @atomic_load_store_poll(%ptr: !tt.ptr<i32>, %out: !tt.ptr<i32>, %flag: !tt.ptr<i32>, %mask: i1) {
    %loaded = tt.atomic_load acquire, gpu, %ptr, %mask : (!tt.ptr<i32>, i1) -> i32
    tt.atomic_store release, gpu, %out, %loaded, %mask : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %matched = tt.atomic_poll acquire, gpu, %flag, %c1 : !tt.ptr<i32>, i32 -> i1
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // A check inside a loop still allocates its buffer in the entry block;
  // a dynamic alloca would re-grow the private stack every iteration.
  // CHECK-LABEL: llvm.func @load_in_loop
  // CHECK-NOT: ^bb
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(array<1 x i64>, array<1 x i8>)> : (i32) -> !llvm.ptr<5>
  // CHECK: ^bb
  // CHECK: llvm.call @__triton_gsan_load_tensor(
  tt.func public @load_in_loop(%ptrs: tensor<128x!tt.ptr<f32>, #blocked>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    scf.for %i = %c0 to %n step %c1 : i32 {
      %loaded = tt.load %ptrs : tensor<128x!tt.ptr<f32>, #blocked>
    }
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // Every thread calls init and exit with the workgroup's thread count, since
  // the runtime's s_barriers need every wave.
  // CHECK-LABEL: llvm.func @cooperative_init_exit
  // CHECK-NOT: llvm.cond_br
  // CHECK: [[INIT_THREADS:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(128 : i32)
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.call @__triton_gsan_init({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %{{[^,]+}}, [[INIT_THREADS]],
  // CHECK-NOT: llvm.cond_br
  // CHECK: [[EXIT_THREADS:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(128 : i32)
  // CHECK-NOT: llvm.cond_br
  // CHECK: llvm.call @__triton_gsan_kernel_exit({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %{{[^,]+}}, [[EXIT_THREADS]],
  // CHECK: llvm.return
  tt.func public @cooperative_init_exit() {
    tt.return
  }
}

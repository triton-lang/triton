// RUN: triton-opt %s -split-input-file -tritoninstrument-global-sanitizer=cluster-sync-orders-memory=false --convert-scf-to-cf --allocate-amdgpu-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 | FileCheck %s
// RUN: triton-opt %s -split-input-file -tritoninstrument-global-sanitizer=cluster-sync-orders-memory=false --convert-scf-to-cf --allocate-amdgpu-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 | FileCheck %s --check-prefix=NO-NV

// No NVIDIA-only constructs anywhere in the output.  The only inline asm is
// empty (it keeps global_smem allocated).
// NO-NV-NOT: nvg.
// NO-NV-NOT: llvm.inline_asm {{.*}} operand_attrs = [] "{{[^"]}}

// The lowering is target-generic, so wave64 gfx950 covers it here even though
// GSan runs only on gfx1250.

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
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
  tt.func public @load_store(%ptrs: tensor<256x!tt.ptr<f32>, #blocked>, %mask: tensor<256xi1, #blocked>,
                      %other: tensor<256xf32, #blocked>, %vals: tensor<256xf32, #blocked>) {
    %loaded = tt.load %ptrs, %mask, %other : tensor<256x!tt.ptr<f32>, #blocked>
    tt.store %ptrs, %vals, %mask : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Begin, the user RMW, and end run one lane at a time over a ballot of
  // masked lanes; the zero-seeded carried value is the RMW result.
  // CHECK-LABEL: llvm.func @atomic_rmw
  // CHECK: [[MASK:%[a-zA-Z0-9_.]+]] = llvm.extractvalue %arg2[0]
  // CHECK: [[SEED:%[a-zA-Z0-9_.]+]] = llvm.mlir.zero : i32
  // CHECK: llvm.br ^[[HEADER:[a-zA-Z0-9_.]+]]([[MASK]], [[SEED]] : i1, i32)
  // CHECK: ^[[HEADER]](%[[PENDING:[a-zA-Z0-9_.]+]]: i1
  // CHECK: [[BALLOT:%[a-zA-Z0-9_.]+]] = rocdl.ballot %[[PENDING]] : i64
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
  tt.func public @atomic_rmw(%ptrs: tensor<256x!tt.ptr<i32>, #blocked>, %vals: tensor<256xi32, #blocked>, %mask: tensor<256xi1, #blocked>) {
    %0 = tt.atomic_rmw add, release, gpu, %ptrs, %vals, %mask : (tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>, tensor<256xi1, #blocked>) -> tensor<256xi32, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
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

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // A masked GSan CAS (from an AMD buffer CAS, whose out-of-bounds lanes the
  // hardware suppresses) runs the check and the CAS only in lanes whose mask
  // is set: only they start pending.
  // CHECK-LABEL: llvm.func @masked_atomic_cas
  // CHECK: [[MASK:%[a-zA-Z0-9_.]+]] = llvm.extractvalue %arg3[0]
  // CHECK: llvm.br ^{{[a-zA-Z0-9_.]+}}([[MASK]],
  // CHECK: llvm.cmpxchg
  tt.func public @masked_atomic_cas(%ptrs: tensor<256x!tt.ptr<i32>, #blocked>, %cmp: tensor<256xi32, #blocked>, %vals: tensor<256xi32, #blocked>, %mask: tensor<256xi1, #blocked>) {
    %0 = tti.experimental_gsan_atomic_cas acq_rel, gpu, %ptrs, %cmp, %vals, %mask : (tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>, tensor<256xi32, #blocked>, tensor<256xi1, #blocked>) -> tensor<256xi32, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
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

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // A check inside a loop still allocates its buffer in the entry block;
  // a dynamic alloca would re-grow the private stack every iteration.
  // CHECK-LABEL: llvm.func @load_in_loop
  // CHECK-NOT: ^bb
  // CHECK: llvm.alloca %{{.*}} x !llvm.struct<(array<1 x i64>, array<1 x i8>)> : (i32) -> !llvm.ptr<5>
  // CHECK: ^bb
  // CHECK: llvm.call @__triton_gsan_load_tensor(
  tt.func public @load_in_loop(%ptrs: tensor<256x!tt.ptr<f32>, #blocked>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    scf.for %i = %c0 to %n step %c1 : i32 {
      %loaded = tt.load %ptrs : tensor<256x!tt.ptr<f32>, #blocked>
    }
    tt.return
  }
}

// -----

// Native AMD descriptors, including host arguments, are passed to the runtime
// by value through private memory.
#shared = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 128]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @tdm_descriptor_checks(
  // CHECK-SAME: [[DESC:%[a-zA-Z0-9_]+]]: !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)>
  // CHECK: [[DESC_BUFFER:%[a-zA-Z0-9_]+]] = llvm.alloca {{.*}} x !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)> : (i32) -> !llvm.ptr<5>
  // CHECK: [[GENERIC:%[a-zA-Z0-9_]+]] = llvm.addrspacecast [[DESC_BUFFER]] : !llvm.ptr<5> to !llvm.ptr
  // CHECK: llvm.store [[DESC]], [[GENERIC]]
  // CHECK: llvm.call @__triton_gsan_load_tensor_desc({{%[^,]+}}, [[GENERIC]],
  tt.func public @tdm_descriptor_checks(%desc: !tt.tensordesc<128x128xf16, #shared>) {
    %zero = arith.constant 0 : i32
    tti.experimental_gsan_tensordesc_access %desc[%zero, %zero], false : !tt.tensordesc<128x128xf16, #shared>
    tt.return
  }
}

// -----

// TDM tile extents are unsigned 16-bit; 32768 must survive.
#shared = #ttg.padded_shared<[128:+4] {order = [0], shape = [32768]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @tdm_unsigned_block_extent(
  // CHECK: [[EXTENT:%[a-zA-Z0-9_]+]] = llvm.mlir.constant(-32768 : i16)
  // CHECK: llvm.store [[EXTENT]],
  // CHECK: llvm.call @__triton_gsan_load_tensor_desc(
  tt.func public @tdm_unsigned_block_extent(%desc: !tt.tensordesc<32768xi8, #shared>) {
    %zero = arith.constant 0 : i32
    tti.experimental_gsan_tensordesc_access %desc[%zero], false : !tt.tensordesc<32768xi8, #shared>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#parent = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 64], warpsPerCTA = [1, 4], order = [1, 0]}>
#idx = #ttg.slice<{dim = 1, parent = #parent}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @tdm_indexed_descriptor_checks(
  // CHECK-SAME: [[DESC:%[a-zA-Z0-9_]+]]: !llvm.struct
  // CHECK: [[BUFFER:%[a-zA-Z0-9_]+]] = llvm.alloca {{.*}} x !llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)> : (i32) -> !llvm.ptr<5>
  // CHECK: [[GENERIC:%[a-zA-Z0-9_]+]] = llvm.addrspacecast [[BUFFER]] : !llvm.ptr<5> to !llvm.ptr
  // CHECK: llvm.store [[DESC]], [[GENERIC]]
  // CHECK: llvm.call @__triton_gsan_load_indexed_tensor_desc({{%[^,]+}}, [[GENERIC]],
  tt.func public @tdm_indexed_descriptor_checks(%desc: !tt.tensordesc<16x64xi32, #shared>, %indices: tensor<16xi32, #idx>) {
    %zero = arith.constant 0 : i32
    tti.experimental_gsan_indexed_tensordesc_access %desc[%indices, %zero], false : !tt.tensordesc<16x64xi32, #shared>, tensor<16xi32, #idx>
    tt.return
  }
}

// -----

// Replicated gfx1250 loads must check all recipient CTAs. A raw cluster
// rendezvous must not add a NVIDIA cluster clock synchronization call.
#replicated = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: llvm.func @gfx1250_replicated_load
  // CHECK-NOT: llvm.amdgcn.cluster.workgroup.id
  // CHECK: llvm.call @__triton_gsan_load_tensor(
  // CHECK-NOT: llvm.call @__triton_gsan_cluster_barrier_sync
  // CHECK: llvm.return
  tt.func public @gfx1250_replicated_load(%ptrs: tensor<128x!tt.ptr<f32>, #replicated>) {
    %v = tt.load %ptrs : tensor<128x!tt.ptr<f32>, #replicated>
    amdg.cluster_barrier_arrive
    amdg.cluster_barrier_wait
    tt.return
  }
}

// -----

module attributes {"ttg.instrumentation_mode" = "gsan", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // Only thread 0 calls init and exit, with gsan::kLeaderOnlyBarrierId (-1);
  // the block barriers stay in the IR around the calls.
  // CHECK-LABEL: llvm.func @leader_only_init_exit
  // CHECK: rocdl.workitem.id.x
  // CHECK: [[IS_LEADER:%[a-zA-Z0-9_.]+]] = llvm.icmp "eq"
  // CHECK-NEXT: [[ZERO:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(0 : i32)
  // CHECK-NEXT: [[ONE:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(1 : i32)
  // CHECK-NEXT: [[NO_BARRIER:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(-1 : i32)
  // CHECK-NEXT: llvm.cond_br [[IS_LEADER]], ^[[INIT:[a-zA-Z0-9_.]+]], ^[[AFTER_INIT:[a-zA-Z0-9_.]+]]
  // CHECK: ^[[INIT]]:
  // CHECK-NEXT: llvm.call @__triton_gsan_init({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, [[ZERO]], [[ONE]], [[NO_BARRIER]],
  // CHECK: ^[[AFTER_INIT]]:
  // CHECK-NEXT: llvm.fence
  // CHECK-NEXT: rocdl.s.barrier
  // CHECK: rocdl.s.barrier
  // CHECK: [[IS_EXIT_LEADER:%[a-zA-Z0-9_.]+]] = llvm.icmp "eq"
  // CHECK-NEXT: [[EXIT_ZERO:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(0 : i32)
  // CHECK-NEXT: [[EXIT_ONE:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(1 : i32)
  // CHECK-NEXT: [[EXIT_NO_BARRIER:%[a-zA-Z0-9_.]+]] = llvm.mlir.constant(-1 : i32)
  // CHECK-NEXT: llvm.cond_br [[IS_EXIT_LEADER]], ^[[EXIT:[a-zA-Z0-9_.]+]], ^[[AFTER_EXIT:[a-zA-Z0-9_.]+]]
  // CHECK: ^[[EXIT]]:
  // CHECK-NEXT: llvm.call @__triton_gsan_kernel_exit({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, [[EXIT_ZERO]], [[EXIT_ONE]], [[EXIT_NO_BARRIER]],
  // CHECK: ^[[AFTER_EXIT]]:
  // CHECK-NEXT: llvm.fence
  // CHECK-NEXT: rocdl.s.barrier
  // CHECK-NOT: llvm.call @__triton_gsan_
  // CHECK: llvm.return
  tt.func public @leader_only_init_exit() {
    tt.return
  }
}

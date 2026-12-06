// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --triton-amdgpu-membar="gfx-arch=gfx1250" | FileCheck %s

// 64 elements over 4 warps of 32 lanes: warps 2 and 3 replicate warps 0 and 1.
#rep = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // In-place update: every replica loads, only the owner stores.
  // CHECK-LABEL: @replicated_load_then_store
  // CHECK: amdg.buffer_load
  // CHECK-NEXT: arith.addf
  // CHECK-NEXT: ttg.barrier global_read
  // CHECK-NEXT: amdg.buffer_store
  tt.func public @replicated_load_then_store(%p: !tt.ptr<f32>) {
    %offs = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rep>
    %one = arith.constant dense<1.0> : tensor<64xf32, #rep>
    %x = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    %y = arith.addf %x, %one : tensor<64xf32, #rep>
    amdg.buffer_store %y, %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    tt.return
  }

  // A scalar is held by every warp.
  // CHECK-LABEL: @scalar_load_then_store
  // CHECK: tt.load
  // CHECK-NEXT: ttg.barrier global_read
  // CHECK-NEXT: tt.store
  tt.func public @scalar_load_then_store(%p: !tt.ptr<i32>) {
    %x = tt.load %p : !tt.ptr<i32>
    tt.store %p, %x : !tt.ptr<i32>
    tt.return
  }

  // The barrier of the first store covers the second; the loop's back edge
  // brings the next iteration's load around to the store again.
  // CHECK-LABEL: @loop
  // CHECK: amdg.buffer_load
  // CHECK: ttg.barrier global_read
  // CHECK-NEXT: amdg.buffer_store
  // CHECK-NOT: ttg.barrier
  // CHECK: amdg.buffer_store
  // CHECK-NOT: ttg.barrier
  // CHECK: tt.return
  tt.func public @loop(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offs = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rep>
    scf.for %i = %c0 to %n step %c1 : i32 {
      %x = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
      amdg.buffer_store %x, %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
      amdg.buffer_store %x, %q[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    }
    tt.return
  }

  // A pipelined loop: the prefetch for the next iteration is only carried to
  // it, so the barrier goes before the prefetch and waits for the previous
  // iteration's load, not for the prefetch.
  // CHECK-LABEL: @pipelined
  // CHECK: ^bb2:
  // CHECK-NEXT: ttg.barrier global_read
  // CHECK-NEXT: amdg.buffer_load
  // CHECK-NEXT: amdg.buffer_store
  // CHECK: ^bb3:
  // CHECK-NEXT: ttg.barrier global_read
  // CHECK-NEXT: amdg.buffer_store
  tt.func public @pipelined(%p: !tt.ptr<f32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %offs = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rep>
    %x0 = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    %last = scf.for %i = %c0 to %n step %c1 iter_args(%x = %x0) -> (tensor<64xf32, #rep>) : i32 {
      %next = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
      amdg.buffer_store %x, %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
      scf.yield %next : tensor<64xf32, #rep>
    }
    amdg.buffer_store %last, %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    tt.return
  }

  // An atomic reads in its owner and broadcasts the result: no replica loads.
  // CHECK-LABEL: @atomic_then_store
  // CHECK-NOT: ttg.barrier
  // CHECK: tt.return
  tt.func public @atomic_then_store(%p: !tt.ptr<i32>, %v: tensor<64xi32, #rep>) {
    %offs = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rep>
    %x = amdg.buffer_atomic_rmw add, acq_rel, gpu, %v, %p[%offs] : !tt.ptr<i32> -> tensor<64xi32, #rep>
    amdg.buffer_store %x, %p[%offs] : !tt.ptr<i32> -> tensor<64xi32, #rep>
    tt.return
  }
}

// -----

// 128 elements over 4 warps of 32 lanes: no replication, no barrier.
#full = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @not_replicated
  // CHECK-NOT: ttg.barrier
  // CHECK: tt.return
  tt.func public @not_replicated(%p: !tt.ptr<f32>) {
    %offs = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #full>
    %x = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<128xf32, #full>
    amdg.buffer_store %x, %p[%offs] : !tt.ptr<f32> -> tensor<128xf32, #full>
    %y = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<128xf32, #full>
    amdg.buffer_store %y, %p[%offs] : !tt.ptr<f32> -> tensor<128xf32, #full>
    tt.return
  }
}

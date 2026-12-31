// RUN: triton-opt %s -split-input-file -tritonamdgpu-gsan-instrument -verify-diagnostics | FileCheck %s

// Operations GSan instruments (here or in the shared GSan pass), assertions,
// printing, and building a buffer descriptor are accepted.

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#copy = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @supported
  tt.func @supported(%ptr: !tt.ptr<f32>, %ptrs: tensor<128x!tt.ptr<f32>, #blocked>, %iptr: !tt.ptr<i32>, %n: i32, %offsets: tensor<128xi32, #blocked>, %value: tensor<128xi32, #blocked>, %cmp: i1) {
    %v = tt.load %ptrs : tensor<128x!tt.ptr<f32>, #blocked>
    tt.store %ptrs, %v : tensor<128x!tt.ptr<f32>, #blocked>
    %c1 = arith.constant 1.0 : f32
    %true = arith.constant true
    %false = arith.constant false
    %0 = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %c1, %true : (!tt.ptr<f32>, f32, i1) -> f32
    %c0_i32 = arith.constant 0 : i32
    %1 = tt.atomic_cas acquire, gpu, %iptr, %c0_i32, %c0_i32 : (!tt.ptr<i32>, i32, i32) -> i32
    %2 = tt.atomic_load acquire, gpu, %iptr : (!tt.ptr<i32>) -> i32
    tt.atomic_store release, gpu, %iptr, %2, %false : !tt.ptr<i32>
    %timeout = arith.constant 100 : i64
    %matched = tt.atomic_poll acquire, gpu, %iptr, %c0_i32 timeout %timeout : !tt.ptr<i32>, i32 -> i1
    tt.print ": " {hex = false, isSigned = array<i32: 0>} : %1 : i32
    tt.assert %cmp, "cond must be true " : i1

    %desc = amdg.make_buffer_desc %iptr, %n : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %3 = amdg.buffer_load %desc[%offsets] : !amdg.buffer_desc<i32> -> tensor<128xi32, #blocked>
    amdg.buffer_store %3, %iptr[%offsets] : !tt.ptr<i32> -> tensor<128xi32, #blocked>
    %4 = amdg.buffer_atomic_rmw add, acq_rel, gpu, %value, %iptr[%offsets] : !tt.ptr<i32> -> tensor<128xi32, #blocked>
    %5 = amdg.buffer_atomic_cas acq_rel, gpu, %3, %4, %iptr[%offsets] : !tt.ptr<i32> -> tensor<128xi32, #blocked>
    %6 = amdg.buffer_atomic_load acquire, gpu, %desc[%offsets] : !amdg.buffer_desc<i32> -> tensor<128xi32, #blocked>
    amdg.buffer_atomic_store release, gpu, %6, %desc[%offsets] : !amdg.buffer_desc<i32> -> tensor<128xi32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @supported_copies
  tt.func @supported_copies(%ptrs: tensor<4x64x!tt.ptr<f32>, #copy>, %buffer: !ttg.memdesc<4x64xf32, #shared, #smem, mutable>) {
    %0 = ttg.async_copy_global_to_local %ptrs, %buffer : tensor<4x64x!tt.ptr<f32>, #copy> -> <4x64xf32, #shared, #smem, mutable>
    %1 = amdg.async_copy_local_to_global %buffer, %ptrs : !ttg.memdesc<4x64xf32, #shared, #smem, mutable> -> tensor<4x64x!tt.ptr<f32>, #copy>
    tt.return
  }

  // Operations with unspecified memory effects are not errors (e.g. sleep
  // loops use non-pure inline assembly), but their accesses are not checked.
  // CHECK-LABEL: @impure_inline_asm
  tt.func @impure_inline_asm(%x: tensor<128xi32, #blocked>) {
    // expected-warning@+1 {{GSan cannot see memory accesses of 'tt.elementwise_inline_asm'}}
    %0 = tt.elementwise_inline_asm "s_sleep 1" {constraints = "=v,v", packed_element = 1 : i32, pure = false} %x : tensor<128xi32, #blocked> -> tensor<128xi32, #blocked>
    tt.return
  }
}

// -----

// Other global-memory operations would escape race detection.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @unchecked_global_access(%desc: !tt.tensordesc<32x64xf16>, %i: i32, %ptr: !llvm.ptr<1>, %mask: i1, %other: f32) {
    // expected-error@+1 {{GSan on AMD cannot check global-memory operation 'tt.descriptor_load'}}
    %0 = tt.descriptor_load %desc[%i, %i] : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #blocked>
    // expected-error@+1 {{GSan on AMD cannot check global-memory operation 'amdg.masked_load'}}
    %v = amdg.masked_load %ptr, %mask, %other : (!llvm.ptr<1>, i1, f32) -> f32
    // expected-error@+1 {{GSan on AMD cannot check global-memory operation 'amdg.masked_store'}}
    amdg.masked_store %ptr, %v, %mask : !llvm.ptr<1>, f32, i1
    tt.return
  }
}

// -----

// Warp pipelining and local barriers are accepted. Each CTA remains one
// participant, and global accesses stay checked at issue time.

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#parent = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#idx = #ttg.slice<{dim = 1, parent = #parent}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @gfx1250_local_sync
  // CHECK: tti.experimental_gsan_tensordesc_access
  // CHECK: amdg.async_tdm_copy_global_to_local {{.*}}, barrier =
  tt.func @gfx1250_local_sync(%desc: !tt.tensordesc<16x64xi32, #shared>, %buf: !ttg.memdesc<16x64xi32, #shared, #smem, mutable>, %indices: tensor<16xi32, #idx>, %bar: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %phase: i32, %ptr: !tt.ptr<f32>, %pred: i1) {
    %loaded = amdg.async_tdm_copy_global_to_local %desc into %buf, barrier = %bar : !tt.tensordesc<16x64xi32, #shared>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<16x64xi32, #shared, #smem, mutable>
    %stored = amdg.async_tdm_copy_local_to_global %desc from %buf, barrier = %bar : !ttg.memdesc<16x64xi32, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !tt.tensordesc<16x64xi32, #shared>
    %gather = amdg.async_tdm_gather %desc[%indices] to %buf, barrier = %bar : tensor<16xi32, #idx>, !ttg.memdesc<16x64xi32, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !tt.tensordesc<16x64xi32, #shared>
    %scatter = amdg.async_tdm_scatter %desc[%indices] from %buf, barrier = %bar : tensor<16xi32, #idx>, !ttg.memdesc<16x64xi32, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !tt.tensordesc<16x64xi32, #shared>
    amdg.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    amdg.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %prior = amdg.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable> -> i32
    amdg.cond_barrier %pred
    %v = arith.constant 0.0 : f32
    scf.execute_region {
      tt.store %ptr, %v : !tt.ptr<f32>
      scf.yield
    } {triton.warp_pipeline.stage = "stage0"}
    tt.return
  }
}

// -----

// Warp specialization is not supported.

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  tt.func @warp_specialize() {
    // expected-error@+1 {{GSan on AMD does not support warp specialization}}
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4>}
    default {
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

// gfx1250 execution-only cluster rendezvous passes through without importing
// NVIDIA cluster memory ordering or dropping global access checks.
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @gfx1250_cluster_execution
  // CHECK: amdg.cluster_barrier_arrive
  // CHECK: amdg.cluster_barrier_wait
  tt.func @gfx1250_cluster_execution() {
    amdg.cluster_barrier_arrive
    amdg.cluster_barrier_wait
    tt.return
  }
}

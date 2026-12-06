// RUN: triton-opt %s --convert-scf-to-cf --triton-amdgpu-membar="gfx-arch=gfx1250 ptr-args-disjoint=true" | FileCheck %s
// RUN: triton-opt %s --convert-scf-to-cf --triton-amdgpu-membar="gfx-arch=gfx1250" | FileCheck %s --check-prefix=MAYOVERLAP

// With disjoint pointer arguments, only a write through the argument a
// replicated load read from (or through a pointer not traced to an argument)
// needs the barrier.
#rep = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @other_argument
  // CHECK-NOT: ttg.barrier
  // CHECK: tt.return
  // MAYOVERLAP-LABEL: @other_argument
  // MAYOVERLAP: ttg.barrier global_read
  tt.func public @other_argument(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %offs = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rep>
    %x = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    amdg.buffer_store %x, %q[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    tt.return
  }

  // The write through %p waits for the load through %p, though a write through
  // %q comes first.
  // CHECK-LABEL: @same_argument
  // CHECK: amdg.buffer_load %arg0
  // CHECK-NEXT: amdg.buffer_store %{{.*}}, %arg1
  // CHECK-NEXT: ttg.barrier global_read
  // CHECK-NEXT: amdg.buffer_store %{{.*}}, %arg0
  tt.func public @same_argument(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %offs = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rep>
    %x = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    amdg.buffer_store %x, %q[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    amdg.buffer_store %x, %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    tt.return
  }

  // A pointer loaded from memory may point anywhere.
  // CHECK-LABEL: @loaded_pointer
  // CHECK: ttg.barrier global_read
  // CHECK-NEXT: tt.store
  tt.func public @loaded_pointer(%p: !tt.ptr<f32>, %pp: !tt.ptr<i64>) {
    %offs = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #rep>
    %x = amdg.buffer_load %p[%offs] : !tt.ptr<f32> -> tensor<64xf32, #rep>
    %i = tt.load %pp : !tt.ptr<i64>
    %q = tt.int_to_ptr %i : i64 -> !tt.ptr<f32>
    %qs = tt.splat %q : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #rep>
    %qo = tt.addptr %qs, %offs : tensor<64x!tt.ptr<f32>, #rep>, tensor<64xi32, #rep>
    tt.store %qo, %x : tensor<64x!tt.ptr<f32>, #rep>
    tt.return
  }
}

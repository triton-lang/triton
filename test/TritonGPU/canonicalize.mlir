// RUN: triton-opt %s -split-input-file -canonicalize -allow-unregistered-dialect | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32} {
// A false copy mask still fills shared memory with the other value.
// CHECK-LABEL: @false_async_copy_keeps_fill
// CHECK: %[[TOKEN:.*]] = ttg.async_copy_global_to_local
// CHECK-NEXT: tt.return %[[TOKEN]] : !ttg.async.token
tt.func @false_async_copy_keeps_fill(%ptr: tensor<128x!tt.ptr<f32>, #blocked>, %mem: !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>) -> !ttg.async.token {
  %false = arith.constant dense<false> : tensor<128xi1, #blocked>
  %zero = arith.constant dense<0.0> : tensor<128xf32, #blocked>
  %token = ttg.async_copy_global_to_local %ptr, %mem mask %false other %zero : tensor<128x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
  tt.return %token : !ttg.async.token
}

// CHECK-LABEL: @true_async_copy_mask
// CHECK-SAME: (%[[PTR:[^:]+]]: {{.*}}, %[[MEM:[^:]+]]:
// CHECK: %[[TOKEN:.*]] = ttg.async_copy_global_to_local %[[PTR]], %[[MEM]] {contiguity = 4 : i32} :
// CHECK-NEXT: tt.return %[[TOKEN]] : !ttg.async.token
tt.func @true_async_copy_mask(%ptr: tensor<128x!tt.ptr<f32>, #blocked>, %mem: !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>) -> !ttg.async.token {
  %true = arith.constant dense<true> : tensor<128xi1, #blocked>
  %zero = arith.constant dense<0.0> : tensor<128xf32, #blocked>
  %token = ttg.async_copy_global_to_local %ptr, %mem mask %true other %zero {contiguity = 4 : i32} : tensor<128x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<128xf32, #shared, #ttg.shared_memory, mutable>
  tt.return %token : !ttg.async.token
}

// CHECK-LABEL: @fold_shared_atomic_mask
// CHECK-NOT: arith.constant
// CHECK: ttg.local_atomic_scatter_rmw add, {{.*}}], %{{[^, ]+}} {axis = 0 : i32}
// CHECK: ttg.local_atomic_scatter_rmw add, {{.*}}], %{{[^, ]+}}, %{{[^, ]+}} {axis = 0 : i32}
tt.func @fold_shared_atomic_mask(%dst: !ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable>, %idx: tensor<128xi32, #blocked>, %val: tensor<128xi32, #blocked>, %mask: tensor<128xi1, #blocked>) {
  %true = arith.constant dense<true> : tensor<128xi1, #blocked>
  %0 = ttg.local_atomic_scatter_rmw add, %dst[%idx], %val, %true {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked>
  %1 = ttg.local_atomic_scatter_rmw add, %dst[%idx], %val, %mask {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked>
  tt.return
}
}

// -----


// CHECK-LABEL: @test_canonicalize_convert_view
// CHECK-SAME: (%[[ARG:.+]]: tensor<64x64xf32
//       CHECK:   %[[C:.+]] = ttg.convert_layout %[[ARG]]
//       CHECK:   %[[V:.+]] = tt.reshape %[[C]]
//       CHECK:   tt.return %[[V]]
#blocked0 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.linear<{register = [[2048], [8], [16], [32]], lane = [[64], [128], [1], [2], [4]], warp = [[256], [512], [1024]], block = []}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [0, 1]}>

module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32, "ttg.target" = "cuda:80"} {
tt.func @test_canonicalize_convert_view(%arg0: tensor<64x64xf32, #blocked0>) -> tensor<4096xf32, #blocked1> {
    %c = ttg.convert_layout %arg0 : tensor<64x64xf32, #blocked0> -> tensor<64x64xf32, #blocked2>
    %r = tt.reshape %c : tensor<64x64xf32, #blocked2> -> tensor<4096xf32, #blocked1>
    tt.return %r : tensor<4096xf32, #blocked1>
}
}  // end module

// -----

// test that the convert doesn't get combined with view if the resulting operations
// is an expensive view which would require moving data across threads.
// CHECK-LABEL: @test_canonicalize_convert_expensive_view
// CHECK-SAME: (%[[ARG:.+]]: tensor<256x16xf32
//       CHECK:   %[[C:.+]] = ttg.convert_layout %[[ARG]]
//       CHECK:   %[[V:.+]] = tt.reshape %[[C]]
//       CHECK:   tt.return %[[V]]
#blocked0 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.linear<{register = [[1], [2], [4], [8]], lane = [[16], [32], [64], [128], [256]], warp = [[512], [1024], [2048]], block = []}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [8, 1], order = [0, 1]}>
module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32, "ttg.target" = "cuda:80"} {
tt.func @test_canonicalize_convert_expensive_view(%arg0: tensor<256x16xf32, #blocked0>) -> tensor<4096xf32, #blocked1> {
    %c = ttg.convert_layout %arg0 : tensor<256x16xf32, #blocked0> -> tensor<256x16xf32, #blocked2>
    %r = tt.reshape %c : tensor<256x16xf32, #blocked2> -> tensor<4096xf32, #blocked1>
    tt.return %r : tensor<4096xf32, #blocked1>
}
}  // end module

// -----

// test that the convert doesn't get combined with view if the resulting operations
// is an expensive view which would require moving data across threads.
// CHECK-LABEL: @test_canonicalize_convert_expensive_view
// CHECK-SAME: (%[[ARG:.+]]: tensor<2xf32
//       CHECK:   %[[C:.+]] = ttg.convert_layout %[[ARG]]
//       CHECK:   tt.return %[[C]]
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80"} {
  tt.func @test_canonicalize_convert_expensive_view2(%arg0: tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked}>>) -> tensor<2xf32, #blocked1> {
    %c = ttg.convert_layout %arg0 : tensor<2xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<2xf32, #blocked1>
    %r = tt.reshape %c : tensor<2xf32, #blocked1> -> tensor<2xf32, #blocked1>
    tt.return %r : tensor<2xf32, #blocked1>
  }
}

// -----

// Retain the conversion when the reshape has an efficient layout.
// CHECK-LABEL: @test_canonicalize_convert_view
// CHECK-SAME: (%[[ARG:.+]]: tensor<64x64xf32
//       CHECK:   %[[C:.+]] = ttg.convert_layout %[[ARG]]
//       CHECK:   %[[V:.+]] = tt.reshape %[[C]]
//       CHECK:   tt.return %[[V]]
#blocked0 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.linear<{register = [[2048], [8], [16], [32]], lane = [[64], [128], [1], [2], [4]], warp = [[256], [512], [1024]], block = []}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [0, 1]}>

module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32, "ttg.target" = "cuda:80"} {
tt.func @test_canonicalize_convert_view(%arg0: tensor<64x64xf32, #blocked0>) -> tensor<4096xf32, #blocked1> {
    %c = ttg.convert_layout %arg0 : tensor<64x64xf32, #blocked0> -> tensor<64x64xf32, #blocked2>
    %r = tt.reshape %c efficient_layout : tensor<64x64xf32, #blocked2> -> tensor<4096xf32, #blocked1>
    tt.return %r : tensor<4096xf32, #blocked1>
}
}  // end module

// -----

// CHECK-LABEL: @test_canonicalize_convert_histogram
// CHECK-SAME: (%[[SRC:.+]]: tensor<256xi32
// CHECK-SAME: %[[MASK:.+]]: tensor<256xi1
//       CHECK:   %[[M:.+]] = ttg.convert_layout %[[MASK]]
//       CHECK:   %[[V:.+]] = tt.histogram %[[SRC]], %[[M]]
//   CHECK-NOT:   ttg.convert_layout
//       CHECK:   tt.return %[[V]]
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.target" = "cuda:80"} {
tt.func @test_canonicalize_convert_histogram(%arg0: tensor<256xi32, #blocked1>, %arg1: tensor<256xi1, #blocked2>) -> tensor<512xi32, #blocked2> {
    %0 = ttg.convert_layout %arg0 : tensor<256xi32, #blocked1> -> tensor<256xi32, #blocked>
    %1 = ttg.convert_layout %arg1 : tensor<256xi1, #blocked2> -> tensor<256xi1, #blocked>
    %2 = tt.histogram %0, %1 : tensor<256xi32, #blocked> -> tensor<512xi32, #blocked>
    %3 = ttg.convert_layout %2 : tensor<512xi32, #blocked> -> tensor<512xi32, #blocked2>
    tt.return %3 : tensor<512xi32, #blocked2>
}
}  // end module

// -----

// CHECK-LABEL: @test_canonicalize_convert_local_load
// CHECK-NOT:   ttg.barrier local
// CHECK: %[[V:.+]] = ttg.local_load {{.*}} token %arg0
// CHECK-NEXT:  ttg.barrier local
// CHECK-NEXT: tt.return %[[V]]

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.compute-capability" = 80} {
tt.func @test_canonicalize_convert_local_load(%arg0: !ttg.async.token) -> tensor<256xi32, #blocked1> {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<256xi32, #shared, #smem, mutable>
    %1 = ttg.local_load %0 token %arg0: !ttg.memdesc<256xi32, #shared, #smem, mutable> -> tensor<256xi32, #blocked>
    ttg.barrier local
    %2 = ttg.convert_layout %1 : tensor<256xi32, #blocked> -> tensor<256xi32, #blocked1>
    tt.return %2 : tensor<256xi32, #blocked1>
}
}  // end module

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 2], order = [0, 1]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0], [0, 32]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
// CHECK-LABEL: test_canonicalize_convert_tmem_store
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @test_canonicalize_convert_tmem_store(
    %arg0: tensor<128x64xbf16, #linear>,
    %arg1: !ttg.memdesc<128x64xbf16, #tmem, #ttng.tensor_memory, mutable>
  ) {
      %true = arith.constant true
      // CHECK-NOT: ttg.convert_layout
      %1 = ttg.convert_layout %arg0 : tensor<128x64xbf16, #linear> -> tensor<128x64xbf16, #blocked>
      // CHECK: ttng.tmem_store %{{.*}} : tensor<128x64xbf16, #linear> ->
      ttng.tmem_store %1, %arg1, %true : tensor<128x64xbf16, #blocked> -> !ttg.memdesc<128x64xbf16, #tmem, #ttng.tensor_memory, mutable>
      tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase=2, maxPhase=8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: local_alloc_nofold1
  tt.func @local_alloc_nofold1(%arg0: tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem> {
    // CHECK: %[[ARG:.+]] = ttg.local_alloc
    // CHECK-NEXT: %[[ARG2:.+]] = ttg.local_load %[[ARG]]
    // CHECK-NEXT: %[[ARG3:.+]] = ttg.local_alloc %[[ARG2]]
    // CHECK-NEXT: tt.return %[[ARG3]]
    %0 = ttg.local_alloc %arg0 : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem, mutable>
    %1 = ttg.local_load %0 : !ttg.memdesc<16x16xf16, #shared, #smem, mutable> -> tensor<16x16xf16, #blocked>
    %2 = ttg.local_alloc %1 : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    tt.return %2 : !ttg.memdesc<16x16xf16, #shared, #smem>
  }
}  // end module


// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase=2, maxPhase=8, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase=1, maxPhase=1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: local_alloc_nofold2
  tt.func @local_alloc_nofold2(%arg0: tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared1, #smem> {
    // CHECK: %[[ARG:.+]] = ttg.local_alloc
    // CHECK-NEXT: %[[ARG2:.+]] = ttg.local_load %[[ARG]]
    // CHECK-NEXT: %[[ARG3:.+]] = ttg.local_alloc %[[ARG2]]
    // CHECK-NEXT: tt.return %[[ARG3]]
    %0 = ttg.local_alloc %arg0 : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    %1 = ttg.local_load %0 : !ttg.memdesc<16x16xf16, #shared, #smem> -> tensor<16x16xf16, #blocked>
    %2 = ttg.local_alloc %1 : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared1, #smem>
    tt.return %2 : !ttg.memdesc<16x16xf16, #shared1, #smem>
  }
}  // end module


// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase=2, maxPhase=8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  tt.func @local_alloc_fold(%arg0: tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem> {
    // CHECK-LABEL: local_alloc_fold
    // CHECK-NEXT: %[[ARG:.+]] = ttg.local_alloc
    // CHECK-NEXT: tt.return %[[ARG]]
    %0 = ttg.local_alloc %arg0 : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    %1 = ttg.local_load %0 : !ttg.memdesc<16x16xf16, #shared, #smem> -> tensor<16x16xf16, #blocked>
    %2 = ttg.local_alloc %1 : (tensor<16x16xf16, #blocked>) -> !ttg.memdesc<16x16xf16, #shared, #smem>
    tt.return %2 : !ttg.memdesc<16x16xf16, #shared, #smem>
  }
}  // end module

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [8, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {
  // CHECK-LABEL: convert_layout_gather_src
  tt.func @convert_layout_gather_src(%arg0: tensor<16x16xf16, #blocked>, %arg1: tensor<16x16xi32, #blocked>) -> tensor<16x16xf16, #blocked> {
    %0 = ttg.convert_layout %arg0 : tensor<16x16xf16, #blocked> -> tensor<16x16xf16, #blocked1>
    // CHECK-NEXT: tt.gather %arg0[%arg1]
    %1 = tt.gather %0[%arg1] {axis = 0 : i32} : (tensor<16x16xf16, #blocked1>, tensor<16x16xi32, #blocked>) -> tensor<16x16xf16, #blocked>
    tt.return %1 : tensor<16x16xf16, #blocked>
  }

  // CHECK-LABEL: gather_efficient_layout
  tt.func @gather_efficient_layout(%arg0: tensor<16x16xf16, #blocked>, %arg1: tensor<16x16xi32, #blocked>) -> tensor<16x16xf16, #blocked> {
    // CHECK-NEXT: convert_layout
    %0 = ttg.convert_layout %arg0 : tensor<16x16xf16, #blocked> -> tensor<16x16xf16, #blocked1>
    // CHECK-NEXT: tt.gather {{.*}} (tensor<16x16xf16, #blocked1>
    %1 = tt.gather %0[%arg1] {axis = 0 : i32, efficient_layout} : (tensor<16x16xf16, #blocked1>, tensor<16x16xi32, #blocked>) -> tensor<16x16xf16, #blocked>
    tt.return %1 : tensor<16x16xf16, #blocked>
  }
}

// -----

#linear = #ttg.linear<{register = [[0, 1], [8, 0], [16, 0]], lane = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], warp = [[0, 8], [0, 16]], block = []}>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_trans = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {

// CHECK-LABEL: @infer_trans
tt.func @infer_trans(%arg0: tensor<32x32xf32, #linear>) -> tensor<32x32xf32, #blocked_trans> {
  // CHECK-NOT: ttg.convert_layout
  %0 = ttg.convert_layout %arg0 : tensor<32x32xf32, #linear> -> tensor<32x32xf32, #blocked>
  %1 = tt.trans %0  {order = array<i32: 1, 0>} : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked_trans>
  tt.return %1 : tensor<32x32xf32, #blocked_trans>
}

}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 16, 16]}>
#dot_t = #ttg.linear<{register = [[1, 0], [0, 8], [8, 0], [16, 0], [32, 0], [64, 0], [128, 0], [0, 64], [0, 128]], lane = [[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]], warp = [[0, 16], [0, 32]], block = []}>
#dot_linear = #ttg.linear<{register = [[0, 1], [8, 0], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [64, 0], [128, 0]], lane = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], warp = [[16, 0], [32, 0]], block = []}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @simplify_trans_trans
  tt.func public @simplify_trans_trans(%arg0: tensor<256x256xf32, #dot_linear>) -> tensor<256x256xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> {
    // CHECK-NEXT: ttg.convert_layout
    %a = tt.trans %arg0 {order=array<i32: 1,0>} : tensor<256x256xf32, #dot_linear> -> tensor<256x256xf32, #dot_t>
    %b = tt.trans %a {order=array<i32: 1,0>} : tensor<256x256xf32, #dot_t> -> tensor<256x256xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
    tt.return %b : tensor<256x256xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
  }
}

// -----

// CHECK-LABEL: @warp_specialize_with_no_uses_and_effects
tt.func @warp_specialize_with_no_uses_and_effects(%arg0: i32) {
  %0 = ttg.warp_specialize(%arg0)
  default {
    %1 = arith.addi %arg0, %arg0 : i32
    ttg.warp_yield %1 : i32
  }
  partition0(%arg1: i32) num_warps(4) {
    arith.addi %arg1, %arg1 : i32
    ttg.warp_return
  } : (i32) -> i32
  // CHECK-NEXT: tt.return
  tt.return
}

// CHECK-LABEL: @canonicalize_within_warp_specialize
tt.func @canonicalize_within_warp_specialize(%arg0: i32) -> i32 {
  %c0_i32 = arith.constant 0 : i32
  %0 = ttg.warp_specialize()
  default {
    %1 = arith.addi %arg0, %c0_i32 : i32
    // CHECK: warp_yield %arg0
    ttg.warp_yield %1 : i32
  }
  // CHECK: partition0
  partition0() num_warps(4) {
    %c0_i32_0 = arith.constant 0 : i32
    // CHECK-NEXT: warp_return
    ttg.warp_return
  } : () -> i32
  tt.return %0 : i32
}

// CHECK-LABEL: @unused_warp_specialize_results
tt.func @unused_warp_specialize_results(%arg0: i32, %arg1: i32, %arg2: i32) -> (i32, i32) {
  // CHECK-NEXT: [[OUTS:%.*]]:2 = ttg.warp_specialize
  %0:3 = ttg.warp_specialize()
  // CHECK-NEXT: default
  default {
    // CHECK-NEXT: ttg.warp_yield %arg0, %arg2 : i32, i32
    ttg.warp_yield %arg0, %arg1, %arg2 : i32, i32, i32
  }
  partition0() num_warps(1) {
    ttg.warp_return
  // CHECK: () -> (i32, i32)
  } : () -> (i32, i32, i32)
  // CHECK-NEXT: return [[OUTS]]#0, [[OUTS]]#1 : i32, i32
  tt.return %0#0, %0#2 : i32, i32
}


// CHECK-LABEL: @unused_warp_specialize_captures
tt.func @unused_warp_specialize_captures(%arg0: i32, %arg1: i32, %arg2: i32) {
  // CHECK-NEXT: ttg.warp_specialize(%arg0, %arg2)
  ttg.warp_specialize(%arg0, %arg1, %arg2)
  default {
    ttg.warp_yield
  }
  // CHECK: partition0(%arg3: i32, %arg4: i32)
  partition0(%arg3: i32, %arg4: i32, %arg5: i32) num_warps(4) {
    // CHECK-NEXT: "use"(%arg3, %arg4) : (i32, i32) -> ()
    "use"(%arg3, %arg5) : (i32, i32) -> ()
    ttg.warp_return
  // CHECK: (i32, i32) -> ()
  } : (i32, i32, i32) -> ()
  tt.return
}

// CHECK-LABEL: @unused_warp_specialize_captures_and_results
tt.func @unused_warp_specialize_captures_and_results(%arg0: i32, %arg1: i32, %arg2: i32) -> (i32, i32) {
  // CHECK-NEXT: [[OUTS:%.*]]:2 = ttg.warp_specialize
  %0:3 = ttg.warp_specialize(%arg0, %arg1, %arg2)
  // CHECK-NEXT: default
  default {
    // CHECK-NEXT: ttg.warp_yield %arg0, %arg2 : i32, i32
    ttg.warp_yield %arg0, %arg1, %arg2 : i32, i32, i32
  }
  // CHECK: partition0(%arg3: i32, %arg4: i32)
  partition0(%arg3: i32, %arg4: i32, %arg5: i32) num_warps(4) {
    // CHECK-NEXT: "use"(%arg3, %arg4) : (i32, i32) -> ()
    "use"(%arg3, %arg5) : (i32, i32) -> ()
    ttg.warp_return
  // CHECK: (i32, i32) -> (i32, i32)
  } : (i32, i32, i32) -> (i32, i32, i32)
  // CHECK-NEXT: return [[OUTS]]#0, [[OUTS]]#1 : i32, i32
  tt.return %0#0, %0#2 : i32, i32
}

// CHECK-LABEL: @duplicate_warp_specialize_captures
tt.func @duplicate_warp_specialize_captures(%arg0: i32, %arg1: i32, %arg2: i32) {
  // CHECK-NEXT: ttg.warp_specialize(%arg0, %arg1)
  ttg.warp_specialize(%arg0, %arg1, %arg1, %arg2, %arg0)
  default {
    ttg.warp_yield
  }
  // CHECK: partition0(%arg3: i32, %arg4: i32)
  partition0(%arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) num_warps(4) {
    // CHECK-NEXT: "use"(%arg3, %arg4, %arg4, %arg3)
    "use"(%arg3, %arg4, %arg5, %arg7) : (i32, i32, i32, i32) -> ()
    ttg.warp_return
  } : (i32, i32, i32, i32, i32) -> ()
  tt.return
}

// -----

#shared = #ttg.swizzled_shared<{vec = 16, perPhase = 2, maxPhase = 8, order = [0, 1]}>
#smem = #ttg.shared_memory

// CHECK-LABEL: @fold_subslice_chain
tt.func @fold_subslice_chain() {
  // CHECK: %[[ALLOC:.*]] = ttg.local_alloc
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<32x64xf8E5M2, #shared, #smem, mutable>
  // CHECK-NOT: ttg.memdesc_subslice %[[ALLOC]][16, 32]
  %subslice = ttg.memdesc_subslice %alloc[16, 32] : !ttg.memdesc<32x64xf8E5M2, #shared, #smem, mutable> -> !ttg.memdesc<16x32xf8E5M2, #shared, #smem, mutable, 32x64>
  // CHECK: %[[SUBSLICE:.*]] = ttg.memdesc_subslice %[[ALLOC]][24, 48]
  %subslice2 = ttg.memdesc_subslice %subslice[8, 16] : !ttg.memdesc<16x32xf8E5M2, #shared, #smem, mutable, 32x64> -> !ttg.memdesc<8x16xf8E5M2, #shared, #smem, mutable, 32x64>
  %dummy_value = arith.constant dense<0.000000e+00> : tensor<8x16xf8E5M2>
  // CHECK: ttg.local_store %{{.*}}, %[[SUBSLICE]]
  ttg.local_store %dummy_value, %subslice2 : tensor<8x16xf8E5M2> -> !ttg.memdesc<8x16xf8E5M2, #shared, #smem, mutable, 32x64>
  tt.return
}

// -----

#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#parent = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 0, parent = #parent}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // The broadcast source is not a slice, so expand_dims cannot move before it.
  // CHECK-LABEL: @expand_dims_after_broadcast_layout_change
  // CHECK: %[[B:.*]] = tt.broadcast
  // CHECK: %[[E:.*]] = tt.expand_dims %[[B]]
  // CHECK: tt.return %[[E]]
  tt.func @expand_dims_after_broadcast_layout_change(%arg: tensor<1xi32, #src>) -> tensor<1x32xi32, #parent> {
    %0 = tt.broadcast %arg : tensor<1xi32, #src> -> tensor<32xi32, #slice>
    %1 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32, #slice> -> tensor<1x32xi32, #parent>
    tt.return %1 : tensor<1x32xi32, #parent>
  }
}

// -----

// CHECK-LABEL: @gsan_descriptor_predicate
// CHECK: tti.experimental_gsan_tensordesc_access %arg0[%arg1, %arg2], false : !tt.tensordesc<4x4xf32>
tt.func @gsan_descriptor_predicate(%desc: !tt.tensordesc<4x4xf32>, %x: i32, %y: i32) {
  %true = arith.constant true
  tti.experimental_gsan_tensordesc_access %desc[%x, %y], false, %true : !tt.tensordesc<4x4xf32>
  tt.return
}

// -----

module attributes {"ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: @single_warp_id
  tt.func @single_warp_id() -> i32 {
    // CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
    // CHECK: tt.return %[[ZERO]]
    %id = ttg.warp_id
    tt.return %id : i32
  }
}

// -----

module attributes {"ttg.num-warps" = 4 : i32} {
  llvm.func @use(i32)

  // CHECK-LABEL: @partition_warp_id
  llvm.func @partition_warp_id() {
    ttg.warp_specialize()
    default {
      ttg.warp_yield
    }
    // CHECK: partition0
    partition0() num_warps(1) {
      // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32)
      // CHECK: llvm.call @use(%[[ZERO]])
      %id = ttg.warp_id
      llvm.call @use(%id) : (i32) -> ()
      ttg.warp_return
    }
    // CHECK: partition1
    partition1() num_warps(2) {
      // CHECK: %[[ID:.*]] = ttg.warp_id
      // CHECK: llvm.call @use(%[[ID]])
      %id = ttg.warp_id
      llvm.call @use(%id) : (i32) -> ()
      ttg.warp_return
    } : () -> ()
    llvm.return
  }
}

// -----

#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, rank = 3}>
#linear_t = #ttg.shared_linear<{offset = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 8, 1], [0, 16, 2], [0, 32, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [1, 0, 0]]}, alignment = 1024>
#linear = #ttg.shared_linear<{offset = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 8], [0, 2, 16], [0, 4, 32], [0, 8, 0], [0, 16, 0], [0, 32, 0], [1, 0, 0]]}, alignment = 1024>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A double transpose composes to an identity permutation, but the inferred
  // result layout is only equivalent to, not identical with, the source layout.
  // CHECK-LABEL: @memdesc_trans_iota_equivalent_layout
  tt.func @memdesc_trans_iota_equivalent_layout(%arg0: !ttg.memdesc<2x64x64xf16, #nvmma, #smem>) -> !ttg.memdesc<2x64x64xf16, #linear, #smem> {
    // CHECK: %[[T:.*]] = ttg.memdesc_trans %arg0 {order = array<i32: 0, 1, 2>}
    // CHECK-NOT: ttg.memdesc_trans
    // CHECK: tt.return %[[T]]
    %0 = ttg.memdesc_trans %arg0 {order = array<i32: 0, 2, 1>} : !ttg.memdesc<2x64x64xf16, #nvmma, #smem> -> !ttg.memdesc<2x64x64xf16, #linear_t, #smem>
    %1 = ttg.memdesc_trans %0 {order = array<i32: 0, 2, 1>} : !ttg.memdesc<2x64x64xf16, #linear_t, #smem> -> !ttg.memdesc<2x64x64xf16, #linear, #smem>
    tt.return %1 : !ttg.memdesc<2x64x64xf16, #linear, #smem>
  }

  // CHECK-LABEL: @memdesc_trans_iota_same_type
  tt.func @memdesc_trans_iota_same_type(%arg0: !ttg.memdesc<2x64x64xf16, #nvmma, #smem>) -> !ttg.memdesc<2x64x64xf16, #nvmma, #smem> {
    // CHECK-NOT: ttg.memdesc_trans
    // CHECK: tt.return %arg0
    %0 = ttg.memdesc_trans %arg0 {order = array<i32: 0, 1, 2>} : !ttg.memdesc<2x64x64xf16, #nvmma, #smem> -> !ttg.memdesc<2x64x64xf16, #nvmma, #smem>
    tt.return %0 : !ttg.memdesc<2x64x64xf16, #nvmma, #smem>
  }
}

// -----

// Keep a convert whose fold would narrow the shared-memory stores to 16 bits;
// still fold when the folded stores stay at least 64 bits wide.
#row = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#col = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [0, 1]}>
#vec4 = #ttg.blocked<{sizePerThread = [2, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [0, 1]}>
#shared = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: local_alloc_keep_narrowing_convert
  tt.func @local_alloc_keep_narrowing_convert(%arg0: tensor<64x64xbf16, #col>) -> !ttg.memdesc<64x64xbf16, #shared, #smem> {
    // CHECK: %[[CVT:.+]] = ttg.convert_layout %arg0
    // CHECK-NEXT: ttg.local_alloc %[[CVT]]
    %0 = ttg.convert_layout %arg0 : tensor<64x64xbf16, #col> -> tensor<64x64xbf16, #row>
    %1 = ttg.local_alloc %0 : (tensor<64x64xbf16, #row>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    tt.return %1 : !ttg.memdesc<64x64xbf16, #shared, #smem>
  }

  // CHECK-LABEL: local_store_keep_narrowing_convert
  tt.func @local_store_keep_narrowing_convert(%arg0: tensor<64x64xbf16, #col>, %arg1: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) {
    // CHECK: %[[CVT:.+]] = ttg.convert_layout %arg0
    // CHECK-NEXT: ttg.local_store %[[CVT]]
    %0 = ttg.convert_layout %arg0 : tensor<64x64xbf16, #col> -> tensor<64x64xbf16, #row>
    ttg.local_store %0, %arg1 : tensor<64x64xbf16, #row> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: local_alloc_fold_64bit_convert
  tt.func @local_alloc_fold_64bit_convert(%arg0: tensor<64x64xbf16, #vec4>) -> !ttg.memdesc<64x64xbf16, #shared, #smem> {
    // CHECK-NOT: ttg.convert_layout
    // CHECK: ttg.local_alloc %arg0
    %0 = ttg.convert_layout %arg0 : tensor<64x64xbf16, #vec4> -> tensor<64x64xbf16, #row>
    %1 = ttg.local_alloc %0 : (tensor<64x64xbf16, #row>) -> !ttg.memdesc<64x64xbf16, #shared, #smem>
    tt.return %1 : !ttg.memdesc<64x64xbf16, #shared, #smem>
  }
}

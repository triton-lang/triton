// RUN: triton-opt %s -split-input-file --allocate-amdgpu-shared-memory | FileCheck %s
// RUN: sed 's/hip:gfx1250"/hip:gfx1251"/g' %s | triton-opt -split-input-file --allocate-amdgpu-shared-memory | FileCheck %s


#blocked1 = #ttg.blocked<{sizePerThread = [8, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>

// This test checks swizzling based converter.
//
// Swizzling converter tries to find swizzling pattern, which provides widest load and store instructions and avoids as much back conflicts as possible.
// Current converter implementation decides that best swizzling patter requires allocation of tile with shape [256, 128], which takes 256*128*4(size of one element) = 131072 bytes
//
// For implementation see mlir::triton::getNumScratchElemsSwizzledCvt function,
// in particular mlir::triton::gpu::optimalSwizzling to get shape of repeat tile.

// CHECK: ttg.shared = 131072 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {

// CHECK-LABEL: @convert_layout_swizzled
tt.func @convert_layout_swizzled(%arg0: tensor<256x256xi32, #blocked1>) {
  // CHECK-NEXT: allocation.offset = 0 : i32
  // CHECK-SAME: allocation.size = 131072 : i32
  %0 = ttg.convert_layout %arg0 : tensor<256x256xi32, #blocked1> -> tensor<256x256xi32, #blocked2>
  tt.return
}

}

// -----

#forced_src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#forced_dst = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: @convert_layout_forced_warp_shuffle
tt.func @convert_layout_forced_warp_shuffle(%arg0: tensor<16x16xi32, #forced_src>) {
  // CHECK-NEXT: %0 = ttg.convert_layout %arg0 {force_warp_shuffle}
  %0 = ttg.convert_layout %arg0 {force_warp_shuffle} : tensor<16x16xi32, #forced_src> -> tensor<16x16xi32, #forced_dst>
  tt.return
}
}

// -----

// WarpSpecialize with a 2D TensorDesc capture.
// 2D TensorDesc = 12 dwords = 48 bytes.
// Capture size + Warp state buffer size = 48 + 4 = 52 bytes.
// CHECK: ttg.shared = 52 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {

// CHECK-LABEL: @ws_tensordesc_2d_capture
// CHECK: allocation.offset = 48 : i32
tt.func @ws_tensordesc_2d_capture(%desc: !tt.tensordesc<64x64xf16>) {
  ttg.warp_specialize(%desc) attributes {warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0(%arg0: !tt.tensordesc<64x64xf16>) num_warps(4) {
    ttg.warp_return
  } : (!tt.tensordesc<64x64xf16>) -> ()
  tt.return
}

}

// -----

// WarpSpecialize with a 5D TensorDesc capture.
// 5D TensorDesc = 20 dwords = 80 bytes.
// Capture size + Warp state buffer size = 80 + 4 = 84 bytes.
// CHECK: ttg.shared = 84 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {

// CHECK-LABEL: @ws_tensordesc_5d_capture
// CHECK: allocation.offset = 80 : i32
tt.func @ws_tensordesc_5d_capture(%desc: !tt.tensordesc<8x8x8x16x16xf16>) {
  ttg.warp_specialize(%desc) attributes {warpGroupStartIds = array<i32: 4>}
  default {
    ttg.warp_yield
  }
  partition0(%arg0: !tt.tensordesc<8x8x8x16x16xf16>) num_warps(4) {
    ttg.warp_return
  } : (!tt.tensordesc<8x8x8x16x16xf16>) -> ()
  tt.return
}

}

// -----

// Four shared pointers and a dimension offset precede the worker state.
#piece = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#layout = #ttg.partitioned_shared<{numPartitions = 4, numGroups = 1, partitionDim = 0, partitionLayout = #piece}>
!view = !ttg.memdesc<128xi32, #layout, #ttg.shared_memory, mutable>

// CHECK: ttg.shared = 24 : i32
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @ws_partitioned_capture
  // CHECK-SAME: allocation.offset = 20 : i32
  tt.func @ws_partitioned_capture(%tile: !view) {
    ttg.warp_specialize(%tile) attributes {warpGroupStartIds = array<i32: 4>}
    default { ttg.warp_yield }
    partition0(%arg0: !view) num_warps(4) { ttg.warp_return } : (!view) -> ()
    tt.return
  }
}

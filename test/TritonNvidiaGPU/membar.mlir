// RUN: triton-opt %s -split-input-file --triton-nvidia-tma-lowering --convert-scf-to-cf --allocate-shared-memory -test-print-membar | FileCheck %s
// RUN: triton-opt %s -split-input-file --triton-nvidia-tma-lowering --convert-scf-to-cf --allocate-shared-memory --triton-nvidia-gpu-membar='compute-capability=90 ptx-version=80' | FileCheck %s --check-prefixes=PREP,FOLD,CLEANUP
// RUN: triton-opt %s -split-input-file --triton-nvidia-tma-lowering --convert-scf-to-cf --allocate-shared-memory --triton-nvidia-gpu-membar='compute-capability=100 ptx-version=94 infer-sync-restrict' | FileCheck %s --check-prefix=INFER

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: init_barrier
	// CHECK: local_alloc
	// CHECK-NEXT: ttg.barrier local
	// CHECK-NEXT: init_barrier
  tt.func @init_barrier() {
  	%cst = arith.constant dense<0> : tensor<1xi64, #blocked0>
  	%alloc = ttg.local_alloc %cst : (tensor<1xi64, #blocked0>) -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }

  // Tensor-map creation only synchronizes a warp; other shared writes stay pending.
  // CHECK-LABEL: tensormap_create_before_shared_load
  tt.func @tensormap_create_before_shared_load(%desc: !tt.ptr<i8>, %src: !tt.ptr<i16>, %size: i32, %data: tensor<128xi32, #blocked0>) -> tensor<128xi32, #blocked0> {
    %c256 = arith.constant 256 : i32
    %c1 = arith.constant 1 : i32
    // CHECK: ttg.local_alloc
    // CHECK-NEXT: ttng.tensormap_create
    // CHECK-NEXT: ttg.barrier warp local
    // CHECK-NEXT: ttg.local_load
    %mem = ttg.local_alloc %data : (tensor<128xi32, #blocked0>) -> !ttg.memdesc<128xi32, #shared0, #smem>
    ttng.tensormap_create %desc, %src, [%c256], [%size], [], [%c1] {elem_type = 3 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 2 : i32} : (!tt.ptr<i8>, !tt.ptr<i16>, i32, i32, i32) -> ()
    %loaded = ttg.local_load %mem : !ttg.memdesc<128xi32, #shared0, #smem> -> tensor<128xi32, #blocked0>
    tt.return %loaded : tensor<128xi32, #blocked0>
  }
}

// -----

#writer = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#reader = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#vec = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:80"} {
  // A register-only histogram leaves the shared write pending.
  // CHECK-LABEL: single_warp_histogram_before_shared_load
  tt.func @single_warp_histogram_before_shared_load(%input: tensor<64xi32, #writer>) -> (tensor<2xi32, #writer>, tensor<64xi32, #reader>) {
    // CHECK: ttg.local_alloc
    // CHECK-NEXT: {{.*}} = tt.histogram
    // CHECK-NEXT: ttg.barrier warp local
    // CHECK-NEXT: {{.*}} = ttg.local_load
    %mem = ttg.local_alloc %input : (tensor<64xi32, #writer>) -> !ttg.memdesc<64xi32, #shared, #smem>
    %hist = tt.histogram %input : tensor<64xi32, #writer> -> tensor<2xi32, #writer>
    %loaded = ttg.local_load %mem : !ttg.memdesc<64xi32, #shared, #smem> -> tensor<64xi32, #reader>
    tt.return %hist, %loaded : tensor<2xi32, #writer>, tensor<64xi32, #reader>
  }

  // One warp reads the scratch before reusing it for the second conversion.
  // CHECK-LABEL: @single_warp_scratch
  // CHECK: ttg.convert_layout
  // CHECK-NEXT: ttg.barrier warp local
  // CHECK-NEXT: {{.*}}ttg.convert_layout
  tt.func @single_warp_scratch(%a: tensor<256xi32, #writer>, %b: tensor<256xi32, #writer>) -> (tensor<256xi32, #vec>, tensor<256xi32, #vec>) {
    %x = ttg.convert_layout %a : tensor<256xi32, #writer> -> tensor<256xi32, #vec>
    %y = ttg.convert_layout %b : tensor<256xi32, #writer> -> tensor<256xi32, #vec>
    tt.return %x, %y : tensor<256xi32, #vec>, tensor<256xi32, #vec>
  }

  // The first warp barrier joins the initializer with lane zero. The second
  // arrival must also publish the intervening stores from the other lanes.
  // FOLD-LABEL: @single_warp_scalar_publication
  // FOLD: ttng.init_barrier {{.*}}, 2 :
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 1 :
  // FOLD-NEXT: tt.store
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 1 :
  tt.func @single_warp_scalar_publication(%ptrs: tensor<64x!tt.ptr<i32>, #writer>, %values: tensor<64xi32, #writer>) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier warp local
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.store %ptrs, %values : tensor<64x!tt.ptr<i32>, #writer>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: inval_barrier
	// CHECK: local_alloc
	// CHECK-NEXT: ttg.barrier local
	// CHECK-NEXT: init_barrier
	// CHECK-NEXT: inval_barrier
  tt.func @inval_barrier() {
  	%cst = arith.constant dense<0> : tensor<1xi64, #blocked0>
  	%alloc = ttg.local_alloc %cst : (tensor<1xi64, #blocked0>) -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
		ttng.inval_barrier %alloc : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: barrier_expect
	// CHECK: local_alloc
	// CHECK-NEXT: ttg.barrier local
	// CHECK-NEXT: init_barrier
	// CHECK-NEXT: ttg.barrier local
	// CHECK-NEXT: barrier_expect
  tt.func @barrier_expect(%pred : i1) {
  	%cst = arith.constant dense<0> : tensor<1xi64, #blocked0>
  	%alloc = ttg.local_alloc %cst : (tensor<1xi64, #blocked0>) -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.barrier_expect %alloc, 16384, %pred : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: wait_barrier
	// CHECK: local_alloc
	// CHECK-NEXT: ttg.barrier local
	// CHECK-NEXT: init_barrier
	// CHECK-NEXT: ttg.barrier local
	// CHECK-NEXT: wait_barrier
  tt.func @wait_barrier(%phase : i32) {
  	%cst = arith.constant dense<0> : tensor<1xi64, #blocked0>
  	%alloc = ttg.local_alloc %cst : (tensor<1xi64, #blocked0>) -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.wait_barrier %alloc, %phase : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----



#blocked0 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tma_load(%arg0: !tt.tensordesc<128x64xf16, #shared>, %arg1: i32) -> tensor<128x64xf16, #blocked0> {
		// CHECK-LABEL: tma_load
		// CHECK: local_dealloc
		// CHECK-NEXT: local_alloc
		// CHECK-NEXT: local_alloc
    // CHECK-NEXT: ttg.barrier local
		// CHECK-NEXT: init_barrier
  	%cst = arith.constant dense<0> : tensor<128x64xi64, #blocked0>
  	%alloc = ttg.local_alloc %cst : (tensor<128x64xi64, #blocked0>) -> !ttg.memdesc<128x64xi64, #shared1, #smem, mutable>
  	ttg.local_dealloc %alloc : !ttg.memdesc<128x64xi64, #shared1, #smem, mutable>
    %l = tt.descriptor_load %arg0[%arg1, %arg1] : !tt.tensordesc<128x64xf16, #shared> -> tensor<128x64xf16, #blocked0>
    tt.return %l : tensor<128x64xf16, #blocked0>
  }
}


// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#nvmma32 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 32}>
#blocked0 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: tma_store
//       CHECK: ttg.local_alloc
//       CHECK-NEXT: ttg.local_dealloc
//       CHECK-NEXT: ttg.barrier local
//       CHECK-NEXT: ttg.local_alloc
  tt.func public @tma_store(%arg0: !tt.tensordesc<128x256xf32, #nvmma32>, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: tensor<128x256xf32, #blocked0>) {
    %cst = arith.constant dense<0> : tensor<128x64xi64, #blocked0>
    %alloc = ttg.local_alloc %cst : (tensor<128x64xi64, #blocked0>) -> !ttg.memdesc<128x64xi64, #shared0, #smem, mutable>
    ttg.local_dealloc %alloc : !ttg.memdesc<128x64xi64, #shared0, #smem, mutable>
    tt.descriptor_store %arg0[%arg1, %arg1], %arg2 : !tt.tensordesc<128x256xf32, #nvmma32>, tensor<128x256xf32, #blocked0>
    tt.return
  }
}

// -----

#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [8, 1], instrShape = [16, 256, 32]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#copy = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 2], order = [1, 0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#smem = #ttg.shared_memory
!counter = !ttg.memdesc<1xi64, #shared2, #smem, mutable>
!lhs = !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
!rhs = !ttg.memdesc<128x128xf16, #shared1, #smem>
!src = !ttg.memdesc<128x128xf32, #copy, #smem, mutable>
!dst = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
!acc_data = tensor<128x128xf32, #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 2], order = [0, 1]}>>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32} {

// A software barrier publishes shared inputs to MMA. The MMA completion
// barrier remains independent and the subsequent TMEM load still waits.
// INFER-LABEL: @infer_mma_inputs
// INFER: ttng.fence_sync_restrict async_release
// INFER-NEXT: ttng.arrive_barrier {{.*}} sem relaxed scope cluster
// INFER: ttng.wait_barrier {{.*}} sem relaxed scope cluster
// INFER-NEXT: ttng.fence_sync_restrict async_acquire
// INFER: ttng.tc_gen5_mma
// INFER: ttng.wait_barrier %{{[^,]+}}, %{{[^ ]+}} :
// INFER: ttng.tmem_load
tt.func @infer_mma_inputs(%x: tensor<128x128xf16, #blocked>, %y: tensor<128x128xf16, #blocked>) -> !acc_data {
  %true = arith.constant true
  %false = arith.constant false
  %phase = arith.constant 0 : i32
  %ready = ttg.local_alloc : () -> !counter
  %done = ttg.local_alloc : () -> !counter
  ttng.init_barrier %ready, 1 : !counter
  ttng.init_barrier %done, 1 : !counter
  %acc = ttng.tmem_alloc {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : () -> !dst
  %a = ttg.local_alloc %x : (tensor<128x128xf16, #blocked>) -> !lhs
  %b = ttg.local_alloc %y : (tensor<128x128xf16, #blocked>) -> !rhs
  ttng.arrive_barrier %ready, 1 : !counter
  ttng.wait_barrier %ready, %phase : !counter
  ttng.tc_gen5_mma %a, %b, %acc, %false, %true, %done[%true] {is_async} : !lhs, !rhs, !dst, !counter
  ttng.wait_barrier %done, %phase : !counter
  %result = ttng.tmem_load %acc : !dst -> !acc_data
  tt.return %result : !acc_data
}

// INFER-LABEL: @keep_tmem_publication
// INFER-NOT: fence_sync_restrict
// INFER-NOT: sem relaxed
// INFER: tt.return
tt.func @keep_tmem_publication(%x: !acc_data) -> (!acc_data, !acc_data) {
  %phase = arith.constant 0 : i32
  %bar = ttg.local_alloc : () -> !counter
  ttng.init_barrier %bar, 1 : !counter
  %mem = ttg.local_alloc %x : (!acc_data) -> !src
  %acc = ttng.tmem_alloc %x {tensor_memory_col_offset = 0 : i32, tensor_memory_row_offset = 0 : i32} : (!acc_data) -> !dst
  ttng.arrive_barrier %bar, 1 : !counter
  ttng.wait_barrier %bar, %phase : !counter
  %a = ttg.local_load %mem : !src -> !acc_data
  %b = ttng.tmem_load %acc : !dst -> !acc_data
  tt.return %a, %b : !acc_data, !acc_data
}

// CHECK-LABEL: @wait_after_mma
tt.func @wait_after_mma(
  %a: !ttg.memdesc<128x128xf16, #shared, #smem>,
  %b: !ttg.memdesc<128x128xf16, #shared1, #smem>,
  %c: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
  %useAcc: i1,
  %pred: i1,
  %barrierPred: i1
) {
  %phase = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared2, #smem, mutable>
  // The scheduled barrier synchronizes both the wait and the fused MMA.
  // CHECK: ttg.async_wait
  ttg.async_wait {num = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_mma
  ttng.tc_gen5_mma %a, %b, %c, %useAcc, %pred, %barrier[%barrierPred] {is_async} :
     !ttg.memdesc<128x128xf16, #shared, #smem>,
     !ttg.memdesc<128x128xf16, #shared1, #smem>,
     !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
     !ttg.memdesc<1xi64, #shared2, #smem, mutable>
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.wait_barrier
  ttng.wait_barrier %barrier, %phase : !ttg.memdesc<1xi64, #shared2, #smem, mutable>
  tt.return
}

// Every writer waits for the MMA to finish reading A.
// CHECK-LABEL: @overwrite_mma_input
// CHECK: ttng.tc_gen5_mma
// CHECK-NEXT: ttng.wait_barrier
// CHECK-NEXT: ttg.local_store
tt.func @overwrite_mma_input(%x: tensor<128x128xf16, #blocked>, %y: tensor<128x128xf16, #blocked>, %acc: !dst) {
  %true = arith.constant true
  %false = arith.constant false
  %phase = arith.constant 0 : i32
  %bar = ttg.local_alloc : () -> !counter
  ttng.init_barrier %bar, 1 : !counter
  %a = ttg.local_alloc %x : (tensor<128x128xf16, #blocked>) -> !lhs
  %b = ttg.local_alloc %y : (tensor<128x128xf16, #blocked>) -> !rhs
  ttng.fence_async_shared {bCluster = false}
  ttg.barrier local
  ttng.tc_gen5_mma %a, %b, %acc, %false, %true, %bar[%true] {is_async} : !lhs, !rhs, !dst, !counter
  ttng.wait_barrier %bar, %phase deps %a, %b : !counter, !lhs, !rhs
  ttg.local_store %y, %a : tensor<128x128xf16, #blocked> -> !lhs
  tt.return
}

// A separate commit covers the copy's shared-memory read.
// CHECK-LABEL: @overwrite_tmem_copy_input
// CHECK: ttng.tmem_copy
// CHECK-NEXT: ttng.tc_gen5_commit
// CHECK-NEXT: ttng.wait_barrier
// CHECK-NEXT: ttg.local_store
tt.func @overwrite_tmem_copy_input(%x: tensor<128x128xf32, #blocked>, %y: tensor<128x128xf32, #blocked>, %dst: !dst) {
  %phase = arith.constant 0 : i32
  %bar = ttg.local_alloc : () -> !counter
  ttng.init_barrier %bar, 1 : !counter
  %src = ttg.local_alloc %x : (tensor<128x128xf32, #blocked>) -> !src
  ttng.fence_async_shared {bCluster = false}
  ttg.barrier local
  ttng.tmem_copy %src, %dst : !src, !dst
  ttng.tc_gen5_commit %bar : !counter
  ttng.wait_barrier %bar, %phase deps %src : !counter, !src
  ttg.local_store %y, %src : tensor<128x128xf32, #blocked> -> !src
  tt.return
}

}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @inline_asm_no_memdesc_effects
  tt.func @inline_asm_no_memdesc_effects(%data: tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked> {
    // CHECK: ttg.local_alloc
    %mem = ttg.local_alloc %data : (tensor<128xi32, #blocked>) -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK-NEXT: ttg.inline_asm
    ttg.inline_asm "// access descriptor" {constraints = "r", pure = false} %mem : (!ttg.memdesc<128xi32, #shared, #smem, mutable>) -> ()
    // CHECK-NEXT: ttg.barrier warp local
    // CHECK-NEXT: {{.*}}ttg.local_load
    %value = ttg.local_load %mem : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> tensor<128xi32, #blocked>
    tt.return %value : tensor<128xi32, #blocked>
  }

  // CHECK-LABEL: @elementwise_inline_asm_memdesc_effects
  tt.func @elementwise_inline_asm_memdesc_effects(%data: tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked> {
    %mem = ttg.local_alloc %data : (tensor<128xi32, #blocked>) -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: ttg.barrier local
    // CHECK-NEXT: {{.*}}tt.elementwise_inline_asm
    %unused = tt.elementwise_inline_asm "mov.u32 $0, 0;" {constraints = "=r,r", packed_element = 1 : i32, pure = false} %mem : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> i32
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_load
    %value = ttg.local_load %mem : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> tensor<128xi32, #blocked>
    tt.return %value : tensor<128xi32, #blocked>
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#store = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#load = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
!values = tensor<128xi32, #store>
!result = tensor<128xi32, #load>
!buffer = !ttg.memdesc<128xi32, #shared, #smem, mutable>
!counter = !ttg.memdesc<1xi64, #shared, #smem, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // The CTA barrier before reading b also orders the overwrite of a.
  // The first read of a only needs a warp barrier.
  // PREP-LABEL: @independent_barriers
  // PREP: ttg.barrier warp local
  // PREP-NEXT: {{.*}}ttg.local_load
  // PREP-NEXT: ttg.barrier local
  // PREP-NEXT: {{.*}}ttg.local_load
  // PREP-NEXT: ttg.local_store
  // PREP-NEXT: ttg.barrier local
  // PREP-NEXT: {{.*}}ttg.local_load
  // PREP-NEXT: ttg.local_store
  // PREP-NEXT: ttg.barrier local
  // PREP-NEXT: {{.*}}ttg.local_load
  tt.func @independent_barriers(%x: !values, %y: !values) -> (!values, !result, !values, !result) {
    %a = ttg.local_alloc %x : (!values) -> !buffer
    %b = ttg.local_alloc %y : (!values) -> !buffer
    %a0 = ttg.local_load %a : !buffer -> !values
    %b0 = ttg.local_load %b : !buffer -> !result
    ttg.local_store %y, %a : !values -> !buffer
    %a1 = ttg.local_load %a : !buffer -> !values
    ttg.local_store %x, %b : !values -> !buffer
    %b1 = ttg.local_load %b : !buffer -> !result
    tt.return %a0, %b0, %a1, %b1 : !values, !result, !values, !result
  }

  // FOLD-LABEL: @map_diagnostics_before_arrival
  // FOLD: tt.map_elementwise.return
  // FOLD-NOT: ttg.barrier
  // FOLD: ttng.arrive_barrier {{.*}}, 1 :
  tt.func @map_diagnostics_before_arrival(%values: tensor<128xi1, #store>) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = "tt.map_elementwise"(%values) <{pack = 1 : i32}> ({
    ^bb0(%ok: i1):
      tt.print "element" {hex = false, isSigned = array<i32: 0>} : %ok : i1
      tt.assert %ok, "invalid element" : i1
      tt.map_elementwise.return %ok : i1
    }) : (tensor<128xi1, #store>) -> tensor<128xi1, #store>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Both arms must acquire. The differing layouts independently require
  // a CTA barrier for the payload, which can also cover the release.
  // FOLD-LABEL: @infer_shared
  // FOLD-NOT: fence_sync_restrict
  // FOLD: tt.return
  // INFER-LABEL: @infer_shared
  // INFER: ttg.local_store
  // INFER-NEXT: ttg.barrier local
  // INFER-NEXT: ttng.fence_sync_restrict release
  // INFER-NEXT: ttng.arrive_barrier {{.*}}, 1 sem relaxed scope cluster :
  // INFER: ttng.wait_barrier {{.*}} sem relaxed scope cluster
  // INFER-NEXT: ttng.fence_sync_restrict acquire
  // INFER: ttng.wait_barrier {{.*}} sem relaxed scope cluster
  // INFER-NEXT: ttng.fence_sync_restrict acquire
  // INFER: ttg.local_load
  tt.func @infer_shared(%data: !values, %cond: i1) -> !result {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !counter
    %mem = ttg.local_alloc : () -> !buffer
    ttng.init_barrier %bar, 1 : !counter
    ttg.barrier local
    ttg.local_store %data, %mem : !values -> !buffer
    ttng.arrive_barrier %bar, 1 : !counter
    scf.if %cond {
      ttng.wait_barrier %bar, %phase : !counter
    } else {
      ttng.wait_barrier %bar, %phase deps %mem : !counter, !buffer
    }
    %val = ttg.local_load %mem : !buffer -> !result
    tt.return %val : !result
  }

  // Even one explicitly ordered wait prevents changing the arrival.
  // INFER-LABEL: @keep_explicit_wait
  // INFER-NOT: fence_sync_restrict
  // INFER-NOT: sem relaxed
  // INFER: tt.return
  tt.func @keep_explicit_wait(%data: !values, %cond: i1) -> !result {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 1 : !counter
    %mem = ttg.local_alloc %data : (!values) -> !buffer
    ttng.arrive_barrier %bar, 1 : !counter
    scf.if %cond {
      ttng.wait_barrier %bar, %phase : !counter
    } else {
      ttng.wait_barrier %bar, %phase sem acquire scope cta : !counter
    }
    %val = ttg.local_load %mem : !buffer -> !result
    tt.return %val : !result
  }

  // A deps list is not an exhaustive description of the published memory.
  // INFER-LABEL: @keep_global_publication
  // INFER-NOT: fence_sync_restrict
  // INFER-NOT: sem relaxed
  // INFER: tt.return
  tt.func @keep_global_publication(%data: !values, %flag: !tt.ptr<i32>) -> (!result, i32) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 1 : !counter
    %mem = ttg.local_alloc %data : (!values) -> !buffer
    tt.store %flag, %phase : !tt.ptr<i32>
    ttng.arrive_barrier %bar, 1 : !counter
    ttng.wait_barrier %bar, %phase deps %mem : !counter, !buffer
    %val = ttg.local_load %mem : !buffer -> !result
    %v = tt.load %flag : !tt.ptr<i32>
    tt.return %val, %v : !result, i32
  }

  // A wait can import effects of another role, even without deps.
  // INFER-LABEL: @keep_relay
  // INFER-NOT: fence_sync_restrict
  // INFER-NOT: sem relaxed
  // INFER: tt.return
  tt.func @keep_relay(%data: !values) -> !result {
    %phase = arith.constant 0 : i32
    %a = ttg.local_alloc : () -> !counter
    %b = ttg.local_alloc : () -> !counter
    ttng.init_barrier %a, 1 : !counter
    ttng.init_barrier %b, 1 : !counter
    %mem = ttg.local_alloc %data : (!values) -> !buffer
    ttng.arrive_barrier %a, 1 : !counter
    ttng.wait_barrier %a, %phase : !counter
    ttng.arrive_barrier %b, 1 : !counter
    ttng.wait_barrier %b, %phase : !counter
    %val = ttg.local_load %mem : !buffer -> !result
    tt.return %val : !result
  }

  // The global write in iteration i reaches the arrival in iteration i+1.
  // INFER-LABEL: @keep_loop_publication
  // INFER-NOT: fence_sync_restrict
  // INFER-NOT: sem relaxed
  // INFER: tt.return
  tt.func @keep_loop_publication(%data: !values, %flag: !tt.ptr<i32>, %n: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %bar = ttg.local_alloc : () -> !counter
    %mem = ttg.local_alloc : () -> !buffer
    ttng.init_barrier %bar, 1 : !counter
    scf.for %i = %zero to %n step %one : i32 {
      %phase = arith.andi %i, %one : i32
      ttg.local_store %data, %mem : !values -> !buffer
      ttng.arrive_barrier %bar, 1 : !counter
      ttng.wait_barrier %bar, %phase : !counter
      %val = ttg.local_load %mem : !buffer -> !result
      tt.store %flag, %i : !tt.ptr<i32>
    }
    tt.return
  }

  // Each warp leader must see its warp's writes before executing the
  // cumulative release. A rendezvous after the fence would be too late.
  // CHECK-LABEL: @restricted_release_before_arrival
  // CHECK: ttg.local_store
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.fence_sync_restrict async_release
  // CHECK-NEXT: ttng.arrive_barrier {{.*}}, 1 sem relaxed scope cluster :
  // FOLD-LABEL: @restricted_release_before_arrival
  // FOLD: ttng.init_barrier {{.*}}, 4 :
  // FOLD: ttg.local_store
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.fence_sync_restrict async_release
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 4 sem relaxed scope cluster {per_warp}
  tt.func @restricted_release_before_arrival(%data: !values) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !counter
    %mem = ttg.local_alloc : () -> !buffer
    ttng.init_barrier %bar, 1 : !counter
    ttg.barrier local
    ttg.local_store %data, %mem : !values -> !buffer
    ttng.fence_sync_restrict async_release
    ttng.arrive_barrier %bar, 1 sem relaxed scope cluster : !counter
    ttng.wait_barrier %bar, %phase sem relaxed scope cluster : !counter
    tt.return
  }

  // The CTA barrier covers the arrival but comes too late to let one
  // thread release the whole payload. Keep all four contributions.
  // FOLD-LABEL: @restricted_release_before_covered_arrival
  // FOLD: ttg.local_store
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.fence_sync_restrict release
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 4 sem relaxed scope cluster {per_warp}
  tt.func @restricted_release_before_covered_arrival(%data: !values) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !counter
    %mem = ttg.local_alloc : () -> !buffer
    ttng.init_barrier %bar, 1 : !counter
    ttg.barrier local
    ttg.local_store %data, %mem : !values -> !buffer
    ttng.fence_sync_restrict release
    ttg.barrier local
    ttng.arrive_barrier %bar, 1 sem relaxed scope cluster : !counter
    ttng.wait_barrier %bar, %phase sem relaxed scope cluster : !counter
    tt.return
  }

  // The same release can also pair with a scalar signal on another path.
  // FOLD-LABEL: @restricted_release_mixed_signals
  // FOLD: ttg.local_store
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.fence_sync_restrict release
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 1 sem relaxed scope cluster :
  tt.func @restricted_release_mixed_signals(%data: !values, %flag: !tt.ptr<i32>, %signal: i1) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !counter
    %mem = ttg.local_alloc : () -> !buffer
    ttng.init_barrier %bar, 1 : !counter
    ttg.barrier local
    ttg.local_store %data, %mem : !values -> !buffer
    ttng.fence_sync_restrict release
    ttng.arrive_barrier %bar, 1 sem relaxed scope cluster : !counter
    scf.if %signal {
      tt.atomic_store relaxed, gpu, %flag, %phase : !tt.ptr<i32>
    }
    ttng.wait_barrier %bar, %phase sem relaxed scope cluster : !counter
    tt.return
  }

  // The payload barrier also orders the store before a scalar arrival.
  // FOLD-LABEL: @distributed_arrival_keeps_payload_hazard
  // FOLD: ttng.init_barrier {{.*}}, 1 :
  // FOLD: ttg.local_store
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 1 :
  // FOLD-NEXT: %{{.*}} = ttg.local_load
  tt.func @distributed_arrival_keeps_payload_hazard(%data: tensor<512xi32, #store>) -> tensor<512xi32, #load> {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %mem = ttg.local_alloc : () -> !ttg.memdesc<512xi32, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    ttg.local_store %data, %mem : tensor<512xi32, #store> -> !ttg.memdesc<512xi32, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %loaded = ttg.local_load %mem : !ttg.memdesc<512xi32, #shared, #smem, mutable> -> tensor<512xi32, #load>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return %loaded : tensor<512xi32, #load>
  }

  // Initialized allocations still write shared memory before publication.
  // Counts divisible by the warp count need no scaling.
  // INFER-LABEL: @arrival_after_initialized_shared_alloc
  // INFER: ttg.barrier warp local
  // INFER-NEXT: ttng.fence_sync_restrict release
  // INFER-NEXT: ttng.arrive_barrier {{.*}}, 4 sem relaxed scope cluster {per_warp}
  // INFER-NEXT: ttng.wait_barrier {{.*}} sem relaxed scope cluster
  // INFER-NEXT: ttng.fence_sync_restrict acquire
  // CLEANUP-LABEL: @arrival_after_initialized_shared_alloc
  // CLEANUP: ttng.init_barrier {{.*}}, 4 :
  // CLEANUP: ttg.barrier local
  // CLEANUP-NEXT: %[[MEM:.*]] = ttg.local_alloc
  // CLEANUP-NEXT: ttg.barrier warp local
  // CLEANUP-NEXT: ttng.arrive_barrier {{.*}}, 4 {per_warp}
  tt.func @arrival_after_initialized_shared_alloc(%data: tensor<512xi32, #store>) -> tensor<512xi32, #store> {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %mem = ttg.local_alloc %data : (tensor<512xi32, #store>) -> !ttg.memdesc<512xi32, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %result = ttg.local_load %mem : !ttg.memdesc<512xi32, #shared, #smem, mutable> -> tensor<512xi32, #store>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return %result : tensor<512xi32, #store>
  }

  // A pure layout conversion can access shared scratch after the CTA barrier.
  // The first arrival needs a warp barrier to publish the scratch reads.
  // The store-to-load CTA barrier covers both arrivals around the pure add.
  // CLEANUP-LABEL: @arrival_after_scratch_conversion
  // CLEANUP: ttg.barrier local
  // CLEANUP-NEXT: %[[CONVERTED:.*]] = ttg.convert_layout
  // CLEANUP-NEXT: ttg.barrier warp local
  // CLEANUP-NEXT: ttng.arrive_barrier {{.*}}, 4 {per_warp}
  // CLEANUP-NEXT: ttg.local_store
  // CLEANUP-NEXT: ttg.barrier local
  // CLEANUP-NEXT: ttng.arrive_barrier {{.*}}, 4 :
  // CLEANUP-NEXT: %{{.*}} = arith.addi %[[CONVERTED]], %[[CONVERTED]]
  // CLEANUP-NEXT: ttng.arrive_barrier {{.*}}, 4 :
  // CLEANUP-NEXT: %{{.*}} = ttg.local_load
  // CLEANUP-NEXT: %[[RESULT:.*]] = arith.addi
  // CLEANUP-NEXT: ttng.wait_barrier
  // CLEANUP: ttng.inval_barrier
  // CLEANUP-NEXT: tt.return %[[RESULT]]
  tt.func @arrival_after_scratch_conversion(%data: tensor<512xi32, #store>) -> tensor<512xi32, #load> {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %mem = ttg.local_alloc : () -> !ttg.memdesc<512xi32, #shared, #smem, mutable>
    ttng.init_barrier %bar, 12 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %converted = ttg.convert_layout %data : tensor<512xi32, #store> -> tensor<512xi32, #load>
    ttng.arrive_barrier %bar, 4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_store %data, %mem : tensor<512xi32, #store> -> !ttg.memdesc<512xi32, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %sum = arith.addi %converted, %converted : tensor<512xi32, #load>
    ttng.arrive_barrier %bar, 4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %loaded = ttg.local_load %mem : !ttg.memdesc<512xi32, #shared, #smem, mutable> -> tensor<512xi32, #load>
    %result = arith.addi %sum, %loaded : tensor<512xi32, #load>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return %result : tensor<512xi32, #load>
  }

  // CLEANUP-LABEL: @store_before_arrival
  // CLEANUP: tt.store
  // CLEANUP-NEXT: tt.return
  tt.func private @store_before_arrival(%out: !tt.ptr<i32>, %value: i32) attributes {noinline = true} {
    tt.store %out, %value : !tt.ptr<i32>
    tt.return
  }

  // Each worker calls this helper. Both arrivals publish the pending store
  // from the callee, so they can share one warp barrier.
  // CLEANUP-LABEL: @arrival_after_call
  // CLEANUP: ttng.init_barrier {{.*}}, 8 :
  // CLEANUP: ttg.barrier local
  // CLEANUP-NEXT: tt.call @store_before_arrival
  // CLEANUP-NEXT: ttg.barrier warp local
  // CLEANUP-NEXT: ttng.arrive_barrier {{.*}}, 4 {per_warp}
  // CLEANUP-NEXT: ttng.arrive_barrier {{.*}}, 4 {per_warp}
  tt.func private @arrival_after_call(%out: !tt.ptr<i32>, %value: i32) attributes {noinline = true} {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    tt.call @store_before_arrival(%out, %value) : (!tt.ptr<i32>, i32) -> ()
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  tt.func @shared_arrival_helper(%out0: !tt.ptr<i32>, %out1: !tt.ptr<i32>, %value: i32) {
    ttg.warp_specialize(%out0, %out1, %value)
    default {
      ttg.warp_yield
    }
    partition0(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %v: i32) num_warps(4) {
      tt.call @arrival_after_call(%x, %v) : (!tt.ptr<i32>, i32) -> ()
      ttg.warp_return
    }
    partition1(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %v: i32) num_warps(4) {
      tt.call @arrival_after_call(%y, %v) : (!tt.ptr<i32>, i32) -> ()
      ttg.warp_return
    } : (!tt.ptr<i32>, !tt.ptr<i32>, i32) -> ()
    tt.return
  }

  // The store ends warp coverage on one path through the join.
  // FOLD-LABEL: @distributed_arrival_cfg_join
  // FOLD: ttng.init_barrier {{.*}}, 4 :
  // FOLD: cf.cond_br %{{.*}}, ^{{bb[0-9]+}}, ^[[JOIN:bb[0-9]+]]
  // FOLD: tt.store
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: cf.br ^[[JOIN]]
  // FOLD: ^[[JOIN]]:
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 4 {per_warp}
  tt.func @distributed_arrival_cfg_join(%condition: i1, %out: !tt.ptr<i32>, %value: i32) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    scf.if %condition {
      tt.store %out, %value : !tt.ptr<i32>
    }
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Thread zero can issue both arrivals after the initialization barrier.
  // FOLD-LABEL: @consecutive_scalar_arrivals
  // FOLD: ttng.init_barrier {{.*}}, 2 :
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 1 :
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 1 :
  // FOLD-NEXT: ttng.wait_barrier
  tt.func @consecutive_scalar_arrivals() {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // The scalar arrival contributes as much as the four warp expectations.
  // FOLD-LABEL: @arrival_with_expect_tx
  // FOLD: ttng.init_barrier {{.*}}, 8 :
  // FOLD: ttng.arrive_barrier {{.*}}, 4 :
  // FOLD: ttg.barrier warp local
  // FOLD-NEXT: ttng.barrier_expect {{.*}}, 0 {per_warp},
  tt.func @arrival_with_expect_tx(%out: !tt.ptr<i32>, %value: i32) {
    %phase = arith.constant 0 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.store %out, %value : !tt.ptr<i32>
    ttng.barrier_expect %bar, 0, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Scalar and distributed expectations contribute to the same phase.
  // FOLD-LABEL: @multiple_expectations_per_phase
  // FOLD: ttng.init_barrier {{.*}}, 8 :
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.barrier_expect %[[BAR:.*]], 0 {fromCTA = 0 : i32}, %[[PRED:.*]] :
  // FOLD-NEXT: ttng.arrive_barrier %[[BAR]], 3, %[[PRED]] {fromCTA = 0 : i32} :
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: tt.store
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.barrier_expect %[[BAR]], 0 {per_warp}, %[[PRED]] :
  tt.func @multiple_expectations_per_phase(%pred: i1, %out: !tt.ptr<i32>, %value: i32) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.barrier_expect %bar, 0 {fromCTA = 0 : i32}, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    ttng.barrier_expect %bar, 0, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %phase, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Both paths can publish per warp at loop exit. The slow path completes its
  // asynchronous store before contributing to the expectation.
  // FOLD-LABEL: @expectation_after_loop_exit
  // FOLD: ttng.init_barrier %[[BAR:.*]], 4 :
  // FOLD: tt.store
  // FOLD-NEXT: cf.cond_br %{{.*}}, ^[[PREHEADER:bb[0-9]+]], ^[[SLOW:bb[0-9]+]]
  // FOLD: ^[[SLOW]]:
  // FOLD-NEXT: ttng.async_tma_store_wait
  // FOLD-NEXT: cf.br ^[[PREHEADER]]
  // FOLD: ^[[PREHEADER]]:
  // FOLD-NEXT: %[[MORE:.*]] = arith.cmpi
  // FOLD-NEXT: cf.cond_br %[[MORE]], ^{{bb[0-9]+}}(%{{.*}} : i32), ^[[DONE:bb[0-9]+]]
  // FOLD: ^[[DONE]]:
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.barrier_expect %[[BAR]], 0 {per_warp}, %{{.*}} :
  // FOLD-NEXT: ttng.wait_barrier
  // FOLD-NOT: ttng.arrive_barrier
  // FOLD: tt.return
  tt.func @expectation_after_loop_exit(%out: !tt.ptr<i32>, %value: i32, %condition: i1, %iterations: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    cf.cond_br %condition, ^preheader, ^slow
  ^slow:
    ttng.async_tma_store_wait {pendings = 0 : i32}
    cf.br ^preheader
  ^preheader:
    %more = arith.cmpi slt, %c0, %iterations : i32
    cf.cond_br %more, ^loop(%c0 : i32), ^done
  ^loop(%i: i32):
    %next = arith.addi %i, %c1 : i32
    %again = arith.cmpi slt, %next, %iterations : i32
    cf.cond_br %again, ^loop(%next : i32), ^done
  ^done:
    ttng.barrier_expect %bar, 0, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Bound both physical arrivals and total bytes across a phase. These
  // barriers have no asynchronous users and can be invalidated while pending.
  // FOLD-LABEL: @expectation_count_limits
  // FOLD: ttng.init_barrier {{.*}}, 1048572 :
  // FOLD: ttng.init_barrier {{.*}}, 262144 :
  // FOLD: ttng.init_barrier {{.*}}, 8 :
  // FOLD: ttng.init_barrier {{.*}}, 2 :
  // FOLD: ttg.barrier warp local
  // FOLD-NEXT: ttng.barrier_expect {{.*}}, 0 {per_warp},
  // FOLD-NEXT: ttng.barrier_expect {{.*}}, 524284 {per_warp},
  // FOLD: ttng.barrier_expect {{.*}}, 0,
  // FOLD: ttng.barrier_expect {{.*}}, 524288,
  tt.func @expectation_count_limits(%pred: i1, %out: !tt.ptr<i32>, %value: i32) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %a, 262143 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %b, 262144 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %c = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %c, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %d = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %d, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    ttng.barrier_expect %a, 0, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.barrier_expect %c, 524284, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.store %out, %value : !tt.ptr<i32>
    ttng.barrier_expect %b, 0, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.store %out, %value : !tt.ptr<i32>
    ttng.barrier_expect %d, 524288, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %a : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %b : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %c : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %d : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // The first counter escapes to the helper. Its select can target either
  // counter even though only the second has a buffer ID in the helper.
  // FOLD-LABEL: @arrival_with_selected_barrier
  // FOLD: ttng.init_barrier {{.*}}, 1 :
  // FOLD: ttng.arrive_barrier {{.*}}, 1 :
  tt.func @arrival_with_selected_barrier(%condition: i1, %out: !tt.ptr<i32>, %value: i32) {
    %first = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %first, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    ttng.arrive_barrier %first, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.call @select_and_arrive(%first, %condition, %out, %value) : (!ttg.memdesc<1xi64, #shared, #smem, mutable>, i1, !tt.ptr<i32>, i32) -> ()
    tt.return
  }

  // FOLD-LABEL: @select_and_arrive
  // FOLD: ttng.init_barrier {{.*}}, 1 :
  // FOLD: ttng.arrive_barrier {{.*}}, 1 :
  // FOLD: arith.select
  // FOLD: ttng.arrive_barrier {{.*}}, 1 :
  tt.func private @select_and_arrive(%first: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %condition: i1, %out: !tt.ptr<i32>, %value: i32) attributes {noinline = true} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %second = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %second, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    ttng.arrive_barrier %second, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %first, %c0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %second, %c0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %selected = arith.select %condition, %first, %second : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %selected, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %selected, %c1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#per_cta = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#broadcast = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:107"} {
  // Each barrier receives one local, one routed, and two multicast contributions.
  // FOLD-LABEL: @distributed_arrival_cta_routes
  // FOLD: ttng.init_barrier {{.*}}, 16 :
  // FOLD: ttng.arrive_barrier {{.*}}, 4 :
  // FOLD: ttng.arrive_barrier {{.*}}, 4 {fromCTA = 0 : i32, per_warp} :
  // FOLD: ttng.arrive_barrier {{.*}}, 4 {multicastCTA = 1 : i32, per_warp} :
  // FOLD-NEXT: ttng.wait_barrier
  tt.func @distributed_arrival_cta_routes() {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.init_barrier %bar, 4 : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.arrive_barrier %bar, 1 {fromCTA = 0 : i32} : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.arrive_barrier %bar, 1 {multicastCTA = 1 : i32} : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    tt.return
  }

  // Both CTAs contribute their warps to the same physical barrier.
  // FOLD-LABEL: @distributed_arrival_broadcast
  // FOLD: ttng.init_barrier {{.*}}, 4 :
  // FOLD: ttng.arrive_barrier {{.*}}, 4 {per_warp} :
  // FOLD-NEXT: ttng.wait_barrier
  tt.func @distributed_arrival_broadcast(%out: !tt.ptr<i32>, %value: i32) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    tt.return
  }

  // Scaling fits the logical count but overflows the physical count: 131072 * 4 * 2.
  // PREP-LABEL: @distributed_arrival_physical_count_overflow
  // PREP: ttng.init_barrier {{.*}}, 131072 :
  // PREP: ttng.arrive_barrier {{.*}}, 131071 :
  // PREP: ttng.arrive_barrier {{.*}}, 1 :
  tt.func @distributed_arrival_physical_count_overflow(%out: !tt.ptr<i32>) {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    ttng.init_barrier %bar, 131072 : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    ttng.arrive_barrier %bar, 131071 : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    tt.store %out, %phase : !tt.ptr<i32>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    tt.return
  }

  // Routed scalar and per-warp expectations each contribute once per CTA.
  // FOLD-LABEL: @distributed_expect_cta_routes
  // FOLD: ttng.init_barrier %[[BAR:.*]], 8 :
  // FOLD: ttng.barrier_expect %[[BAR]], 0 {fromCTA = 0 : i32, per_warp}, %[[PRED:.*]] :
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.barrier_expect %[[BAR]], 0 {fromCTA = 0 : i32}, %[[PRED]] :
  // FOLD-NEXT: ttng.arrive_barrier %[[BAR]], 3, %[[PRED]] {fromCTA = 0 : i32} :
  // FOLD-NEXT: ttng.wait_barrier
  tt.func @distributed_expect_cta_routes(%out: !tt.ptr<i32>, %value: i32) {
    %phase = arith.constant 0 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.init_barrier %bar, 2 : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    ttng.barrier_expect %bar, 0 {fromCTA = 0 : i32}, %true : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttg.barrier local
    ttng.barrier_expect %bar, 0 {fromCTA = 0 : i32}, %true : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    tt.return
  }

  // The shared barrier's physical arrival count would be 131072 * 4 * 2.
  // PREP-LABEL: @distributed_expect_physical_count_overflow
  // PREP: ttng.init_barrier %[[BAR:.*]], 131072 :
  // PREP: ttng.barrier_expect %[[BAR]], 0,
  tt.func @distributed_expect_physical_count_overflow(%out: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %count = arith.constant 131072 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    ttng.init_barrier %bar, 131072 : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    scf.for %i = %c0 to %count step %c1 : i32 {
      tt.store %out, %i : !tt.ptr<i32>
      ttng.barrier_expect %bar, 0, %true : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    }
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #broadcast, #smem, mutable>
    tt.return
  }

  tt.func private @pure_before_arrival(%value: i32) -> i32 attributes {noinline = true, "ttg.num-warps" = 2 : i32} {
    tt.return %value : i32
  }

  // The preceding CTA barrier covers the arrival across the pure call.
  // CLEANUP-LABEL: @outlined_arrival_uses_full_count
  // CLEANUP: ttng.init_barrier {{.*}}, 1 :
  // CLEANUP: ttg.barrier local
  // CLEANUP-NEXT: %[[VALUE:.*]] = tt.call @pure_before_arrival
  // CLEANUP-NEXT: ttng.arrive_barrier {{.*}}, 1 :
  // CLEANUP: tt.return %[[VALUE]]
  tt.func private @outlined_arrival_uses_full_count(%value: i32) -> i32 attributes {noinline = true, "ttg.num-warps" = 2 : i32} {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttg.barrier local
    %result = tt.call @pure_before_arrival(%value) : (i32) -> i32
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.wait_barrier %bar, %phase : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<2xi64, #per_cta, #smem, mutable>
    tt.return %result : i32
  }

  // Keep the outlined functions reachable by the dataflow analysis.
  tt.func @call_outlined_arrival(%value: i32) -> i32 attributes {"ttg.num-warps" = 2 : i32} {
    %result = tt.call @outlined_arrival_uses_full_count(%value) : (i32) -> i32
    tt.return %result : i32
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Expectations follow captured and loop-carried views of one allocation.
  // PREP-LABEL: @distributed_expect_loop_carried_view
  // PREP: ttng.init_barrier {{.*}}, 4 :
  // PREP: ttg.barrier warp local
  // PREP-NEXT: ttng.barrier_expect {{.*}}, 0 {per_warp},
  // PREP: ttng.inval_barrier
  tt.func @distributed_expect_loop_carried_view(%n: i32, %index: i32) {
    %bars = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %bar = ttg.memdesc_index %bars[%index] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%n, %index, %bars, %bar)
    default {
      ttg.warp_yield
    }
    partition0(%limit: i32, %idx: i32, %storage: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %initial: !ttg.memdesc<1xi64, #shared, #smem, mutable>) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %true = arith.constant true
      %result:2 = scf.for %i = %c0 to %limit step %c1 iter_args(%iter = %initial, %phase = %c0) -> (!ttg.memdesc<1xi64, #shared, #smem, mutable>, i32) : i32 {
        ttng.barrier_expect %iter, 0, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %iter, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %next = ttg.memdesc_index %storage[%idx] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %next_phase = arith.xori %phase, %c1 : i32
        scf.yield %next, %next_phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>, i32
      }
      ttg.warp_return
    } : (i32, i32, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // The launch rendezvous converges both roles before their first arrivals.
  // PREP-LABEL: @role_entry_arrivals
  // PREP: default {
  // PREP-NEXT: ttng.arrive_barrier {{.*}}, 1 :
  // PREP: partition0(
  // PREP-NEXT: ttng.arrive_barrier {{.*}}, 1 :
  // PREP-NEXT: ttg.warp_return
  tt.func @role_entry_arrivals() {
    %phase = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%bar)
    default {
      ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.warp_yield
    }
    partition0(%ready: !ttg.memdesc<1xi64, #shared, #smem, mutable>) num_warps(4) {
      ttng.arrive_barrier %ready, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Different-width producers can own successive phases of the same barrier.
  // FOLD-LABEL: @expectations_with_different_warp_counts
  // FOLD: ttng.init_barrier {{.*}}, 1 :
  // FOLD: ttng.barrier_expect {{.*}}, 0,
  // FOLD: ttng.barrier_expect {{.*}}, 0,
  tt.func @expectations_with_different_warp_counts(%out: !tt.ptr<i32>, %value: i32) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    ttng.barrier_expect %bar, 0, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%bar)
    default {
      ttg.warp_yield
    }
    partition0(%captured: !ttg.memdesc<1xi64, #shared, #smem, mutable>) num_warps(2) {
      %c1 = arith.constant 1 : i32
      %pred = arith.constant true
      ttng.barrier_expect %captured, 0, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttng.wait_barrier %captured, %c1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Descriptor forwarding preserves the common software count scale.
  // FOLD-LABEL: @software_arrival_same_allocation_join
  // FOLD: ttng.init_barrier {{.*}}, 4 :
  // FOLD: ttng.init_barrier {{.*}}, 4 :
  // FOLD: ttng.arrive_barrier {{.*}}, 4 {per_warp}
  // FOLD: ttng.wait_barrier {{.*}} deps {{.*}}
  tt.func @software_arrival_same_allocation_join(%condition: i1, %out: !tt.ptr<i32>, %value: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %bars = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %first = ttg.memdesc_index %bars[%c0] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %second = ttg.memdesc_index %bars[%c1] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %first, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %second, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    tt.store %out, %value : !tt.ptr<i32>
    %joined = scf.if %condition -> (!ttg.memdesc<1xi64, #shared, #smem, mutable>) {
      scf.yield %first : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    } else {
      scf.yield %second : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    }
    %selected = arith.select %condition, %joined, %first : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %selected, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %selected, %c0 deps %bars : !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    tt.return
  }

}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
!desc = !tt.tensordesc<16x64xf16, #shared>
!tile = !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
!values = tensor<16x64xf16, #blocked>
!counter = !ttg.memdesc<1xi64, #barrier, #smem, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // INFER-LABEL: @infer_async
  // INFER: ttng.fence_sync_restrict async_release
  // INFER-NEXT: ttng.arrive_barrier {{.*}} sem relaxed scope cluster
  // INFER: ttng.wait_barrier {{.*}} sem relaxed scope cluster
  // INFER-NEXT: ttng.fence_sync_restrict async_acquire
  // INFER: ttng.async_tma_copy_local_to_global
  tt.func @infer_async(%desc: !desc, %data: !values) {
    %c0 = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 1 : !counter
    %mem = ttg.local_alloc %data : (!values) -> !tile
    ttng.arrive_barrier %bar, 1 : !counter
    ttng.wait_barrier %bar, %c0 : !counter
    ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %mem : !desc, !tile
    ttng.async_tma_store_wait {pendings = 0 : i32}
    tt.return
  }

  // All readers execute the non-cumulative release before the warp leader
  // signals that the TMA partition can overwrite the tile.
  // INFER-LABEL: @infer_read_before_tma
  // INFER: ttg.local_load
  // INFER-NEXT: ttng.fence_sync_restrict async_release_read
  // INFER-NEXT: ttg.barrier warp local
  // INFER-NEXT: ttng.arrive_barrier {{.*}} sem relaxed scope cluster
  // INFER: ttng.wait_barrier {{.*}} sem relaxed scope cluster
  // INFER-NEXT: ttng.fence_sync_restrict async_acquire
  // INFER: ttng.barrier_expect
  // INFER: ttng.async_tma_copy_global_to_local
  // INFER: ttng.wait_barrier {{.*}} :
  tt.func @infer_read_before_tma(%desc: !desc, %data: !values) -> !values {
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 1 : !counter
    %mem = ttg.local_alloc %data : (!values) -> !tile
    %value = ttg.warp_specialize(%mem, %bar, %desc)
    default {
      %old = ttg.local_load %mem : !tile -> !values
      ttng.arrive_barrier %bar, 1 : !counter
      ttg.warp_yield %old : !values
    }
    partition0(%dst: !tile, %empty: !counter, %src: !desc) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %true = arith.constant true
      %done = ttg.local_alloc : () -> !counter
      ttng.init_barrier %done, 1 : !counter
      ttng.wait_barrier %empty, %c0 : !counter
      ttng.barrier_expect %done, 2048, %true : !counter
      ttng.async_tma_copy_global_to_local %src[%c0, %c0] %dst, %done, %true : !desc, !counter -> !tile
      ttng.wait_barrier %done, %c0 : !counter
      ttng.inval_barrier %done : !counter
      ttg.warp_return
    } : (!tile, !counter, !desc) -> !values
    ttng.inval_barrier %bar : !counter
    tt.return %value : !values
  }

  // Waiting on this counter also acquires a hardware completion.
  // INFER-LABEL: @keep_mixed_completion
  // INFER-NOT: fence_sync_restrict
  // INFER-NOT: sem relaxed
  // INFER: tt.return
  tt.func @keep_mixed_completion(%desc: !desc, %data: !values) -> (!values, !values) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 2 : !counter
    %a = ttg.local_alloc %data : (!values) -> !tile
    %b = ttg.local_alloc : () -> !tile
    ttng.arrive_barrier %bar, 1 : !counter
    ttng.barrier_expect %bar, 2048, %true : !counter
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %b, %bar, %true : !desc, !counter -> !tile
    ttng.wait_barrier %bar, %c0 : !counter
    %x = ttg.local_load %a : !tile -> !values
    %y = ttg.local_load %b : !tile -> !values
    tt.return %x, %y : !values, !values
  }

  // Both proxies read the same shared writes.
  // INFER-LABEL: @keep_mixed_consumers
  // INFER-NOT: fence_sync_restrict
  // INFER-NOT: sem relaxed
  // INFER: tt.return
  tt.func @keep_mixed_consumers(%desc: !desc, %data: !values) -> !values {
    %c0 = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 1 : !counter
    %mem = ttg.local_alloc %data : (!values) -> !tile
    ttng.arrive_barrier %bar, 1 : !counter
    ttng.wait_barrier %bar, %c0 : !counter
    ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %mem : !desc, !tile
    %value = ttg.local_load %mem : !tile -> !values
    ttng.async_tma_store_wait {pendings = 0 : i32}
    tt.return %value : !values
  }

  // Per-warp publication does not order another warp's old payload read.
  // The barrier before the expectation finishes every warp's old payload read.
  // FOLD-LABEL: @distributed_expect_keeps_payload_war
  // FOLD: ttg.local_load
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.barrier_expect {{.*}}, 2048,
  // FOLD-NEXT: ttng.async_tma_copy_global_to_local
  // FOLD-NEXT: ttng.wait_barrier
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.inval_barrier
  tt.func @distributed_expect_keeps_payload_war(%desc: !tt.tensordesc<16x64xf16, #shared>, %data: tensor<16x64xf16, #blocked>) -> tensor<16x64xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %mem = ttg.local_alloc %data : (tensor<16x64xf16, #blocked>) -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttg.barrier local
    %old = ttg.local_load %mem : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    ttng.barrier_expect %bar, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %mem, %bar, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.return %old : tensor<16x64xf16, #blocked>
  }

  // Completion permits another TMA write to the same live payload.
  // CHECK-LABEL: @tma_rows_reuse_payload
  // CHECK: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: {{.*}}ttg.local_load
  // FOLD-LABEL: @tma_rows_reuse_payload
  // FOLD: ttng.init_barrier %[[FIRST:.*]], 1 :
  // FOLD: ttng.init_barrier %[[SECOND:.*]], 1 :
  // FOLD: ttng.barrier_expect %[[FIRST]], 2048, {{.*}} :
  // FOLD-NEXT: ttng.barrier_expect %[[SECOND]], 2048, {{.*}} :
  // FOLD: ttng.async_tma_copy_global_to_local
  // FOLD-NEXT: ttng.wait_barrier
  // FOLD-NEXT: ttng.async_tma_copy_global_to_local
  tt.func @tma_rows_reuse_payload(%desc: !tt.tensordesc<16x64xf16, #shared>) -> tensor<16x64xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %true = arith.constant true
    %first = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %second = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %mem = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.init_barrier %first, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %second, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %first, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %second, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %mem, %first, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %first, %c0 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c16, %c0] %mem, %second, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %second, %c0 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %result = ttg.local_load %mem : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    ttng.inval_barrier %first : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.inval_barrier %second : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.return %result : tensor<16x64xf16, #blocked>
  }

  // Distinct allocation origins keep physical storage reuse conservative.
  // CHECK-LABEL: @tma_payload_distinct_allocations
  // CHECK: ttg.local_alloc {{.*}}allocation.offset = [[PAYLOAD_OFFSET:[0-9]+]] : i32{{.*}}!ttg.memdesc<16x64xf16
  // CHECK: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.local_dealloc
  // CHECK-NEXT: ttg.local_alloc {{.*}}allocation.offset = [[PAYLOAD_OFFSET]] : i32{{.*}}!ttg.memdesc<16x64xf16
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  tt.func @tma_payload_distinct_allocations(%desc: !tt.tensordesc<16x64xf16, #shared>) -> tensor<16x64xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %true = arith.constant true
    %first = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %second = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %first, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %second, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %first, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %second, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %a = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %a, %first, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %first, %c0 deps %a : !ttg.memdesc<1xi64, #barrier, #smem, mutable>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c16, %c0] %b, %second, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %second, %c0 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %result = ttg.local_load %b : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    ttng.inval_barrier %first : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.inval_barrier %second : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.return %result : tensor<16x64xf16, #blocked>
  }

  // The ordinary read must finish before another TMA overwrites the payload.
  // CHECK-LABEL: @tma_payload_after_generic_read
  // CHECK: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: {{.*}}ttg.local_load
  // CHECK-NEXT: ttng.fence_async_shared
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  tt.func @tma_payload_after_generic_read(%desc: !tt.tensordesc<16x64xf16, #shared>) -> tensor<16x64xf16, #blocked> {
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %true = arith.constant true
    %first = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %second = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %mem = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.init_barrier %first, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %second, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %first, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %second, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %mem, %first, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %first, %c0 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %before = ttg.local_load %mem : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    ttng.fence_async_shared {bCluster = false}
    ttng.async_tma_copy_global_to_local %desc[%c16, %c0] %mem, %second, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %second, %c0 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %after = ttg.local_load %mem : !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> tensor<16x64xf16, #blocked>
    %result = arith.addf %before, %after : tensor<16x64xf16, #blocked>
    ttng.inval_barrier %first : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.inval_barrier %second : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.return %result : tensor<16x64xf16, #blocked>
  }

  // A uniform selection preserves completion for either allocation and proxy.
  // CHECK-LABEL: @tma_payload_selected_allocation
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: ttng.async_tma_copy_local_to_global
  tt.func @tma_payload_selected_allocation(%src: !tt.tensordesc<16x64xf16, #shared>, %dst: !tt.tensordesc<16x64xf16, #shared>, %choose: i1) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %a = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    %mem = arith.select %choose, %a, %b : !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %bar, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.async_tma_copy_global_to_local %src[%c0, %c0] %mem, %bar, %true : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.async_tma_copy_local_to_global %dst[%c0, %c0] %mem : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.async_tma_store_wait {pendings = 0 : i32}
    ttg.local_dealloc %a : !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttg.local_dealloc %b : !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: @read_tma_tile
  // CHECK-NOT: ttg.barrier local
  // CHECK: ttg.local_load
  tt.func private @read_tma_tile(%tile: !tile) -> !values attributes {noinline = true} {
    %result = ttg.local_load %tile : !tile -> !values
    tt.return %result : !values
  }

  // Each call waits for its own tile before the nested helper reads it.
  // CHECK-LABEL: @tma_load_read_in_callee
  // CHECK: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: {{.*}}tt.call @read_tma_tile
  tt.func private @tma_load_read_in_callee(%desc: !desc) attributes {noinline = true} {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %tile = ttg.local_alloc : () -> !tile
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.barrier_expect %bar, 2048, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %tile, %bar, %true : !desc, !ttg.memdesc<1xi64, #barrier, #smem, mutable> -> !tile
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %result = tt.call @read_tma_tile(%tile) : (!tile) -> !values
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.print "tile" {hex = false, isSigned = array<i32: 0>} : %result : !values
    tt.return
  }

  tt.func @tma_load_twice(%a: !desc, %b: !desc) {
    tt.call @tma_load_read_in_callee(%a) : (!desc) -> ()
    tt.call @tma_load_read_in_callee(%b) : (!desc) -> ()
    tt.return
  }

  // The caller refills the shared tile as soon as the outlined store returns.
  // PREP-LABEL: @tma_store_for_refill
  // PREP: ttng.async_tma_store_wait
  // PREP-NEXT: tt.return
  tt.func private @tma_store_for_refill(%desc: !desc, %tile: !tile) attributes {noinline = true} {
    %c0 = arith.constant 0 : i32
    ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %tile : !desc, !tile
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    tt.return
  }

  // PREP-LABEL: @tma_refill_after_call
  // PREP: tt.call @tma_store_for_refill
  // PREP-NEXT: ttg.barrier local
  // PREP-NEXT: ttg.local_store
  // PREP: ttng.async_tma_store_wait
  // PREP-NEXT: cf.br ^[[EXIT:bb[0-9]+]]
  // PREP: ^[[EXIT]]:
  // PREP-NEXT: ttg.local_dealloc
  // PREP-NEXT: tt.return
  tt.func public @tma_refill_after_call(%desc: !desc, %store: i1) {
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %zeros = arith.constant dense<0.0> : !values
    %ones = arith.constant dense<1.0> : !values
    %tile = ttg.local_alloc %zeros : (!values) -> !tile
    ttng.fence_async_shared {bCluster = false}
    tt.call @tma_store_for_refill(%desc, %tile) : (!desc, !tile) -> ()
    ttg.local_store %ones, %tile : !values -> !tile
    ttng.fence_async_shared {bCluster = false}
    scf.if %store {
      ttng.async_tma_copy_local_to_global %desc[%c16, %c0] %tile : !desc, !tile
      ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    }
    ttg.local_dealloc %tile : !tile
    tt.return
  }

  // A refill needs all issuing warps to finish their reads. At kernel exit
  // the tile can be released even when the dispatcher still has workers.
  // PREP-LABEL: @tma_refill_after_warp_specialize
  // PREP: ttng.async_tma_store_wait
  // PREP-NEXT: ttg.barrier local
  // PREP-NEXT: ttg.local_store
  // PREP: ttng.async_tma_store_wait
  // PREP-NEXT: ttg.local_dealloc
  // PREP-NEXT: tt.return
  tt.func public @tma_refill_after_warp_specialize(%desc: !desc, %marker: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %zeros = arith.constant dense<0.0> : !values
    %ones = arith.constant dense<1.0> : !values
    ttg.warp_specialize(%marker)
    default {
      ttg.warp_yield
    }
    partition0(%ptr: !tt.ptr<i32>) num_warps(4) {
      %one = arith.constant 1 : i32
      tt.store %ptr, %one : !tt.ptr<i32>
      ttg.warp_return
    } : (!tt.ptr<i32>) -> ()
    %tile = ttg.local_alloc %zeros : (!values) -> !tile
    ttng.fence_async_shared {bCluster = false}
    ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %tile : !desc, !tile
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    ttg.local_store %ones, %tile : !values -> !tile
    ttng.fence_async_shared {bCluster = false}
    ttng.async_tma_copy_local_to_global %desc[%c16, %c0] %tile : !desc, !tile
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    ttg.local_dealloc %tile : !tile
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
!barrier = !ttg.memdesc<1xi64, #shared, #smem, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // The selected slot can alias the wait. Each warp finishes waiting before
  // its leader contributes to the selected phase.
  // FOLD-LABEL: @wait_before_indexed_arrival
  // FOLD: ttng.wait_barrier
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 4 {per_warp}
  tt.func @wait_before_indexed_arrival(%i: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %slot = arith.andi %i, %c1 : i32
    %phase = arith.xori %slot, %c1 : i32
    %bars = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %first = ttg.memdesc_index %bars[%c0] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !barrier
    %second = ttg.memdesc_index %bars[%c1] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !barrier
    %selected = ttg.memdesc_index %bars[%slot] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !barrier
    ttng.init_barrier %first, 1 : !barrier
    ttng.init_barrier %second, 1 : !barrier
    ttg.barrier local
    ttng.arrive_barrier %first, 1 : !barrier
    ttng.wait_barrier %first, %c0 : !barrier
    ttng.arrive_barrier %selected, 1 : !barrier
    ttng.wait_barrier %selected, %phase : !barrier
    tt.return
  }

  // The same progress guarantee holds for a distributed expectation.
  // FOLD-LABEL: @wait_before_distributed_expectation
  // FOLD: ttng.wait_barrier
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.wait_barrier
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.barrier_expect {{.*}}, 0 {per_warp},
  // FOLD-NEXT: ttng.wait_barrier
  tt.func @wait_before_distributed_expectation(%pred: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.barrier_expect %bar, 0, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    ttng.wait_barrier %bar, %c0, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.barrier_expect %bar, 0, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c1, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Each warp finishes its wait before contributing to the next phase.
  // FOLD-LABEL: @wait_before_distributed_arrival
  // FOLD: ttng.wait_barrier
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.wait_barrier
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 4, {{.*}} {per_warp}
  // FOLD-NEXT: ttng.wait_barrier
  // FOLD-NEXT: ttg.barrier local
  // FOLD-NEXT: ttng.inval_barrier
  tt.func @wait_before_distributed_arrival(%pred: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    ttng.wait_barrier %bar, %c0, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %bar, 1, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.wait_barrier %bar, %c1, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }

  // Join after the wait on the backedge. This orders both the next arrival
  // and invalidation without an extra barrier on entry.
  // FOLD-LABEL: @distributed_arrival_on_backedge
  // FOLD: cf.br ^[[HEADER:bb[0-9]+]]
  // FOLD: arith.cmpi
  // FOLD-NEXT: cf.cond_br
  // FOLD: ttng.arrive_barrier {{.*}}, 1 :
  // FOLD-NEXT: ttg.barrier local
  // FOLD: ttng.wait_barrier
  // FOLD: ttg.barrier local
  // FOLD-NEXT: cf.br ^[[HEADER]]
  tt.func @distributed_arrival_on_backedge(%iterations: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    scf.for %i = %c0 to %iterations step %c1 : i32 {
      ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.barrier local
      %phase = arith.andi %i, %c1 : i32
      ttng.wait_barrier %bar, %phase : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    }
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#per_cta = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
!counter = !ttg.memdesc<2xi64, #per_cta, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:107"} {
  // Both CTAs observe phase zero before CTA 0 contributes to phase one.
  // The local arrivals keep phase one open until every warp repeats the wait.
  // FOLD-LABEL: @routed_expectation_after_wait
  // FOLD: ttng.wait_barrier
  // FOLD: ttng.wait_barrier
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.barrier_expect {{.*}}, 0 {fromCTA = 0 : i32, per_warp},
  tt.func @routed_expectation_after_wait() {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %bar = ttg.local_alloc : () -> !counter
    ttng.init_barrier %bar, 2 : !counter
    ttng.barrier_expect %bar, 0, %true : !counter
    ttng.barrier_expect %bar, 0, %true : !counter
    ttng.wait_barrier %bar, %c0 : !counter
    ttng.cluster_barrier
    ttng.wait_barrier %bar, %c0 : !counter
    ttng.barrier_expect %bar, 0 {fromCTA = 0 : i32}, %true : !counter
    ttng.barrier_expect %bar, 0, %true : !counter
    ttng.wait_barrier %bar, %c1 : !counter
    ttng.inval_barrier %bar : !counter
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!bar = !ttg.memdesc<1xi64, #shared, #ttg.shared_memory, mutable>
!dst = !ttg.memdesc<4096xf32, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @bulk_wait
  // FOLD-LABEL: @bulk_wait
  // FOLD: ttng.init_barrier {{.*}}, 8 :
  // FOLD: ttng.barrier_expect {{.*}}, 10240,
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 3,
  // FOLD: ttng.async_bulk_copy_global_to_local
  // FOLD-NEXT: ttg.barrier warp local
  // FOLD-NEXT: ttng.arrive_barrier {{.*}}, 4 {per_warp}
  tt.func @bulk_wait(%src: !tt.ptr<f32>) {
    %true = arith.constant true
    %phase = arith.constant 0 : i32
    %dst = ttg.local_alloc : () -> !dst
    %bar = ttg.local_alloc : () -> !bar
    ttng.init_barrier %bar, 2 : !bar
    // CHECK: ttng.init_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.barrier_expect
    // CHECK-NEXT: ttng.async_bulk_copy_global_to_local
    // CHECK: ttng.wait_barrier
    ttng.barrier_expect %bar, 10240, %true : !bar
    ttng.async_bulk_copy_global_to_local %src, %dst, 10240, %bar, %true : !tt.ptr<f32>, !dst, !bar
    ttng.arrive_barrier %bar, 1 : !bar
    ttng.wait_barrier %bar, %phase : !bar
    ttng.inval_barrier %bar : !bar
    tt.return
  }
}

// -----

#write = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#left = #ttg.linear<{register = [], lane = [[1], [2], [4], [8], [16]], warp = [[64], [32]], block = []}>
#right = #ttg.linear<{register = [], lane = [[1], [2], [4], [8], [32]], warp = [[16], [64]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Only one reader executes, so each arm can rendezvous at its own load.
  // PREP-LABEL: @shared_barrier_in_each_arm
  // PREP: ttg.local_alloc
  // PREP-NEXT: cf.cond_br
  // PREP: ^bb{{[0-9]+}}:
  // PREP-NEXT: ttg.barrier local
  // PREP-NEXT: ttg.local_load
  // PREP: ^bb{{[0-9]+}}:
  // PREP-NEXT: ttg.barrier local
  // PREP-NEXT: ttg.local_load
  // PREP-NOT: ttg.barrier
  // PREP: tt.return
  tt.func @shared_barrier_in_each_arm(%cond: i1, %data: tensor<128xi32, #write>, %left_out: tensor<128x!tt.ptr<i32>, #left>, %right_out: tensor<128x!tt.ptr<i32>, #right>) {
    %tile = ttg.local_alloc %data : (tensor<128xi32, #write>) -> !ttg.memdesc<128xi32, #shared, #smem>
    scf.if %cond {
      %value = ttg.local_load %tile : !ttg.memdesc<128xi32, #shared, #smem> -> tensor<128xi32, #left>
      tt.store %left_out, %value : tensor<128x!tt.ptr<i32>, #left>
    } else {
      %value = ttg.local_load %tile : !ttg.memdesc<128xi32, #shared, #smem> -> tensor<128xi32, #right>
      tt.store %right_out, %value : tensor<128x!tt.ptr<i32>, #right>
    }
    tt.return
  }
}

// -----

#linear = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#lanes = #ttg.linear<{register = [], lane = [[2], [1], [4], [8], [16]], warp = [[32], [64]], block = []}>
#warps = #ttg.linear<{register = [], lane = [[1], [2], [4], [8], [16]], warp = [[64], [32]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!mem = !ttg.memdesc<128xi64, #shared, #ttg.shared_memory, mutable>
!tile = tensor<128xi64, #linear>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  // A loop backedge reuses the same bytes in each warp.
  // CHECK-LABEL: @shared_store_loop
  // CHECK: ttg.barrier warp local
  // CHECK-NEXT: ttg.local_store
  tt.func @shared_store_loop(%values: !tile, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %slot = ttg.local_alloc : () -> !mem
    scf.for %i = %c0 to %n step %c1 : i32 {
      ttg.local_store %values, %slot : !tile -> !mem
    }
    tt.return
  }

  // CHECK-LABEL: @shared_permute_lanes
  // CHECK: ttg.local_alloc
  // CHECK-NEXT: ttg.barrier warp local
  // CHECK-NEXT: {{.*}}ttg.local_load
  tt.func @shared_permute_lanes(%values: !tile) -> tensor<128xi64, #lanes> {
    %slot = ttg.local_alloc %values : (!tile) -> !mem
    %v = ttg.local_load %slot : !mem -> tensor<128xi64, #lanes>
    tt.return %v : tensor<128xi64, #lanes>
  }

  // The second load needs region order for the original store.
  // CHECK-LABEL: @shared_permute_warps_after_lanes
  // CHECK: ttg.local_alloc
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: {{.*}}ttg.local_load
  // CHECK-NEXT: {{.*}}ttg.local_load
  tt.func @shared_permute_warps_after_lanes(%values: !tile) -> (tensor<128xi64, #lanes>, tensor<128xi64, #warps>) {
    %slot = ttg.local_alloc %values : (!tile) -> !mem
    %x = ttg.local_load %slot : !mem -> tensor<128xi64, #lanes>
    %y = ttg.local_load %slot : !mem -> tensor<128xi64, #warps>
    tt.return %x, %y : tensor<128xi64, #lanes>, tensor<128xi64, #warps>
  }

  // Warp one of the low view writes the same bytes as warp zero of the high view.
  // CHECK-LABEL: @shared_shifted_origins
  // CHECK: ttg.local_store
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_store
  // CHECK: ttg.local_store
  // CHECK-NEXT: ttg.barrier warp local
  // CHECK-NEXT: {{.*}}ttg.local_load
  tt.func @shared_shifted_origins(%values: !tile, %choose: i1) -> tensor<128xi64, #lanes> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<8x32xi64, #shared, #ttg.shared_memory, mutable>
    %lo = ttg.memdesc_subslice %buf [0, 0] : !ttg.memdesc<8x32xi64, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<4x32xi64, #shared, #ttg.shared_memory, mutable, 8x32>
    %hi = ttg.memdesc_subslice %buf [1, 0] : !ttg.memdesc<8x32xi64, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<4x32xi64, #shared, #ttg.shared_memory, mutable, 8x32>
    %first = ttg.memdesc_reinterpret %lo : !ttg.memdesc<4x32xi64, #shared, #ttg.shared_memory, mutable, 8x32> -> !mem
    %second = ttg.memdesc_reinterpret %hi : !ttg.memdesc<4x32xi64, #shared, #ttg.shared_memory, mutable, 8x32> -> !mem
    ttg.local_store %values, %first : !tile -> !mem
    ttg.local_store %values, %second : !tile -> !mem
    %selected = arith.select %choose, %first, %second : !mem
    ttg.local_store %values, %selected : !tile -> !mem
    %v = ttg.local_load %selected : !mem -> tensor<128xi64, #lanes>
    tt.return %v : tensor<128xi64, #lanes>
  }

  // All four warps access the same 32 elements.
  // CHECK-LABEL: @shared_replicated_warp
  // CHECK: ttg.local_alloc
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: {{.*}}ttg.local_load
  tt.func @shared_replicated_warp(%values: tensor<32xi64, #linear>) -> tensor<32xi64, #linear> {
    %slot = ttg.local_alloc %values : (tensor<32xi64, #linear>) -> !ttg.memdesc<32xi64, #shared, #ttg.shared_memory, mutable>
    %v = ttg.local_load %slot : !ttg.memdesc<32xi64, #shared, #ttg.shared_memory, mutable> -> tensor<32xi64, #linear>
    tt.return %v : tensor<32xi64, #linear>
  }
}

// -----

#regs = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#padded = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 8, fp4Padded = true}>
#lanes = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#bytes = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!tile = tensor<128x64xi8, #regs>
!mem = !ttg.memdesc<128x64xi8, #padded, #ttg.shared_memory, mutable>
!raw = !ttg.memdesc<16384xi8, #bytes, #ttg.shared_memory, mutable>
!padding = !ttg.memdesc<8xi8, #bytes, #ttg.shared_memory, mutable, 16384>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // The padding and the packed FP4 bytes have the same warp owner.
  // CHECK-LABEL: @shared_fp4_padding
  // CHECK: ttg.local_alloc
  // CHECK-NEXT: ttg.barrier warp local
  // CHECK-NEXT: {{.*}}ttg.local_load
  tt.func @shared_fp4_padding(%values: !tile) -> !tile {
    %slot = ttg.local_alloc %values : (!tile) -> !mem
    %v = ttg.local_load %slot : !mem -> !tile
    tt.return %v : !tile
  }

  // Bytes 8 through 15 belong to the first group of FP4 padding.
  // CHECK-LABEL: @shared_fp4_padding_alias
  // CHECK: ttg.memdesc_subslice
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_store
  tt.func @shared_fp4_padding_alias(%values: !tile, %bytes: tensor<8xi8, #lanes>) {
    %slot = ttg.local_alloc %values : (!tile) -> !mem
    %raw = ttg.memdesc_reinterpret %slot : !mem -> !raw
    %padding = ttg.memdesc_subslice %raw[8] : !raw -> !padding
    ttg.local_store %bytes, %padding : tensor<8xi8, #lanes> -> !padding
    tt.return
  }
}

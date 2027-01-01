// RUN: triton-opt %s -split-input-file | FileCheck %s
// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-resolve-tma-store-tokens | FileCheck %s --check-prefix=RESOLVE
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv=compute-capability=90 -triton-nvidia-gpu-resolve-tma-store-tokens | FileCheck %s --check-prefix=ALLOC

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#offsets = #ttg.slice<{dim = 0, parent = #blocked}>
#bulk_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: @tma_store_tokens
  // CHECK: %{{.*}} = ttng.async_tma_copy_local_to_global
  // CHECK: %{{.*}} = ttng.async_tma_reduce
  // CHECK: %{{.*}} = ttng.async_tma_scatter
  // CHECK: ttng.async_tma_store_wait %{{.*}} {read_only} deps %{{.*}}
  // RESOLVE-LABEL: @tma_store_tokens
  // RESOLVE: ttng.async_tma_store_wait {pendings = 2 : i32, read_only} deps %{{.*}}
  // RESOLVE: ttng.async_tma_store_wait {pendings = 1 : i32}
  // RESOLVE: ttng.async_tma_store_wait {pendings = 0 : i32}
  tt.func @tma_store_tokens(%desc: !tt.tensordesc<128x128xf32, #shared>,
                            %scatter_desc: !tt.tensordesc<1x128xf32, #shared>,
                            %alloc: !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>,
                            %x: i32,
                            %offsets: tensor<128xi32, #offsets>) {
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
    %tok1 = ttng.async_tma_reduce add, %desc[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
    %tok2 = ttng.async_tma_scatter %scatter_desc[%offsets, %x] %alloc : !tt.tensordesc<1x128xf32, #shared>, tensor<128xi32, #offsets>, i32, !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
    ttng.async_tma_store_wait %tok0 {read_only} deps %alloc : !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
    ttng.async_tma_store_wait %tok1
    ttng.async_tma_store_wait %tok2
    tt.return
  }

  // RESOLVE-LABEL: @loop_carried_tma_store_token
  // RESOLVE: scf.for
  // RESOLVE: ttng.async_tma_store_wait {pendings = 1 : i32}
  // RESOLVE-NOT: ttng.async_tma_store_wait %
  tt.func @loop_carried_tma_store_token(%desc: !tt.tensordesc<128x128xf32, #shared>,
                                        %alloc: !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>,
                                        %lb: i32, %ub: i32, %step: i32,
                                        %x: i32) {
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
    %final = scf.for %iv = %lb to %ub step %step iter_args(%tok = %tok0) -> (!ttg.async.token) : i32 {
      %tok1 = ttng.async_tma_copy_local_to_global %desc[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
      %tok2 = ttng.async_tma_copy_local_to_global %desc[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
      scf.yield %tok1 : !ttg.async.token
    }
    ttng.async_tma_store_wait %final
    tt.return
  }

  // A predicated bulk store commits no group when its predicate is false,
  // so it must not count toward the pending count.
  // RESOLVE-LABEL: @tma_store_token_with_bulk_store
  // RESOLVE: ttng.async_bulk_copy_local_to_global
  // RESOLVE: ttng.async_tma_store_wait {pendings = 0 : i32, read_only} deps %{{.*}}
  tt.func @tma_store_token_with_bulk_store(%desc: !tt.tensordesc<128x128xf32, #shared>,
                                           %alloc: !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>,
                                           %ptr: !tt.ptr<i32>,
                                           %bulk_alloc: !ttg.memdesc<16xi32, #bulk_shared, #ttg.shared_memory, mutable>,
                                           %pred: i1, %x: i32) {
    %tok = ttng.async_tma_copy_local_to_global %desc[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
    ttng.async_bulk_copy_local_to_global %ptr, %bulk_alloc, 48, %pred : !tt.ptr<i32>, !ttg.memdesc<16xi32, #bulk_shared, #ttg.shared_memory, mutable>
    ttng.async_tma_store_wait %tok {read_only} deps %alloc : !ttg.memdesc<128x128xf32, #shared, #ttg.shared_memory>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32, CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
// A reduce token isn't atomic data, so it gets no shared scratch and no
// cross-CTA broadcast: shared memory holds exactly the source allocation.
// ALLOC: "ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 65536 : i32
// ALLOC-LABEL: @reduce_token_multicta
// ALLOC-NOT: allocation.size
// ALLOC: ttng.async_tma_store_wait {pendings = 1 : i32, read_only} deps %{{.*}}
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @reduce_token_multicta(%desc: !tt.tensordesc<128x128xf32, #shared>, %x: i32) {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %tok = ttng.async_tma_reduce add, %desc[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %later = ttng.async_tma_copy_local_to_global %desc[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    ttng.async_tma_store_wait %tok {read_only} deps %alloc : !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    tt.return
  }
}

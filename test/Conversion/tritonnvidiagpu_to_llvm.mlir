// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-resolve-tma-store-tokens --triton-nvidia-gpu-membar='compute-capability=90' --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm=compute-capability=90 --initialize-ws-cluster-barriers=compute-capability=90 -reconcile-unrealized-casts | FileCheck %s
// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-resolve-tma-store-tokens --triton-nvidia-gpu-membar='compute-capability=90 ptx-version=85' --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=85' --initialize-ws-cluster-barriers='compute-capability=90 ptx-version=85' -reconcile-unrealized-casts | FileCheck --check-prefix=PTX85 %s
// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-resolve-tma-store-tokens --triton-nvidia-gpu-membar='compute-capability=90 ptx-version=86' --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=86' --initialize-ws-cluster-barriers='compute-capability=90 ptx-version=86' -reconcile-unrealized-casts | FileCheck --check-prefix=PTX86 %s
// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-resolve-tma-store-tokens --triton-nvidia-gpu-membar='compute-capability=90 ptx-version=93' --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=93' --initialize-ws-cluster-barriers='compute-capability=90 ptx-version=93' -reconcile-unrealized-casts | FileCheck --check-prefix=PTX93 %s
// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-resolve-tma-store-tokens --triton-nvidia-gpu-membar='compute-capability=107 ptx-version=94' --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm='compute-capability=107 ptx-version=94' --initialize-ws-cluster-barriers='compute-capability=107 ptx-version=94' -reconcile-unrealized-casts | FileCheck --check-prefix=RUBIN %s
// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-resolve-tma-store-tokens --triton-nvidia-gpu-membar='compute-capability=90' --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm=compute-capability=90 --initialize-ws-cluster-barriers=compute-capability=90 --canonicalize-llvm-ir -reconcile-unrealized-casts | FileCheck --check-prefix=CLUSTER-MASK %s
// RUN: triton-opt %s -split-input-file -triton-nvidia-gpu-resolve-tma-store-tokens --triton-nvidia-gpu-membar='compute-capability=100 ptx-version=95' --triton-nvidia-gpu-cluster-barrier-mbar-allocator --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=95' --initialize-ws-cluster-barriers='compute-capability=100 ptx-version=95' --canonicalize-llvm-ir -reconcile-unrealized-casts | FileCheck --check-prefix=CANONICALIZE-SM100 %s
// RUN: triton-opt %s -split-input-file --allocate-shared-memory-nv=compute-capability=90 --test-print-buffer-region -verify-diagnostics=only-expected -o /dev/null
// RUN: split-file %s %t
// RUN: triton-opt %t/async-shared-store.mlir --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_90 -mattr=+ptx83 | FileCheck %s --check-prefix=ASYNC-STORE-PTX

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: init_barrier
  tt.func @init_barrier(%alloc: !ttg.memdesc<1xi64, #shared0, #smem>) {
    // CHECK-DAG: [[ONE:%.*]] = llvm.mlir.constant(1 : i32)
    // CHECK-DAG: [[ZERO:%.*]] = llvm.mlir.constant(0 : i32)
    // CHECK: [[WARP:%.*]] = ttg.warp_id
    // CHECK: [[WARP0:%.*]] = llvm.icmp "eq" [[WARP]], [[ZERO]]
    // CHECK: [[ELECT:%.*]] = nvvm.elect.sync
    // CHECK: [[ISSUER:%.*]] = llvm.and [[WARP0]], [[ELECT]] : i1
    // CHECK: nvvm.mbarrier.init %{{.*}}, [[ONE]], predicate = [[ISSUER]]
    // PTX86: [[ONE:%.*]] = llvm.mlir.constant(1 : i32)
    // PTX86: nvvm.mbarrier.init %{{.*}}, [[ONE]], predicate =
    // PTX93: nvvm.mbarrier.init {{.*}} layout = 1, predicate =
    // RUBIN: nvvm.mbarrier.init {{.*}} layout = 1, predicate =
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // RUBIN-LABEL: conditional_barrier_wait
  // PTX93-LABEL: conditional_barrier_wait
  tt.func @conditional_barrier_wait(%alloc: !ttg.memdesc<1xi64, #shared0, #smem>, %phase: i32, %pred: i1) {
    // PTX93: mbarrier.try_wait.parity.phase_type::conditional.shared::cta.b64
    // RUBIN: mbarrier.try_wait.parity.phase_type::conditional.shared::cta.b64
    ttng.wait_barrier %alloc, %phase, %pred, conditional : !ttg.memdesc<1xi64, #shared0, #smem>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: init_barrier_cluster_broadcast
  // CLUSTER-MASK-LABEL: init_barrier_cluster_broadcast
  tt.func @init_barrier_cluster_broadcast() {
    %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    // CHECK-DAG: [[TWO:%.*]] = llvm.mlir.constant(2 : i32)
    // CHECK-DAG: nvg.cluster_id
    // CLUSTER-MASK: [[CTA:%.*]] = nvg.cluster_id
    // CLUSTER-MASK-NOT: llvm.and [[CTA]], {{.*}} : i32
    // CLUSTER-MASK: llvm.icmp "eq" [[CTA]], {{.*}} : i32
    // CHECK: nvvm.mbarrier.init %{{.*}}, [[TWO]], predicate =
    ttng.init_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    ttng.inval_barrier %alloc : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: inval_barrier_cluster_broadcast
  tt.func @inval_barrier_cluster_broadcast(%alloc: !ttg.memdesc<1xi64, #shared0, #smem, mutable>) {
    // CHECK: nvg.cluster_id
    // CHECK: llvm.ptrtoint
    // CHECK: llvm.and
    // CHECK: llvm.inttoptr
    // CHECK: @$0 mbarrier.inval.shared::cta.b64 [$1];
    ttng.inval_barrier %alloc : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: wait_barrier
  tt.func @wait_barrier(%alloc: !ttg.memdesc<1xi64, #shared0, #smem>, %phase: i32, %pred: i1) {
    // CHECK: waitLoop:
    // CHECK: mbarrier.try_wait.parity.shared::cta.b64
    // CHECK: @!complete bra.uni waitLoop
    // CHECK-NOT: skipWait
    // CHECK: %{{[0-9]+}}, %arg1 :
    ttng.wait_barrier %alloc, %phase : !ttg.memdesc<1xi64, #shared0, #smem>
    %true = arith.constant true

    // CHECK: waitLoop:
    // CHECK: mbarrier.try_wait.parity.shared::cta.b64
    // CHECK: @!complete bra.uni waitLoop
    // CHECK-NOT: skipWait
    // CHECK: %{{[0-9]+}}, %arg1 :
    ttng.wait_barrier %alloc, %phase, %true : !ttg.memdesc<1xi64, #shared0, #smem>

    // CHECK: @!$2 bra.uni skipWait
    // CHECK: waitLoop:
    // CHECK: mbarrier.try_wait.parity.shared::cta.b64
    // CHECK: @!complete bra.uni waitLoop
    // CHECK: skipWait:
    // CHECK: %{{[0-9]+}}, %arg1, %arg2 :
    ttng.wait_barrier %alloc, %phase, %pred : !ttg.memdesc<1xi64, #shared0, #smem>
    tt.return
  }

  // CHECK-LABEL: arrive_barrier
  // CHECK-DAG: [[C127:%.*]] = llvm.mlir.constant(127 : i32)
  // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  tt.func @arrive_barrier(%alloc: !ttg.memdesc<1xi64, #shared0, #smem>) {
    // CHECK-NEXT: [[BASE:%.*]] = llvm.extractvalue %arg0[0] : !llvm.struct<(ptr<3>, i32)>
    // CHECK-NOT: nvvm.barrier
    // CHECK-NEXT: [[TID:%.*]] = nvvm.read.ptx.sreg.tid.x
    // CHECK-NEXT: [[RTID:%.*]] = llvm.and [[TID]], [[C127]]
    // CHECK-NEXT: [[IS_ZERO:%.*]] = llvm.icmp "eq" [[RTID]], [[C0]]
    // CHECK-NEXT: "@$0 mbarrier.arrive.shared::cta.b64 _, [$1], 2;", "b,r" [[IS_ZERO]], [[BASE]]
    ttng.arrive_barrier %alloc, 2 : !ttg.memdesc<1xi64, #shared0, #smem>
    tt.return
  }

  // CHECK-LABEL: explicit_mbarrier_ordering
  tt.func @explicit_mbarrier_ordering(%bar: !ttg.memdesc<1xi64, #shared0, #smem>, %phase: i32) {
    // CHECK: mbarrier.arrive.release.cta.shared::cta.b64
    // CHECK: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64
    ttng.arrive_barrier %bar, 1 sem release scope cta : !ttg.memdesc<1xi64, #shared0, #smem>
    ttng.wait_barrier %bar, %phase sem acquire scope cta : !ttg.memdesc<1xi64, #shared0, #smem>
    // Cluster scope does not change the barrier's local address space.
    // CHECK: mbarrier.arrive.release.cluster.shared::cta.b64
    // CHECK: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64
    ttng.arrive_barrier %bar, 1 sem release scope cluster : !ttg.memdesc<1xi64, #shared0, #smem>
    ttng.wait_barrier %bar, %phase sem acquire scope cluster : !ttg.memdesc<1xi64, #shared0, #smem>
    tt.return
  }

  // CHECK-LABEL: arrive_barrier_pred
  // CHECK-DAG: [[C127:%.*]] = llvm.mlir.constant(127 : i32)
  // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  tt.func @arrive_barrier_pred(%alloc: !ttg.memdesc<1xi64, #shared0, #smem>, %pred: i1) {
    // CHECK-NEXT: [[BASE:%.*]] = llvm.extractvalue %arg0[0] : !llvm.struct<(ptr<3>, i32)>
    // CHECK-NOT: nvvm.barrier
    // CHECK-NEXT: [[TID:%.*]] = nvvm.read.ptx.sreg.tid.x
    // CHECK-NEXT: [[RTID:%.*]] = llvm.and [[TID]], [[C127]]
    // CHECK-NEXT: [[IS_ZERO:%.*]] = llvm.icmp "eq" [[RTID]], [[C0]]
    // CHECK-NEXT: [[PRED:%.*]] = llvm.and [[IS_ZERO]], %arg1
    // CHECK-NEXT: "@$0 mbarrier.arrive.shared::cta.b64 _, [$1], 2;", "b,r" [[PRED]], [[BASE]]
    ttng.arrive_barrier %alloc, 2, %pred : !ttg.memdesc<1xi64, #shared0, #smem>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: arrive_barrier_cluster_broadcast
  tt.func @arrive_barrier_cluster_broadcast(%alloc: !ttg.memdesc<1xi64, #shared0, #smem>, %phase: i32) {
    // CHECK-NOT: nvvm.barrier
    // CHECK-NOT: nvg.cluster_id
    // CHECK: llvm.ptrtoint
    // CHECK: llvm.and
    // CHECK: llvm.inttoptr
    // CHECK: mbarrier.arrive.shared::cluster.b64
    // CHECK-NOT: mbarrier.arrive.shared::cta.b64
    ttng.arrive_barrier %alloc, 1 : !ttg.memdesc<1xi64, #shared0, #smem>
    // CHECK: mbarrier.try_wait.parity.shared::cta.b64
    ttng.wait_barrier %alloc, %phase : !ttg.memdesc<1xi64, #shared0, #smem>
    tt.return
  }
}

// -----

#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: arrive_barrier_fromCTA0
  tt.func @arrive_barrier_fromCTA0(%alloc: !ttg.memdesc<2xi64, #barrier, #smem, mutable>, %pred: i1) {
    // CHECK: llvm.icmp "ult"
    // CHECK: nvvm.read.ptx.sreg.cluster.ctarank
    // CHECK: llvm.ptrtoint
    // CHECK: llvm.xor
    // CHECK: mbarrier.arrive.shared::cluster.b64
    ttng.arrive_barrier %alloc, 1, %pred {fromCTA = 0 : i32} : !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    tt.return
  }
}


// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: arrive_barrier_multicast_absent
  tt.func @arrive_barrier_multicast_absent(%alloc: !ttg.memdesc<2xi64, #shared0, #smem, mutable>) {
    // No multicastCTA → non-multicast path.
    // CHECK: mbarrier.arrive.shared::cta.b64
    // CHECK-NOT: mbarrier.arrive.shared::cluster.multicast
    ttng.arrive_barrier %alloc, 1 : !ttg.memdesc<2xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: arrive_barrier_multicast
  tt.func @arrive_barrier_multicast(%alloc: !ttg.memdesc<2xi64, #shared0, #smem, mutable>) {
    // CHECK: mbarrier.arrive.shared::cluster.multicast::cluster::32b.b64 _, [${{.*}}], ${{.*}};
    // CHECK-NOT: mbarrier.arrive.shared::cta.b64
    ttng.arrive_barrier %alloc, 1 {multicastCTA = 1 : i32} : !ttg.memdesc<2xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tma_copy_global_to_local
  // CHECK: elect.sync
  // CHECK: "@$0 cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [$1], [$2, {$3, $4}], [$5];", "b,r,l,r,r,r" {{.*}} : (i1, !llvm.ptr<3>, !llvm.ptr, i32, i32, !llvm.ptr<3>) -> !llvm.void
  // CHECK-NOT: cp.async.bulk.tensor.2d.shared
  // CHECK: return
  tt.func @tma_copy_global_to_local(%tma: !tt.tensordesc<128x128xf32, #shared1>, %alloc: !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #shared0, #smem>, %pred: i1) {
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<1xi64, #shared0, #smem> -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
    tt.return
  }

  // RUBIN-LABEL: tma_copy_global_to_local_report_validity
  // RUBIN: .mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::80000000
  // RUBIN: .mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::8000
  // RUBIN: .mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::80
  // RUBIN: .mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::8
  // RUBIN: .mbarrier::complete_tx::bytes.mbarrier::report::validity::per_element::ff
  tt.func @tma_copy_global_to_local_report_validity(%tma: !tt.tensordesc<128x128xf32, #shared1>, %alloc: !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #shared0, #smem>, %pred: i1) {
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred reportValidity = per_16B_fp32 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<1xi64, #shared0, #smem> -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred reportValidity = per_16B_fp16 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<1xi64, #shared0, #smem> -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred reportValidity = per_16B_fp8 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<1xi64, #shared0, #smem> -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred reportValidity = per_16B_fp4 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<1xi64, #shared0, #smem> -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred reportValidity = per_elem_1B : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<1xi64, #shared0, #smem> -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: async_shared_store
  // CHECK: %[[CTA_ID:.*]] = nvg.cluster_id
  // CHECK: nvvm.mapa {{.*}}, %[[CTA_ID]]
  // CHECK: nvvm.mapa {{.*}}, %[[CTA_ID]]
  // CHECK: llvm.call_intrinsic "llvm.nvvm.st.async"({{.*}}) : (!llvm.ptr<7>, i32, !llvm.ptr<7>) -> ()
  tt.func @async_shared_store(%src: tensor<128xi32, #blocked>, %dst: !ttg.memdesc<128xi32, #shared1, #smem, mutable>, %mbarrier: !ttg.memdesc<2xi64, #shared0, #smem, mutable>) {
    ttng.async_shared_store %src, %dst, %mbarrier : tensor<128xi32, #blocked> -> !ttg.memdesc<128xi32, #shared1, #smem, mutable>, !ttg.memdesc<2xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[1]]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: async_shared_store_predicates_redundant_threads
  // CHECK-DAG: %[[REDUNDANT_MASK:.*]] = llvm.mlir.constant(3 : i32)
  // CHECK: %[[WARP:.*]] = ttg.warp_id
  // CHECK: %[[REDUNDANT_WARP:.*]] = llvm.and %[[WARP]], %[[REDUNDANT_MASK]]
  // CHECK: %[[UNIQUE_THREAD:.*]] = llvm.icmp "eq" %[[REDUNDANT_WARP]]
  // CHECK: "@$3 st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32
  // CHECK-SAME: "r,r,r,b" {{.*}}%[[UNIQUE_THREAD]]
  tt.func @async_shared_store_predicates_redundant_threads(%src: tensor<64xi32, #blocked>, %dst: !ttg.memdesc<64xi32, #shared, #smem, mutable>, %mbarrier: !ttg.memdesc<2xi64, #shared, #smem, mutable>) {
    ttng.async_shared_store %src, %dst, %mbarrier : tensor<64xi32, #blocked> -> !ttg.memdesc<64xi32, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1], [2], [4]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 8 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: expect_barrier_fromCTA0145
  // CHECK-DAG: llvm.mlir.constant(2 : i32)
  tt.func @expect_barrier_fromCTA0145(%barrier: !ttg.memdesc<8xi64, #barrier, #smem, mutable>, %pred: i1) {
    // CHECK: llvm.icmp "ult"
    // CHECK: nvvm.read.ptx.sreg.cluster.ctarank
    // CHECK: llvm.shl
    // CHECK: llvm.ptrtoint
    // CHECK: llvm.xor
    // CHECK: @$0 mbarrier.arrive.expect_tx.shared::cluster.b64 _, [$1], 16384;
    ttng.barrier_expect %barrier, 16384 {fromCTA = 5 : i32}, %pred : !ttg.memdesc<8xi64, #barrier, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: expect_barrier_fromCTA0145_distributed
  // CHECK-DAG: %[[EXPECT_C32:.*]] = llvm.mlir.constant(32 : i32)
  tt.func @expect_barrier_fromCTA0145_distributed(%barrier: !ttg.memdesc<8xi64, #barrier, #smem, mutable>, %pred: i1) {
    // CHECK: nvvm.read.ptx.sreg.tid.x
    // CHECK: %[[EXPECT_LANE:.*]] = llvm.urem %{{.*}}, %[[EXPECT_C32]] : i32
    // CHECK: llvm.icmp "ult" %[[EXPECT_LANE]],
    // CHECK: nvvm.read.ptx.sreg.cluster.ctarank
    // CHECK: llvm.xor
    // CHECK: @$0 mbarrier.arrive.expect_tx.shared::cluster.b64 _, [$1], 4096;
    ttng.barrier_expect %barrier, 16384 {fromCTA = 5 : i32, per_warp}, %pred : !ttg.memdesc<8xi64, #barrier, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true} {
  // CHECK-LABEL: async_shared_store_two_cta_barrier
  // CHECK: nvvm.mapa
  // CHECK: nvvm.mapa
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.inttoptr
  // CHECK: llvm.call_intrinsic "llvm.nvvm.st.async"({{.*}}) : (!llvm.ptr<7>, i32, !llvm.ptr<7>) -> ()
  tt.func @async_shared_store_two_cta_barrier(%src: tensor<128xi32, #blocked>, %dst: !ttg.memdesc<128xi32, #shared1, #smem, mutable>, %mbarrier: !ttg.memdesc<1xi64, #shared0, #smem, mutable>) {
    ttng.async_shared_store %src, %dst, %mbarrier : tensor<128xi32, #blocked> -> !ttg.memdesc<128xi32, #shared1, #smem, mutable>, !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: async_shared_store_f16
  // CHECK: llvm.bitcast {{.*}} : vector<2xf16> to i32
  // CHECK: llvm.call_intrinsic "llvm.nvvm.st.async"({{.*}}) : (!llvm.ptr<7>, i32, !llvm.ptr<7>) -> ()
  tt.func @async_shared_store_f16(%src: tensor<256xf16, #blocked>, %dst: !ttg.memdesc<256xf16, #shared1, #smem, mutable>, %mbarrier: !ttg.memdesc<2xi64, #shared0, #smem, mutable>) {
    ttng.async_shared_store %src, %dst, %mbarrier : tensor<256xf16, #blocked> -> !ttg.memdesc<256xf16, #shared1, #smem, mutable>, !ttg.memdesc<2xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

// TMA copy with barrier mask zero: barrier has no CGALayout -> shared::cta
#shared0_cta = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tma_copy_barrier_mask_zero
  // CHECK: cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes
  // CHECK-NOT: cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier
  tt.func @tma_copy_barrier_mask_zero(%tma: !tt.tensordesc<128x128xf32, #shared1>, %alloc: !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #shared0_cta, #smem>, %pred: i1) {
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<1xi64, #shared0_cta, #smem> -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

// TMA copy with barrier mask non-zero: barrier has CGALayout
#shared0_cluster = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#shared1_cga = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8, CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true} {
  // CHECK-LABEL: tma_copy_barrier_mask_nonzero
  // Barrier pointer is modified when barrier mask != 0
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.inttoptr
  // TMA uses shared::cluster when barrier mask is non-zero
  // CHECK: cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes
  // CHECK-NOT: cp.async.bulk.tensor.2d.shared::cta.global.mbarrier
  tt.func @tma_copy_barrier_mask_nonzero(%tma: !tt.tensordesc<128x128xf32, #shared1_cga>, %alloc: !ttg.memdesc<128x128xf32, #shared1_cga, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #shared0_cluster, #smem>, %pred: i1) {
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred : !tt.tensordesc<128x128xf32, #shared1_cga>, !ttg.memdesc<1xi64, #shared0_cluster, #smem> -> !ttg.memdesc<128x128xf32, #shared1_cga, #smem, mutable>
    tt.return
  }
}

// -----

#shared0_cta = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#shared1_cga = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8, CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true} {
  // CHECK-LABEL: tma_copy_single_cta_barrier_in_two_cta_kernel
  // CHECK: cp.async.bulk.tensor.2d.cta_group::1.shared::cta.global.mbarrier::complete_tx::bytes
  // CHECK-NOT: cp.async.bulk.tensor.2d.cta_group::2
  tt.func @tma_copy_single_cta_barrier_in_two_cta_kernel(%tma: !tt.tensordesc<128x128xf32, #shared1_cga>, %alloc: !ttg.memdesc<128x128xf32, #shared1_cga, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<2xi64, #shared0_cta, #smem>, %pred: i1) {
    ttng.async_tma_copy_global_to_local %tma[%x, %x] %alloc, %barrier, %pred : !tt.tensordesc<128x128xf32, #shared1_cga>, !ttg.memdesc<2xi64, #shared0_cta, #smem> -> !ttg.memdesc<128x128xf32, #shared1_cga, #smem, mutable>
    tt.return
  }
}

// -----

#blocked_offsets = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 1]]}>
#shared0_cluster = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#shared1_split = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttng.two-ctas" = true} {
  // CHECK-LABEL: tma_gather_barrier_mask_nonzero
  // Gather uses shared::cluster when barrier mask is non-zero
  // CHECK: cp.async.bulk.tensor.2d.tile::gather4.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes
  // CHECK-NOT: cp.async.bulk.tensor.2d.tile::gather4.cta_group::1
  tt.func @tma_gather_barrier_mask_nonzero(%tma: !tt.tensordesc<1x128xbf16, #shared1_split>, %alloc: !ttg.memdesc<32x128xbf16, #shared1_split, #smem, mutable>, %x_offsets: tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked_offsets}>>, %y: i32, %barrier: !ttg.memdesc<1xi64, #shared0_cluster, #smem>, %pred: i1) {
    ttng.async_tma_gather %tma[%x_offsets, %y] %alloc, %barrier, %pred : !tt.tensordesc<1x128xbf16, #shared1_split>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked_offsets}>>, i32, !ttg.memdesc<1xi64, #shared0_cluster, #smem>, !ttg.memdesc<32x128xbf16, #shared1_split, #smem, mutable>, i1
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tma_copy_global_to_local_im2col
  // CHECK: elect.sync
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // CHECK-NOT: cp.async.bulk.tensor.4d.shared::cta.global.mbarrier
  // CHECK: return
  tt.func @tma_copy_global_to_local_im2col(%tma: !ttng.tensordesc_im2col<16x64xf32, #shared1>, %alloc: !ttg.memdesc<16x64xf32, #shared1, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #shared0, #smem>, %pred: i1) {
    %off_w = arith.constant 1 : i16
    %off_h = arith.constant 2 : i16
    ttng.async_tma_copy_global_to_local %tma[%x, %x, %x, %x] offsets = [%off_w, %off_h] %alloc, %barrier, %pred : !ttng.tensordesc_im2col<16x64xf32, #shared1>, !ttg.memdesc<1xi64, #shared0, #smem> -> !ttg.memdesc<16x64xf32, #shared1, #smem, mutable>
    tt.return
  }
}

// -----

// Test im2col with multiple TMA messages in the channel dimension (no swizzle).
// Channel dim = 1024 exceeds max 256, requiring 1024/256 = 4 messages.
// With num-warps = 1, the loop iterates 4 times, generating 4 TMA instructions.
// Channel offsets: 0, 256, 512, 768 (computed as copyIdx << 8).
// Pixel offset is always 0 for im2col mode.
#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: tma_copy_global_to_local_im2col_multi_msg
  // CHECK-DAG: llvm.mlir.constant(8 : i32)
  // CHECK-DAG: llvm.mlir.constant(1 : i32)
  // CHECK-DAG: llvm.mlir.constant(2 : i32)
  // CHECK-DAG: llvm.mlir.constant(3 : i32)
  // CHECK: elect.sync
  // Verify 4 TMA messages are generated with offsets computed via shift-left by 8 (multiply by 256)
  // Message 1 (copyIdx=0): offset = 0 << 8 = 0
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // Message 2 (copyIdx=1): offset = 1 << 8 = 256
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // Message 3 (copyIdx=2): offset = 2 << 8 = 512
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // Message 4 (copyIdx=3): offset = 3 << 8 = 768
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // CHECK: return
  tt.func @tma_copy_global_to_local_im2col_multi_msg(%tma: !ttng.tensordesc_im2col<64x1024xf32, #shared2>, %alloc: !ttg.memdesc<64x1024xf32, #shared2, #smem, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #shared0, #smem>, %pred: i1) {
    %off_w = arith.constant 1 : i16
    %off_h = arith.constant 2 : i16
    ttng.async_tma_copy_global_to_local %tma[%x, %x, %x, %x] offsets = [%off_w, %off_h] %alloc, %barrier, %pred : !ttng.tensordesc_im2col<64x1024xf32, #shared2>, !ttg.memdesc<1xi64, #shared0, #smem> -> !ttg.memdesc<64x1024xf32, #shared2, #smem, mutable>
    tt.return
  }
}

// -----

// Test im2col with multiple TMA messages with swizzle enabled.
// swizzlingByteWidth=128, f16 (16-bit) -> block size = (8 * 128) / 16 = 64 elements.
// Channel dim = 256 requires 256/64 = 4 messages.
// Channel offsets: 0, 64, 128, 192 (computed as copyIdx << 6).
// Pixel offset is always 0 for im2col mode.
#shared0_swz = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared_swz = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem_swz = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: tma_copy_global_to_local_im2col_multi_msg_swizzle
  // CHECK-DAG: llvm.mlir.constant(6 : i32)
  // CHECK-DAG: llvm.mlir.constant(1 : i32)
  // CHECK-DAG: llvm.mlir.constant(2 : i32)
  // CHECK-DAG: llvm.mlir.constant(3 : i32)
  // CHECK: elect.sync
  // Verify 4 TMA messages are generated with offsets computed via shift-left by 6 (multiply by 64)
  // Message 1 (copyIdx=0): offset = 0 << 6 = 0
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // Message 2 (copyIdx=1): offset = 1 << 6 = 64
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // Message 3 (copyIdx=2): offset = 2 << 6 = 128
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // Message 4 (copyIdx=3): offset = 3 << 6 = 192
  // CHECK: cp.async.bulk.tensor.4d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
  // CHECK: return
  tt.func @tma_copy_global_to_local_im2col_multi_msg_swizzle(%tma: !ttng.tensordesc_im2col<64x256xf16, #shared_swz>, %alloc: !ttg.memdesc<64x256xf16, #shared_swz, #smem_swz, mutable>, %x: i32, %barrier: !ttg.memdesc<1xi64, #shared0_swz, #smem_swz>, %pred: i1) {
    %off_w = arith.constant 1 : i16
    %off_h = arith.constant 2 : i16
    ttng.async_tma_copy_global_to_local %tma[%x, %x, %x, %x] offsets = [%off_w, %off_h] %alloc, %barrier, %pred : !ttng.tensordesc_im2col<64x256xf16, #shared_swz>, !ttg.memdesc<1xi64, #shared0_swz, #smem_swz> -> !ttg.memdesc<64x256xf16, #shared_swz, #smem_swz, mutable>
    tt.return
  }
}

// -----

#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tma_copy_local_to_global
  // CHECK: elect.sync
  // CHECK: "@$0 cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$1, {$2, $3}], [$4];", "b,l,r,r,r" {{.*}} : (i1, !llvm.ptr, i32, i32, !llvm.ptr<3>) -> !llvm.void
  // CHECK-NOT: cp.async.bulk.tensor.2d.global.shared::cta.bulk_group
  // CHECK: nvvm.cp.async.bulk.commit.group
  tt.func @tma_copy_local_to_global(%tma: !tt.tensordesc<128x128xf32, #shared1>, %alloc: !ttg.memdesc<128x128xf32, #shared1, #smem>, %x: i32) {
    %tma_token_1 = ttng.async_tma_copy_local_to_global %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem>
    tt.return
  }
}

// -----

#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tma_reduce
  // CHECK: elect.sync
  // CHECK: "@$0 cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [$1, {$2, $3}], [$4];", "b,l,r,r,r" {{.*}} : (i1, !llvm.ptr, i32, i32, !llvm.ptr<3>) -> !llvm.void
  // CHECK-NOT: cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group
  // CHECK: nvvm.cp.async.bulk.commit.group
  tt.func @tma_reduce(%tma: !tt.tensordesc<128x128xf32, #shared1>, %alloc: !ttg.memdesc<128x128xf32, #shared1, #smem>, %x: i32) {
    %tma_token_2 = ttng.async_tma_reduce add, %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem>
    tt.return
  }
}

// -----

#shared1_broadcast = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8, CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: tma_copy_local_to_global_broadcast
  // CHECK: elect.sync
  // CHECK: nvg.cluster_id
  // CHECK: llvm.and
  // CHECK: llvm.icmp "eq"
  // CHECK: "@$0 cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$1, {$2, $3}], [$4];", "b,l,r,r,r" {{.*}} : (i1, !llvm.ptr, i32, i32, !llvm.ptr<3>) -> !llvm.void
  // CHECK-NOT: shared::cluster
  // CHECK: nvvm.cp.async.bulk.commit.group
  tt.func @tma_copy_local_to_global_broadcast(%tma: !tt.tensordesc<128x128xf32, #shared1_broadcast>, %alloc: !ttg.memdesc<128x128xf32, #shared1_broadcast, #smem>, %x: i32) {
    %tma_token_3 = ttng.async_tma_copy_local_to_global %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1_broadcast>, !ttg.memdesc<128x128xf32, #shared1_broadcast, #smem>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: async_tma_store_wait
  // CHECK: nvvm.cp.async.bulk.wait_group 0{{$}}
  tt.func @async_tma_store_wait() {
    ttng.async_tma_store_wait {pendings = 0 : i32}
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: async_tma_store_wait_read_only
  // CHECK: nvvm.cp.async.bulk.wait_group 0 read
  tt.func @async_tma_store_wait_read_only() {
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    tt.return
  }
}

// -----

#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: async_tma_store_wait_token_same_block
  // CHECK: nvvm.cp.async.bulk.commit.group
  // CHECK: nvvm.cp.async.bulk.commit.group
  // CHECK: nvvm.cp.async.bulk.wait_group 1 read
  tt.func @async_tma_store_wait_token_same_block(%tma: !tt.tensordesc<128x128xf32, #shared1>, %alloc: !ttg.memdesc<128x128xf32, #shared1, #smem>, %x: i32) {
    %tok = ttng.async_tma_copy_local_to_global %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem>
    %later = ttng.async_tma_copy_local_to_global %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem>
    ttng.async_tma_store_wait %tok {read_only} deps %alloc : !ttg.memdesc<128x128xf32, #shared1, #smem>
    tt.return
  }
}

// -----

#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: async_tma_store_wait_token_cfg_min
  // CHECK: nvvm.cp.async.bulk.wait_group 1
  tt.func @async_tma_store_wait_token_cfg_min(%tma: !tt.tensordesc<128x128xf32, #shared1>, %alloc: !ttg.memdesc<128x128xf32, #shared1, #smem>, %x: i32, %cond: i1) {
    %tok = ttng.async_tma_copy_local_to_global %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem>
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %tok1 = ttng.async_tma_copy_local_to_global %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem>
    cf.br ^bb3
  ^bb2:
    %tok2 = ttng.async_tma_copy_local_to_global %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem>
    %tok3 = ttng.async_tma_reduce add, %tma[%x, %x] %alloc : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem>
    cf.br ^bb3
  ^bb3:
    ttng.async_tma_store_wait %tok deps %alloc : !ttg.memdesc<128x128xf32, #shared1, #smem>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: expect_barrier
  // CHECK-DAG: [[C127:%.*]] = llvm.mlir.constant(127 : i32)
  // CHECK-DAG: [[C0:%.*]] = llvm.mlir.constant(0 : i32)
  // CHECK-NOT: nvvm.barrier
  // CHECK: [[TID:%.*]] = nvvm.read.ptx.sreg.tid.x
  // CHECK: [[RTID:%.*]] = llvm.and [[TID]], [[C127]]
  // CHECK: [[IS_ZERO:%.*]] = llvm.icmp "eq" [[RTID]], [[C0]]
  // CHECK: [[PRED:%.*]] = llvm.and [[IS_ZERO]], %arg1
  // CHECK: @$0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], 16384;
  tt.func @expect_barrier(%barrier: !ttg.memdesc<1xi64, #shared0, #smem, mutable>, %pred: i1) {
    ttng.barrier_expect %barrier, 16384, %pred : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }

  // The helper's two warps split the bytes through explicit identity routing.
  // CHECK-LABEL: expect_barrier_distributed
  // CHECK-DAG: [[C32:%.*]] = llvm.mlir.constant(32 : i32)
  // CHECK: nvvm.read.ptx.sreg.tid.x
  // CHECK: llvm.urem {{.*}}, [[C32]] : i32
  // CHECK: @$0 mbarrier.arrive.expect_tx.shared::cluster.b64 _, [$1], 8192;
  tt.func private @expect_barrier_distributed(%barrier: !ttg.memdesc<1xi64, #shared0, #smem, mutable>, %pred: i1) attributes {noinline = true, "ttg.num-warps" = 2 : i32} {
    ttng.barrier_expect %barrier, 16384 {fromCTA = 0 : i32, per_warp}, %pred : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

#shared0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32} {
  // CHECK-LABEL: expect_barrier_cluster_broadcast
  // CHECK-NOT: nvvm.barrier
  // CHECK-NOT: nvg.cluster_id
  // CHECK: llvm.ptrtoint
  // CHECK: llvm.and
  // CHECK: llvm.inttoptr
  // CHECK: @$0 mbarrier.arrive.expect_tx.shared::cluster.b64 _, [$1], 16384;
  // CHECK-NOT: mbarrier.arrive.shared::cluster.b64
  tt.func @expect_barrier_cluster_broadcast(%barrier: !ttg.memdesc<1xi64, #shared0, #smem, mutable>, %pred: i1) {
    ttng.barrier_expect %barrier, 16384, %pred : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: expect_barrier_cluster_broadcast_distributed
  // CHECK-DAG: %[[BROADCAST_C32:.*]] = llvm.mlir.constant(32 : i32)
  tt.func @expect_barrier_cluster_broadcast_distributed(%barrier: !ttg.memdesc<1xi64, #shared0, #smem, mutable>, %pred: i1) {
    // CHECK: llvm.ptrtoint
    // CHECK: llvm.and
    // CHECK: %[[BROADCAST_PTR:.*]] = llvm.inttoptr
    // CHECK: nvvm.read.ptx.sreg.tid.x
    // CHECK: %[[BROADCAST_LANE:.*]] = llvm.urem %{{.*}}, %[[BROADCAST_C32]] : i32
    // CHECK: llvm.icmp "eq" %[[BROADCAST_LANE]],
    // CHECK: @$0 mbarrier.arrive.expect_tx.shared::cluster.b64 _, [$1], 4096;
    // CHECK-SAME: "b,r" %{{[^,]+}}, %[[BROADCAST_PTR]]
    ttng.barrier_expect %barrier, 16384 {per_warp}, %pred : !ttg.memdesc<1xi64, #shared0, #smem, mutable>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CHECK-LABEL: byval_tma_desc
  // CHECK: llvm.align = 64
  // CHECK: llvm.byval = !llvm.array<128 x i8>
  // CHECK: nvvm.grid_constant
  tt.func @byval_tma_desc(%desc: !tt.ptr<i8, "descriptor"> {tt.nv_tma_desc = 1 : i32}) {
    tt.return
  }
}

// -----

// CHECK-LABEL: device_tensormap_create1d
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @device_tensormap_create1d(%arg0: !tt.ptr<i16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    // The box size of 256 is encoded as 0xff in the high byte of word 13.
    // CHECK: llvm.mlir.constant(-16777216 : i32)
    // CHECK: st.shared::cta.b32
    // CHECK: bar.warp.sync
    // CHECK: llvm.cond_br
    // CHECK: nvvm.tensormap.replace field = global_address{{.*}} : !llvm.ptr<3>, i64
    // CHECK-NOT: nvvm.tensormap.replace
    // CHECK: nvvm.tensormap.replace field = global_dim[0]
    // CHECK-NOT: nvvm.tensormap.replace
    // CHECK: tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [ $0 + 0 ], [ $1 + 0 ], 0x80;
    ttng.tensormap_create %arg1, %arg0, [%c256_i32], [%arg2], [], [%c1_i32] {elem_type = 3 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 2 : i32, allocation.offset = 0 : i32} : (!tt.ptr<i8>, !tt.ptr<i16>, i32, i32, i32) -> ()
    tt.return
  }
}

// -----

// CHECK-LABEL: device_tensormap_create2d
// RUBIN-LABEL: device_tensormap_create2d
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @device_tensormap_create2d(%arg0: !tt.ptr<i16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}) {
    %c256_i32 = arith.constant 256 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1024_i64 = arith.constant 1024 : i64
    // The fallback initializes all words to zero and then sets the rank.
    // RUBIN-NOT: llvm.select
    // RUBIN: st.shared::cta.b32
    // RUBIN: nvvm.tensormap.replace field = rank
    // CHECK: st.shared::cta.b32
    // CHECK: bar.warp.sync
    // CHECK: llvm.cond_br {{.*}}, ^{{bb[0-9]+}}, ^[[COPY:bb[0-9]+]]
    // CHECK: nvvm.tensormap.replace field = global_address{{.*}} : !llvm.ptr<3>, i64
    // CHECK-NOT: nvvm.tensormap.replace
    // CHECK: nvvm.tensormap.replace field = global_dim[0]
    // CHECK-NEXT: nvvm.tensormap.replace field = global_dim[1]
    // CHECK-NOT: nvvm.tensormap.replace
    // CHECK: ^[[COPY]]:
    // CHECK: bar.warp.sync
    // CHECK: tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [ $0 + 0 ], [ $1 + 0 ], 0x80;
    ttng.tensormap_create %arg1, %arg0, [%c256_i32, %c256_i32], [%arg2, %arg2], [%c1024_i64], [%c1_i32, %c1_i32] {elem_type = 3 : i32, fill_mode = 1 : i32, interleave_layout = 1 : i32, swizzle_mode = 2 : i32, allocation.offset = 0 : i32} : (!tt.ptr<i8>, !tt.ptr<i16>, i32, i32, i32, i32, i64, i32, i32) -> ()
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CANONICALIZE-SM100-LABEL: llvm.func @device_tensormap_alloc_class(
  // CANONICALIZE-SM100-SAME: %[[ROWS:[^:]+]]: i32, %[[STRIDE:[^:]+]]: i64
  tt.func public @device_tensormap_alloc_class(%src: !tt.ptr<i8>, %desc: !tt.ptr<i8>, %rows: i32, %stride: i64) {
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : i32
    // For UINT8 with 16 columns, the last element starts at byte
    // (rows - 1) * stride + 15. Blackwell uses the large allocation class when
    // this offset reaches 128 KiB - 1 and the tensor is nonempty.
    // CANONICALIZE-SM100-DAG: %[[LIMIT:.*]] = llvm.mlir.constant(131071 : i64)
    // CANONICALIZE-SM100-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32)
    // CANONICALIZE-SM100-DAG: %[[ONE:.*]] = llvm.mlir.constant(1 : i32)
    // CANONICALIZE-SM100: st.shared::cta.b32
    // CANONICALIZE-SM100: bar.warp.sync
    // CANONICALIZE-SM100: nvvm.tensormap.replace field = global_address
    // CANONICALIZE-SM100: %[[ROWS_NONZERO:.*]] = llvm.icmp "ne" %[[ROWS]], %[[ZERO]] : i32
    // CANONICALIZE-SM100: %[[NONEMPTY:.*]] = llvm.and %{{.*}}, %[[ROWS_NONZERO]] : i1
    // CANONICALIZE-SM100: %[[LAST_ROW:.*]] = llvm.sub %[[ROWS]], %[[ONE]] : i32
    // CANONICALIZE-SM100: %[[LAST_ROW64:.*]] = llvm.zext %[[LAST_ROW]] : i32 to i64
    // CANONICALIZE-SM100: %[[CAPPED_STRIDE:.*]] = llvm.intr.umin(%[[STRIDE]], %[[LIMIT]]) : (i64, i64) -> i64
    // CANONICALIZE-SM100: %[[ROW_OFFSET:.*]] = llvm.mul %[[LAST_ROW64]], %[[CAPPED_STRIDE]] : i64
    // CANONICALIZE-SM100: %[[LAST_BYTE:.*]] = llvm.add %{{.*}}, %[[ROW_OFFSET]] : i64
    // CANONICALIZE-SM100: %[[LARGE:.*]] = llvm.icmp "uge" %[[LAST_BYTE]], %[[LIMIT]] : i64
    // CANONICALIZE-SM100: %[[USE_LARGE:.*]] = llvm.and %[[NONEMPTY]], %[[LARGE]] : i1
    // CANONICALIZE-SM100: "@$1 tensormap.replace.tile.alloc_large.shared::cta.b1024{{.*}}"{{.*}} %[[USE_LARGE]]
    ttng.tensormap_create %desc, %src, [%c16, %c1], [%c16, %rows], [%stride], [%c1, %c1] {elem_type = 0 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 0 : i32, allocation.offset = 0 : i32} : (!tt.ptr<i8>, !tt.ptr<i8>, i32, i32, i32, i32, i64, i32, i32) -> ()
    tt.return
  }
}

// -----

// CHECK-LABEL: tensormap_fenceproxy_acquire
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensormap_fenceproxy_acquire(%arg0: !tt.ptr<i8> {tt.divisibility = 16 : i32}) {
    // CHECK: fence.proxy.tensormap::generic.acquire.gpu [ $0 + 0 ], 0x80;
    // ptxas missing fence workaround:
    // CHECK: cp.async.bulk.commit_group
    // CHECK: cp.async.bulk.wait_group.read 0
    ttng.tensormap_fenceproxy_acquire %arg0 : !tt.ptr<i8>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

// CHECK-LABEL: async_copy_mbarrier_arrive
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @async_copy_mbarrier_arrive(%arg0: !ttg.memdesc<1xi64, #shared, #ttg.shared_memory>)  attributes { noinline = false } {
    // CHECK: nvvm.cp.async.mbarrier.arrive %{{.*}} : !llvm.ptr<3>
    ttng.async_copy_mbarrier_arrive %arg0 : !ttg.memdesc<1xi64, #shared, #ttg.shared_memory>
    // CHECK: nvvm.cp.async.mbarrier.arrive %{{.*}} noinc = true : !llvm.ptr<3>
    ttng.async_copy_mbarrier_arrive %arg0 { noIncrement } : !ttg.memdesc<1xi64, #shared, #ttg.shared_memory>
    tt.return
  }
}

// -----

// CHECK-LABEL: mbarrier_sync_cluster_init
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @mbarrier_sync_cluster_init() {
    // CHECK-NOT: nvvm.elect.sync
    // CHECK: nvvm.fence.mbarrier.init
    // CHECK-NEXT: nvvm.cluster.arrive.relaxed
    // CHECK-NEXT: nvvm.cluster.wait
    ttng.fence_mbarrier_init_release_cluster
    ttng.cluster_barrier {relaxed = 1 : i1}
    tt.return
  }
}

// -----

#local_gather_scatter_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 1]]}>
#local_gather_scatter_shared_split = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>
#local_gather_scatter_shared_broadcast = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 0]]}>
#local_subslice_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0]]}>
#local_subslice_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @local_gather_scatter_same_ownership
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i32
  // CHECK: nvvm.barrier
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.store {{.*}} atomic syncscope("block") monotonic {{.*}} : i32, !llvm.ptr<3>
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.return
  tt.func @local_gather_scatter_same_ownership(%out: !tt.ptr<i32>, %vals: tensor<2x32xi32, #local_gather_scatter_blocked>) {
    %src = ttg.local_alloc {allocation.offset = [0 : i32, 256 : i32]} : () -> !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_split, #ttg.shared_memory, mutable>
    %idx = arith.constant dense<0> : tensor<2x32xi32, #local_gather_scatter_blocked>
    %g = ttg.local_gather %src[%idx] {axis = 0 : i32} : !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_split, #ttg.shared_memory, mutable>, tensor<2x32xi32, #local_gather_scatter_blocked> -> tensor<2x32xi32, #local_gather_scatter_blocked>
    ttg.local_scatter %src[%idx], %vals {axis = 0 : i32} : !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_split, #ttg.shared_memory, mutable>, tensor<2x32xi32, #local_gather_scatter_blocked>, tensor<2x32xi32, #local_gather_scatter_blocked>
    %ptrs = tt.splat %out : !tt.ptr<i32> -> tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>
    %offs = arith.constant dense<0> : tensor<2x32xi32, #local_gather_scatter_blocked>
    %out_ptrs = tt.addptr %ptrs, %offs : tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>, tensor<2x32xi32, #local_gather_scatter_blocked>
    tt.store %out_ptrs, %g : tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>
    tt.return
  }

  // CHECK-LABEL: @local_gather_scatter_broadcast
  // CHECK: nvg.cluster_id
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i32
  // CHECK: nvvm.barrier
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.store {{.*}} atomic syncscope("block") monotonic {{.*}} : i32, !llvm.ptr<3>
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.return
  tt.func @local_gather_scatter_broadcast(%out: !tt.ptr<i32>, %vals: tensor<2x32xi32, #local_gather_scatter_blocked>) {
    %src = ttg.local_alloc {allocation.offset = [0 : i32, 256 : i32]} : () -> !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_broadcast, #ttg.shared_memory, mutable>
    %idx = arith.constant dense<0> : tensor<2x32xi32, #local_gather_scatter_blocked>
    %g = ttg.local_gather %src[%idx] {axis = 0 : i32} : !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_broadcast, #ttg.shared_memory, mutable>, tensor<2x32xi32, #local_gather_scatter_blocked> -> tensor<2x32xi32, #local_gather_scatter_blocked>
    ttg.local_scatter %src[%idx], %vals {axis = 0 : i32} : !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_broadcast, #ttg.shared_memory, mutable>, tensor<2x32xi32, #local_gather_scatter_blocked>, tensor<2x32xi32, #local_gather_scatter_blocked>
    %ptrs = tt.splat %out : !tt.ptr<i32> -> tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>
    %offs = arith.constant dense<0> : tensor<2x32xi32, #local_gather_scatter_blocked>
    %out_ptrs = tt.addptr %ptrs, %offs : tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>, tensor<2x32xi32, #local_gather_scatter_blocked>
    tt.store %out_ptrs, %g : tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>
    tt.return
  }

  // CHECK-LABEL: @local_gather_scatter_cross_cta
  // CHECK: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<7> -> i32
  // CHECK: nvvm.barrier
  // CHECK: nvvm.mapa
  // CHECK: llvm.store {{.*}} atomic syncscope("cluster") monotonic {{.*}} : i32, !llvm.ptr<7>
  tt.func @local_gather_scatter_cross_cta(%out: !tt.ptr<i32>, %vals: tensor<2x32xi32, #local_gather_scatter_blocked>) {
    %src = ttg.local_alloc {allocation.offset = [0 : i32, 256 : i32]} : () -> !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_split, #ttg.shared_memory, mutable>
    %idx = arith.constant dense<0> : tensor<2x32xi32, #local_gather_scatter_blocked>
    %g = ttg.local_gather %src[%idx] {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_split, #ttg.shared_memory, mutable>, tensor<2x32xi32, #local_gather_scatter_blocked> -> tensor<2x32xi32, #local_gather_scatter_blocked>
    ttg.local_scatter %src[%idx], %vals {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #local_gather_scatter_shared_split, #ttg.shared_memory, mutable>, tensor<2x32xi32, #local_gather_scatter_blocked>, tensor<2x32xi32, #local_gather_scatter_blocked>
    %ptrs = tt.splat %out : !tt.ptr<i32> -> tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>
    %offs = arith.constant dense<0> : tensor<2x32xi32, #local_gather_scatter_blocked>
    %out_ptrs = tt.addptr %ptrs, %offs : tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>, tensor<2x32xi32, #local_gather_scatter_blocked>
    tt.store %out_ptrs, %g : tensor<2x32x!tt.ptr<i32>, #local_gather_scatter_blocked>
    tt.return
  }
}

// -----

#local_subslice_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0], CGALayout = [[0, 0]]}>
#local_subslice_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @local_gather_subslice_other_cta
  // CHECK: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<7> -> i32
  // SUBSLICE-LABEL: @local_gather_subslice_other_cta
  // SUBSLICE: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
  // SUBSLICE: %[[TWO:.*]] = llvm.mlir.constant(2 : i32) : i32
  // SUBSLICE: %[[MASKED_BLOCK:.*]] = llvm.and %{{.*}}, %[[TWO]] : i32
  // SUBSLICE-NEXT: %[[SHIFTED_BLOCK:.*]] = llvm.lshr %[[MASKED_BLOCK]], %[[ONE]] : i32
  // SUBSLICE-NEXT: %[[BLOCK_OFFSET_BITS:.*]] = llvm.or disjoint %[[SHIFTED_BLOCK]], %{{.*}} : i32
  // SUBSLICE-NEXT: %[[BLOCK_OFFSET:.*]] = llvm.xor %{{.*}}, %[[BLOCK_OFFSET_BITS]] : i32
  // SUBSLICE: %[[TARGET_CTA:.*]] = llvm.xor %{{.*}}, %[[BLOCK_OFFSET]] : i32
  // SUBSLICE: nvvm.mapa %{{.*}}, %[[TARGET_CTA]]
  tt.func @local_gather_subslice_other_cta(%out: !tt.ptr<i32>) {
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable>
    %tile = ttg.memdesc_subslice %src [2, 0] : !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>
    %idx = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    %g = ttg.local_gather %tile[%idx] {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>, tensor<2x32xi32, #local_subslice_blocked> -> tensor<2x32xi32, #local_subslice_blocked>
    %ptrs = tt.splat %out : !tt.ptr<i32> -> tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>
    %offs = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    %out_ptrs = tt.addptr %ptrs, %offs : tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>, tensor<2x32xi32, #local_subslice_blocked>
    tt.store %out_ptrs, %g : tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>
    tt.return
  }

  // CHECK-LABEL: @local_load_subslice_other_cta
  // CHECK: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<7>
  tt.func @local_load_subslice_other_cta(%out: !tt.ptr<i32>) {
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable>
    %tile = ttg.memdesc_subslice %src [2, 0] : !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>
    %loaded = ttg.local_load %tile : !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32> -> tensor<2x32xi32, #local_subslice_blocked>
    %ptrs = tt.splat %out : !tt.ptr<i32> -> tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>
    %offs = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    %out_ptrs = tt.addptr %ptrs, %offs : tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>, tensor<2x32xi32, #local_subslice_blocked>
    tt.store %out_ptrs, %loaded : tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>
    tt.return
  }

  // CHECK-LABEL: @local_store_subslice_other_cta
  // CHECK: nvvm.mapa
  // CHECK: llvm.store {{.*}} atomic syncscope("cluster") monotonic {{.*}} : i32, !llvm.ptr<7>
  tt.func @local_store_subslice_other_cta(%vals: tensor<2x32xi32, #local_subslice_blocked>) {
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable>
    %tile = ttg.memdesc_subslice %src [2, 0] : !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>
    ttg.local_store %vals, %tile : tensor<2x32xi32, #local_subslice_blocked> -> !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>
    tt.return
  }

  // CHECK-LABEL: @local_scatter_subslice_other_cta
  // CHECK: nvvm.mapa
  // CHECK: llvm.store {{.*}} atomic syncscope("cluster") monotonic {{.*}} : i32, !llvm.ptr<7>
  tt.func @local_scatter_subslice_other_cta(%vals: tensor<2x32xi32, #local_subslice_blocked>) {
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable>
    %tile = ttg.memdesc_subslice %src [2, 0] : !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>
    %idx = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    ttg.local_scatter %tile[%idx], %vals {axis = 1 : i32} : !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>, tensor<2x32xi32, #local_subslice_blocked>, tensor<2x32xi32, #local_subslice_blocked>
    tt.return
  }

  // CHECK-LABEL: @local_atomic_subslice_other_cta
  // CHECK: nvvm.mapa
  // CHECK: atom.shared::cluster.cluster.relaxed.add.u32
  // CHECK: nvvm.cluster.arrive
  // CHECK: nvvm.cluster.wait
  tt.func @local_atomic_subslice_other_cta(%out: !tt.ptr<i32>, %vals: tensor<2x32xi32, #local_subslice_blocked>) {
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable>
    %tile = ttg.memdesc_subslice %src [2, 0] : !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>
    %idx = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    %old = ttg.local_atomic_scatter_rmw add, %tile[%idx], %vals {axis = 1 : i32, allocation.offset = 256 : i32} : (!ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>, tensor<2x32xi32, #local_subslice_blocked>, tensor<2x32xi32, #local_subslice_blocked>) -> tensor<2x32xi32, #local_subslice_blocked>
    %ptrs = tt.splat %out : !tt.ptr<i32> -> tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>
    %offs = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    %out_ptrs = tt.addptr %ptrs, %offs : tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>, tensor<2x32xi32, #local_subslice_blocked>
    tt.store %out_ptrs, %old : tensor<2x32x!tt.ptr<i32>, #local_subslice_blocked>
    tt.return
  }

  // CHECK-LABEL: @local_atomic_inc_subslice_other_cta
  // CHECK: nvvm.mapa
  // CHECK: red.shared::cluster.cluster.relaxed.inc.u32
  tt.func @local_atomic_inc_subslice_other_cta() {
    %src = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable>
    %tile = ttg.memdesc_subslice %src [2, 0] : !ttg.memdesc<4x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>
    %idx = arith.constant dense<0> : tensor<2x32xi32, #local_subslice_blocked>
    %one = arith.constant dense<1> : tensor<2x32xi32, #local_subslice_blocked>
    %unused = ttg.local_atomic_scatter_rmw add, %tile[%idx], %one {axis = 1 : i32} : (!ttg.memdesc<2x32xi32, #local_subslice_shared, #ttg.shared_memory, mutable, 4x32>, tensor<2x32xi32, #local_subslice_blocked>, tensor<2x32xi32, #local_subslice_blocked>) -> tensor<2x32xi32, #local_subslice_blocked>
    tt.return
  }
}

// -----

#local_gather_cga16_blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0], CGALayout = [[0, 1], [1, 0], [0, 2], [2, 0]]}>
#local_gather_cga16_sharded = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0], CGALayout = [[0, 1], [1, 0], [0, 2], [2, 0]]}>
#local_gather_cga16_partial = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0], CGALayout = [[0, 1], [0, 0], [1, 0], [0, 0]]}>
#local_gather_cga16_broadcast = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0], CGALayout = [[0, 0], [0, 0], [0, 0], [0, 0]]}>

module attributes {"ttg.num-ctas" = 16 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @local_gather_sharded_16_ctas
  // CHECK: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<7> -> i32
  // CHECK: llvm.return
  tt.func @local_gather_sharded_16_ctas(%out: tensor<32x32x!tt.ptr<i32>, #local_gather_cga16_blocked>) {
    %src = ttg.local_alloc {allocation.offset = [0 : i32]} : () -> !ttg.memdesc<32x32xi32, #local_gather_cga16_sharded, #ttg.shared_memory, mutable>
    %idx = arith.constant dense<0> : tensor<32x32xi32, #local_gather_cga16_blocked>
    // expected-remark @+1 {{Buffers: [0, 256]}}
    %g = ttg.local_gather %src[%idx] {axis = 1 : i32} : !ttg.memdesc<32x32xi32, #local_gather_cga16_sharded, #ttg.shared_memory, mutable>, tensor<32x32xi32, #local_gather_cga16_blocked> -> tensor<32x32xi32, #local_gather_cga16_blocked>
    tt.store %out, %g : tensor<32x32x!tt.ptr<i32>, #local_gather_cga16_blocked>
    tt.return
  }

  // CHECK-LABEL: @local_gather_partial_broadcast_16_ctas
  // CHECK-DAG: %[[LO_SHIFT:.*]] = llvm.mlir.constant(5 : i32)
  // CHECK-DAG: %[[BIT_MASK:.*]] = llvm.mlir.constant(256 : i32)
  // CHECK-DAG: %[[REPLICA_HI:.*]] = llvm.mlir.constant(12 : i32)
  // CHECK: %[[CTA:.*]] = nvg.cluster_id
  // CHECK: %[[CTA_SHIFTED:.*]] = llvm.shl %[[CTA]], %{{.*}} : i32
  // CHECK: %[[PACKED:.*]] = llvm.or %{{.*}}, %[[CTA_SHIFTED]] : i32
  // CHECK: %[[REPLICA_LO:.*]] = llvm.lshr %{{.*}}, %[[LO_SHIFT]] : i32
  // CHECK: %[[BROADCAST_BIT:.*]] = llvm.and %[[PACKED]], %[[BIT_MASK]] : i32
  // CHECK: %[[IS_ZERO:.*]] = llvm.icmp "eq" %[[BROADCAST_BIT]], %{{.*}} : i32
  // CHECK: %[[REPLICA:.*]] = llvm.select %[[IS_ZERO]], %{{.*}}, %[[REPLICA_HI]] : i1, i32
  // CHECK: llvm.or disjoint %[[REPLICA_LO]], %[[REPLICA]] : i32
  // CHECK: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<7> -> i32
  // CHECK: llvm.return
  tt.func @local_gather_partial_broadcast_16_ctas(%out: tensor<32x32x!tt.ptr<i32>, #local_gather_cga16_blocked>) {
    %src = ttg.local_alloc {allocation.offset = [0 : i32]} : () -> !ttg.memdesc<32x32xi32, #local_gather_cga16_partial, #ttg.shared_memory, mutable>
    %idx = arith.constant dense<0> : tensor<32x32xi32, #local_gather_cga16_blocked>
    // expected-remark @+1 {{Buffers: [0, 1024]}}
    %g = ttg.local_gather %src[%idx] {axis = 1 : i32} : !ttg.memdesc<32x32xi32, #local_gather_cga16_partial, #ttg.shared_memory, mutable>, tensor<32x32xi32, #local_gather_cga16_blocked> -> tensor<32x32xi32, #local_gather_cga16_blocked>
    tt.store %out, %g : tensor<32x32x!tt.ptr<i32>, #local_gather_cga16_blocked>
    tt.return
  }

  // CHECK-LABEL: @local_gather_full_broadcast_16_ctas
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i32
  // CHECK-NOT: nvvm.mapa
  // CHECK: llvm.return
  tt.func @local_gather_full_broadcast_16_ctas(%out: tensor<32x32x!tt.ptr<i32>, #local_gather_cga16_blocked>) {
    %src = ttg.local_alloc {allocation.offset = [0 : i32]} : () -> !ttg.memdesc<32x32xi32, #local_gather_cga16_broadcast, #ttg.shared_memory, mutable>
    %idx = arith.constant dense<0> : tensor<32x32xi32, #local_gather_cga16_blocked>
    // expected-remark @+1 {{Buffers: [0, 4096]}}
    %g = ttg.local_gather %src[%idx] {axis = 1 : i32} : !ttg.memdesc<32x32xi32, #local_gather_cga16_broadcast, #ttg.shared_memory, mutable>, tensor<32x32xi32, #local_gather_cga16_blocked> -> tensor<32x32xi32, #local_gather_cga16_blocked>
    tt.store %out, %g : tensor<32x32x!tt.ptr<i32>, #local_gather_cga16_blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 5 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: module attributes {
  // CHECK-DAG: ttg.shared = 40 : i32
  // CHECK-DAG: ttg.ws_cluster_barrier_count = 1 : i32
  // CHECK-LABEL: @cluster_barrier_inside_warp_specialize
  // CHECK: [[WARP:%.*]] = ttg.warp_id
  // CHECK: [[ZERO:%.*]] = llvm.mlir.constant(0 : i32)
  // CHECK: [[WARP0:%.*]] = llvm.icmp "eq" [[WARP]], [[ZERO]]
  // CHECK: [[ELECT:%.*]] = nvvm.elect.sync
  // CHECK: [[INIT:%.*]] = llvm.and [[WARP0]], [[ELECT]] : i1
  // CHECK-COUNT-2: nvvm.mbarrier.init {{.*}}, predicate = [[INIT]]
  // CHECK: st.shared::cta.b32 {{.*}}, [[INIT]] :
  // CHECK-NOT: st.shared::cta.b32
  // CHECK: nvvm.fence.mbarrier.init
  // CHECK: nvvm.cluster.arrive.relaxed
  // CHECK-NEXT: nvvm.cluster.wait
  tt.func @cluster_barrier_inside_warp_specialize() {
    ttg.warp_specialize()
    default {
      // CHECK-NOT: nvvm.barrier
      // CHECK: %[[COUNTER:.*]] = llvm.load
      // CHECK-NEXT: nvvm.barrier
      // CHECK: %[[BARRIER_IDX:.*]] = llvm.and %[[COUNTER]]
      // CHECK: %[[PARITY:.*]] = llvm.lshr %[[COUNTER]]
      // CHECK: %[[BARRIER:.*]] = llvm.getelementptr %{{.*}}[%[[BARRIER_IDX]]]
      // CHECK: %[[BARRIER_INT:.*]] = llvm.ptrtoint
      // CHECK: %[[PEER_BARRIER_INT:.*]] = llvm.xor %[[BARRIER_INT]],
      // CHECK: llvm.inttoptr %[[PEER_BARRIER_INT]]
      // CHECK-NOT: mapa
      // CHECK: mbarrier.arrive.release.cluster.shared::cluster.b64
      // CHECK: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64
      // CHECK-NOT: nvvm.barrier
      // CHECK: %[[NEXT_COUNTER:.*]] = llvm.add %[[COUNTER]]
      // CHECK: llvm.and %[[NEXT_COUNTER]]
      // CHECK: st.shared::cta.b32
      // CHECK-NEXT: nvvm.barrier
      ttng.cluster_barrier
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // PTX85-LABEL: @relaxed_cluster_barrier_inside_warp_specialize
  // PTX85: mbarrier.arrive.release.cluster.shared::cluster.b64
  // PTX86-LABEL: @relaxed_cluster_barrier_inside_warp_specialize
  // PTX86: mbarrier.arrive.relaxed.cluster.shared::cluster.b64
  tt.func @relaxed_cluster_barrier_inside_warp_specialize() {
    ttg.warp_specialize()
    default {
      ttng.cluster_barrier {relaxed = true}
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @cluster_barrier_inside_warp_specialize_rubin
  // CHECK: [[THREE:%.*]] = llvm.mlir.constant(3 : i32)
  // CHECK: nvvm.mbarrier.init %{{.*}}, [[THREE]], predicate =
  // CHECK: nvvm.mbarrier.init
  // CHECK: nvvm.barrier
  // CHECK: %[[RAW_TID:.*]] = nvvm.read.ptx.sreg.tid.x
  // CHECK: %[[TID:.*]] = llvm.and %[[RAW_TID]], %{{.*}} : i32
  // CHECK: %[[PEER_ID:.*]] = llvm.add %[[TID]], %{{.*}} : i32
  // CHECK: %[[PEER_OFFSET:.*]] = llvm.shl %[[PEER_ID]], %{{.*}} : i32
  // CHECK: %[[PEER_BARRIER:.*]] = llvm.xor %{{.*}}, %[[PEER_OFFSET]] : i32
  // CHECK: %[[ARRIVE_PRED:.*]] = llvm.icmp "ult" %[[TID]], %{{.*}} : i32
  // CHECK-COUNT-1: mbarrier.arrive.release.cluster.shared::cluster.b64
  // CHECK-NOT: mbarrier.arrive
  // CHECK: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64
  // CHECK: nvvm.barrier
  // RUBIN-LABEL: @cluster_barrier_inside_warp_specialize_rubin
  // RUBIN-COUNT-2: nvvm.mbarrier.init {{.*}} layout = 1, predicate =
  // RUBIN: nvvm.fence.mbarrier.init
  // RUBIN: nvvm.cluster.wait
  // RUBIN-DAG: %[[ALL_CTAS:.*]] = llvm.mlir.constant(15 : i32) : i32
  // RUBIN-NOT: nvvm.barrier
  // RUBIN: %[[RUBIN_COUNTER:.*]] = llvm.load
  // RUBIN-NEXT: nvvm.barrier
  // RUBIN: %[[CTA:.*]] = nvvm.read.ptx.sreg.cluster.ctarank
  // RUBIN: %[[SELF_MASK:.*]] = llvm.shl %{{.*}}, %[[CTA]] : i32
  // RUBIN: %[[PEER_MASK:.*]] = llvm.xor %[[ALL_CTAS]], %[[SELF_MASK]] : i32
  // RUBIN-COUNT-1: mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b.b64 _, [$1], $2;
  // RUBIN-NOT: mbarrier.arrive
  // RUBIN: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64
  // RUBIN-NOT: nvvm.barrier
  // RUBIN: %[[RUBIN_NEXT_COUNTER:.*]] = llvm.add %[[RUBIN_COUNTER]]
  // RUBIN: llvm.and %[[RUBIN_NEXT_COUNTER]]
  // RUBIN: st.shared::cta.b32
  // RUBIN-NEXT: nvvm.barrier
  tt.func @cluster_barrier_inside_warp_specialize_rubin() {
    ttg.warp_specialize()
    default {
      ttng.cluster_barrier
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 5 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: module attributes {
  // CHECK-DAG: ttg.shared = 104 : i32
  // CHECK-DAG: ttg.ws_cluster_barrier_count = 3 : i32
  // CHECK-LABEL: @cluster_barrier_inside_warp_specialize_reuses_slots
  // CHECK-COUNT-6: nvvm.mbarrier.init
  // CHECK-COUNT-1: nvvm.fence.mbarrier.init
  // CHECK-COUNT-1: nvvm.cluster.arrive.relaxed
  // CHECK-COUNT-3: mbarrier.arrive.release.cluster.shared::cluster.b64
  tt.func @cluster_barrier_inside_warp_specialize_reuses_slots() {
    ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4, 8>}
    default {
      ttng.cluster_barrier
      ttng.cluster_barrier
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttng.cluster_barrier
      tt.call @sync() : () -> ()
      ttg.warp_return
    }
    partition1() num_warps(4) {
      tt.call @sync() : () -> ()
      ttg.warp_return
    } : () -> ()
    tt.return
  }

  // Both workers call the same function, which indexes the calling role's slots.
  // CHECK-LABEL: llvm.func internal @sync
  // CHECK: llvm.mlir.addressof @global_smem
  // CHECK: %[[ID:.*]] = nvg.warp_group_barrier_id
  // CHECK: %[[ROLE:.*]] = llvm.intr.usub.sat(%[[ID]]
  // CHECK: llvm.getelementptr {{.*}}[%[[ROLE]]]
  // CHECK: mbarrier.arrive.release.cluster.shared::cluster
  tt.func private @sync() attributes {noinline = true} {
    ttng.cluster_barrier
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: ttg.ws_cluster_barrier_count = 1 : i32
  // CHECK-LABEL: @cluster_barrier_created_during_conversion
  // CHECK-DAG: llvm.mlir.constant(8 : i32)
  // CHECK: nvvm.mbarrier.init
  // CHECK: mbarrier.arrive.release.cluster.shared::cluster.b64
  tt.func @cluster_barrier_created_during_conversion(%arg0: !tt.ptr<i32>) {
    ttg.warp_specialize()
    default {
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %0 = tt.atomic_cas acq_rel, gpu, %arg0, %c0_i32, %c1_i32 {allocation.offset = 0 : i32} : (!tt.ptr<i32>, i32, i32) -> i32
      tt.store %arg0, %0 : !tt.ptr<i32>
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

#blockedBroadcast = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 512 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: ttg.ws_cluster_barrier_count = 1 : i32
  // CHECK-LABEL: @tensor_atomic_cluster_barrier_created_during_conversion
  // CHECK: nvvm.mbarrier.init
  // CHECK: mbarrier.arrive.release.cluster.shared::cluster.b64
  tt.func @tensor_atomic_cluster_barrier_created_during_conversion(%arg0: !tt.ptr<i32>) {
    ttg.warp_specialize()
    default {
      %ptrs = tt.splat %arg0 : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #blockedBroadcast>
      %zeros = arith.constant dense<0> : tensor<128xi32, #blockedBroadcast>
      %ones = arith.constant dense<1> : tensor<128xi32, #blockedBroadcast>
      %cas = tt.atomic_cas acq_rel, gpu, %ptrs, %zeros, %ones {allocation.offset = 0 : i32} : (tensor<128x!tt.ptr<i32>, #blockedBroadcast>, tensor<128xi32, #blockedBroadcast>, tensor<128xi32, #blockedBroadcast>) -> tensor<128xi32, #blockedBroadcast>
      tt.store %ptrs, %cas : tensor<128x!tt.ptr<i32>, #blockedBroadcast>
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

#blockedSplitM = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1], CGALayout = [[1, 0]]}>
#slice0 = #ttg.slice<{dim = 0, parent = #blockedSplitM}>

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 16384 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK: ttg.ws_cluster_barrier_count = 1 : i32
  // CHECK-LABEL: @cluster_barrier_created_within_reduce_lowering
  // CHECK: nvvm.mbarrier.init
  // CHECK: mbarrier.arrive.release.cluster.shared::cluster.b64
  tt.func @cluster_barrier_created_within_reduce_lowering() {
    ttg.warp_specialize()
    default {
      %cst = arith.constant dense<0.000000e+00> : tensor<256x128xf16, #blockedSplitM>
      %red = "tt.reduce"(%cst) ({
      ^bb0(%lhs: f16, %rhs: f16):
        %add = arith.addf %lhs, %rhs : f16
        tt.reduce.return %add : f16
      }) {allocation.offset = 0 : i32, axis = 0 : i32} : (tensor<256x128xf16, #blockedSplitM>) -> tensor<128xf16, #slice0>
      ttg.warp_yield
    }
    partition0() num_warps(4) {
      ttg.warp_return
    } : () -> ()
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 4 : i32} {
  // CHECK-LABEL: @cluster_barrier_not_warp_specialized
  llvm.func @cluster_barrier_not_warp_specialized() {
    // CHECK-NOT: ttg.warp_specialize
    // CHECK: nvvm.cluster.arrive
    // CHECK-NEXT: nvvm.cluster.wait
    ttng.cluster_barrier
    llvm.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 8 : i32} {
  // CHECK-LABEL: @cluster_barrier_warp_specialized
  llvm.func @cluster_barrier_warp_specialized() {
    // CHECK: ttg.warp_specialize() attributes {warpGroupStartIds = array<i32: 4>}
    // CHECK: default {
    // CHECK-NEXT: nvvm.cluster.arrive.relaxed
    // CHECK-NEXT: nvvm.cluster.wait
    // CHECK-NEXT: ttg.warp_yield
    // CHECK: partition0() num_warps(4) {
    // CHECK-NEXT: nvvm.cluster.arrive.relaxed
    // CHECK-NEXT: nvvm.cluster.wait
    // CHECK-NEXT: ttg.warp_return
    ttng.cluster_barrier {relaxed = true}
    llvm.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CANONICALIZE-SM100-LABEL: @redux_max_abs(
  // CANONICALIZE-SM100-NOT: llvm.intr.fabs
  // CANONICALIZE-SM100: nvvm.redux.sync fmax {{.*}} abs = true : f32 -> f32
  // CANONICALIZE-SM100-NEXT: llvm.return
  tt.func private @redux_max_abs(%x: tensor<32xf32, #blocked>) -> f32 {
    %abs = math.absf %x : tensor<32xf32, #blocked>
    %r = "tt.reduce"(%abs) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %combined = arith.maxnumf %a, %b : f32
      tt.reduce.return %combined : f32
    }) {allocation.offset = 0 : i32} : (tensor<32xf32, #blocked>) -> f32
    tt.return %r : f32
  }

  // CANONICALIZE-SM100-LABEL: @redux_max_abs_nan(
  // CANONICALIZE-SM100-NOT: llvm.intr.fabs
  // CANONICALIZE-SM100: nvvm.redux.sync fmax {{.*}} abs = true nan = true : f32 -> f32
  // CANONICALIZE-SM100-NEXT: llvm.return
  tt.func private @redux_max_abs_nan(%x: tensor<32xf32, #blocked>) -> f32 {
    %abs = math.absf %x : tensor<32xf32, #blocked>
    %r = "tt.reduce"(%abs) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %combined = arith.maximumf %a, %b : f32
      tt.reduce.return %combined : f32
    }) {allocation.offset = 0 : i32} : (tensor<32xf32, #blocked>) -> f32
    tt.return %r : f32
  }

  // CANONICALIZE-SM100-LABEL: @redux_min_abs(
  // CANONICALIZE-SM100-NOT: llvm.intr.fabs
  // CANONICALIZE-SM100: nvvm.redux.sync fmin {{.*}} abs = true : f32 -> f32
  // CANONICALIZE-SM100-NEXT: llvm.return
  tt.func private @redux_min_abs(%x: tensor<32xf32, #blocked>) -> f32 {
    %abs = math.absf %x : tensor<32xf32, #blocked>
    %r = "tt.reduce"(%abs) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %combined = arith.minnumf %a, %b : f32
      tt.reduce.return %combined : f32
    }) {allocation.offset = 0 : i32} : (tensor<32xf32, #blocked>) -> f32
    tt.return %r : f32
  }

  // CANONICALIZE-SM100-LABEL: @redux_max_abs_multiple_values(
  // CANONICALIZE-SM100-COUNT-2: llvm.intr.fabs
  // CANONICALIZE-SM100-NEXT: llvm.intr.maxnum
  // CANONICALIZE-SM100-NEXT: nvvm.redux.sync fmax %{{[^ ]+}}, %{{[^ ]+}} : f32 -> f32
  // CANONICALIZE-SM100-NEXT: llvm.return
  tt.func private @redux_max_abs_multiple_values(%x: tensor<64xf32, #blocked>) -> f32 {
    %abs = math.absf %x : tensor<64xf32, #blocked>
    %r = "tt.reduce"(%abs) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %combined = arith.maxnumf %a, %b : f32
      tt.reduce.return %combined : f32
    }) {allocation.offset = 0 : i32} : (tensor<64xf32, #blocked>) -> f32
    tt.return %r : f32
  }
}

// -----

//--- async-shared-store.mlir

#scalar = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#vector = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#vector4 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @async_shared_store_scalar_widths
  // CHECK: llvm.call_intrinsic "llvm.nvvm.st.async"({{.*}}) : (!llvm.ptr<7>, i32, !llvm.ptr<7>) -> ()
  // CHECK: llvm.call_intrinsic "llvm.nvvm.st.async"({{.*}}) : (!llvm.ptr<7>, i64, !llvm.ptr<7>) -> ()
  // ASYNC-STORE-PTX-LABEL: async_shared_store_scalar_widths(
  // ASYNC-STORE-PTX: st.async.shared::cluster.mbarrier::complete_tx::bytes.b32
  // ASYNC-STORE-PTX: st.async.shared::cluster.mbarrier::complete_tx::bytes.b64
  tt.func public @async_shared_store_scalar_widths(%src32: tensor<128xi32, #scalar>, %src64: tensor<128xi64, #scalar>, %dst32: !ttg.memdesc<128xi32, #shared, #smem, mutable>, %dst64: !ttg.memdesc<128xi64, #shared, #smem, mutable>, %mbarrier: !ttg.memdesc<2xi64, #barrier, #smem, mutable>) {
    ttng.async_shared_store %src32, %dst32, %mbarrier : tensor<128xi32, #scalar> -> !ttg.memdesc<128xi32, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    ttng.async_shared_store %src64, %dst64, %mbarrier : tensor<128xi64, #scalar> -> !ttg.memdesc<128xi64, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: @async_shared_store_vector
  // CHECK: llvm.bitcast {{.*}} : vector<2xi32> to i64
  // CHECK: llvm.call_intrinsic "llvm.nvvm.st.async"({{.*}}) : (!llvm.ptr<7>, i64, !llvm.ptr<7>) -> ()
  // ASYNC-STORE-PTX-LABEL: async_shared_store_vector(
  // ASYNC-STORE-PTX: st.async.shared::cluster.mbarrier::complete_tx::bytes.b64
  tt.func public @async_shared_store_vector(%src: tensor<256xi32, #vector>, %dst: !ttg.memdesc<256xi32, #shared, #smem, mutable>, %mbarrier: !ttg.memdesc<2xi64, #barrier, #smem, mutable>) {
    ttng.async_shared_store %src, %dst, %mbarrier : tensor<256xi32, #vector> -> !ttg.memdesc<256xi32, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: @async_shared_store_vector_128
  // CHECK: st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32
  // CHECK: st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b64
  // ASYNC-STORE-PTX-LABEL: async_shared_store_vector_128(
  // ASYNC-STORE-PTX: st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32
  // ASYNC-STORE-PTX: st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b64
  tt.func public @async_shared_store_vector_128(%src32: tensor<512xi32, #vector4>, %src64: tensor<256xf64, #vector>, %dst32: !ttg.memdesc<512xi32, #shared, #smem, mutable>, %dst64: !ttg.memdesc<256xf64, #shared, #smem, mutable>, %mbarrier: !ttg.memdesc<2xi64, #barrier, #smem, mutable>) {
    ttng.async_shared_store %src32, %dst32, %mbarrier : tensor<512xi32, #vector4> -> !ttg.memdesc<512xi32, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    ttng.async_shared_store %src64, %dst64, %mbarrier : tensor<256xf64, #vector> -> !ttg.memdesc<256xf64, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    tt.return
  }

  // CHECK-LABEL: @async_shared_store_vector_predicated
  // CHECK-NOT: llvm.call_intrinsic "llvm.nvvm.st.async"
  // CHECK: "@$4 st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32
  // ASYNC-STORE-PTX-LABEL: async_shared_store_vector_predicated(
  // ASYNC-STORE-PTX: @%p{{[0-9]+}} st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32
  tt.func public @async_shared_store_vector_predicated(%src: tensor<128xi32, #vector>, %dst: !ttg.memdesc<128xi32, #shared, #smem, mutable>, %mbarrier: !ttg.memdesc<2xi64, #barrier, #smem, mutable>) {
    ttng.async_shared_store %src, %dst, %mbarrier : tensor<128xi32, #vector> -> !ttg.memdesc<128xi32, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #barrier, #smem, mutable>
    tt.return
  }
}

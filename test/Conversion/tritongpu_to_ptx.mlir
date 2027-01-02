// RUN: split-file %s %t
// RUN: triton-opt %t/mma-partition.mlir --tritongpu-allocate-warp-groups --allocate-shared-memory-nv='compute-capability=100 ptx-version=87' --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=87' --canonicalize-llvm-ir --convert-warp-specialize-to-llvm --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -passes=instcombine -S | FileCheck %s --check-prefix=MMA-PARTITION
// RUN: triton-opt %t/common.mlir --allocate-shared-memory-nv='compute-capability=90 ptx-version=83' --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_90 -mattr=+ptx83 | FileCheck --check-prefixes CHECK,SM90 --dump-input-context=20 %s
// RUN: triton-opt %t/common.mlir --allocate-shared-memory-nv='compute-capability=80 ptx-version=83' --convert-triton-gpu-to-llvm='compute-capability=80 ptx-version=83' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_80 -mattr=+ptx83 | FileCheck --check-prefixes CHECK,SM80 --dump-input-context=20 %s
// RUN: triton-opt %t/common.mlir --allocate-shared-memory-nv='compute-capability=100 ptx-version=87' --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=87' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_100 -mattr=+ptx87 | FileCheck --check-prefixes CHECK,SM100 --dump-input-context=20 %s
// RUN: triton-opt %t/common.mlir --convert-triton-gpu-to-llvm='compute-capability=80 ptx-version=83' -cse | FileCheck --check-prefix=VEC80 --dump-input-context=20 %s
// RUN: triton-opt %t/common.mlir --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' -cse | FileCheck --check-prefix=VEC90 --dump-input-context=20 %s
// RUN: triton-opt %t/common.mlir --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=87' -cse | FileCheck --check-prefix=VEC100 --dump-input-context=20 %s
// RUN: triton-opt %t/fp4.mlir --allocate-shared-memory-nv='compute-capability=100 ptx-version=87' --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=87' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_100a -mattr=+ptx87 | FileCheck %s --check-prefix=FP4
// RUN: triton-opt %t/f64_bf16.mlir --allocate-shared-memory-nv='compute-capability=90 ptx-version=83' --convert-triton-gpu-to-llvm='compute-capability=90 ptx-version=83' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_90 -mattr=+ptx83 | FileCheck --check-prefix=F64BF16 --dump-input-context=20 %s
// RUN: triton-opt %t/f64_bf16.mlir --allocate-shared-memory-nv='compute-capability=100 ptx-version=87' --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=87' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_100 -mattr=+ptx87 | FileCheck --check-prefix=F64BF16 --dump-input-context=20 %s
// RUN: triton-opt %t/f64_bf16.mlir --allocate-shared-memory-nv='compute-capability=80 ptx-version=83' --convert-triton-gpu-to-llvm='compute-capability=80 ptx-version=83' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_80 -mattr=+ptx83 | FileCheck --check-prefix=F64BF16-SM80 --dump-input-context=20 %s
// RUN: triton-opt %t/clmul.mlir --convert-triton-gpu-to-llvm='compute-capability=80 ptx-version=93' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_80 -mattr=+ptx93 | FileCheck %s --check-prefix=CLMUL

// RUN: triton-opt %t/mixed-reduce.mlir --allocate-shared-memory-nv='compute-capability=107 ptx-version=94' --convert-triton-gpu-to-llvm='compute-capability=107 ptx-version=94' --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_107a -mattr=+ptx94 | FileCheck %s --check-prefix=SM107

// DEFINE: %{tmem_ptx} = triton-opt --tritongpu-allocate-warp-groups --allocate-shared-memory-nv='compute-capability=100 ptx-version=87' --triton-tensor-memory-allocation --triton-nvidia-gpu-membar='compute-capability=100 ptx-version=87' --convert-triton-gpu-to-llvm='compute-capability=100 ptx-version=87' --canonicalize-llvm-ir --convert-warp-specialize-to-llvm --convert-nv-gpu-to-llvm --convert-nvvm-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_100a -mattr=+ptx87
// RUN: cat %t/tcgen05-layouts.mlir %t/tcgen05-cta.mlir | %{tmem_ptx} | FileCheck %s --check-prefix=FENCE
// RUN: cat %t/tcgen05-layouts.mlir %t/tcgen05-handoff.mlir | %{tmem_ptx} > %t/handoff4.ptx
// RUN: cat %t/tcgen05-layouts.mlir %t/tcgen05-handoff.mlir | sed 's/num_warps(4)/num_warps(8)/; /!producer =/s/#blocked4/#blocked8/' | %{tmem_ptx} > %t/handoff8.ptx
// RUN: FileCheck %s --check-prefixes=PRODUCER,WARPS4 < %t/handoff4.ptx
// RUN: FileCheck %s --check-prefixes=PRODUCER,WARPS8 < %t/handoff8.ptx
// RUN: FileCheck %s --check-prefix=CONSUMER < %t/handoff4.ptx
// RUN: FileCheck %s --check-prefix=CONSUMER < %t/handoff8.ptx
// RUN: cat %t/tcgen05-layouts.mlir %t/tcgen05-handoff.mlir | sed '/ttng.tc_gen5_fence/d' | %{tmem_ptx} > %t/auto-handoff.ptx
// RUN: FileCheck %s --check-prefixes=PRODUCER,WARPS4 < %t/auto-handoff.ptx
// RUN: FileCheck %s --check-prefix=CONSUMER < %t/auto-handoff.ptx

// DEFINE: %{mma_inputs} = cat %t/tcgen05-layouts.mlir %t/tcgen05-mma-layouts.mlir
// RUN: %{mma_inputs} %t/tcgen05-acc-reuse.mlir | %{tmem_ptx} | FileCheck %s --check-prefix=REUSE
// RUN: %{mma_inputs} %t/tcgen05-ld-to-mma.mlir | %{tmem_ptx} > %t/ld-to-mma.ptx
// RUN: FileCheck %s --check-prefix=LD-RELEASE < %t/ld-to-mma.ptx
// RUN: FileCheck %s --check-prefix=MMA-ACQUIRE < %t/ld-to-mma.ptx
// RUN: %{mma_inputs} %t/tcgen05-ld-to-mma.mlir | sed '/ttng.tc_gen5_fence/d' | %{tmem_ptx} > %t/auto-ld-to-mma.ptx
// RUN: FileCheck %s --check-prefix=LD-RELEASE < %t/auto-ld-to-mma.ptx
// RUN: FileCheck %s --check-prefix=MMA-ACQUIRE < %t/auto-ld-to-mma.ptx
// RUN: %{mma_inputs} %t/tcgen05-mma-to-ld.mlir | %{tmem_ptx} > %t/mma-to-ld.ptx
// RUN: FileCheck %s --check-prefix=MMA-COMMIT < %t/mma-to-ld.ptx
// RUN: FileCheck %s --check-prefix=LD-ACQUIRE < %t/mma-to-ld.ptx
// RUN: %{mma_inputs} %t/tcgen05-mma-to-ld.mlir | sed '/ttng.tc_gen5_fence/d' | %{tmem_ptx} | FileCheck %s --check-prefix=LD-ACQUIRE
// RUN: %{mma_inputs} %t/tcgen05-mma-local.mlir | %{tmem_ptx} | FileCheck %s --check-prefix=LOCAL-MMA
// RUN: %{mma_inputs} %t/tcgen05-mma-launch.mlir | %{tmem_ptx} | FileCheck %s --check-prefix=LAUNCH
// RUN: %{mma_inputs} %t/tcgen05-mma-join.mlir | %{tmem_ptx} | FileCheck %s --check-prefix=JOIN
// RUN: %{mma_inputs} %t/tcgen05-mma-relay.mlir | %{tmem_ptx} > %t/mma-relay.ptx
// RUN: FileCheck %s --check-prefixes=MMA-COMMIT,RELAY < %t/mma-relay.ptx
// RUN: FileCheck %s --check-prefixes=RELAY-INIT,LD-ACQUIRE < %t/mma-relay.ptx
// RUN: %{mma_inputs} %t/tcgen05-mma-relay.mlir | sed '/ttng.tc_gen5_fence/d' | %{tmem_ptx} > %t/auto-relay.ptx
// RUN: FileCheck %s --check-prefixes=MMA-COMMIT,RELAY < %t/auto-relay.ptx
// RUN: FileCheck %s --check-prefixes=RELAY-INIT,LD-ACQUIRE < %t/auto-relay.ptx
// The relay supplies only the relaxed endpoint's fence. The other endpoint
// and the final consumer must get their fences from completion inference.
// RUN: %{mma_inputs} %t/tcgen05-mma-relay.mlir | sed '/before = false/d; s/signal, 1 :/signal, 1 sem relaxed scope cta :/' | %{tmem_ptx} > %t/relaxed-arrive.ptx
// RUN: FileCheck %s --check-prefixes=MMA-COMMIT,RELAY < %t/relaxed-arrive.ptx
// RUN: FileCheck %s --check-prefix=RELAXED-ARRIVE < %t/relaxed-arrive.ptx
// RUN: FileCheck %s --check-prefixes=RELAY-INIT,LD-ACQUIRE < %t/relaxed-arrive.ptx
// RUN: %{mma_inputs} %t/tcgen05-mma-relay.mlir | sed '/before = true/d; /wait_barrier .*ready/{n;d;}; /wait_barrier .*complete/s/ :/ sem relaxed scope cta :/' | %{tmem_ptx} > %t/relaxed-wait.ptx
// RUN: FileCheck %s --check-prefixes=MMA-COMMIT,RELAY < %t/relaxed-wait.ptx
// RUN: FileCheck %s --check-prefix=RELAXED-WAIT < %t/relaxed-wait.ptx
// RUN: FileCheck %s --check-prefixes=RELAY-INIT,LD-ACQUIRE < %t/relaxed-wait.ptx

//--- mma-partition.mlir
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
!operand = !ttg.memdesc<128x128xf16, #shared, #ttg.shared_memory>
!acc = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
module attributes {"ttg.num-warps" = 4 : i32} {
  // MMA-PARTITION-LABEL: @single_warp_mma(
  // MMA-PARTITION-SAME: i1 [[PRED:%[0-9]+]]
  // MMA-PARTITION: br i1 [[PRED]],
  // MMA-PARTITION: tcgen05.mma.
  tt.func public @single_warp_mma(%a: !operand, %b: !operand, %acc: !acc, %pred: i1) {
    ttg.warp_specialize(%a, %b, %acc, %pred)
    default {
      ttg.warp_yield
    }
    partition0(%lhs: !operand, %rhs: !operand, %dst: !acc, %issue: i1) num_warps(1) {
      %false = arith.constant false
      ttng.tc_gen5_mma %lhs, %rhs, %dst, %false, %issue {is_async} : !operand, !operand, !acc
      ttg.warp_return
    } : (!operand, !operand, !acc, i1) -> ()
    tt.return
  }
}

//--- tcgen05-layouts.mlir
#blocked4 = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked8 = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [32, 1], warpsPerCTA = [4, 2], order = [0, 1]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!data = tensor<128x64xi32, #blocked4>
!ptrs = tensor<128x64x!tt.ptr<i32>, #blocked4>
!tile = !ttg.memdesc<128x64xi32, #tmem, #ttng.tensor_memory, mutable>
!bar = !ttg.memdesc<1xi64, #shared, #ttg.shared_memory, mutable>

//--- tcgen05-cta.mlir
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // FENCE-LABEL: .entry tcgen05_fence_cta(
  // FENCE: tcgen05.st.sync.aligned
  // FENCE: tcgen05.wait::st.sync.aligned
  // FENCE: tcgen05.fence::before_thread_sync
  // FENCE: bar{{(rier)?}}.sync
  // FENCE: tcgen05.fence::after_thread_sync
  // FENCE: tcgen05.ld.sync.aligned
  // FENCE: tcgen05.wait::ld.sync.aligned
  // FENCE: tcgen05.fence::before_thread_sync
  tt.func public @tcgen05_fence_cta(%src: !data, %dst: !ptrs) {
    %tile = ttng.tmem_alloc %src : (!data) -> !tile
    ttng.tc_gen5_fence {before = true}
    ttg.barrier all
    ttng.tc_gen5_fence {before = false}
    %value = ttng.tmem_load %tile : !tile -> !data
    ttng.tc_gen5_fence {before = true}
    tt.store %dst, %value : !ptrs
    tt.return
  }
}

//--- tcgen05-handoff.mlir
!producer = tensor<128x64xi32, #blocked4>
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // Use register-only producers so no global load forces a warp barrier.
  // Check each partition independently of its position in the PTX.
  // PRODUCER-LABEL: .entry tcgen05_fence_handoff(
  // WARPS4: @%p{{[0-9]+}} mbarrier.init.{{.*}}, 4;
  // WARPS8: @%p{{[0-9]+}} mbarrier.init.{{.*}}, 8;
  // PRODUCER: tcgen05.st.sync.aligned
  // PRODUCER: tcgen05.wait::st.sync.aligned
  // PRODUCER: tcgen05.fence::before_thread_sync
  // PRODUCER-NOT: tcgen05.fence
  // PRODUCER: bar.warp.sync
  // PRODUCER-NOT: tcgen05.fence
  // PRODUCER-NOT: bar.warp.sync
  // PRODUCER: mbarrier.arrive.
  // CONSUMER-LABEL: .entry tcgen05_fence_handoff(
  // CONSUMER: mbarrier.try_wait.parity
  // CONSUMER: tcgen05.fence::after_thread_sync
  // CONSUMER-NOT: tcgen05.fence
  // CONSUMER: tcgen05.ld.sync.aligned
  tt.func public @tcgen05_fence_handoff(%dst: !ptrs) {
    %tile = ttng.tmem_alloc : () -> !tile
    %ready = ttg.local_alloc : () -> !bar
    ttng.init_barrier %ready, 1 : !bar
    ttg.warp_specialize(%tile, %ready)
    default {
      %zero = arith.constant 0 : i32
      ttng.wait_barrier %ready, %zero : !bar
      ttng.tc_gen5_fence {before = false}
      %value = ttng.tmem_load %tile : !tile -> !data
      tt.store %dst, %value : !ptrs
      ttg.warp_yield
    }
    partition0(%mem: !tile, %bar: !bar) num_warps(4) {
      %true = arith.constant true
      %data = arith.constant dense<1> : !producer
      ttng.tmem_store %data, %mem, %true : !producer -> !tile
      ttng.tc_gen5_fence {before = true}
      ttng.arrive_barrier %bar, 1 : !bar
      ttg.warp_return
    } : (!tile, !bar) -> ()
    ttng.inval_barrier %ready : !bar
    tt.return
  }
}

//--- tcgen05-mma-layouts.mlir
#lhs = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#rhs = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16}>
!a = !ttg.memdesc<128x16xf16, #lhs, #ttg.shared_memory>
!b = !ttg.memdesc<16x64xf16, #rhs, #ttg.shared_memory>
!acc = !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
!values = tensor<128x64xf32, #blocked4>
!out = tensor<128x64x!tt.ptr<f32>, #blocked4>

//--- tcgen05-acc-reuse.mlir
// The elected MMA issuer overwrites the accumulator even with use_acc=false.
// The initializer and the load share one handoff, with no explicit fences.
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // REUSE-LABEL: .entry tcgen05_acc_reuse(
  // REUSE: tcgen05.st.sync.aligned
  // REUSE: tcgen05.ld.sync.aligned
  // REUSE: tcgen05.wait::ld.sync.aligned
  // REUSE-NOT: tcgen05.fence
  // REUSE: tcgen05.wait::st.sync.aligned
  // REUSE: tcgen05.fence::before_thread_sync
  // REUSE-NOT: tcgen05.fence
  // REUSE: bar{{(rier)?}}.sync
  // REUSE: tcgen05.fence::after_thread_sync
  // REUSE-NOT: tcgen05.fence
  // REUSE: tcgen05.mma.
  tt.func public @tcgen05_acc_reuse(%a: !a, %b: !b, %init: !values, %dst: !out) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %done = ttg.local_alloc : () -> !bar
    ttng.init_barrier %done, 1 : !bar
    %acc = ttng.tmem_alloc %init : (!values) -> !acc
    %old = ttng.tmem_load %acc : !acc -> !values
    ttng.tc_gen5_mma %a, %b, %acc, %false, %true, %done[%true] {is_async} : !a, !b, !acc, !bar
    ttng.wait_barrier %done, %zero : !bar
    ttng.inval_barrier %done : !bar
    tt.store %dst, %old : !out
    tt.return
  }
}

//--- tcgen05-ld-to-mma.mlir
// PTX ISA 9.7.18.6.4.4, example 1. Finish reading the accumulator before
// the MMA warp overwrites it. Triton uses CTA-scoped mbarriers in these tests.
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // LD-RELEASE: mbarrier.init.{{.*}}, 4;
  // LD-RELEASE: tcgen05.ld.sync.aligned
  // LD-RELEASE: tcgen05.wait::ld.sync.aligned
  // LD-RELEASE: tcgen05.fence::before_thread_sync
  // LD-RELEASE-NOT: tcgen05.fence
  // LD-RELEASE: bar.warp.sync
  // LD-RELEASE: mbarrier.arrive.
  // MMA-ACQUIRE: mbarrier.try_wait.parity
  // MMA-ACQUIRE-NEXT: @!complete bra.uni waitLoop
  // MMA-ACQUIRE: tcgen05.fence::after_thread_sync
  // MMA-ACQUIRE-NOT: tcgen05.fence
  // MMA-ACQUIRE: tcgen05.mma.
  tt.func public @tcgen05_ld_to_mma(%a: !a, %b: !b, %init: !values, %dst: !out) {
    %acc = ttng.tmem_alloc %init : (!values) -> !acc
    %free = ttg.local_alloc : () -> !bar
    %done = ttg.local_alloc : () -> !bar
    ttng.init_barrier %free, 1 : !bar
    ttng.init_barrier %done, 1 : !bar
    ttg.warp_specialize(%a, %b, %acc, %free, %done)
    default {
      %old = ttng.tmem_load %acc : !acc -> !values
      ttng.tc_gen5_fence {before = true}
      ttng.arrive_barrier %free, 1 : !bar
      tt.store %dst, %old : !out
      ttg.warp_yield
    }
    partition0(%lhs: !a, %rhs: !b, %tile: !acc, %empty: !bar, %complete: !bar) num_warps(1) {
      %zero = arith.constant 0 : i32
      %true = arith.constant true
      %false = arith.constant false
      ttng.wait_barrier %empty, %zero : !bar
      ttng.tc_gen5_fence {before = false}
      ttng.tc_gen5_mma %lhs, %rhs, %tile, %false, %true, %complete[%true] {is_async} : !a, !b, !acc, !bar
      ttng.wait_barrier %complete, %zero : !bar
      ttg.warp_return
    } : (!a, !b, !acc, !bar, !bar) -> ()
    ttng.inval_barrier %free : !bar
    ttng.inval_barrier %done : !bar
    tt.return
  }
}

//--- tcgen05-mma-to-ld.mlir
// PTX ISA 9.7.18.6.4.4, example 2. The MMA commit signals the reader directly.
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // MMA-COMMIT: @[[ISSUE:%p[0-9]+]] tcgen05.mma.
  // MMA-COMMIT: @[[ISSUE]] tcgen05.commit.cta_group::1.mbarrier::arrive::one.{{.*}}[[DONE:%r[0-9]+]]];

  // In the composed case the reader waits on the second mbarrier.
  // RELAY-INIT: mbarrier.init.
  // LD-ACQUIRE: mbarrier.init.{{.*}}[[READY:%r[0-9]+]]], 1;
  // LD-ACQUIRE: mbarrier.try_wait.parity.{{.*}}[[READY]]],
  // LD-ACQUIRE-NEXT: @!complete bra.uni waitLoop
  // LD-ACQUIRE: tcgen05.fence::after_thread_sync
  // LD-ACQUIRE-NOT: tcgen05.fence
  // LD-ACQUIRE: tcgen05.ld.sync.aligned
  tt.func public @tcgen05_mma_to_ld(%a: !a, %b: !b, %dst: !out) {
    %acc = ttng.tmem_alloc : () -> !acc
    %done = ttg.local_alloc : () -> !bar
    ttng.init_barrier %done, 1 : !bar
    ttg.warp_specialize(%a, %b, %acc, %done)
    default {
      %zero = arith.constant 0 : i32
      ttng.wait_barrier %done, %zero : !bar
      ttng.tc_gen5_fence {before = false}
      %result = ttng.tmem_load %acc : !acc -> !values
      tt.store %dst, %result : !out
      ttg.warp_yield
    }
    partition0(%lhs: !a, %rhs: !b, %tile: !acc, %complete: !bar) num_warps(1) {
      %true = arith.constant true
      %false = arith.constant false
      ttng.tc_gen5_mma %lhs, %rhs, %tile, %false, %true, %complete[%true] {is_async} : !a, !b, !acc, !bar
      ttg.warp_return
    } : (!a, !b, !acc, !bar) -> ()
    ttng.inval_barrier %done : !bar
    tt.return
  }
}

//--- tcgen05-mma-local.mlir
// PTX ISA 9.7.18.6.4.2, example 2. The issuing role reads its own result.
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // LOCAL-MMA-LABEL: .entry tcgen05_mma_local(
  // LOCAL-MMA: tcgen05.mma.
  // LOCAL-MMA-NOT: tcgen05.fence
  // LOCAL-MMA: tcgen05.commit.
  // LOCAL-MMA: mbarrier.try_wait.parity
  // LOCAL-MMA-NEXT: @!complete bra.uni waitLoop
  // LOCAL-MMA: tcgen05.fence::after_thread_sync
  // LOCAL-MMA-NOT: tcgen05.fence
  // LOCAL-MMA: tcgen05.ld.sync.aligned
  tt.func public @tcgen05_mma_local(%a: !a, %b: !b, %dst: !out) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %done = ttg.local_alloc : () -> !bar
    ttng.init_barrier %done, 1 : !bar
    %acc = ttng.tmem_alloc : () -> !acc
    ttng.tc_gen5_mma %a, %b, %acc, %false, %true, %done[%true] {is_async} : !a, !b, !acc, !bar
    ttng.wait_barrier %done, %zero : !bar
    ttng.inval_barrier %done : !bar
    %value = ttng.tmem_load %acc : !acc -> !values
    tt.store %dst, %value : !out
    tt.return
  }
}

//--- tcgen05-mma-launch.mlir
// The worker skips the parent's wait and acquire. It must acquire the
// accumulator on its own side of the launch rendezvous.
#row_major = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
!result = !ttg.memdesc<128x64xf32, #row_major, #ttg.shared_memory, mutable>
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // LAUNCH-LABEL: .entry tcgen05_mma_launch(
  // LAUNCH: bra [[WORKER:\$L__BB[0-9]+_[0-9]+]];
  // LAUNCH: tcgen05.commit.
  // LAUNCH: mbarrier.try_wait.parity
  // LAUNCH: tcgen05.fence::after_thread_sync
  // LAUNCH-NOT: barrier.sync 1;
  // LAUNCH: tcgen05.fence::before_thread_sync
  // LAUNCH: barrier.sync 1;
  // LAUNCH: tcgen05.ld.sync.aligned
  // LAUNCH: [[WORKER]]:
  // LAUNCH: barrier.sync 1;
  // LAUNCH-NOT: tcgen05.ld.sync.aligned
  // LAUNCH: tcgen05.fence::after_thread_sync
  // LAUNCH: tcgen05.ld.sync.aligned
  tt.func public @tcgen05_mma_launch(%a: !a, %b: !b, %dst: !out, %result: !result) {
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %acc = ttng.tmem_alloc : () -> !acc
    %done = ttg.local_alloc : () -> !bar
    ttng.init_barrier %done, 1 : !bar
    ttng.tc_gen5_mma %a, %b, %acc, %false, %true, %done[%true] {is_async} : !a, !b, !acc, !bar
    ttng.wait_barrier %done, %zero : !bar
    ttg.warp_specialize(%acc, %result)
    default {
      %value = ttng.tmem_load %acc : !acc -> !values
      tt.store %dst, %value : !out
      ttg.warp_yield
    }
    partition0(%tile: !acc, %out: !result) num_warps(4) {
      %value = ttng.tmem_load %tile : !acc -> !values
      ttg.local_store %value, %out : !values -> !result
      ttg.warp_return
    } : (!acc, !result) -> ()
    ttng.inval_barrier %done : !bar
    tt.return
  }
}

//--- tcgen05-mma-join.mlir
// Only the worker waits for the MMA. It must publish the completion before
// returning, and the default warps must acquire it after the join.
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // JOIN-LABEL: .entry tcgen05_mma_join(
  // JOIN: bra [[WORKER:\$L__BB[0-9]+_[0-9]+]];
  // JOIN: barrier.sync 1;
  // JOIN: tcgen05.fence::after_thread_sync
  // JOIN-NOT: barrier.sync 1;
  // JOIN: tcgen05.ld.sync.aligned
  // JOIN: [[WORKER]]:
  // JOIN: tcgen05.commit.
  // JOIN: mbarrier.try_wait.parity
  // JOIN-NOT: barrier.sync 1;
  // JOIN: tcgen05.fence::after_thread_sync
  // JOIN-NOT: barrier.sync 1;
  // JOIN: tcgen05.fence::before_thread_sync
  // JOIN: barrier.sync 1;
  tt.func public @tcgen05_mma_join(%a: !a, %b: !b, %dst: !out) {
    %acc = ttng.tmem_alloc : () -> !acc
    %done = ttg.local_alloc : () -> !bar
    ttng.init_barrier %done, 1 : !bar
    ttg.warp_specialize(%a, %b, %acc, %done)
    default {
      ttg.warp_yield
    }
    partition0(%lhs: !a, %rhs: !b, %tile: !acc, %complete: !bar) num_warps(1) {
      %zero = arith.constant 0 : i32
      %true = arith.constant true
      %false = arith.constant false
      ttng.tc_gen5_mma %lhs, %rhs, %tile, %false, %true, %complete[%true] {is_async} : !a, !b, !acc, !bar
      ttng.wait_barrier %complete, %zero : !bar
      ttg.warp_return
    } : (!a, !b, !acc, !bar) -> ()
    %value = ttng.tmem_load %acc : !acc -> !values
    tt.store %dst, %value : !out
    ttng.inval_barrier %done : !bar
    tt.return
  }
}

//--- tcgen05-mma-relay.mlir
// PTX ISA 9.7.18.6.4.4, composed example. The MMA warp observes completion
// on the first mbarrier and signals the reader on the second.
module attributes {ttg.target = "cuda:100", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // RELAXED-WAIT: mbarrier.try_wait.parity.relaxed.cta.
  // RELAXED-ARRIVE: mbarrier.arrive.relaxed.cta.
  // RELAY: mbarrier.try_wait.parity.{{.*}}[[DONE]]],
  // RELAY-NEXT: @!complete bra.uni waitLoop
  // RELAY-NOT: tcgen05.fence
  // RELAY: tcgen05.fence::after_thread_sync
  // RELAY-NOT: tcgen05.fence
  // RELAY: tcgen05.fence::before_thread_sync
  // RELAY-NOT: tcgen05.fence
  // RELAY: bar.warp.sync
  // RELAY: mbarrier.arrive.
  tt.func public @tcgen05_mma_relay(%a: !a, %b: !b, %dst: !out) {
    %acc = ttng.tmem_alloc : () -> !acc
    %done = ttg.local_alloc : () -> !bar
    %ready = ttg.local_alloc : () -> !bar
    ttng.init_barrier %done, 1 : !bar
    ttng.init_barrier %ready, 1 : !bar
    ttg.warp_specialize(%a, %b, %acc, %done, %ready)
    default {
      %zero = arith.constant 0 : i32
      ttng.wait_barrier %ready, %zero : !bar
      ttng.tc_gen5_fence {before = false}
      %result = ttng.tmem_load %acc : !acc -> !values
      tt.store %dst, %result : !out
      ttg.warp_yield
    }
    partition0(%lhs: !a, %rhs: !b, %tile: !acc, %complete: !bar, %signal: !bar) num_warps(1) {
      %zero = arith.constant 0 : i32
      %true = arith.constant true
      %false = arith.constant false
      ttng.tc_gen5_mma %lhs, %rhs, %tile, %false, %true, %complete[%true] {is_async} : !a, !b, !acc, !bar
      ttng.wait_barrier %complete, %zero : !bar
      ttng.tc_gen5_fence {before = false}
      ttng.tc_gen5_fence {before = true}
      ttng.arrive_barrier %signal, 1 : !bar
      ttg.warp_return
    } : (!a, !b, !acc, !bar, !bar) -> ()
    ttng.inval_barrier %done : !bar
    ttng.inval_barrier %ready : !bar
    tt.return
  }
}

//--- common.mlir
#blocked = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#packed_fp4 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#byte_pairs = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked_reduce = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [1, 0]}>
#narrow_src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#narrow_dst = #ttg.linear<{register = [], lane = [[2], [1], [4], [8], [16]], warp = [[32]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: .entry load_store_byte_pairs(
  // CHECK-NOT: prmt.b32
  // CHECK: ld.global.b16
  // CHECK-NOT: prmt.b32
  // CHECK: st.global.b16
  // CHECK-NOT: prmt.b32
  // CHECK: ret;
  tt.func public @load_store_byte_pairs(%input: !tt.ptr<i8> {tt.divisibility = 2 : i32}, %output: !tt.ptr<i8> {tt.divisibility = 2 : i32}) {
    %offsets = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #byte_pairs>
    %in = tt.splat %input : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>, #byte_pairs>
    %out = tt.splat %output : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>, #byte_pairs>
    %src = tt.addptr %in, %offsets : tensor<128x!tt.ptr<i8>, #byte_pairs>, tensor<128xi32, #byte_pairs>
    %dst = tt.addptr %out, %offsets : tensor<128x!tt.ptr<i8>, #byte_pairs>, tensor<128xi32, #byte_pairs>
    %values = tt.load %src : tensor<128x!tt.ptr<i8>, #byte_pairs>
    tt.store %dst, %values : tensor<128x!tt.ptr<i8>, #byte_pairs>
    tt.return
  }

  // CHECK-LABEL: .entry load_store_byte_pairs_volatile(
  // CHECK-NOT: prmt.b32
  // CHECK: ld.volatile.global.b16
  // CHECK-NOT: prmt.b32
  // CHECK: st.global.b16
  // CHECK-NOT: prmt.b32
  // CHECK: ret;
  tt.func public @load_store_byte_pairs_volatile(%input: !tt.ptr<i8> {tt.divisibility = 2 : i32}, %output: !tt.ptr<i8> {tt.divisibility = 2 : i32}) {
    %offsets = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #byte_pairs>
    %in = tt.splat %input : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>, #byte_pairs>
    %out = tt.splat %output : !tt.ptr<i8> -> tensor<128x!tt.ptr<i8>, #byte_pairs>
    %src = tt.addptr %in, %offsets : tensor<128x!tt.ptr<i8>, #byte_pairs>, tensor<128xi32, #byte_pairs>
    %dst = tt.addptr %out, %offsets : tensor<128x!tt.ptr<i8>, #byte_pairs>, tensor<128xi32, #byte_pairs>
    %values = tt.load %src {isVolatile = true} : tensor<128x!tt.ptr<i8>, #byte_pairs>
    tt.store %dst, %values : tensor<128x!tt.ptr<i8>, #byte_pairs>
    tt.return
  }

  tt.func public @reciprocal_f32(%ptr: !tt.ptr<f32>, %arg: f32) {
    // CHECK-LABEL: reciprocal_f32(
    // CHECK: div.full.f32
    %one = arith.constant 1.0 : f32
    %result = arith.divf %one, %arg : f32
    tt.store %ptr, %result : !tt.ptr<f32>
    tt.return
  }

  tt.func public @approx_reciprocal_tensor_f32(%ptr: tensor<256x!tt.ptr<f32>, #blocked>, %arg: tensor<256xf32, #blocked>) {
    // CHECK-LABEL: approx_reciprocal_tensor_f32(
    // CHECK-COUNT-8: rcp.approx.f32
    %one = arith.constant dense<1.0> : tensor<256xf32, #blocked>
    %result = tt.approx_divf %one, %arg : tensor<256xf32, #blocked>
    tt.store %ptr, %result : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }

  tt.func public @divide_f32(%ptr: !tt.ptr<f32>, %lhs: f32, %rhs: f32) {
    // CHECK-LABEL: divide_f32(
    // CHECK: div.full.f32
    %result = arith.divf %lhs, %rhs : f32
    tt.store %ptr, %result : !tt.ptr<f32>
    tt.return
  }

  tt.func public @approx_divide_f32(%ptr: !tt.ptr<f32>, %lhs: f32, %rhs: f32) {
    // CHECK-LABEL: approx_divide_f32(
    // CHECK: div.approx.f32
    %result = tt.approx_divf %lhs, %rhs : f32
    tt.store %ptr, %result : !tt.ptr<f32>
    tt.return
  }

  tt.func public @approx_reciprocal_f32(%ptr: !tt.ptr<f32>, %arg: f32) {
    // CHECK-LABEL: approx_reciprocal_f32(
    // CHECK: rcp.approx.f32
    %one = arith.constant 1.0 : f32
    %result = tt.approx_divf %one, %arg : f32
    tt.store %ptr, %result : !tt.ptr<f32>
    tt.return
  }

  tt.func public @reciprocal_f64(%ptr: !tt.ptr<f64>, %arg: f64) {
    // CHECK-LABEL: reciprocal_f64(
    // CHECK: div.rn.f64
    %one = arith.constant 1.0 : f64
    %result = arith.divf %one, %arg : f64
    tt.store %ptr, %result : !tt.ptr<f64>
    tt.return
  }

  tt.func public @precise_reciprocal_f32(%ptr: !tt.ptr<f32>, %arg: f32) {
    // CHECK-LABEL: precise_reciprocal_f32(
    // CHECK: rcp.rn.f32
    %one = arith.constant 1.0 : f32
    %result = tt.precise_divf %one, %arg : f32
    tt.store %ptr, %result : !tt.ptr<f32>
    tt.return
  }

  tt.func public @precise_sqrt_f32(%ptr: !tt.ptr<f32>, %arg: f32) {
    // CHECK-LABEL: precise_sqrt_f32(
    // CHECK: sqrt.rn.f32
    %result = tt.precise_sqrt %arg : f32
    tt.store %ptr, %result : !tt.ptr<f32>
    tt.return
  }

  tt.func public @sqrt_f32(%ptr: !tt.ptr<f32>, %arg: f32) {
    // CHECK-LABEL: .entry sqrt_f32(
    // CHECK: sqrt.approx.f32 %r{{[0-9]+}}, %r{{[0-9]+}};
    %result = math.sqrt %arg : f32
    tt.store %ptr, %result : !tt.ptr<f32>
    tt.return
  }

  tt.func public @sqrt_f64(%ptr: !tt.ptr<f64>, %arg: f64) {
    // CHECK-LABEL: .entry sqrt_f64(
    // CHECK: sqrt.rn.f64 %rd{{[0-9]+}}, %rd{{[0-9]+}};
    %result = math.sqrt %arg : f64
    tt.store %ptr, %result : !tt.ptr<f64>
    tt.return
  }

  tt.func public @rsqrt_f32(%ptr: !tt.ptr<f32>, %arg: f32) {
    // CHECK-LABEL: .entry rsqrt_f32(
    // CHECK: rsqrt.approx.f32 %r{{[0-9]+}}, %r{{[0-9]+}};
    %result = math.rsqrt %arg : f32
    tt.store %ptr, %result : !tt.ptr<f32>
    tt.return
  }

  tt.func public @rsqrt_f64(%ptr: !tt.ptr<f64>, %arg: f64) {
    // CHECK-LABEL: .entry rsqrt_f64(
    // CHECK: rsqrt.approx.f64 %rd{{[0-9]+}}, %rd{{[0-9]+}};
    %result = math.rsqrt %arg : f64
    tt.store %ptr, %result : !tt.ptr<f64>
    tt.return
  }

  tt.func public @sqrt_tensor_f32(%ptr: tensor<256x!tt.ptr<f32>, #blocked>, %arg: tensor<256xf32, #blocked>) {
    // CHECK-LABEL: .entry sqrt_tensor_f32(
    // CHECK-COUNT-8: sqrt.approx.f32 %r{{[0-9]+}}, %r{{[0-9]+}};
    %result = math.sqrt %arg : tensor<256xf32, #blocked>
    tt.store %ptr, %result : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }

  tt.func public @sqrt_tensor_f64(%ptr: tensor<256x!tt.ptr<f64>, #blocked>, %arg: tensor<256xf64, #blocked>) {
    // CHECK-LABEL: .entry sqrt_tensor_f64(
    // CHECK-COUNT-8: sqrt.rn.f64 %rd{{[0-9]+}}, %rd{{[0-9]+}};
    %result = math.sqrt %arg : tensor<256xf64, #blocked>
    tt.store %ptr, %result : tensor<256x!tt.ptr<f64>, #blocked>
    tt.return
  }

  tt.func public @rsqrt_tensor_f32(%ptr: tensor<256x!tt.ptr<f32>, #blocked>, %arg: tensor<256xf32, #blocked>) {
    // CHECK-LABEL: .entry rsqrt_tensor_f32(
    // CHECK-COUNT-8: rsqrt.approx.f32 %r{{[0-9]+}}, %r{{[0-9]+}};
    %result = math.rsqrt %arg : tensor<256xf32, #blocked>
    tt.store %ptr, %result : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }

  tt.func public @rsqrt_tensor_f64(%ptr: tensor<256x!tt.ptr<f64>, #blocked>, %arg: tensor<256xf64, #blocked>) {
    // CHECK-LABEL: .entry rsqrt_tensor_f64(
    // CHECK-COUNT-8: rsqrt.approx.f64 %rd{{[0-9]+}}, %rd{{[0-9]+}};
    %result = math.rsqrt %arg : tensor<256xf64, #blocked>
    tt.store %ptr, %result : tensor<256x!tt.ptr<f64>, #blocked>
    tt.return
  }

  tt.func public @add_bf16(%ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg0: tensor<256xbf16, #blocked>, %arg1: tensor<256xbf16, #blocked>) {
    // CHECK-LABEL: add_bf16
    // SM80-COUNT-8: fma.rn.bf16
    // SM90-COUNT-8: add.rn.bf16
    %0 = arith.addf %arg0, %arg1 : tensor<256xbf16, #blocked>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %2 = tt.splat %ptr : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<bf16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %3, %0 : tensor<256x!tt.ptr<bf16>, #blocked>
    tt.return
  }

  tt.func public @sub_bf16(%ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg0: tensor<256xbf16, #blocked>, %arg1: tensor<256xbf16, #blocked>) {
    // CHECK-LABEL: sub_bf16
    // SM80-COUNT-8: fma.rn.bf16
    // SM90-COUNT-8: sub.rn.bf16
    %0 = arith.subf %arg0, %arg1 : tensor<256xbf16, #blocked>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %2 = tt.splat %ptr : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<bf16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %3, %0 : tensor<256x!tt.ptr<bf16>, #blocked>
    tt.return
  }

  tt.func public @mul_bf16(%ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg0: tensor<256xbf16, #blocked>, %arg1: tensor<256xbf16, #blocked>) {
    // CHECK-LABEL: mul_bf16
    // SM80-COUNT-8: fma.rn.bf16
    // SM90-COUNT-8: mul.rn.bf16
    %0 = arith.mulf %arg0, %arg1 : tensor<256xbf16, #blocked>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %2 = tt.splat %ptr : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<bf16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %3, %0 : tensor<256x!tt.ptr<bf16>, #blocked>
    tt.return
  }

  tt.func public @sitofp_s8_to_bf16(%ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg0: tensor<256xi8, #blocked>) {
    // CHECK-LABEL: sitofp_s8_to_bf16
    // SM80: cvt.rn.f32.s16
    // SM80: mov.b32 {_,
    // SM80-COUNT-4: mov.b32 {{%r[0-9]+}}, {
    // SM90: prmt.b32
    // SM90: sub.rn.bf16x2
    // SM100: prmt.b32
    // SM100: sub.rn.bf16x2
    // VEC80-LABEL: llvm.func @sitofp_s8_to_bf16
    // VEC80: llvm.sitofp {{.*}} : vector<4xi8> to vector<4xf32>
    // VEC80: llvm.shufflevector {{.*}} [1, 3, 5, 7] : vector<8xi16>
    // VEC80-NOT: llvm.fsub {{.*}} : vector<4xbf16>
    // VEC90-LABEL: llvm.func @sitofp_s8_to_bf16
    // VEC90: llvm.fsub {{.*}} : vector<4xbf16>
    // VEC100-LABEL: llvm.func @sitofp_s8_to_bf16
    // VEC100: llvm.fsub {{.*}} : vector<4xbf16>
    %0 = arith.sitofp %arg0 : tensor<256xi8, #blocked> to tensor<256xbf16, #blocked>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %2 = tt.splat %ptr : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<bf16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %3, %0 : tensor<256x!tt.ptr<bf16>, #blocked>
    tt.return
  }

  tt.func public @scalar_s8_to_bf16(%ptr: !tt.ptr<bf16>, %input: i8) {
    // CHECK-LABEL: scalar_s8_to_bf16
    // VEC80-LABEL: llvm.func @scalar_s8_to_bf16
    // VEC80: llvm.sitofp {{.*}} : i8 to bf16
    // VEC90-LABEL: llvm.func @scalar_s8_to_bf16
    // VEC90: llvm.sitofp {{.*}} : i8 to f32
    // VEC90: llvm.lshr
    // VEC100-LABEL: llvm.func @scalar_s8_to_bf16
    // VEC100: llvm.sitofp {{.*}} : i8 to f32
    // VEC100: llvm.lshr
    %result = arith.sitofp %input : i8 to bf16
    tt.store %ptr, %result : !tt.ptr<bf16>
    tt.return
  }

  tt.func public @i1_to_bf16(%signed_ptr: !tt.ptr<bf16>, %unsigned_ptr: !tt.ptr<bf16>, %input: i1) {
    // CHECK-LABEL: i1_to_bf16
    // VEC80-LABEL: llvm.func @i1_to_bf16
    // VEC80: llvm.sitofp {{.*}} : i1 to bf16
    // VEC80: llvm.uitofp {{.*}} : i1 to bf16
    // VEC90-LABEL: llvm.func @i1_to_bf16
    // VEC90-DAG: %[[NEG:.*]] = llvm.mlir.constant(-1.000000e+00 : bf16)
    // VEC90-DAG: %[[POS:.*]] = llvm.mlir.constant(1.000000e+00 : bf16)
    // VEC90-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0.000000e+00 : bf16)
    // VEC90: llvm.select {{.*}}, %[[NEG]], %[[ZERO]] : i1, bf16
    // VEC90: llvm.select {{.*}}, %[[POS]], %[[ZERO]] : i1, bf16
    // VEC100-LABEL: llvm.func @i1_to_bf16
    // VEC100-DAG: %[[NEG:.*]] = llvm.mlir.constant(-1.000000e+00 : bf16)
    // VEC100-DAG: %[[POS:.*]] = llvm.mlir.constant(1.000000e+00 : bf16)
    // VEC100-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0.000000e+00 : bf16)
    // VEC100: llvm.select {{.*}}, %[[NEG]], %[[ZERO]] : i1, bf16
    // VEC100: llvm.select {{.*}}, %[[POS]], %[[ZERO]] : i1, bf16
    %signed = arith.sitofp %input : i1 to bf16
    %unsigned = arith.uitofp %input : i1 to bf16
    tt.store %signed_ptr, %signed : !tt.ptr<bf16>
    tt.store %unsigned_ptr, %unsigned : !tt.ptr<bf16>
    tt.return
  }

  tt.func public @extf_bf16(%ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg0: tensor<256xbf16, #blocked>) {
    // CHECK-LABEL: extf_bf16
    // SM80-NOT: cvt.f32.bf16
    // SM80: shl.b32
    // SM80-NOT: cvt.f32.bf16
    // SM90-NOT: cvt.f32.bf16
    // SM90: shl.b32
    // SM90-NOT: cvt.f32.bf16
    // SM100-COUNT-8: cvt.f32.bf16
    // VEC80-LABEL: llvm.func @extf_bf16
    // VEC80: %[[BITS:.*]] = llvm.bitcast {{.*}} : bf16 to i16
    // VEC80: %[[WIDE:.*]] = llvm.zext %[[BITS]] : i16 to i32
    // VEC80: llvm.shl %[[WIDE]], {{.*}} : i32
    // VEC80-NOT: llvm.fpext
    // VEC80: llvm.return
    // VEC90-LABEL: llvm.func @extf_bf16
    // VEC90: %[[BITS:.*]] = llvm.bitcast {{.*}} : bf16 to i16
    // VEC90: %[[WIDE:.*]] = llvm.zext %[[BITS]] : i16 to i32
    // VEC90: llvm.shl %[[WIDE]], {{.*}} : i32
    // VEC90-NOT: llvm.fpext
    // VEC90: llvm.return
    // VEC100-LABEL: llvm.func @extf_bf16
    // VEC100: llvm.fpext {{.*}} : bf16 to f32
    %0 = arith.extf %arg0 : tensor<256xbf16, #blocked> to tensor<256xf32, #blocked>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %2 = tt.splat %ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    tt.store %3, %0 : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }

  tt.func public @truncf_bf16(%ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg0: tensor<256xf32, #blocked>) {
    // CHECK-LABEL: truncf_bf16
    // CHECK-COUNT-4: cvt.rn.bf16x2.f32
    %0 = arith.truncf %arg0 : tensor<256xf32, #blocked> to tensor<256xbf16, #blocked>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %2 = tt.splat %ptr : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<bf16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %3, %0 : tensor<256x!tt.ptr<bf16>, #blocked>
    tt.return
  }

  tt.func public @extf_f16(%ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg0: tensor<256xf16, #blocked>) {
    // CHECK-LABEL: extf_f16
    // CHECK-COUNT-8: cvt.f32.f16
    %0 = arith.extf %arg0 : tensor<256xf16, #blocked> to tensor<256xf32, #blocked>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %2 = tt.splat %ptr : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<f32>, #blocked>, tensor<256xi32, #blocked>
    tt.store %3, %0 : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }

  tt.func public @truncf_f16(%ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg0: tensor<256xf32, #blocked>) {
    // CHECK-LABEL: truncf_f16
    // CHECK-COUNT-4: cvt.rn.f16x2.f32
    %0 = arith.truncf %arg0 : tensor<256xf32, #blocked> to tensor<256xf16, #blocked>
    %1 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %2 = tt.splat %ptr : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked>
    %3 = tt.addptr %2, %1 : tensor<256x!tt.ptr<f16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %3, %0 : tensor<256x!tt.ptr<f16>, #blocked>
    tt.return
  }

  // CHECK-LABEL: .entry fp32_to_bf16_rounding(
  // CHECK-DAG: cvt.rn.bf16.f32
  // CHECK-DAG: cvt.rz.bf16.f32
  tt.func public @fp32_to_bf16_rounding(%rn_out: !tt.ptr<bf16>, %rz_out: !tt.ptr<bf16>, %arg: f32) {
    %rn = tt.fp_to_fp %arg, rounding = rtne : f32 -> bf16
    %rz = tt.fp_to_fp %arg, rounding = rtz : f32 -> bf16
    tt.store %rn_out, %rn : !tt.ptr<bf16>
    tt.store %rz_out, %rz : !tt.ptr<bf16>
    tt.return
  }

  // CHECK-LABEL: .entry fp32_to_fp16_rounding(
  // CHECK-DAG: cvt.rn.f16.f32
  // CHECK-DAG: cvt.rz.f16.f32
  tt.func public @fp32_to_fp16_rounding(%rn_out: !tt.ptr<f16>, %rz_out: !tt.ptr<f16>, %arg: f32) {
    %rn = tt.fp_to_fp %arg, rounding = rtne : f32 -> f16
    %rz = tt.fp_to_fp %arg, rounding = rtz : f32 -> f16
    tt.store %rn_out, %rn : !tt.ptr<f16>
    tt.store %rz_out, %rz : !tt.ptr<f16>
    tt.return
  }

  // CHECK-LABEL: .entry precise_divf(
  // CHECK-DAG: div.rn.f32
  // CHECK-DAG: rcp.rn.f32
  tt.func public @precise_divf(%out: !tt.ptr<f32>, %rcp_out: !tt.ptr<f32>, %x: f32, %y: f32) {
    %one = arith.constant 1.0 : f32
    %div = tt.precise_divf %x, %y : f32
    %rcp = tt.precise_divf %one, %y : f32
    tt.store %out, %div : !tt.ptr<f32>
    tt.store %rcp_out, %rcp : !tt.ptr<f32>
    tt.return
  }

  // CHECK-LABEL: .entry precise_divf_f64(
  // CHECK-DAG: div.rn.f64
  // CHECK-DAG: rcp.rn.f64
  tt.func public @precise_divf_f64(%out: !tt.ptr<f64>, %rcp_out: !tt.ptr<f64>, %x: f64, %y: f64) {
    %one = arith.constant 1.0 : f64
    %div = tt.precise_divf %x, %y : f64
    %rcp = tt.precise_divf %one, %y : f64
    tt.store %out, %div : !tt.ptr<f64>
    tt.store %rcp_out, %rcp : !tt.ptr<f64>
    tt.return
  }

  // CHECK-LABEL: atomic_poll_relaxed_gpu
  // CHECK: ld.relaxed.gpu.global.b32
  // CHECK-NOT: fence.acquire
  tt.func public @atomic_poll_relaxed_gpu(%ptr: !tt.ptr<i32>, %expected: i32, %out: !tt.ptr<i32>) {
    %matched = tt.atomic_poll relaxed, gpu, %ptr, %expected {allocation.offset = 0 : i32} : !tt.ptr<i32>, i32 -> i1
    %result = arith.extui %matched : i1 to i32
    tt.store %out, %result : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: atomic_poll_acquire_cta
  // CHECK: ld.relaxed.cta.global.b32
  // SM80: fence.acq_rel.cta
  // SM90: fence.acq_rel.cta
  // SM100: fence.acquire.cta
  tt.func public @atomic_poll_acquire_cta(%ptr: !tt.ptr<i32>, %expected: i32, %out: !tt.ptr<i32>) {
    %matched = tt.atomic_poll acquire, cta, %ptr, %expected {allocation.offset = 0 : i32} : !tt.ptr<i32>, i32 -> i1
    %result = arith.extui %matched : i1 to i32
    tt.store %out, %result : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: atomic_poll_acquire_gpu
  // CHECK: ld.relaxed.gpu.global.b32
  // SM80: fence.acq_rel.gpu
  // SM90: fence.acq_rel.gpu
  // SM100: fence.acquire.gpu
  tt.func public @atomic_poll_acquire_gpu(%ptr: !tt.ptr<i32>, %expected: i32, %out: !tt.ptr<i32>) {
    %matched = tt.atomic_poll acquire, gpu, %ptr, %expected {allocation.offset = 0 : i32} : !tt.ptr<i32>, i32 -> i1
    %result = arith.extui %matched : i1 to i32
    tt.store %out, %result : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: atomic_poll_acquire_sys
  // CHECK: ld.relaxed.sys.global.b32
  // SM80: fence.acq_rel.sys
  // SM90: fence.acq_rel.sys
  // SM100: fence.acquire.sys
  tt.func public @atomic_poll_acquire_sys(%ptr: !tt.ptr<i32>, %expected: i32, %out: !tt.ptr<i32>) {
    %matched = tt.atomic_poll acquire, sys, %ptr, %expected {allocation.offset = 0 : i32} : !tt.ptr<i32>, i32 -> i1
    %result = arith.extui %matched : i1 to i32
    tt.store %out, %result : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: reduce_f16_store
  // SM80-NOT: add.rn.f16x2
  // SM90: add.rn.f16x2
  // SM100: add.rn.f16x2
  // VEC80-LABEL: llvm.func @reduce_f16_store
  // VEC80-NOT: llvm.fadd {{.*}} : vector<2xf16>
  // VEC90-LABEL: llvm.func @reduce_f16_store
  // VEC90: llvm.fadd {{.*}} : vector<2xf16>
  // VEC100-LABEL: llvm.func @reduce_f16_store
  // VEC100: llvm.fadd {{.*}} : vector<2xf16>
  tt.func public @reduce_f16_store(%out: !tt.ptr<f16>, %arg0: tensor<1x256xf16, #blocked_reduce>) {
    %r = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%a: f16, %b: f16):
      %sum = arith.addf %a, %b : f16
      tt.reduce.return %sum : f16
    }) {allocation.offset = 0 : i32} : (tensor<1x256xf16, #blocked_reduce>) -> tensor<1xf16, #ttg.slice<{dim = 1, parent = #blocked_reduce}>>
    %ptr = tt.splat %out : !tt.ptr<f16> -> tensor<1x!tt.ptr<f16>, #ttg.slice<{dim = 1, parent = #blocked_reduce}>>
    tt.store %ptr, %r : tensor<1x!tt.ptr<f16>, #ttg.slice<{dim = 1, parent = #blocked_reduce}>>
    tt.return
  }

  // CHECK-LABEL: reduce_f32_store
  // VEC80-LABEL: llvm.func @reduce_f32_store
  // VEC80-NOT: llvm.fadd {{.*}} : vector<2xf32>
  // VEC90-LABEL: llvm.func @reduce_f32_store
  // VEC90-NOT: llvm.fadd {{.*}} : vector<2xf32>
  // VEC100-LABEL: llvm.func @reduce_f32_store
  // VEC100: llvm.fadd {{.*}} : vector<2xf32>
  tt.func public @reduce_f32_store(%out: !tt.ptr<f32>, %arg0: tensor<1x256xf32, #blocked_reduce>) {
    %r = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) {allocation.offset = 0 : i32} : (tensor<1x256xf32, #blocked_reduce>) -> tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked_reduce}>>
    %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_reduce}>>
    tt.store %ptr, %r : tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_reduce}>>
    tt.return
  }

  // CHECK-LABEL: .visible .entry shuffle_i1_no_mask(
  tt.func public @shuffle_i1_no_mask(%arg: tensor<64xi1, #narrow_src>, %out: tensor<64x!tt.ptr<i32>, #narrow_dst>) {
    // CHECK: shfl.sync.idx.b32 [[VALUE:%r[0-9]+]],
    // CHECK-NOT: and.b32
    // CHECK: st.global.b32 {{.*}}, [[VALUE]];
    %0 = ttg.convert_layout %arg : tensor<64xi1, #narrow_src> -> tensor<64xi1, #narrow_dst>
    %1 = arith.extui %0 : tensor<64xi1, #narrow_dst> to tensor<64xi32, #narrow_dst>
    tt.store %out, %1 : tensor<64x!tt.ptr<i32>, #narrow_dst>
    tt.return
  }
  // CHECK-LABEL: .visible .entry shuffle_i16_no_mask(
  tt.func public @shuffle_i16_no_mask(%arg: tensor<64xi16, #narrow_src>, %out: tensor<64x!tt.ptr<i32>, #narrow_dst>) {
    // CHECK: shfl.sync.idx.b32 [[VALUE:%r[0-9]+]],
    // CHECK-NOT: and.b32
    // CHECK: st.global.b32 {{.*}}, [[VALUE]];
    %0 = ttg.convert_layout %arg : tensor<64xi16, #narrow_src> -> tensor<64xi16, #narrow_dst>
    %1 = arith.extui %0 : tensor<64xi16, #narrow_dst> to tensor<64xi32, #narrow_dst>
    tt.store %out, %1 : tensor<64x!tt.ptr<i32>, #narrow_dst>
    tt.return
  }

  // CHECK-LABEL: .entry fp4_to_bf16(
  // CHECK: and.b32 {{.*}}, 2004318071;
  // CHECK: prmt.b32
  // CHECK: prmt.b32
  // CHECK: prmt.b32
  // CHECK: st.global
  // VEC80-LABEL: llvm.func @fp4_to_bf16
  // VEC80: llvm.inline_asm
  // VEC80-SAME: prmt.b32
  // VEC90-LABEL: llvm.func @fp4_to_bf16
  // VEC90: llvm.inline_asm
  // VEC90-SAME: prmt.b32
  // VEC100-LABEL: llvm.func @fp4_to_bf16
  // VEC100: llvm.inline_asm
  // VEC100-SAME: prmt.b32
  tt.func public @fp4_to_bf16(%ptr: tensor<512x!tt.ptr<bf16>, #blocked>, %arg: tensor<256xi8, #packed_fp4>) {
    %result = ttg.fp4_to_fp %arg {axis = 0 : i32} : tensor<256xi8, #packed_fp4> -> tensor<512xbf16, #blocked>
    tt.store %ptr, %result : tensor<512x!tt.ptr<bf16>, #blocked>
    tt.return
  }


  // CHECK-LABEL: .entry fp8e5_to_fp16(
  // SM80-DAG: prmt.b32 {{.*}}, 0, {{.*}}, 0x5040U;
  // SM80-DAG: prmt.b32 {{.*}}, 0, {{.*}}, 0x7060U;
  // SM90: cvt.rn.f16x2.e5m2x2
  // SM100: cvt.rn.f16x2.e5m2x2
  tt.func public @fp8e5_to_fp16(%ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %input: !tt.ptr<f8E5M2> {tt.divisibility = 16 : i32}) {
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %input_base = tt.splat %input : !tt.ptr<f8E5M2> -> tensor<256x!tt.ptr<f8E5M2>, #blocked>
    %input_ptrs = tt.addptr %input_base, %offsets : tensor<256x!tt.ptr<f8E5M2>, #blocked>, tensor<256xi32, #blocked>
    %arg = tt.load %input_ptrs : tensor<256x!tt.ptr<f8E5M2>, #blocked>
    %result = tt.fp_to_fp %arg : tensor<256xf8E5M2, #blocked> -> tensor<256xf16, #blocked>
    %base = tt.splat %ptr : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<f16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %ptrs, %result : tensor<256x!tt.ptr<f16>, #blocked>
    tt.return
  }

  // CHECK-LABEL: .entry packed_arith_f32(
  // SM100: add{{(\.rn)?}}.f32x2
  // SM100: sub{{(\.rn)?}}.f32x2
  // SM100: mul{{(\.rn)?}}.f32x2
  // SM100: fma.rn.f32x2
  tt.func public @packed_arith_f32(%ptr: tensor<256x!tt.ptr<f32>, #blocked>, %a: tensor<256xf32, #blocked>, %b: tensor<256xf32, #blocked>, %c: tensor<256xf32, #blocked>) {
    %add = ttng.packed_arith add %a, %b : (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    %sub = ttng.packed_arith sub %add, %b : (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    %mul = ttng.packed_arith mul %sub, %b : (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    %fma = ttng.packed_arith fma %mul, %b, %c : (tensor<256xf32, #blocked>, tensor<256xf32, #blocked>, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    tt.store %ptr, %fma : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // CHECK-LABEL: .entry packed_arith_f16(
  // CHECK: add{{(\.rn)?}}.f16x2
  // CHECK: sub{{(\.rn)?}}.f16x2
  // CHECK: mul{{(\.rn)?}}.f16x2
  // CHECK: fma.rn.f16x2
  // CHECK: min.f16x2
  // CHECK: max.f16x2
  tt.func public @packed_arith_f16(%ptr: tensor<256x!tt.ptr<f16>, #blocked>, %a: tensor<256xf16, #blocked>, %b: tensor<256xf16, #blocked>, %c: tensor<256xf16, #blocked>) {
    %add = ttng.packed_arith add %a, %b : (tensor<256xf16, #blocked>, tensor<256xf16, #blocked>) -> tensor<256xf16, #blocked>
    %sub = ttng.packed_arith sub %add, %b : (tensor<256xf16, #blocked>, tensor<256xf16, #blocked>) -> tensor<256xf16, #blocked>
    %mul = ttng.packed_arith mul %sub, %b : (tensor<256xf16, #blocked>, tensor<256xf16, #blocked>) -> tensor<256xf16, #blocked>
    %fma = ttng.packed_arith fma %mul, %b, %c : (tensor<256xf16, #blocked>, tensor<256xf16, #blocked>, tensor<256xf16, #blocked>) -> tensor<256xf16, #blocked>
    %min = ttng.packed_arith min %fma, %b : (tensor<256xf16, #blocked>, tensor<256xf16, #blocked>) -> tensor<256xf16, #blocked>
    %max = ttng.packed_arith max %min, %c : (tensor<256xf16, #blocked>, tensor<256xf16, #blocked>) -> tensor<256xf16, #blocked>
    tt.store %ptr, %max : tensor<256x!tt.ptr<f16>, #blocked>
    tt.return
  }

  // CHECK-LABEL: .entry packed_arith_bf16(
  // SM90: add{{(\.rn)?}}.bf16x2
  // SM90: sub{{(\.rn)?}}.bf16x2
  // SM90: mul{{(\.rn)?}}.bf16x2
  // SM90: fma.rn.bf16x2
  // SM90: min.bf16x2
  // SM90: max.bf16x2
  // SM100: add{{(\.rn)?}}.bf16x2
  // SM100: sub{{(\.rn)?}}.bf16x2
  // SM100: mul{{(\.rn)?}}.bf16x2
  // SM100: fma.rn.bf16x2
  // SM100: min.bf16x2
  // SM100: max.bf16x2
  tt.func public @packed_arith_bf16(%ptr: tensor<256x!tt.ptr<bf16>, #blocked>, %a: tensor<256xbf16, #blocked>, %b: tensor<256xbf16, #blocked>, %c: tensor<256xbf16, #blocked>) {
    %add = ttng.packed_arith add %a, %b : (tensor<256xbf16, #blocked>, tensor<256xbf16, #blocked>) -> tensor<256xbf16, #blocked>
    %sub = ttng.packed_arith sub %add, %b : (tensor<256xbf16, #blocked>, tensor<256xbf16, #blocked>) -> tensor<256xbf16, #blocked>
    %mul = ttng.packed_arith mul %sub, %b : (tensor<256xbf16, #blocked>, tensor<256xbf16, #blocked>) -> tensor<256xbf16, #blocked>
    %fma = ttng.packed_arith fma %mul, %b, %c : (tensor<256xbf16, #blocked>, tensor<256xbf16, #blocked>, tensor<256xbf16, #blocked>) -> tensor<256xbf16, #blocked>
    %min = ttng.packed_arith min %fma, %b : (tensor<256xbf16, #blocked>, tensor<256xbf16, #blocked>) -> tensor<256xbf16, #blocked>
    %max = ttng.packed_arith max %min, %c : (tensor<256xbf16, #blocked>, tensor<256xbf16, #blocked>) -> tensor<256xbf16, #blocked>
    tt.store %ptr, %max : tensor<256x!tt.ptr<bf16>, #blocked>
    tt.return
  }


  // CHECK-LABEL: .entry fp8e5_to_bf16(
  // SM80: cvt.f32.f16
  // SM80: prmt.b32
  // SM90: cvt.rn.f16x2.e5m2x2
  // SM90: cvt.rn.bf16x2.f32
  // SM100: cvt.rn.f16x2.e5m2x2
  // SM100: cvt.rn.bf16x2.f32
  // VEC80-LABEL: llvm.func @fp8e5_to_bf16
  // VEC80: llvm.fpext {{.*}} : vector<4xf16> to vector<4xf32>
  // VEC80: llvm.shufflevector
  // VEC90-LABEL: llvm.func @fp8e5_to_bf16
  // VEC90: nvvm.convert.f8x2.to.f16x2
  // VEC100-LABEL: llvm.func @fp8e5_to_bf16
  // VEC100: nvvm.convert.f8x2.to.f16x2
  tt.func public @fp8e5_to_bf16(%ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg: tensor<256xf8E5M2, #blocked>) {
    %result = tt.fp_to_fp %arg : tensor<256xf8E5M2, #blocked> -> tensor<256xbf16, #blocked>
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %base = tt.splat %ptr : !tt.ptr<bf16> -> tensor<256x!tt.ptr<bf16>, #blocked>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<bf16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %ptrs, %result : tensor<256x!tt.ptr<bf16>, #blocked>
    tt.return
  }

  // CHECK-LABEL: .entry fp16_to_fp8e5_rtne(
  // SM80: set.nan.f16x2.f16x2
  // SM80: min.f16x2
  // SM80: add.s32
  // SM80: prmt.b32
  // SM90: cvt.rn.satfinite.e5m2x2.f16x2
  // SM100: cvt.rn.satfinite.e5m2x2.f16x2
  // VEC80-LABEL: llvm.func @fp16_to_fp8e5_rtne
  // VEC80: llvm.call_intrinsic "llvm.minimumnum"
  // VEC80: llvm.add
  // VEC80: llvm.intr.copysign
  // VEC80: llvm.shufflevector
  tt.func public @fp16_to_fp8e5_rtne(%ptr: !tt.ptr<f8E5M2> {tt.divisibility = 16 : i32}, %arg: tensor<256xf16, #blocked>) {
    %result = tt.fp_to_fp %arg, rounding = rtne : tensor<256xf16, #blocked> -> tensor<256xf8E5M2, #blocked>
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %base = tt.splat %ptr : !tt.ptr<f8E5M2> -> tensor<256x!tt.ptr<f8E5M2>, #blocked>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<f8E5M2>, #blocked>, tensor<256xi32, #blocked>
    tt.store %ptrs, %result : tensor<256x!tt.ptr<f8E5M2>, #blocked>
    tt.return
  }

  // CHECK-LABEL: .entry fp32_to_fp8e5_rtne(
  // SM80: add.s32 [[ROUND:%r[0-9]+]], [[BITS:%r[0-9]+]], 65535;
  // SM80: and.b32 [[JAM:%r[0-9]+]], [[ROUND]], 65536;
  // SM80: or.b32 {{%r[0-9]+}}, [[JAM]], [[BITS]];
  // SM80: cvt.rz.f16x2.f32
  // SM80: set.nan.f16x2.f16x2
  // SM80: min.f16x2
  // SM80: prmt.b32
  // SM90: cvt.rn.satfinite.e5m2x2.f32
  // SM100: cvt.rn.satfinite.e5m2x2.f32
  // SM90-NOT: prmt.b32
  // SM100-NOT: prmt.b32
  // CHECK: st.global.
  // VEC80-LABEL: llvm.func @fp32_to_fp8e5_rtne
  // VEC80: nvvm.convert.f32x2.to.f16x2 {{.*}}rnd = <rz>
  // VEC80: llvm.call_intrinsic "llvm.minimumnum"
  // VEC80: llvm.intr.copysign
  tt.func public @fp32_to_fp8e5_rtne(%ptr: !tt.ptr<f8E5M2> {tt.divisibility = 16 : i32}, %arg: tensor<512xf32, #blocked>) {
    %result = tt.fp_to_fp %arg, rounding = rtne : tensor<512xf32, #blocked> -> tensor<512xf8E5M2, #blocked>
    %offsets = tt.make_range {end = 512 : i32, start = 0 : i32} : tensor<512xi32, #blocked>
    %base = tt.splat %ptr : !tt.ptr<f8E5M2> -> tensor<512x!tt.ptr<f8E5M2>, #blocked>
    %ptrs = tt.addptr %base, %offsets : tensor<512x!tt.ptr<f8E5M2>, #blocked>, tensor<512xi32, #blocked>
    tt.store %ptrs, %result : tensor<512x!tt.ptr<f8E5M2>, #blocked>
    tt.return
  }

  // CHECK-LABEL: .entry fp32_to_fp8e5_rtz(
  // CHECK: cvt.rz.f16.f32
  // CHECK: prmt.b32
  // VEC80-LABEL: llvm.func @fp32_to_fp8e5_rtz
  // VEC80: llvm.shufflevector {{.*}} [1, 3, 5, 7] : vector<8xi8>
  // VEC90-LABEL: llvm.func @fp32_to_fp8e5_rtz
  // VEC90: nvvm.prmt
  // VEC100-LABEL: llvm.func @fp32_to_fp8e5_rtz
  // VEC100: nvvm.prmt
  tt.func public @fp32_to_fp8e5_rtz(%ptr: !tt.ptr<f8E5M2> {tt.divisibility = 16 : i32}, %arg: tensor<256xf32, #blocked>) {
    %result = tt.fp_to_fp %arg, rounding = rtz : tensor<256xf32, #blocked> -> tensor<256xf8E5M2, #blocked>
    %offsets = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %base = tt.splat %ptr : !tt.ptr<f8E5M2> -> tensor<256x!tt.ptr<f8E5M2>, #blocked>
    %ptrs = tt.addptr %base, %offsets : tensor<256x!tt.ptr<f8E5M2>, #blocked>, tensor<256xi32, #blocked>
    tt.store %ptrs, %result : tensor<256x!tt.ptr<f8E5M2>, #blocked>
    tt.return
  }

  // CHECK-LABEL: fp_trunc_f32_to_f16_rtne(
  // CHECK: cvt.rn.f16.f32
  tt.func public @fp_trunc_f32_to_f16_rtne(%out: !tt.ptr<f16>, %arg: f32) {
    %result = tt.fp_to_fp %arg, rounding = rtne : f32 -> f16
    tt.store %out, %result : !tt.ptr<f16>
    tt.return
  }

  // CHECK-LABEL: fp_trunc_f32_to_f16_rtz(
  // CHECK: cvt.rz.f16.f32
  tt.func public @fp_trunc_f32_to_f16_rtz(%out: !tt.ptr<f16>, %arg: f32) {
    %result = tt.fp_to_fp %arg, rounding = rtz : f32 -> f16
    tt.store %out, %result : !tt.ptr<f16>
    tt.return
  }

  // CHECK-LABEL: fp_trunc_f32_to_bf16_rtne(
  // CHECK: cvt.rn.bf16.f32
  tt.func public @fp_trunc_f32_to_bf16_rtne(%out: !tt.ptr<bf16>, %arg: f32) {
    %result = tt.fp_to_fp %arg, rounding = rtne : f32 -> bf16
    tt.store %out, %result : !tt.ptr<bf16>
    tt.return
  }

  // CHECK-LABEL: fp_trunc_f32_to_bf16_rtz(
  // CHECK: cvt.rz.bf16.f32
  tt.func public @fp_trunc_f32_to_bf16_rtz(%out: !tt.ptr<bf16>, %arg: f32) {
    %result = tt.fp_to_fp %arg, rounding = rtz : f32 -> bf16
    tt.store %out, %result : !tt.ptr<bf16>
    tt.return
  }

  // CHECK-LABEL: fp_trunc_f64_to_f32_rtne(
  // CHECK: cvt.rn.f32.f64
  tt.func public @fp_trunc_f64_to_f32_rtne(%out: !tt.ptr<f32>, %arg: f64) {
    %result = tt.fp_to_fp %arg, rounding = rtne : f64 -> f32
    tt.store %out, %result : !tt.ptr<f32>
    tt.return
  }

  // CHECK-LABEL: fp_trunc_f64_to_f32_rtz(
  // CHECK: cvt.rz.f32.f64
  tt.func public @fp_trunc_f64_to_f32_rtz(%out: !tt.ptr<f32>, %arg: f64) {
    %result = tt.fp_to_fp %arg, rounding = rtz : f64 -> f32
    tt.store %out, %result : !tt.ptr<f32>
    tt.return
  }

  // CHECK-LABEL: fp_trunc_f64_to_f16_rtne(
  // CHECK: cvt.rn.f16.f64
  tt.func public @fp_trunc_f64_to_f16_rtne(%out: !tt.ptr<f16>, %arg: f64) {
    %result = tt.fp_to_fp %arg, rounding = rtne : f64 -> f16
    tt.store %out, %result : !tt.ptr<f16>
    tt.return
  }

  // CHECK-LABEL: fp_trunc_f64_to_f16_rtz(
  // CHECK: cvt.rz.f16.f64
  tt.func public @fp_trunc_f64_to_f16_rtz(%out: !tt.ptr<f16>, %arg: f64) {
    %result = tt.fp_to_fp %arg, rounding = rtz : f64 -> f16
    tt.store %out, %result : !tt.ptr<f16>
    tt.return
  }

  // CHECK-LABEL: fp_convert_f16_to_bf16_default(
  // SM80: cvt.f32.f16
  // SM80: cvt.rn.bf16.f32
  // SM90: cvt.rn.bf16.f16
  // SM100: cvt.rn.bf16.f16
  tt.func public @fp_convert_f16_to_bf16_default(%out: !tt.ptr<bf16>, %arg: f16) {
    %result = tt.fp_to_fp %arg : f16 -> bf16
    tt.store %out, %result : !tt.ptr<bf16>
    tt.return
  }

  // CHECK-LABEL: fp_convert_f16_to_bf16_rtz(
  // SM80: cvt.f32.f16
  // SM80: cvt.rz.bf16.f32
  // SM90: cvt.rz.bf16.f16
  // SM100: cvt.rz.bf16.f16
  tt.func public @fp_convert_f16_to_bf16_rtz(%out: !tt.ptr<bf16>, %arg: f16) {
    %result = tt.fp_to_fp %arg, rounding = rtz : f16 -> bf16
    tt.store %out, %result : !tt.ptr<bf16>
    tt.return
  }

  // CHECK-LABEL: fp_convert_bf16_to_f16_default(
  // SM80: cvt.f32.bf16
  // SM80: cvt.rn.f16.f32
  // SM90: cvt.rn.f16.bf16
  // SM100: cvt.rn.f16.bf16
  tt.func public @fp_convert_bf16_to_f16_default(%out: !tt.ptr<f16>, %arg: bf16) {
    %result = tt.fp_to_fp %arg : bf16 -> f16
    tt.store %out, %result : !tt.ptr<f16>
    tt.return
  }

  // CHECK-LABEL: fp_convert_bf16_to_f16_rtz(
  // SM80: cvt.f32.bf16
  // SM80: cvt.rz.f16.f32
  // SM90: cvt.rz.f16.bf16
  // SM100: cvt.rz.f16.bf16
  tt.func public @fp_convert_bf16_to_f16_rtz(%out: !tt.ptr<f16>, %arg: bf16) {
    %result = tt.fp_to_fp %arg, rounding = rtz : bf16 -> f16
    tt.store %out, %result : !tt.ptr<f16>
    tt.return
  }

  // CHECK-LABEL: fp32_to_fp8_rtz_intermediate(
  // CHECK: cvt.rz.f16.f32
  tt.func public @fp32_to_fp8_rtz_intermediate(%out: !tt.ptr<f8E5M2>, %arg: f32) {
    %result = tt.fp_to_fp %arg, rounding = rtz : f32 -> f8E5M2
    tt.store %out, %result : !tt.ptr<f8E5M2>
    tt.return
  }

  // CHECK-LABEL: bf16_to_fp8_rtne_intermediate(
  // SM80: cvt.rn.f16x2.f32
  // SM80: min.f16x2
  // SM80: prmt.b32
  // SM90: cvt.rn.satfinite.e5m2x2.f32
  // SM100: cvt.rn.satfinite.e5m2x2.f32
  tt.func public @bf16_to_fp8_rtne_intermediate(%out: tensor<256x!tt.ptr<f8E5M2>, #blocked>, %arg: tensor<256xbf16, #blocked>) {
    %result = tt.fp_to_fp %arg, rounding = rtne : tensor<256xbf16, #blocked> -> tensor<256xf8E5M2, #blocked>
    tt.store %out, %result : tensor<256x!tt.ptr<f8E5M2>, #blocked>
    tt.return
  }
}

//--- f64_bf16.mlir
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32} {
  // F64BF16-LABEL: fp_trunc_f64_to_bf16_rtne(
  // F64BF16: cvt.rn.bf16.f64
  // F64BF16-SM80-LABEL: fp_trunc_f64_to_bf16_rtne(
  // F64BF16-SM80: cvt.rn.f32.f64
  // F64BF16-SM80: cvt.f64.f32
  // F64BF16-SM80: cvt.rn.bf16.f32
  tt.func public @fp_trunc_f64_to_bf16_rtne(%out: !tt.ptr<bf16>, %arg: f64) {
    %result = tt.fp_to_fp %arg, rounding = rtne : f64 -> bf16
    tt.store %out, %result : !tt.ptr<bf16>
    tt.return
  }

  // F64BF16-LABEL: fp_trunc_f64_to_bf16_rtz(
  // F64BF16: cvt.rz.bf16.f64
  // F64BF16-SM80-LABEL: fp_trunc_f64_to_bf16_rtz(
  // F64BF16-SM80: cvt.rz.f32.f64
  // F64BF16-SM80: cvt.rz.bf16.f32
  tt.func public @fp_trunc_f64_to_bf16_rtz(%out: !tt.ptr<bf16>, %arg: f64) {
    %result = tt.fp_to_fp %arg, rounding = rtz : f64 -> bf16
    tt.store %out, %result : !tt.ptr<bf16>
    tt.return
  }
}

//--- clmul.mlir
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  // CLMUL-LABEL: .visible .entry clmul_i64(
  // CLMUL-NOT: xor.b64
  // CLMUL: clmad.lo.u64 %rd{{[0-9]+}}, %rd{{[0-9]+}}, %rd{{[0-9]+}}, 0;
  // CLMUL-NOT: xor.b64
  // CLMUL: ret;
  tt.func public @clmul_i64(%x: i64, %y: i64, %out: !tt.ptr<i64>) {
    %product = tt.clmul %x, %y : i64
    tt.store %out, %product : !tt.ptr<i64>
    tt.return
  }

  // CLMUL-LABEL: .visible .entry clmul_xor_i64(
  // CLMUL-NOT: xor.b64
  // CLMUL: clmad.lo.u64 %rd{{[0-9]+}}, %rd{{[0-9]+}}, %rd{{[0-9]+}}, %rd{{[0-9]+}};
  // CLMUL-NOT: xor.b64
  // CLMUL: ret;
  tt.func public @clmul_xor_i64(%x: i64, %y: i64, %acc: i64, %out: !tt.ptr<i64>) {
    %product = tt.clmul %x, %y : i64
    %result = arith.xori %product, %acc : i64
    tt.store %out, %result : !tt.ptr<i64>
    tt.return
  }
}

//--- fp4.mlir
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  // FP4-LABEL: .visible .entry extern_fp4_pack(
  // FP4: cvt.rn.satfinite.e2m1x2.f32
  // FP4: st.global.b16
  tt.func public @extern_fp4_pack(%hi: f32, %lo: f32, %out: !tt.ptr<i16>) {
    %false = arith.constant false
    %packed = tt.extern_elementwise %hi, %lo, %false {libname = "", libpath = "", pure = true, symbol = "llvm.nvvm.ff.to.e2m1x2.rn.satfinite"} : (f32, f32, i1) -> i16
    tt.store %out, %packed : !tt.ptr<i16>
    tt.return
  }
}

//--- mixed-reduce.mlir
// Widen then add must fold in NVPTX into mixed-precision instructions.
// Explicit sequential scheduling increases fusion coverage from 8 to 15.
#blocked_mixed_reduce = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [1, 32], warpsPerCTA = [1, 2], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // SM107-LABEL: reduce_f16_to_f32_default
  // SM107-COUNT-8: add.rn.f32x2.f16x2.f32x2
  // SM107-NOT: add.rn.f32x2.f16x2.f32x2
  // SM107: ret;
  tt.func public @reduce_f16_to_f32_default(%out: !tt.ptr<f32>, %arg0: tensor<1x2048xf16, #blocked_mixed_reduce>) {
    %wide = arith.extf %arg0 : tensor<1x2048xf16, #blocked_mixed_reduce> to tensor<1x2048xf32, #blocked_mixed_reduce>
    %r = "tt.reduce"(%wide) <{axis = 1 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) {allocation.offset = 0 : i32} : (tensor<1x2048xf32, #blocked_mixed_reduce>) -> tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.store %ptr, %r : tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.return
  }

  // SM107-LABEL: reduce_f16_to_f32_tree
  // SM107-COUNT-8: add.rn.f32x2.f16x2.f32x2
  // SM107-NOT: add.rn.f32x2.f16x2.f32x2
  // SM107: ret;
  tt.func public @reduce_f16_to_f32_tree(%out: !tt.ptr<f32>, %arg0: tensor<1x2048xf16, #blocked_mixed_reduce>) {
    %wide = arith.extf %arg0 : tensor<1x2048xf16, #blocked_mixed_reduce> to tensor<1x2048xf32, #blocked_mixed_reduce>
    %r = "tt.reduce"(%wide) <{axis = 1 : i32, in_thread_reduction = 0 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) {allocation.offset = 0 : i32} : (tensor<1x2048xf32, #blocked_mixed_reduce>) -> tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.store %ptr, %r : tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.return
  }

  // SM107-LABEL: reduce_f16_to_f32_sequential
  // SM107-COUNT-15: add.rn.f32x2.f16x2.f32x2
  // SM107-NOT: add.rn.f32x2.f16x2.f32x2
  // SM107: ret;
  tt.func public @reduce_f16_to_f32_sequential(%out: !tt.ptr<f32>, %arg0: tensor<1x2048xf16, #blocked_mixed_reduce>) {
    %wide = arith.extf %arg0 : tensor<1x2048xf16, #blocked_mixed_reduce> to tensor<1x2048xf32, #blocked_mixed_reduce>
    %r = "tt.reduce"(%wide) <{axis = 1 : i32, in_thread_reduction = 1 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) {allocation.offset = 0 : i32} : (tensor<1x2048xf32, #blocked_mixed_reduce>) -> tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.store %ptr, %r : tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.return
  }

  // SM107-LABEL: reduce_bf16_to_f32_default
  // SM107-COUNT-8: add.rn.f32x2.bf16x2.f32x2
  // SM107-NOT: add.rn.f32x2.bf16x2.f32x2
  // SM107: ret;
  tt.func public @reduce_bf16_to_f32_default(%out: !tt.ptr<f32>, %arg0: tensor<1x2048xbf16, #blocked_mixed_reduce>) {
    %wide = arith.extf %arg0 : tensor<1x2048xbf16, #blocked_mixed_reduce> to tensor<1x2048xf32, #blocked_mixed_reduce>
    %r = "tt.reduce"(%wide) <{axis = 1 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) {allocation.offset = 0 : i32} : (tensor<1x2048xf32, #blocked_mixed_reduce>) -> tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.store %ptr, %r : tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.return
  }

  // SM107-LABEL: reduce_bf16_to_f32_tree
  // SM107-COUNT-8: add.rn.f32x2.bf16x2.f32x2
  // SM107-NOT: add.rn.f32x2.bf16x2.f32x2
  // SM107: ret;
  tt.func public @reduce_bf16_to_f32_tree(%out: !tt.ptr<f32>, %arg0: tensor<1x2048xbf16, #blocked_mixed_reduce>) {
    %wide = arith.extf %arg0 : tensor<1x2048xbf16, #blocked_mixed_reduce> to tensor<1x2048xf32, #blocked_mixed_reduce>
    %r = "tt.reduce"(%wide) <{axis = 1 : i32, in_thread_reduction = 0 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) {allocation.offset = 0 : i32} : (tensor<1x2048xf32, #blocked_mixed_reduce>) -> tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.store %ptr, %r : tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.return
  }

  // SM107-LABEL: reduce_bf16_to_f32_sequential
  // SM107-COUNT-15: add.rn.f32x2.bf16x2.f32x2
  // SM107-NOT: add.rn.f32x2.bf16x2.f32x2
  // SM107: ret;
  tt.func public @reduce_bf16_to_f32_sequential(%out: !tt.ptr<f32>, %arg0: tensor<1x2048xbf16, #blocked_mixed_reduce>) {
    %wide = arith.extf %arg0 : tensor<1x2048xbf16, #blocked_mixed_reduce> to tensor<1x2048xf32, #blocked_mixed_reduce>
    %r = "tt.reduce"(%wide) <{axis = 1 : i32, in_thread_reduction = 1 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) {allocation.offset = 0 : i32} : (tensor<1x2048xf32, #blocked_mixed_reduce>) -> tensor<1xf32, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.store %ptr, %r : tensor<1x!tt.ptr<f32>, #ttg.slice<{dim = 1, parent = #blocked_mixed_reduce}>>
    tt.return
  }

}

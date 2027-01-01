// Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining
// a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
// IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
// CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
// SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#ifndef TRITONNVIDIAGPU_OPS
#define TRITONNVIDIAGPU_OPS

include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUDialect.td"
include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUAttrDefs.td"
include "triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUOpInterfaces.td"
include "mlir/Dialect/Arith/IR/ArithBase.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonAttrDefs.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "triton/Dialect/Triton/IR/TritonOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypeInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUMemoryEffects.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td" // Pure
include "mlir/Interfaces/InferTypeOpInterface.td" // SameOperandsAndResultType
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/ViewLikeInterface.td"

def GlobalMemory : Resource<"::mlir::triton::GlobalMemory">;
def TensorMemory : Resource<"::mlir::triton::nvidia_gpu::TensorMemory">;

class TTNG_Op<string mnemonic, list<Trait> traits = []> :
    Op<TritonNvidiaGPU_Dialect, mnemonic,
       !listconcat(traits, [VerifyTensorLayoutsTrait, VerifyMemDescLayoutsTrait])> {
}

def TTNG_PackedArithOperandElement : AnyTypeOf<[
  I8, F8E8M0FNU, F8E4M3FN, F8E5M2, F16, BF16, F32
], "packed arithmetic operand element">;
def TTNG_PackedArithResultElement : AnyTypeOf<[
  F8E4M3FN, F8E5M2, F16, BF16, F32
], "packed arithmetic result element">;

def TTNG_PackedArithOp : TTNG_Op<"packed_arith", [Pure]> {
  let summary = "Apply elementwise arithmetic using a packed PTX instruction";

  let description = [{
    Applies packed x2, mixed-precision, and FP8/FP4/UE8M0 x4 arithmetic.
    Instruction types, modifiers, and grouping are inferred from tensor types.
    FP4 uses lower-nibble-first i8 values along the inferred halved dimension.
  }];

  let arguments = (ins
    TTNG_PackedArithOpKindAttr:$op_kind,
    Variadic<RankedTensorOf<[TTNG_PackedArithOperandElement]>>:$operands
  );
  let results = (outs RankedTensorOf<[TTNG_PackedArithResultElement]>:$result);

  let assemblyFormat = [{
    $op_kind $operands attr-dict `:` functional-type($operands, $result)
  }];

  let hasVerifier = 1;
}

def TTNG_FenceAsyncGlobalOp : TTNG_Op<"fence_async_global"> {
  let summary = "Order generic and async proxy accesses to global memory";
  let assemblyFormat = "attr-dict";
  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return computeCapability >= 90;
    }
  }];
}

def TTNG_FenceAsyncSharedOp : TTNG_Op<"fence_async_shared"> {
  let arguments = (ins BoolAttr:$bCluster);

  let summary = "fence proxy async";

  let assemblyFormat = "attr-dict";

  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return computeCapability >= 90;
    }
  }];
}

def TTNG_FenceSyncRestrictOp : TTNG_Op<"fence_sync_restrict"> {
  let summary = "Cluster-scope acquire or release restricted to shared memory";
  let description = [{
    Each thread releases CTA shared memory or acquires cluster shared memory.
    The async variants order the generic proxy before the async proxy.
    The read-only release covers only this thread's cluster shared reads.
    These fences require a matching synchronization pattern and do not
    rendezvous threads or wait for asynchronous operations.
  }];
  let arguments = (ins TTNG_FenceSyncRestrictKindAttr:$kind);
  let assemblyFormat = "$kind attr-dict";
}

def TTNG_FenceMBarrierInitReleaseClusterOp : TTNG_Op<
    "fence_mbarrier_init_release_cluster"> {
  let summary = "fence mbarrier init release.cluster";

  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return ::mlir::triton::nvidia_gpu::TargetFeatures(computeCapability)
          .supportClusterOps();
    }
  }];
}

def TTNG_ClusterBarrierOp : TTNG_Op<"cluster_barrier", []> {
  let arguments = (ins DefaultValuedAttr<BoolAttr, "false">:$relaxed);
  let summary = "Synchronize all warps at cluster scope";
  let description = [{
    Lowers to a cluster arrive/wait pair.

    In warp-specialized kernels, lowering wraps the barrier in a synthetic
    `ttg.warp_specialize` region so worker warps also execute a barrier outside
    existing warp-specialized code. A barrier inside `ttg.warp_specialize`
    lowers through a cluster-scoped mbarrier.
  }];
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

//
// Cluster Launch Control (CLC) Ops - Blackwell SM100+
//
def TTNG_CLCTryCancelSyncOp : TTNG_Op<"clc_try_cancel_sync"> {
  let summary = "Request cancellation of a pending cluster";
  let results = (outs TT_Tensor:$response);
  let assemblyFormat = "attr-dict `:` type($response)";
  let hasVerifier = 1;
}

def TTNG_CLCTryCancelOp : TTNG_Op<"clc_try_cancel", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Issue CLC try_cancel to cancel a pending cluster";

  let description = [{
    Issues a clusterlaunchcontrol.try_cancel instruction to atomically cancel
    a pending cluster launch. The result is written asynchronously to the
    result buffer and the mbarrier is signaled on completion.

    This is used for dynamic persistent kernels on Blackwell (SM100+).

    The result buffer must be a 16-byte aligned `2xi64` shared memory memdesc.
    The mbarrier must be 8-byte aligned shared memory.
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", AsyncSharedWrite>:$result,
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$mbarrier
  );

  let assemblyFormat = [{
    $result `,` $mbarrier attr-dict `:` qualified(type($result)) `,` qualified(type($mbarrier))
  }];
  let hasVerifier = 1;
}

def TTNG_CLCLoadResultOp : TTNG_Op<"clc_load_result", []> {
  let summary = "Load CLC response from shared memory into registers";

  let description = [{
    Loads the 128-bit CLC response from shared memory into an i128 value.
    This allows subsequent clc_is_canceled and clc_get_program_id operations to
    operate on registers without re-reading shared memory.
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", GenericSharedRead>:$src
  );

  let results = (outs I128:$clcResult);

  let assemblyFormat = [{
    $src attr-dict `:` qualified(type($src)) `->` type($clcResult)
  }];
  let hasVerifier = 1;
}

def TTNG_CLCIsCanceledOp : TTNG_Op<"clc_is_canceled", [Pure]> {
  let summary = "Check if CLC response indicates successful cancellation";

  let description = [{
    Decodes the CLC response to check if a cluster was successfully
    canceled. Returns true if canceled, false otherwise.
  }];

  let arguments = (ins I128:$clcResult);

  let results = (outs I1:$is_canceled);

  let assemblyFormat = [{
    $clcResult attr-dict `:` type($clcResult) `->` type($is_canceled)
  }];
}

def TTNG_CLCGetProgramIdOp : TTNG_Op<"clc_get_program_id", [Pure]> {
  let summary = "Get program ID coordinate from CLC response";

  let description = [{
    Decodes the CLC response to get the program ID coordinate of the
    canceled cluster. The dim attribute specifies which dimension (0=x, 1=y, 2=z).
  }];

  let arguments = (ins
    I128:$clcResult,
    TT_ProgramDim:$dim
  );

  let results = (outs I32:$result);

  let assemblyFormat = [{
    $clcResult `,` $dim attr-dict `:` type($clcResult) `->` type($result)
  }];

  let builders = [
    OpBuilder<(ins "Value":$clcResult, "int":$axis), [{
      build($_builder, $_state, clcResult, ProgramIDDim(axis));
    }]>
  ];
}

//
// WarpGroupDot Op
//
def TTNG_WarpGroupDotOp : TTNG_Op<"warp_group_dot", [
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<DotOpInterface>,
  TypesMatchWith<"result's type matches accumulator's type", "d", "c", "$_self">
]> {
  let summary = "warp group dot";

  let description = [{
    $d = matrix_multiply($a, $b) + $c. For docs on InputPrecisionAttr, see TT_DotOp
  }];

  let arguments = (ins
    TTG_TensorOrMemDesc:$a,
    TTG_MemDescType:$b,
    TT_FpIntTensor:$c,
    Optional<I1>:$useC,
    DefaultValuedAttr<TT_InputPrecisionAttr, "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
    DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc,
    DefaultValuedAttr<BoolAttr, "false">:$isAsync
  );

  let results = (outs TT_FpIntTensor:$d);

  let assemblyFormat = [{
    $a`,` $b`,` $c (`,` $useC^)? attr-dict
    `:` type($a) `*` qualified(type($b)) `->` type($d)
  }];

  let extraClassDeclaration = [{
    bool needsPartialAccumulator();
  }];

  let hasVerifier = 1;
}

def TTNG_WarpGroupDotWaitOp : TTNG_Op<"warp_group_dot_wait", [DeclareOpInterfaceMethods<InferTypeOpInterface>,
                                                              AllTypesMatch<["inputs", "outputs"]>]> {
  let summary = "warp group dot wait";
  let arguments = (ins Variadic<TTG_TensorOrMemDesc>:$inputs, I32Attr:$pendings, UnitAttr:$warpGroupLocal);
  let results = (outs Variadic<TTG_TensorOrMemDesc>:$outputs);
  let description = [{
    Waits until there are $pendings or fewer outstanding async dot operations.

    $inputs must be the tensors corresponding to the async dot ops that we're
    waiting on. For example, if there are N pending async dot ops and we wait
    until one remains pending, then $inputs must include the results of the
    first N - 1 dot ops.

    The `warpGroupLocal` attribute specifies that we only wait for the local
    warp group, and if num_warps > 4 then shared memory inputs may still be in
    use by other warp groups. This is useful when only the result register
    values need to be ready and the shared memory inputs will not be overwritten.
  }];

  let assemblyFormat = "$inputs attr-dict `:` type($inputs)";
  let hasVerifier = 1;
}

def TTNG_InitBarrierOp : TTNG_Op<"init_barrier", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Initialize a barrier in the given shared memory allocation.";

  let description = [{
      Initializes a shared memory allocation with mbarrier information.
      `alloc` is a descriptor to the shared memory allocation. `count` is the
      number of arrives expected by the barrier.

      This lowers to PTX mbarrier.init.shared::cta.b64.
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", GenericSharedWrite>:$alloc,
    I32Attr:$count
  );
  let assemblyFormat = "$alloc `,` $count attr-dict `:` qualified(type($alloc))";
  let hasVerifier = 1;
}

def TTNG_InvalBarrierOp : TTNG_Op<"inval_barrier", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Invalidate a barrier allocation.";

  let description = [{
    Invalidate a barrier allocation so that it can be re-used. According to PTX
    spec this has to be done before any reuse of the memory used by mbarrier.

    https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-inval
  }];

  let arguments = (ins Arg<TTG_MemDescType, "", GenericSharedWrite>:$alloc);
  let assemblyFormat = "$alloc attr-dict `:` qualified(type($alloc))";
}

def TTNG_BarrierExpectOp : TTNG_Op<"barrier_expect", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier", "isPerWarp"]>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "Signal a barrier of an expected number of bytes to be copied.";

  let description = [{
    This signals the barrier that `size` bytes are expected to be copied. The
    associated barrier wait will block until the expected number of bytes has
    been copied. The optional `fromCTA` attribute is a CTA-ID
    basis-selection mask: set bits are preserved and unset bits are zeroed
    when selecting the CTA that routes the arrival to each per-CTA barrier.

    The compiler-owned `per_warp` flag distributes each contributing CTA's
    expectation across its execution region's warps. Each warp publishes its
    prior effects and contributes one arrival and an equal share of the
    expected bytes. The barrier's initialization count must be scaled to match;
    `size` remains the byte count per contributing CTA and target barrier.
  }];

  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$alloc,
    I32Attr:$size,
    I1:$pred,
    OptionalAttr<I32Attr>:$fromCTA,
    UnitAttr:$per_warp
  );

  let builders = [
    OpBuilder<(ins "Value":$alloc, "uint32_t":$size, "Value":$pred), [{
      build($_builder, $_state, alloc, size, pred, /*fromCTA=*/IntegerAttr(),
            /*per_warp=*/false);
    }]>
  ];

  let assemblyFormat = [{
    $alloc `,` $size attr-dict `,` $pred `:` qualified(type($alloc))
  }];

}

def TTNG_WaitBarrierOp : TTNG_Op<"wait_barrier", [AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>,
    FoldTruePredicate, DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "wait until the mbarrier phase completes.";
  let hasCanonicalizeMethod = 1;
  let hasVerifier = 1;

  let description = [{
    Blocks the program progress until the mbarrier object in `alloc` completes
    the requested phase.

    The optional `sem` selects acquire or relaxed ordering. The optional
    `scope` selects CTA (default) or cluster synchronization. A wait
    always polls a local shared-memory address, regardless of scope.

    `phase` is the phase/parity value to wait for. `phaseType` selects either
    the barrier's primary phase or its conditional phase. In particular, the latter
    is used by TMA report-validity operations.

    Accepts an optional list of memory dependencies. If present, it is assumed
    that any of the dependencies may be accessed until the barrier completes.

    The barrier behavior is described here:
    https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-asynchronous-copy-completion-mechanisms
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
    I32:$phase,
    Optional<I1>:$pred,
    DefaultValuedAttr<TTNG_MBarrierPhaseTypeAttr,
                      "::mlir::triton::nvidia_gpu::MBarrierPhaseType::PRIMARY">:$phaseType,
    Variadic<TTG_MemDescType>:$deps,
    OptionalAttr<TT_MemSemanticAttr>:$sem,
    OptionalAttr<TTNG_MBarrierScopeAttr>:$scope
  );

  let builders = [
    OpBuilder<(ins "Value":$alloc, "Value":$phase),
    [{
    build($_builder, $_state, alloc, phase, /*pred=*/static_cast<mlir::Value>(nullptr),
          /*phaseType=*/MBarrierPhaseType::PRIMARY, /*deps=*/{},
          /*sem=*/MemSemanticAttr(), /*scope=*/MBarrierScopeAttr());
    }]>,
    OpBuilder<(ins "Value":$alloc, "Value":$phase, "Value":$pred),
    [{
    build($_builder, $_state, alloc, phase, pred,
          /*phaseType=*/MBarrierPhaseType::PRIMARY, /*deps=*/{},
          /*sem=*/MemSemanticAttr(), /*scope=*/MBarrierScopeAttr());
    }]>,
    OpBuilder<(ins "Value":$alloc, "Value":$phase, "ValueRange":$deps),
    [{
    build($_builder, $_state, alloc, phase, /*pred=*/static_cast<mlir::Value>(nullptr),
          /*phaseType=*/MBarrierPhaseType::PRIMARY, deps,
          /*sem=*/MemSemanticAttr(), /*scope=*/MBarrierScopeAttr());
    }]>,
  ];

  let assemblyFormat = [{
    $alloc `,` $phase (`,` $pred^)? (`,` $phaseType^)? (`deps` $deps^)?
    (`sem` $sem^)? (`scope` $scope^)? attr-dict `:` qualified(type($alloc)) (`,` type($deps)^)?
  }];
}

def TTNG_BarrierTestWaitReportOp : TTNG_Op<"barrier_test_wait_report", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "test primary mbarrier completion and retrieve its report";

  let description = [{
    Performs a single non-blocking test of the requested primary mbarrier phase
    and returns both its completion predicate and report predicate as scalar
    `i1` values.

    This operation is supported only when `ttg.num-ctas` is 1. Its predicate
    must be uniform among the participating threads. Completion is reduced
    across the execution region and is true only when every participating
    thread observes completion. The report predicate is zero unless completion
    is true. Participating warps must execute convergently.
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
    I32:$phase,
    Optional<I1>:$pred
  );
  let results = (outs I1:$waitComplete, I1:$reportPredicate);

  let assemblyFormat = [{
    $alloc `,` $phase (`,` $pred^)? attr-dict `:` qualified(type($alloc))
    `->` `(` type($waitComplete) `,` type($reportPredicate) `)`
  }];
  let hasVerifier = 1;
}

def TTNG_ArriveBarrierOp : TTNG_Op<"arrive_barrier", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier", "isPerWarp"]>,
    FoldTruePredicate, DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "perform the arrive operation on an mbarrier";
  let description = [{
    The `ttng.arrive_barrier` operation performs the "arrive" operation on an
    mbarrier object in shared memory. The operation requires a `count` attribute
    of at least 1 and decreases the pending arrival count of the mbarrier by
    the specified count.

    The optional `sem` selects release or relaxed ordering. The optional
    `scope` selects CTA (default) or cluster synchronization independently
    of the address space used for routing the arrival.

    The compiler-owned `per_warp` flag selects an arrival from each of the
    execution region's warps. The count is the total decrement per source CTA
    and target barrier and must be divisible by the warp count. Membar
    inserts the required warp synchronization before each warp contributes its
    equal share to every routed target.

    When `multicastCTA` is non-zero, the arrive is multicast across the cluster.
    Each bit set in the mask identifies a CTA ID dimension to multicast
    along. CTA IDs `a` and `b` belong to the same equivalence class iff
    `a & ~multicastCTA == b & ~multicastCTA`; all CTAs in a class multicast to each
    other. Multicast requires `numCTAs > 1`, `0 < multicastCTA <= numCTAs - 1`,
    and the barrier must have the identity CGA layout `[[1], [2], ...]`. The
    default value of `multicastCTA` is 0 (no multicast).

    The operation accepts an optional predicate and `fromCTA` attribute. The
    latter is a CTA-ID basis-selection mask: set bits are preserved and unset
    bits are zeroed when selecting the CTA that routes the arrival to each
    per-CTA barrier. A non-identity `fromCTA` cannot be combined with
    multicast.

    Example:

    ```mlir
    ttng.arrive_barrier %barrier, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %barrier, 1, %pred : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.arrive_barrier %barrier, 1 {multicastCTA = 1 : i32} : !ttg.memdesc<2xi64, #shared, #smem, mutable>
    ```
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
    I32Attr:$count,
    Optional<I1>:$pred,
    OptionalAttr<I32Attr>:$fromCTA,
    DefaultValuedOptionalAttr<I32Attr, "0">:$multicastCTA,
    UnitAttr:$per_warp,
    OptionalAttr<TT_MemSemanticAttr>:$sem,
    OptionalAttr<TTNG_MBarrierScopeAttr>:$scope
  );

  let assemblyFormat = [{
    $alloc `,` $count (`,` $pred^)? (`sem` $sem^)? (`scope` $scope^)?
    attr-dict `:` qualified(type($alloc))
  }];

  let builders = [
    OpBuilder<(ins "Value":$alloc, "uint32_t":$count,
                   CArg<"Value", "Value()">:$pred), [{
      build($_builder, $_state, alloc, count, pred, /*fromCTA=*/IntegerAttr(),
            /*multicastCTA=*/0u, /*per_warp=*/false, /*sem=*/MemSemanticAttr(),
            /*scope=*/MBarrierScopeAttr());
    }]>
  ];

  let extraClassDeclaration = [{
    bool isMulticast() { return getMulticastCTA() != 0; }
  }];

  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
}

def TTNG_AsyncCopyMbarrierArriveOp : TTNG_Op<"async_copy_mbarrier_arrive", [
    DeclareOpInterfaceMethods<MBarrierOpInterface>]> {
  let summary = "arrive on mbarrier once all previously issued copies are completed";
  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
    UnitAttr:$noIncrement
  );
  let assemblyFormat = "$barrier attr-dict `:` qualified(type($barrier))";
}


def TTNG_AsyncSharedStoreOp : TTNG_Op<"async_shared_store", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "store a distributed tensor to shared memory asynchronously";

  let description = [{
    Store a distributed tensor into shared memory using PTX st.async.shared.
    The store completion decrements the transaction count of `mbarrier`.
    This op requires a CTA cluster with at least two CTAs.
  }];

  let arguments = (ins
    TT_Tensor:$src,
    Arg<TTG_MemDescType, "", GenericSharedWrite>:$dst,
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$mbarrier
  );

  let assemblyFormat = [{
    $src `,` $dst `,` $mbarrier attr-dict `:` type($src) `->`
    qualified(type($dst)) `,` qualified(type($mbarrier))
  }];
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    static bool isSupported(int computeCapability) {
      return ::mlir::triton::nvidia_gpu::TargetFeatures(computeCapability)
          .supportClusterOps();
    }
  }];
}


// Leave effects opaque, as in NVVM: a read-only op with no results is erased.
def TTNG_PrefetchBulkOp : TTNG_Op<"prefetch_bulk", [
    SameOperandsShape, SameOperandsEncoding]> {
  let summary = "prefetch global-memory ranges into L2";
  let description = [{
    For each enabled logical element, issues an asynchronous hint to prefetch
    numBytes bytes starting at ptr into the GPU's L2 cache. Each source address
    must be aligned to 16 bytes and each unsigned byte count must be a multiple
    of 16. Scalar operands specify one range for the program.
  }];
  let arguments = (ins TT_PtrLike:$ptr, TT_I32Like:$numBytes, TT_BoolLike:$pred);
  let assemblyFormat = [{
    $ptr `,` $numBytes `,` $pred attr-dict `:` type($ptr) `,`
    type($numBytes) `,` type($pred)
  }];
  let hasVerifier = 1;
}

def TTNG_AsyncBulkCopyGlobalToLocalOp : TTNG_Op<"async_bulk_copy_global_to_local", [
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>, AsyncLoadOpInterface]> {
  let summary = "copy a linear global-memory range to shared memory asynchronously";
  let description = [{
    Copies numBytes bytes in total, guarded by the scalar predicate, using
    cp.async.bulk with mbarrier completion. The total is divided equally among
    the distinct CTA tiles of the destination; replicated CTAs do not increase
    the total. Each per-CTA count must be a positive multiple of 16 and fit in
    the contiguous destination view. With multiple CTAs, including replicated
    layouts, the copy must fill the entire destination view. Partial copies
    are supported only with one CTA. Source and destination addresses must be
    16-byte aligned.

    Source tiles are packed in increasing CTA-id order, omitting broadcast
    bits, with a stride of numBytes / numTiles.
    This is a raw physical byte copy: a swizzled destination is supported, but
    the source must already have the desired physical ordering. With multicast,
    only the representative CTA issues a copy to the destination replicas.
    The CGA layout may partition, replicate, or combine both; it need not be
    the identity layout. Each CTA must have its own completion barrier.

    The destination effect conservatively covers the entire view. Completion
    decrements each barrier's transaction count by numBytes / numTiles; users
    must wait on the barrier before consuming or reusing the memory.
  }];
  let arguments = (ins
    Arg<TTG_MemDescType, "", AsyncSharedWrite>:$dst,
    Arg<TT_Ptr, "", [MemRead<GlobalMemory>]>:$src,
    I32Attr:$numBytes,
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
    I1:$pred,
    UnitAttr:$multicast
  );
  let assemblyFormat = [{
    $src `,` $dst `,` $numBytes `,` $barrier `,` $pred attr-dict `:`
    type($src) `,` qualified(type($dst)) `,` qualified(type($barrier))
  }];
  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
  let extraClassDeclaration = [{
    Value getResult() { return getDst(); }
    int64_t getNumBytesPerCTA();
    static bool isSupported(int computeCapability) {
      return computeCapability >= 90;
    }
  }];
}

def TTNG_AsyncBulkCopyLocalToGlobalOp : TTNG_Op<"async_bulk_copy_local_to_global", [
    DeclareOpInterfaceMethods<PredicatedOpInterface>, AsyncStoreOpInterface]> {
  let summary = "copy a linear shared-memory range to global memory asynchronously";
  let description = [{
    Copies numBytes bytes in total, guarded by the scalar predicate, using
    cp.async.bulk with bulk async-group completion. The size and physical
    layout requirements match async_bulk_copy_global_to_local. Source tiles
    are packed into global memory in increasing CTA-id order, omitting
    broadcast bits. Only the representative of each replicated tile issues
    the store. This is a raw physical byte copy without unswizzling.

    Each executed store commits one group to the same queue as TMA stores.
    A false predicate neither copies nor commits a group. Wait using
    async_tma_store_wait before reusing shared memory or accessing the global
    destination; global visibility requires a wait without read_only.
    The source effect conservatively covers the entire view.
  }];
  let arguments = (ins
    Arg<TT_Ptr, "", [MemWrite<GlobalMemory>]>:$dst,
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
    I32Attr:$numBytes,
    I1:$pred
  );
  let assemblyFormat = [{
    $dst `,` $src `,` $numBytes `,` $pred attr-dict `:`
    type($dst) `,` qualified(type($src))
  }];
  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
  let extraClassDeclaration = [{
    int64_t getNumBytesPerCTA();
    static bool isSupported(int computeCapability) {
      return computeCapability >= 90;
    }
  }];
}

def TTNG_AsyncTMACopyGlobalToLocalOp : TTNG_Op<"async_tma_copy_global_to_local", [
    AttrSizedOperandSegments, DeclareOpInterfaceMethods<MBarrierOpInterface>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>, TMALoadLikeOpInterface]> {
  let summary = "copy data based on descriptor from global memory to local memory asynchronously";
  let hasCanonicalizeMethod = 1;

  let description = [{
    This operation copies data from global memory to local memory
    asynchronously. This is analogous to tt.load except the data is copied to
    local memory pointed to by the memory descriptor instead of to a distributed
    tensor. The copied data depends on the global memory descriptor pointed to
    by `desc`.

    The optional `cachePolicy` attribute accepts a generic `tt.cache_policy`
    or an NVIDIA `ttng.cache_policy` with only an L2 eviction policy. Generic
    first/last eviction policies apply to all lines (fraction 1.0). An absent
    policy emits no cache hint. Explicit detailed L2 policies, including
    `evict_normal`, are preserved. Cache modifiers, L1 policies, L2 prefetch
    sizes, and volatile accesses are not supported. Hints do not change memory
    effects or synchronization.

    The tensor mode is determined by the descriptor type:
    - tt.tensordesc: TILED mode - Regular tiled tensor memory access
      - See: https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-tiled-mode
    - ttng.tensordesc_im2col: IM2COL mode - Im2col mode for convolution-friendly access patterns
      - In IM2COL mode, 'coord' is the coordinate in the input tensor
        - For example, for a 4D tensor (NHWC), 'coord' is [batch_idx, channel_idx, h, w]
      - In IM2COL mode, additional `offsets` must be provided (uint16 values)
        - For 3D tensors (NWC): 1 offset (offset_w)
        - For 4D tensors (NHWC): 2 offsets (offset_w, offset_h)
        - For 5D tensors (NDHWC): 3 offsets (offset_w, offset_h, offset_d)
        - General rule: number of offsets = coord.size() - 2
      - See: https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-im2col-mode

    `reportValidity` selects an optional TMA validity-reporting mechanism and
    does not support two-CTA TMA mode. The conditonal phase in the provided barrier is
    flipped when the loaded data is deemed to be valid - when a bit pattern encoding an
    invalid value does not match none of sampled elements in the loaded data.
    The supported modes inspect:
    - `per_16B_fp32`: one sampled FP32 element per aligned 16-byte chunk,
      matching the `-0` bit pattern `0x80000000`.
    - `per_16B_fp16`: one sampled FP16 element per aligned 16-byte chunk,
      matching the `-0` bit pattern `0x8000`.
    - `per_16B_fp8`: one sampled FP8 element per aligned 16-byte chunk,
      matching `0x80`.
    - `per_16B_fp4`: one sampled FP4 element per aligned 16-byte chunk,
      matching `0x8`.
    - `per_elem_1B`: every byte, matching `0xff`.
  }];

  let hasVerifier = 1;
  let arguments = (ins
    Arg<TT_AnyTensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
    Variadic<I32>:$coord,
    Variadic<I16>:$offsets,
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
    Arg<TTG_MemDescType, "", AsyncSharedWrite>:$result,
    I1:$pred,
    UnitAttr:$multicast,
    OptionalAttr<AnyAttr>:$cachePolicy,
    DefaultValuedAttr<BoolAttr, "false">:$isVolatile,
    DefaultValuedAttr<TT_ReportValidityAttr, "triton::ReportValidity::NONE">:$reportValidity
  );

  let builders = [
    // Builder for TILED mode (no offsets required, attributes default to standard values)
    OpBuilder<(ins "Value":$desc, "ValueRange":$coord, "Value":$barrier,
                   "Value":$result, "Value":$pred,
                   CArg<"bool", "false">:$multicast,
                   CArg<"Attribute", "{}">:$cachePolicy,
                   CArg<"bool", "false">:$isVolatile,
                   CArg<"triton::ReportValidity", "triton::ReportValidity::NONE">:$reportValidity), [{
      multicast &= ::mlir::triton::nvidia_gpu::hasCGABroadcast(
                                   ::mlir::cast<::mlir::triton::gpu::MemDescType>(
                                       result.getType()));
      build($_builder, $_state, desc, coord, /*offsets=*/ValueRange{}, barrier,
            result, pred, multicast, cachePolicy, isVolatile, reportValidity);
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $coord `]` (`offsets` `=` `[` $offsets^ `]`)? $result `,` $barrier `,` $pred
    oilist(`reportValidity` `=` $reportValidity)
    attr-dict `:` qualified(type($desc)) `,` qualified(type($barrier)) `->` qualified(type($result))
  }];

}

def TTNG_AsyncTMACopyLocalToGlobalOp : TTNG_Op<"async_tma_copy_local_to_global", [
    TMAStoreLikeOpInterface]> {
  let summary = "copy data based on descriptor from local memory to global memory asynchronously";

  let description = [{
    This operation copies data from local memory to global memory
    asynchronously. This is analogous to tt.store except the data is copied from
    local memory pointed to by the memory descriptor instead of from a
    distributed tensor. The copied data depends on the global memory descriptor
    pointed to by `desc`.

    The optional `cachePolicy` attribute has the same L2-only policy contract
    as `async_tma_copy_global_to_local`. An absent policy emits no hint;
    explicit detailed policies, including `evict_normal`, are preserved.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
    Variadic<I32>:$coord,
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
    OptionalAttr<AnyAttr>:$cachePolicy
  );
  let results = (outs TTG_AsyncToken:$token);

  let builders = [
    OpBuilder<(ins "Value":$desc, "ValueRange":$coord, "Value":$src), [{
      build($_builder, $_state, desc, coord, src, Attribute{});
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $coord `]` $src
    attr-dict `:` qualified(type($desc)) `,` qualified(type($src))
  }];
  let hasVerifier = 1;
}

def TTNG_AsyncTMAReduceOp : TTNG_Op<"async_tma_reduce", [AtomicOpInterface, TMAStoreLikeOpInterface]> {
  let summary = "reduce result in gmem based on a TMA descriptor";

  let description = [{
    This operation copies data from local memory to global memory
    asynchronously, and atomically performs the specified reduction kind.
    Atomicity is at the granularity of individual elements, and only relaxed
    semantics are implied.
  }];

  let arguments = (ins
    TT_DescriptorReduceKindAttr:$kind,
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
    Variadic<I32>:$coord,
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src
  );
  let results = (outs TTG_AsyncToken:$token);

  let assemblyFormat = [{
    $kind `,` $desc `[` $coord `]` $src
    attr-dict `:` qualified(type($desc)) `,` qualified(type($src))
  }];
  let extraClassDeclaration = [{
    ::mlir::Value getPtr() { return getDesc(); }
    ::mlir::triton::MemSemantic getMemSemantic() {
      return ::mlir::triton::MemSemantic::RELAXED;
    }
    static bool isSupportedReduceKind(::mlir::triton::DescriptorReduceKind kind,
                                      ::mlir::Type elementType);
  }];
  let hasVerifier = 1;
}

def TTNG_AsyncTMAGatherOp : TTNG_Op<"async_tma_gather", [
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>, TMALoadLikeOpInterface]> {
  let summary = "gather data based on descriptor from global memory to local memory asynchronously";
  let hasCanonicalizeMethod = 1;

  let description = [{
    This operation gathers multiple rows of data from a global memory matrix to
    local memory asynchronously. This is similar to
    async_tma_copy_global_to_local except that each row is indexed independently.

    The optional `cachePolicy` attribute has the same L2-only policy contract
    as `async_tma_copy_global_to_local`. An absent policy emits no hint;
    explicit detailed policies, including `evict_normal`, are preserved.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
    RankedTensorOf<[I32]>:$x_offsets,
    I32:$y_offset,
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
    Arg<TTG_MemDescType, "", AsyncSharedWrite>:$result,
    I1:$pred,
    UnitAttr:$multicast,
    OptionalAttr<AnyAttr>:$cachePolicy
  );

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$xOffsets, "Value":$yOffset,
                   "Value":$barrier, "Value":$result, "Value":$pred,
                   CArg<"bool", "false">:$multicast), [{
      build($_builder, $_state, desc, xOffsets, yOffset, barrier, result, pred, multicast, Attribute{});
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $x_offsets `,` $y_offset `]` $result `,` $barrier `,` $pred
    attr-dict `:` type(operands)
  }];

  let hasVerifier = 1;
}

def TTNG_AsyncTMAScatterOp : TTNG_Op<"async_tma_scatter", [
    TMAStoreLikeOpInterface]> {
  let summary = "scatter data from local memory into global memory based on a descriptor asynchronously";

  let description = [{
    The `ttng.async_tma_scatter` operation scatters multiple separately-indexed
    rows of data from local memory into global memory asynchronously. The
    operation scatters a 2D tensor in shared memory, laid out using the core
    tensor tiles nvmma_shared layout, into separately indexed rows in global
    memory at a given `y` offset.

    The optional `cachePolicy` attribute has the same L2-only policy contract
    as `async_tma_copy_global_to_local`. An absent policy emits no hint;
    explicit detailed policies, including `evict_normal`, are preserved.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
    RankedTensorOf<[I32]>:$x_offsets,
    I32:$y_offset,
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
    OptionalAttr<AnyAttr>:$cachePolicy
  );
  let results = (outs TTG_AsyncToken:$token);

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$xOffsets, "Value":$yOffset, "Value":$src), [{
      build($_builder, $_state, desc, xOffsets, yOffset, src, Attribute{});
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $x_offsets `,` $y_offset `]` $src
    attr-dict `:` type(operands)
  }];

  let hasVerifier = 1;
}

def TTNG_TMAStoreWaitOp : TTNG_Op<"async_tma_store_wait", [AttrSizedOperandSegments, MemWaitOpInterface]> {
  let summary = "wait for pending bulk and TMA store operations.";
  let arguments = (ins Optional<TTG_AsyncToken>:$token,
                       OptionalAttr<I32Attr>:$pendings,
                       UnitAttr:$read_only,
                       Variadic<TTG_MemDescType>:$deps);
  let description = [{
    Wait for the associated store operations to complete. Exactly one of
    `token` and `pendings` must be present: `pendings` allows that many
    committed store groups to remain pending, while `token` waits for the
    TMA store that produced the token (a later pass resolves it to an
    explicit pending count). When `read_only` is set, only wait until their
    reads from shared memory have completed. This is needed before shared
    memory can be written to again. Optional dependencies keep the source
    buffers live through this wait; a token does not replace them.
  }];

  let builders = [
    OpBuilder<(ins "uint32_t":$pendings, "bool":$readOnly), [{
      build($_builder, $_state, Value(),
            $_builder.getI32IntegerAttr(pendings), readOnly, ValueRange{});
    }]>,
    OpBuilder<(ins "uint32_t":$pendings, "bool":$readOnly,
                   "ValueRange":$deps), [{
      build($_builder, $_state, Value(),
            $_builder.getI32IntegerAttr(pendings), readOnly, deps);
    }]>,
    OpBuilder<(ins "Value":$token, "bool":$readOnly), [{
      build($_builder, $_state, token, IntegerAttr(), readOnly, ValueRange{});
    }]>,
    OpBuilder<(ins "Value":$token, "bool":$readOnly, "ValueRange":$deps), [{
      build($_builder, $_state, token, IntegerAttr(), readOnly, deps);
    }]>
  ];
  let assemblyFormat = "($token^)? attr-dict (`deps` $deps^ `:` type($deps))?";
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    bool getMayCompleteGlobalWrites() { return !getReadOnly(); }
  }];
}

def TTNG_TCGen5MMAOp : TTNG_Op<"tc_gen5_mma", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<DotOpInterface>,
    DeclareOpInterfaceMethods<MMAv5OpInterface>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>,
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    AttrSizedOperandSegments
]> {
  let summary = "block-level op mapping to Tensor Core Gen5 MMA";

  let description = [{
    $d += matrix_multiply($a, $b).
    If `is_async` is false, the op executes synchronously. The barrier operands
    must not be present in that case. Otherwise, if a barrier is given, the op
    will trigger a commit/arrive on it. The result will be safe to read after a
    barrier wait. If `$two_ctas` is set, the op will execute a matmul across two
    contiguous CTAs and read the data distributed across the two CTAs. It will
    also synchronize both CTAs if the op is synchronous.

    This operation takes and produces an optional token to indicate TMEM read
    and write on its accumulator operand. When the tokens are present, they can
    be used to check aliasing and modref on the accumulator memory.

    The `isUnsigned` attribute is only relevant when performing an integer MMA operation.
    If true, the integer values are treated as unsigned, otherwise they are treated as signed.
  }];

  let arguments = (ins
    TTG_MemDescType:$a,
    TTG_MemDescType:$b,
    TTG_MemDescType:$d,
    Optional<TTG_AsyncToken>:$acc_dep,
    I1:$useD,
    I1:$pred,
    Variadic<TTG_MemDescType>:$barriers,
    Variadic<I1>:$barrier_preds,
    UnitAttr:$is_async,
    UnitAttr:$two_ctas,
    UnitAttr:$multicast,
    UnitAttr:$is_unsigned,
    OptionalAttr<TT_ScaleDotElemTypeAttr>:$a_type,
    OptionalAttr<TT_ScaleDotElemTypeAttr>:$b_type
  );
  let results = (outs Optional<TTG_AsyncToken>:$token);

  let builders = [
    OpBuilder<(ins "Type":$token,
      "Value":$a, "Value":$b, "Value":$d, "Value":$acc_dep, "Value":$useD,
      "Value":$pred, CArg<"bool", "false">:$two_ctas,
      CArg<"bool", "false">:$multicast,
      CArg<"ValueRange", "{}">:$barriers,
      CArg<"ValueRange", "{}">:$barrier_preds,
      CArg<"bool", "false">:$is_async,
      CArg<"bool", "false">:$is_unsigned,
      CArg<"::mlir::triton::ScaleDotElemTypeAttr", "{}">:$a_type,
      CArg<"::mlir::triton::ScaleDotElemTypeAttr", "{}">:$b_type)>
  ];

  let assemblyFormat = [{
    $a `,` $b `,` $d `` custom<Token>($acc_dep, type($token)) `,` $useD`,`
    $pred `` custom<BarriersAndPreds>($barriers, $barrier_preds)
    attr-dict `:` qualified(type($a)) `,` qualified(type($b)) `,`
    qualified(type($d)) (`,` qualified(type($barriers))^)?
  }];

  let extraClassDeclaration = [{
    Type getAElementType();
    Type getBElementType();
  }];
  let hasVerifier = 1;
}

def TTNG_TCGen5MMAScaledOp : TTNG_Op<"tc_gen5_mma_scaled", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    DeclareOpInterfaceMethods<DotOpInterface, ["verifyDims", "verifyOutputDims"]>,
    DeclareOpInterfaceMethods<MMAv5OpInterface>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>,
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    AttrSizedOperandSegments
]> {
  let summary = "block-level op mapping to Tensor Core Gen5 MMA";

  let description = [{
    $d += matrix_multiply(scale($a, $a_scale), scale($b, $b_scale))
    If `$two_ctas` is set, the op will execute a matmul across two contiguous
    CTAs, read the data distributed across the two CTAs, and synchronize both
    CTAs if the op is synchronous.
    If `is_async` is false, the op executes synchronously. The barrier operands
    must not be present in that case.
    Otherwise, if a barrier is given, the op will trigger a commit/arrive on it.
    The result will be safe to read after a barrier wait.

    This operation takes and produces an optional token to indicate TMEM read
    and write on its accumulator operand. When the tokens are present, they can
    be used to check aliasing and modref on the accumulator memory.
  }];

  let arguments = (ins
    TTG_MemDescType:$a,
    TTG_MemDescType:$b,
    TTG_MemDescType:$d,
    Optional<TTG_AsyncToken>:$acc_dep,
    TTG_MemDescType:$a_scale,
    TTG_MemDescType:$b_scale,
    TT_ScaleDotElemTypeAttr:$a_type,
    TT_ScaleDotElemTypeAttr:$b_type,
    I1:$useD,
    I1:$pred,
    Variadic<TTG_MemDescType>:$barriers,
    Variadic<I1>:$barrier_preds,
    UnitAttr:$two_ctas,
    UnitAttr:$multicast,
    UnitAttr:$is_async
  );
  let results = (outs Optional<TTG_AsyncToken>:$token);

  let extraClassDeclaration = [{
    int64_t getBlockM();
    int64_t getBlockN();
    int64_t getBlockK();
  }];

  let builders = [
    // Namespaces need to be prefixed so ODS prefers our
    // custom builder signature over the default-generated one.
    OpBuilder<(ins "::mlir::Type":$token,
      "::mlir::Value":$a, "::mlir::Value":$b, "::mlir::Value":$d,
      "::mlir::Value":$acc_dep, "::mlir::Value":$a_scale,
      "::mlir::Value":$b_scale, "::mlir::triton::ScaleDotElemType":$a_type,
      "::mlir::triton::ScaleDotElemType":$b_type,
      "::mlir::Value":$useD, "::mlir::Value":$pred,
      CArg<"::mlir::ValueRange", "{}">:$barriers,
      CArg<"::mlir::ValueRange", "{}">:$barrier_preds,
      CArg<"bool", "false">:$two_ctas,
      CArg<"bool", "false">:$is_async,
      CArg<"bool", "false">:$multicast)>
  ];

  let assemblyFormat = [{
    $a `,` $b `,` $d `` custom<Token>($acc_dep, type($token)) `,` $a_scale `,`
    $b_scale `,` $useD `,` $pred `lhs` `=` $a_type `rhs` `=` $b_type
    `` custom<BarriersAndPreds>($barriers, $barrier_preds)
    attr-dict `:` qualified(type($a)) `,` qualified(type($b)) `,`
    qualified(type($d)) `,` qualified(type($a_scale)) `,`
    qualified(type($b_scale)) (`,` qualified(type($barriers))^)?
  }];

  let hasVerifier = 1;
}

def TTNG_TCGen5CommitOp : TTNG_Op<"tc_gen5_commit", [AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    FoldTruePredicate, DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "make an mbarrier track completion of all prior async tcgen5 ops";
  let hasCanonicalizeMethod = 1;

  let description = [{
    The `ttng.tc_gen5_commit` is an asynchronous operation that makes the
    mbarrier object track the completion of prior asynchronous tcgen5
    operations. Upon completion of the asynchronous operations, the mbarrier
    arrive operation is performed on the mbarrier with a count of 1.

    By default, this operation tracks completion of all prior asynchronous
    tcgen5 operations. On Rubin, `early_a_release` modifies the operation
    to track only the completion of the A operand read from shared memory for
    a tcgen5 MMA operation.

    If `descs` are provided, the commit will be multicast across the CTA cluster
    based on the shared layouts of those descriptors. This should be used when
    the inputs to the tcgen5 MMA, including scaled-MMA scale inputs, come from
    TMA descriptors using multicast.

    Note that the completion mechanisms are guaranteed to occur sequentially in
    the order the commit operations were issued. This means, for example:

    ```mlir
    ttng.tmem_copy
    ttng.tc_gen5_mma
    ttng.tc_gen5_commit %barrierA
    ttng.tc_gen5_commit %barrierB
    ```

    `%barrierA` tracks the completion of the previous TMEM copy and MMA
    operations, but since the commit groups are sequential, the arrive-on
    operation on `%barrierA` is guaranteed to be performed before the arrive-on
    operation on `%barrierB`, even though its commit group is empty.
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedWrite>:$barrier,
    Optional<I1>:$pred,
    Variadic<TTG_MemDescType>:$descs,
    UnitAttr:$early_a_release
  );

  let assemblyFormat = [{
    $barrier (`,` $pred^)? (`descs` $descs^)? attr-dict `:`
    qualified(type($barrier)) (`,` qualified(type($descs))^)?
  }];

  let hasVerifier = 1;
}

// Give the fence resource-wide TMEM effects so descriptor accesses stay
// ordered while unrelated global reads remain eligible for CSE.
def TTNG_TCGen5FenceOp : TTNG_Op<"tc_gen5_fence",
    [MemoryEffects<[MemRead<TensorMemory>, MemWrite<TensorMemory>]>]> {
  let summary = "Order tcgen05 operations across an explicit thread handoff";
  let description = [{
    A before fence precedes the signal. An after fence follows the wait.
    Neither fence completes transfers or synchronizes participating threads.
  }];
  let arguments = (ins BoolAttr:$before);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

// Inserted by TMEM synchronization and instrumentation before lowering.
def TTNG_TMEMWaitOp : TTNG_Op<"tmem_wait"> {
  let summary = "Wait for tensor memory loads or stores to complete";
  let description = [{
    Waits for all prior tensor memory loads or stores issued by the executing
    threads, as selected by `kind`. All threads in each executing warp must
    execute this operation. It does not synchronize different warps or wait for
    asynchronous MMA or tensor memory copy operations.

    Lowers to `tcgen05.wait::ld.sync.aligned` or
    `tcgen05.wait::st.sync.aligned`.
  }];
  let arguments = (ins TTNG_TMEMWaitKindAttr:$kind);
  let assemblyFormat = "$kind attr-dict";
  let hasVerifier = 1;
}

def TTNG_TMEMLoadOp : TTNG_Op<"tmem_load", [AttrSizedResultSegments]> {
  let summary = "Load a buffer from tensor memory into a distributed tensor";

  let description = [{
    This is similar to ttg.local_load except the result layout is restricted to
    only a few possibilities. Therefore, we cannot combine this op with layout
    conversions like local_load.

    This operation takes and produces an optional token to indicate TMEM read
    on its source operand. When the tokens are present, they can
    be used to check aliasing and modref on the TMEM buffer.

    Optional reduction modifier:
    When `redOp` is specified, the load operation additionally performs an
    element-wise reduction along the N-dimension of the input and produces a
    second result tensor `red`. For an input of shape `[M, N]`, the
    reduced result has shape `[M]`, containing one reduced value per "slice"
    of the N-dimension.

    Currently restricted to f32 element type.

    - redOp: Specifies the reduction operation (MIN or MAX) to apply along
             the N-dimension. When set, the `red` result must be present.
    - abs:   When true, applies absolute value to each element before performing
             the reduction. Only valid when `redOp` is specified.
    - NaN:   When true, the reduction propagates NaN values (if any input element
             in a slice is NaN, the corresponding reduced value is NaN).
             When false, NaN values are ignored during reduction.
             Only valid when `redOp` is specified.

    Example:
      Input in TMEM of shape [M=2, N=4]:
        [[ 1.0, 3.0, 2.0, 4.0],
         [-5.0, 1.0, 8.0, 2.0]]

      With redOp=MAX:
        result = [[ 1.0, 3.0, 2.0, 4.0],   // unchanged
                  [-5.0, 1.0, 8.0, 2.0]]
        red    = [4.0, 8.0]               // max along N per row

      With redOp=MIN, abs=true:
        red    = [1.0, 1.0]               // min of |values| per row

    This operation lowers to hardware-accelerated reduction via the PTX
    tcgen05.ld.red instruction on supported architectures, e.g. Blackwell Ultra.
  }];
  let arguments = (ins
    Arg<TTG_MemDescType, "", [MemRead<TensorMemory>]>:$src,
    Optional<TTG_AsyncToken>:$dep,
    OptionalAttr<TTNG_TMEMLoadReduceModifierEnum>:$redOp,
    OptionalAttr<BoolAttr>:$abs,
    OptionalAttr<BoolAttr>:$NaN
  );
  let results = (outs
    TT_Tensor:$result,
    Optional<TTG_AsyncToken>:$token,
    Optional<TT_Tensor>:$red
  );

  let assemblyFormat = [{
    $src `` custom<Token>($dep, type($token))
    attr-dict `:` qualified(type($src)) `->` type($result) (`,` type($red)^)?
  }];

  let builders = [
    // Basic builder: result type, optional token type, src, optional dep
    OpBuilder<(ins "Type":$result, "Type":$token, "Value":$src, "Value":$dep), [{
      build($_builder, $_state, result, token, /*red=*/Type(), src, dep,
            /*redOp=*/nullptr, /*abs=*/nullptr, /*NaN=*/nullptr);
    }]>,
    // Builder without token
    OpBuilder<(ins "Type":$result, "Value":$src), [{
      build($_builder, $_state, result, /*token=*/Type(), /*red=*/Type(), src,
            /*dep=*/Value(), /*redOp=*/nullptr, /*abs=*/nullptr, /*NaN=*/nullptr);
    }]>,
    // Builder with reduction - infers red type from result type
    OpBuilder<(ins "Type":$result, "Type":$token, "Value":$src, "Value":$dep,
               "::mlir::triton::nvidia_gpu::TMEMLoadReduceModifierAttr":$redOp,
               "BoolAttr":$abs, "BoolAttr":$NaN), [{
      Type redTy;
      if (redOp) {
        auto tensorTy = ::mlir::cast<RankedTensorType>(result);
        SmallVector<int64_t> redShape = {tensorTy.getShape()[0]};
        auto parentEnc = ::mlir::cast<::mlir::triton::gpu::DistributedEncodingTrait>(
            tensorTy.getEncoding());
        auto sliceEnc = ::mlir::triton::gpu::SliceEncodingAttr::get(
            $_builder.getContext(), 1, parentEnc);
        redTy = RankedTensorType::get(redShape, tensorTy.getElementType(), sliceEnc);
      }
      build($_builder, $_state, result, token, redTy, src, dep, redOp, abs, NaN);
    }]>,
  ];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    RankedTensorType getType() { return getResult().getType(); }
    operator TypedValue<RankedTensorType>() { return getResult(); }
  }];
}

def TTNG_TMEMStoreOp : TTNG_Op<"tmem_store", [
    DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "Store a distributed tensor into a buffer in tensor memory";
  let hasCanonicalizeMethod = 1;

  let description = [{
    This is similar to ttg.local_store except the source layout is restricted to
    only a few possibilities.

    This operation takes and produces an optional token to indicate TMEM write
    on its destination operand. When the tokens are present, they can
    be used to check aliasing and modref on the TMEM buffer.
  }];
  let arguments = (ins
    Arg<TTG_MemDescType, "", [MemWrite<TensorMemory>]>:$dst,
    Optional<TTG_AsyncToken>:$dep,
    TT_Tensor:$src,
    I1:$pred
  );
  let results = (outs Optional<TTG_AsyncToken>:$token);

  let builders = [
    OpBuilder<(ins "Value":$dst, "Value":$src, "Value":$pred), [{
      build($_builder, $_state, Type(), dst, Value(), src, pred);
    }]>
  ];

  let assemblyFormat = [{
    $src `,` $dst `` custom<Token>($dep, type($token)) `,` $pred
    attr-dict `:` type($src) `->` qualified(type($dst))
  }];
  let hasVerifier = 1;
}

def TTNG_TMEMAllocOp : TTNG_Op<"tmem_alloc", [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "allocate tensor memory";
  let description = [{
    This operation allocates a buffer in tensor memory and returns a descriptor
    containing the address and a view of the buffer.
    This is similar to ttg.local_alloc except the buffer is allocated in tensor memory.

    Explicitly deallocating a buffer is optional; see local_dealloc.
  }];
  let arguments = (ins Optional<TT_Tensor>:$src);
  let results = (outs
    TTG_MemDescType:$result,
    Optional<TTG_AsyncToken>:$token
  );

  let assemblyFormat = [{
    ($src^)? attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    triton::gpu::MemDescType getType() { return getResult().getType(); }
    operator TypedValue<triton::gpu::MemDescType>() { return getResult(); }
  }];
}

def TTNG_TMEMSubSliceOp : TTNG_Op<"tmem_subslice", [Pure,
                                                    MemDescViewTrait]> {
  let summary = "Take a subslice of a tensor memory allocation";
  let description = [{
    This operation takes a subslice of a tensor memory allocation and returns a
    new descriptor containing the address and a view of the subslice.
    This is similar to ttg.memdesc_subslice and can slice either physical-layout
    dimension or the leading pipeline dimension of an ordinary descriptor. Scale
    descriptors support their two physical-layout dimensions.
  }];
  let arguments = (ins TTG_MemDescType:$src, I32Attr:$offset,
                       DefaultValuedAttr<I32Attr, "1">:$dim);

  let assemblyFormat = [{
    $src attr-dict `:` qualified(type($src)) `->` qualified(type($result))
  }];

  let builders = [
      OpBuilder<(ins "Value":$alloc, "int":$offset, "int":$size, "int":$dim)>,
    ];
  let results = (outs TTG_MemDescType:$result);
  let hasVerifier = 1;
}

def TTNG_TMEMCopyOp : TTNG_Op<"tmem_copy", [
    FoldTruePredicate, DeclareOpInterfaceMethods<PredicatedOpInterface>]> {
  let summary = "Initiate an asynchronous copy operation from shared memory to tensor memory.";

  let description = [{
    2D blocks stored contiguously in SMEM are copied into TMEM as specified by the destination address.
    This op lowers to the PTX instruction tcgen05.cp. This supports writing to
    the scales TMEM layout as well as the default TMEM layout.
    The copy is skipped when the optional predicate is false. An omitted
    predicate is equivalent to true.
    For the default layout, each contiguous TMEM row segment must contain at
    least 128 bits, the minimum width supported by tcgen05.cp.
    Currently, the semantics are different when writing to the TMEM scale layout.

    In the case of the default layout, the copy doesn't change the logical
    elements between the source and destination memdesc.

    In the case of the scale layout:
    Each 32x128b block in SMEM is duplicated over 4 warps and stored into 128 rows
    and 4 columns of TMEM. The primary use case of this op is to copy blocked scales from SMEM to TMEM.

    The shape of the input SMEM can be flexibly chosen depending on use cases. In the simplest case (e.g. unit test),
    the source SMEM can be of shape (32 x num_blocks, 16), and the destination TMEM should be of shape (128, 16 x num_blocks),
    for copying 8-bit values. For scaled GEMM, rep_m x rep_k copies of a 32x128b block need to be stored in SMEM, where
    rep_m = BLOCK_M / 128, rep_k = BLOCK_K / scale_vec_size / 4, and scale_vec_size = 32 for MXFP.
    Conceptually, the SMEM is organized in a high-dimensional layout, (rep_m, rep_k, 32, 4, 4B).
    Some axes can be flattened into one to reduce the rank of the load. For example, the following patterns are supported:
     * (rep_m, rep_k * 32 x 4 x 4B), 2D scale load with cp.async
     * (rep_m, rep_k, 32, 16B), 4D scale load with TMA
     * (rep_m, rep_k, 32, 4, 4B), 5D scale load with cp.async
    Since rep_m blocks are not contiguous in SMEM, this axis cannot be flattened into inner ones.

    In Triton, the TMEM memdesc for blocked scales must be of the following form:
    * Its shape must be (BLOCK_MN, BLOCK_K / scale_vec_size), representing the logical shape of blocked scales.
    * It must be attached with `tensor_memory_scales_encoding` to indicate the chunk-based layout and its duplication over 4 warps.

    In contrast, the source SMEM must be in the explicit chunk-based layout as
    described above. Therefore, the IR might look like this:

    %0 = ttng.tmem_alloc : () -> !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>
    ttng.tmem_copy %1, %0 : !ttg.memdesc<1x1x32x4x4xi8, #shared1, #smem>, !ttg.memdesc<128x4xi8, #tmem_scales, #ttng.tensor_memory>

    We interpret the semantics of this copy operation as follows. The chunk-based layout in SMEM implies that
    the logical shape (BLOCK_MN, BLOCK_K / scale_vec_size) in TMEM is the result of certain reshape and transpose operations.
    In practice, to take advantage of the native scale layout and the TMEM copy op, users need to do
    `scales5D.trans(0, 3, 2, 1, 4).reshape(BLOCK_M, BLOCK_K // scale_vec_size)` before feeding scales into dot_scaled.
    When we use tmem_copy in the IR, such reshape and transpose operations are removed. But the change in the logical shape they have caused in
    registers is now understood to be incorporated into tmem_copy itself. Ideally, we would lift reshape / transpose done on registers onto
    the SMEM memdesc, making tmem_copy a straightforward 2D copy operation: (BLOCK_MN, BLOCK_K / scale_vec_size) -> (BLOCK_MN, BLOCK_K / scale_vec_size).
    In the absence of such operations on memdesc, we resort to implicitly encoding the reshape/transpose semantics in tmem_copy.

  }];
  let arguments = (ins
    Arg<TTG_MemDescType, "", AsyncSharedRead>:$src,
    Arg<TTG_MemDescType, "", [MemWrite<TensorMemory>]>:$dst,
    Optional<I1>:$pred
  );

  let assemblyFormat = [{
    $src `,` $dst (`,` $pred^)? attr-dict `:`
    qualified(type($src)) `,` qualified(type($dst))
  }];
  let hasVerifier = 1;
}

def TTNG_ReinterpretTensorDescOp : TTNG_Op<"reinterpret_tensor_descriptor", [Pure]> {
  let summary = "Reinterpret a pointer as a tensor descriptor";

  let description = [{
     This op exists to help the transition from untyped raw TMA objects to typed tensor descriptor objects.
     Ideally, we can remove this once the APIs are fully fleshed out.
  }];

  let arguments = (ins TT_Ptr:$rawDesc);
  let results = (outs TT_TensorDescType:$result);

  let assemblyFormat = [{
    $rawDesc attr-dict `:` qualified(type($rawDesc))  `to` qualified(type($result))
  }];
}

def TTNG_TensormapCreateOp: TTNG_Op<
  "tensormap_create",
  [
    MemoryEffects<[MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>,
    AttrSizedOperandSegments,
  ]
> {
  let summary = "Create a new TMA descriptor on device";
  let arguments = (
      ins
      TT_PtrType:$desc_ptr,
      TT_PtrType:$global_address,
      Variadic<I32>:$box_dim,
      Variadic<I32>:$global_dim,
      Variadic<I64>:$global_stride,
      Variadic<I32>:$element_stride,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<15>]>:$elem_type,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<2>]>:$interleave_layout,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<3>]>:$swizzle_mode,
      ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<1>]>:$fill_mode
  );
  let extraClassDeclaration = [{
      int32_t getRank() {
          return getBoxDim().size();
      }
  }];
  let assemblyFormat = [{
    $desc_ptr `,` $global_address `,`
    `[` $box_dim `]` `,`
    `[` $global_dim `]` `,`
    `[` $global_stride `]` `,`
    `[` $element_stride `]`
    attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

def TTNG_TensormapFenceproxyAcquireOp: TTNG_Op<
  "tensormap_fenceproxy_acquire",
  [MemoryEffects<[MemWrite<GlobalMemory>]>]
> {
  let summary = "Acquire fence on a tensormap object";
  let arguments = (ins TT_PtrType:$desc_ptr);
  let assemblyFormat = [{
    $desc_ptr attr-dict `:` qualified(type($desc_ptr))
  }];
}

#endif

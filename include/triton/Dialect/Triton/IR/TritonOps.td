#ifndef TRITON_OPS
#define TRITON_OPS

include "triton/Dialect/Triton/IR/TritonDialect.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonAttrDefs.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td" // SymbolUserOpInterface
include "mlir/IR/OpAsmInterface.td" // OpAsmOpInterface
include "mlir/Interfaces/FunctionInterfaces.td" // FunctionOpInterface
include "mlir/Interfaces/SideEffectInterfaces.td" // Pure
include "mlir/Interfaces/ControlFlowInterfaces.td" // BranchOpInterface
include "mlir/Interfaces/InferTypeOpInterface.td" // SameOperandsAndResultType
include "mlir/Interfaces/CallInterfaces.td" // CallOpInterface
include "triton/Dialect/Triton/IR/TritonOpInterfaces.td"


//
// Interfaces
//
def GlobalMemory : Resource<"::mlir::triton::GlobalMemory">;

//
// Op Base
//
class TT_Op<string mnemonic, list<Trait> traits = []> :
    Op<Triton_Dialect, mnemonic,
       !listconcat(traits, [TensorSizeTrait, VerifyTensorLayoutsTrait])> {
}

//
// Value annotations
//
def TT_AnnotateOp : TT_Op<"annotate", [Pure, Elementwise,
                                      SameOperandsAndResultType]> {
    let summary = "Attach compiler hints to a single value";
    let description = [{
        Returns its operand unchanged. Attributes on this operation describe
        only its result, allowing compiler hints to be attached independently
        to each result of a multi-result operation, such as a function call.
        When the operand has a single-result defining operation, the hints can
        be folded into that operation. Otherwise, the annotation is preserved
        until lowering to LLVM.
    }];

    let arguments = (ins TT_Type:$src);
    let results = (outs TT_Type:$result);
    let assemblyFormat = "$src attr-dict `:` type($result)";
    let hasFolder = 1;
    let hasCanonicalizer = 1;
}

//
// Cast Ops
//
// Use cast ops in arith:
//   bitcast
//   fptoui, fptosi, uitofp, sitofp,
//   extf, tructf,
//   extui, extsi, tructi
def TT_IntToPtrOp : TT_Op<"int_to_ptr", [Elementwise,
                                         SameOperandsAndResultShape,
                                         SameOperandsAndResultEncoding,
                                         Pure]> {
    let summary = "Cast int64 to pointer";

    let arguments = (ins TT_I64Like:$src);

    let results = (outs TT_PtrLike:$result);

    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";

    let hasCanonicalizer = 1;
}

def TT_PtrToIntOp : TT_Op<"ptr_to_int", [Elementwise,
                                         SameOperandsAndResultShape,
                                         SameOperandsAndResultEncoding,
                                         Pure]> {
    let summary = "Cast pointer to int64";

    let arguments = (ins TT_PtrLike:$src);

    let results = (outs TT_I64Like:$result);

    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

// arith.bitcast doesn't support pointers
def TT_BitcastOp : TT_Op<"bitcast", [Elementwise,
                                     SameOperandsAndResultShape,
                                     SameOperandsAndResultEncoding,
                                     Pure]> {
    let summary = "Cast between types of the same bitwidth";

    let arguments = (ins TT_Type:$src);

    let results = (outs TT_Type:$result);

    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
    let hasFolder = 1;
    let hasVerifier = 1;
}

def TT_FpToFpOp : TT_Op<"fp_to_fp", [Elementwise,
                                     SameOperandsAndResultShape,
                                     SameOperandsAndResultEncoding,
                                     Pure]> {
    let summary = "Floating point casting for custom types";

    let description = [{
        Floating point casting for custom types (F8), and non-default rounding modes.

        F8 <-> FP16, BF16, FP32, FP64
    }];

    let arguments = (
      ins TT_FloatLike:$src,
      OptionalAttr<TT_RoundingModeAttr>:$rounding
    );

    let results = (outs TT_FloatLike:$result);

    let assemblyFormat = "$src attr-dict  (`,` `rounding` `=` $rounding^)? `:` type($src) `->` type($result)";

    let hasVerifier = 1;

    let hasFolder = 1;
}

//
// Arithmetic Ops
//

def TT_ClampFOp : TT_Op<"clampf", [Elementwise,
                                   SameOperandsAndResultType,
                                   Pure]> {
    let summary = "Clamp operation for floating point types";

    let description = [{
        Clamp operation for floating point types.

        The operation takes three arguments: x, min, and max. It returns a tensor of the same shape as x with its values clamped to the range [min, max].
    }];

    let arguments = (
      ins
      TT_FloatLike:$x,
      TT_FloatLike:$min,
      TT_FloatLike:$max,
      TT_PropagateNanAttr:$propagateNan
    );

    let results = (outs TT_FloatLike:$result);

    // List $propagateNan explicitly rather than relying on attr-dict to pick it
    // up, because if it's inside attr-dict, its value will be printed as a
    // number rather than as a meaningful string.
    let assemblyFormat = "$x `,` $min `,` $max `,` `propagateNan` `=` $propagateNan attr-dict `:` type($result)";
}

//
// Math Ops
//

def TT_FpSanBarrierOp : TT_Op<"fpsan_barrier", [Elementwise,
                                               SameOperandsAndResultType,
                                               Pure]> {
    let summary = "Mark an expression boundary for floating-point sanitization";
    let description = [{
        Apply a deterministic, non-homomorphic transformation to the input's
        FPSan payload. This makes the placement of the boundary observable
        without changing the input's shape, element type, or layout.

        The frontend emits this operation only when FPSan is enabled. It is
        neither a synchronization barrier nor a floating-point rounding mode.
    }];
    let arguments = (ins TT_FloatLike:$input);
    let results = (outs TT_FloatLike:$result);
    let assemblyFormat = "$input attr-dict `:` type($input)";
}

def TT_FpSanCompactExp2Op : TT_Op<"fpsan_compact_exp2", [Elementwise,
                                         SameOperandsAndResultType, Pure]> {
    let summary = "Compute a base-2 exponential with 128 distinct FPSan payloads";
    let description = [{
        Raise 1 + 2^25 to the input payload modulo 2^32. The 128 powers
        can be encoded exactly by an FPSan probability cast.
    }];
    let arguments = (ins AnyTypeOf<[F32, RankedTensorOf<[F32]>]>:$input);
    let results = (outs AnyTypeOf<[F32, RankedTensorOf<[F32]>]>:$result);
    let assemblyFormat = "$input attr-dict `:` type($input)";
}

def TT_FpSanHomomorphicCastOp : TT_Op<"fpsan_homomorphic_cast", [Elementwise,
                                      SameOperandsAndResultShape,
                                      SameOperandsAndResultEncoding, Pure]> {
    let summary = "Project an FPSan payload into a same-width or narrower ring";
    let description = [{
        Preserve the low bits of the input's FPSan payload in the destination
        floating-point type. Unlike an ordinary FPSan downcast, this operation
        preserves addition and multiplication. Widening is not supported.

        The frontend emits this operation only when FPSan is enabled.
    }];
    let arguments = (ins TT_FloatLike:$input);
    let results = (outs TT_FloatLike:$result);
    let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
    let hasVerifier = 1;
}

def TT_PreciseSqrtOp : TT_Op<"precise_sqrt", [Elementwise,
                                              SameOperandsAndResultType,
                                              Pure]> {
    let summary = "Precise sqrt for floating point types";

    let description = [{
        Precise sqrt for floating point types.
    }];

    let arguments = (ins TT_FloatLike:$x);

    let results = (outs TT_FloatLike:$result);

    let assemblyFormat = "$x attr-dict `:` type($x)";
}

def TT_PreciseDivFOp : TT_Op<"precise_divf", [Elementwise,
                                              SameOperandsAndResultType,
                                              Pure]> {
    let summary = "Precise div for floating point types";

    let description = [{
        Precise div for floating point types.
    }];

    let arguments = (ins TT_FloatLike:$x, TT_FloatLike:$y);

    let results = (outs TT_FloatLike:$result);

    let assemblyFormat = "$x `,` $y attr-dict `:` type($x)";
}

def TT_ApproxDivFOp
    : TT_Op<"approx_divf", [Elementwise, SameOperandsAndResultType, Pure]> {
  let summary = "Approximate division for 32-bit floating point types";

  let description = [{
        Divides x by y with approximate accuracy. On NVIDIA, this lowers to
        div.approx.f32, with a maximum error of 2 ULP for denominators whose
        magnitude is in [2^-126, 2^126]. Results outside this range may differ
        from full-range division. On AMD, this lowers to llvm.amdgcn.fdiv.fast,
        with a maximum error of 2.5 ULP and no support for denormal inputs or
        results.
    }];

  let arguments = (ins AnyTypeOf<[F32, RankedTensorOf<[F32]>]>:$x,
      AnyTypeOf<[F32, RankedTensorOf<[F32]>]>:$y);

  let results = (outs AnyTypeOf<[F32, RankedTensorOf<[F32]>]>:$result);

  let assemblyFormat = "$x `,` $y attr-dict `:` type($x)";
}

def TT_ClMulOp : TT_Op<"clmul", [Elementwise, Commutative,
                                 SameOperandsAndResultType, Pure]> {
  let summary = "Low N bits of the carry-less product of two N-bit integers";

  let description = [{
        Multiplies the operands as binary polynomials over GF(2), replacing
        addition with XOR, and returns the low N bits. Signed operands are
        interpreted by their bit patterns. Tensor operands operate elementwise.
    }];

  let arguments = (ins TT_IntLike:$x, TT_IntLike:$y);
  let results = (outs TT_IntLike:$result);
  let assemblyFormat = "$x `,` $y attr-dict `:` type($x)";
}

def TT_MulhiUIOp : TT_Op<"mulhiui", [Elementwise,
                                     SameOperandsAndResultType,
                                     Pure]> {
    let summary = "Most significant N bits of the 2N-bit product of two integers";

    let description = [{
        Most significant N bits of the 2N-bit product of two integers.
    }];

    let arguments = (ins TT_IntLike:$x, TT_IntLike:$y);

    let results = (outs TT_IntLike:$result);

    let assemblyFormat = "$x `,` $y attr-dict `:` type($x)";
}

//
// Pointer Arith Ops
//
def TT_AddPtrOp : TT_Op<"addptr",
                        [Pure,
                         Elementwise,
                         SameOperandsAndResultShape,
                         SameOperandsAndResultEncoding,
                         TypesMatchWith<"result type matches ptr type",
                                        "result", "ptr", "$_self">]> {
    let arguments = (ins TT_PtrLike:$ptr, TT_IntLike:$offset);

    let results = (outs TT_PtrLike:$result);

    let assemblyFormat = "$ptr `,` $offset attr-dict `:` type($result) `,` type($offset)";
    let hasFolder = 1;
}

//
// Load/Store Ops
//
def TT_LoadOp : TT_Op<"load", [
  FoldTruePredicate,
  SameLoadStoreOperandsAndResultShape,
  SameLoadStoreOperandsAndResultEncoding,
  AttrSizedOperandSegments,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  TypesMatchWith<"result matches ptr type", "ptr", "result", "getPointeeType($_self)">,
  TypesMatchWith<"mask type matches ptr type", "ptr", "mask", "getI1SameShape(getPointeeType($_self))",
                 "($_op.getOperands().size() <= 1) || std::equal_to<>()">,
  TypesMatchWith<"other matches ptr type", "ptr", "other", "getPointeeType($_self)",
                 "($_op.getOperands().size() <= 2) || std::equal_to<>()">
]> {
    let summary = "Load from a pointer or tensor of pointers";

    let arguments = (
      ins
      TT_PtrLike:$ptr,
      Optional<TT_BoolLike>:$mask,
      Optional<TT_Type>:$other,
      OptionalAttr<AnyAttr>:$cachePolicy,
      DefaultValuedAttr<BoolAttr, "false">:$isVolatile
    );

    let results = (outs TT_Type:$result);

    let builders = [
        // A tensor of pointers or a pointer to a scalar
        OpBuilder<(ins "Value":$ptr,
                       CArg<"bool", "false">:$isVolatile)>,
        // A tensor of pointers or a pointer to a scalar with mask
        OpBuilder<(ins "Value":$ptr, "Value":$mask,
                       CArg<"bool", "false">:$isVolatile)>,
        // A tensor of pointers or a pointer to a scalar with mask and other
        OpBuilder<(ins "Value":$ptr, "Value":$mask, "Value":$other,
                       CArg<"bool", "false">:$isVolatile)>
    ];

    let assemblyFormat = [{
      $ptr (`,` $mask^)? (`,` $other^)?
      attr-dict `:` type($ptr)
    }];

    let hasVerifier = 1;
    let hasCanonicalizeMethod = 1;
}

def TT_StoreOp : TT_Op<"store", [
  FoldTruePredicate,
  SameLoadStoreOperandsShape,
  SameLoadStoreOperandsEncoding,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"value type matches ptr type", "ptr", "value",
                 "getPointeeType($_self)">,
  TypesMatchWith<"mask type matches ptr type", "ptr", "mask",
                 "getI1SameShape(getPointeeType($_self))",
                 "($_op.getOperands().size() <= 2) || std::equal_to<>()">
]> {
    let summary = "Store through a pointer or tensor of pointers";

    let arguments = (ins
      Arg<TT_PtrLike, "", [MemWrite<GlobalMemory>]>:$ptr,
      TT_Type:$value,
      Optional<TT_BoolLike>:$mask,
      OptionalAttr<AnyAttr>:$cachePolicy,
      UnitAttr:$ignore_cta
    );

    let builders = [
        // A tensor of pointers or a pointer to a scalar
        OpBuilder<(ins "Value":$ptr, "Value":$value)>,
        // A tensor of pointers or a pointer to a scalar with mask
        OpBuilder<(ins "Value":$ptr, "Value":$value, "Value":$mask,
                       CArg<"bool", "false">:$ignore_cta)>
    ];

    let assemblyFormat = [{
      $ptr `,` $value (`,` $mask^)?
      attr-dict `:` type($ptr)
    }];

    let hasVerifier = 1;
    let hasCanonicalizeMethod = 1;
}

//
// Atomic Ops
//
def TT_GridDependencyWaitOp
    : TT_Op<"grid_dependency_wait", [MemoryEffects<[MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>]> {
    let summary = "wait for prerequisite grids and acquire their memory writes";
    let arguments = (ins);
    let assemblyFormat = "attr-dict";
}

def TT_GridDependencyLaunchDependentsOp
    : TT_Op<"grid_dependency_launch_dependents", [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
    let summary = "allow dependent grids to begin execution";
    let arguments = (ins);
    let assemblyFormat = "attr-dict";
}

def TT_AtomicLoadOp : TT_Op<"atomic_load", [
  FoldTruePredicate,
  AtomicOpInterface,
  SameLoadStoreOperandsAndResultShape,
  SameLoadStoreOperandsAndResultEncoding,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"result matches ptr type", "ptr", "result",
                 "getPointeeType($_self)">,
  TypesMatchWith<"mask type matches ptr type", "ptr", "mask",
                 "getI1SameShape(getPointeeType($_self))",
                 "($_op.getOperands().size() <= 1) || std::equal_to<>()">
]> {
    let summary = "Atomically load from a pointer or tensor of pointers";

    let arguments = (ins
      // Atomic loads are observable synchronization operations even when the
      // loaded value is unused. Model that side effect so canonicalization and
      // LICM cannot remove or coalesce polling loads.
      Arg<TT_PtrLike, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      Optional<TT_BoolLike>:$mask,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope
    );

    let results = (outs TT_Type:$result);

    let assemblyFormat = [{
      $sem `,` $scope `,` $ptr (`,` $mask^)? attr-dict `:`
      functional-type(operands, $result)
    }];

    let hasVerifier = 1;
}

def TT_AtomicStoreOp : TT_Op<"atomic_store", [
  FoldTruePredicate,
  AtomicOpInterface,
  SameLoadStoreOperandsShape,
  SameLoadStoreOperandsEncoding,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"value type matches ptr type", "ptr", "value",
                 "getPointeeType($_self)">,
  TypesMatchWith<"mask type matches ptr type", "ptr", "mask",
                 "getI1SameShape(getPointeeType($_self))",
                 "($_op.getOperands().size() <= 2) || std::equal_to<>()">
]> {
    let summary = "Atomically store through a pointer or tensor of pointers";

    let arguments = (ins
      Arg<TT_PtrLike, "", [MemWrite<GlobalMemory>]>:$ptr,
      TT_Type:$value,
      Optional<TT_BoolLike>:$mask,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope
    );

    let assemblyFormat = [{
      $sem `,` $scope `,` $ptr `,` $value (`,` $mask^)? attr-dict `:`
      type($ptr)
    }];

    let hasVerifier = 1;
    let hasCanonicalizeMethod = 1;
}

def TT_AtomicPollOp : TT_Op<"atomic_poll", [
  AtomicOpInterface,
  SameOperandsAndResultEncoding,
  TypesMatchWith<"ptr type matches expected type", "expected", "ptr",
                 "getPointerTypeSameShape($_self)">,
  TypesMatchWith<"result type matches expected shape", "expected", "result",
                 "getI1SameShape($_self)">
]> {
    let summary = "poll an atomic value";

    let description = [{
        Repeatedly load each logical element of $ptr with relaxed semantics
        until it equals $expected or the operation's timeout expires. One thread polls
        each element; threads replicating that element wait for its result.
        For acquire semantics, issue an acquire fence after each successful
        poll. The block waits for all elements to finish. The result has the
        same shape and encoding as $ptr. All elements share one timeout budget,
        and each element is loaded at least once, even with a zero timeout.
    }];

    let arguments = (ins
      Arg<TT_PtrLike, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      TT_IntLike:$expected,
      Optional<I64>:$timeout,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope
    );

    let results = (outs TT_BoolLike:$result);

    let assemblyFormat = [{
      $sem `,` $scope `,` $ptr `,` $expected (`timeout` $timeout^)?
      attr-dict `:` qualified(type($ptr)) `,` type($expected) `->` type($result)
    }];

    let hasVerifier = 1;
}

def TT_AtomicRMWOp : TT_Op<"atomic_rmw", [
  FoldTruePredicate,
  AtomicOpInterface,
  SameOperandsAndResultShape,
  SameOperandsAndResultEncoding,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"ptr type matches value type", "val", "ptr",
                 "getPointerTypeSameShape($_self)">,
  TypesMatchWith<"mask type matches value type",
                 "val", "mask", "getI1SameShape($_self)",
                 "($_op.getOperands().size() <= 2) || std::equal_to<>()">
]> {
    let summary = "atomic rmw";

    let description = [{
        load data at $ptr, do $rmw_op with $val, and store result to $ptr.

        return old value at $ptr
    }];

    let arguments = (ins
      TT_AtomicRMWAttr:$atomic_rmw_op,
      Arg<TT_PtrLike, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      TT_Type:$val,
      Optional<TT_BoolLike>:$mask,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope
    );

    let results = (outs TT_Type:$result);

    // Explicitly list $atomic_rmw_op, $sem, and $scope rather than relying on
    // attr-dict so they're printed as strings rather than opaque integers.
    let assemblyFormat = [{
      $atomic_rmw_op `,` $sem `,` $scope `,` $ptr `,` $val (`,` $mask^)?  attr-dict `:`
      functional-type(operands, $result)
    }];

    let hasVerifier = 1;
}

def TT_AtomicCASOp : TT_Op<"atomic_cas", [
  AtomicOpInterface,
  SameOperandsAndResultShape,
  SameOperandsAndResultEncoding,
  TypesMatchWith<"ptr type matches cmp type", "cmp", "ptr",
                  "getPointerTypeSameShape($_self)">,
  TypesMatchWith<"ptr type matches value type", "val", "ptr",
                  "getPointerTypeSameShape($_self)">
]> {
    let summary = "atomic cas";

    let description = [{
        compare $cmp with data $old at location $ptr,

        if $old == $cmp, store $val to $ptr,

        else store $old to $ptr,

        return $old
    }];

    let arguments = (ins
      Arg<TT_PtrLike, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      TT_Type:$cmp,
      TT_Type:$val,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope
    );

    let results = (outs TT_Type:$result);

    // Explicitly list $sem and $scope rather than relying on attr-dict so
    // they're printed as strings rather than opaque integers.
    let assemblyFormat = [{
      $sem `,` $scope `,` $ptr `,` $cmp `,` $val attr-dict `:`
      functional-type(operands, $result)
     }];
}

//
// Shape Manipulation Ops
//
def TT_SplatOp : TT_Op<"splat", [Pure,
                                 SameOperandsAndResultElementType,
                                 SameOperandsAndResultEncoding]> {
    let summary = "splat";

    let arguments = (ins TT_Type:$src);

    let results = (outs TT_Tensor:$result);

    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";

    let hasFolder = 1;
}

def TT_UnsplatOp : TT_Op<"unsplat", [Pure,
                                     DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
    let summary = "convert a tensor with a single element to a scalar";
    let arguments = (ins TT_Tensor:$src);
    let results = (outs TT_Type:$result);

    let assemblyFormat = "$src attr-dict `:` type($src)";
    let hasVerifier = 1;
}

def TT_ExpandDimsOp : TT_Op<"expand_dims", [Pure,
                                            DeclareOpInterfaceMethods<InferTypeOpInterface>,
                                            SameOperandsAndResultElementType]> {
    let summary = "expand_dims";

    let arguments = (ins TT_Tensor:$src, I32Attr:$axis);

    let results = (outs TT_Tensor:$result);

    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";

    let hasCanonicalizeMethod = 1;
    let hasFolder = 1;
}

def TT_ReshapeOp : TT_Op<"reshape", [Pure,
                                     SameOperandsAndResultElementType,
                                     EfficientLayoutOpInterface]> {
    let summary = "reinterpret a tensor to a different shape.";
    let description = [{
        reinterpret a tensor to a different shape.

        If efficient_layout is set, this is a hint that the destination layout should be kept for performance reason.
        The compiler is still free to change it for better performance.
    }];
    let builders = [
      OpBuilder<(ins "ArrayRef<int64_t>":$shape, "Value":$src)>
    ];

    let arguments = (ins TT_Tensor:$src, UnitAttr:$efficient_layout);
    let results = (outs TT_Tensor:$result);
    let assemblyFormat = "$src (`efficient_layout` $efficient_layout^)? attr-dict `:` type($src) `->` type($result)";
    let hasCanonicalizeMethod = 1;
    let hasFolder = 1;
    let hasVerifier = 1;
    let extraClassDeclaration = [{
      std::optional<unsigned> getExpandDimsAxis();
    }];
}

def TT_BroadcastOp : TT_Op<"broadcast", [Pure,
                                         SameOperandsAndResultElementType]> {
    let summary = "broadcast a tensor";

    let description = [{
      For a given tensor, broadcast changes one or more dimensions with size 1
      to a new size, e.g. tensor<1x32x1xf32> -> tensor<2x32x4xf32>.  You cannot
      change the size of a non-1 dimension.
      After projecting the result layout onto the source shape, the layouts
      must match up to repeated registers. Broadcasting cannot permute registers
      or move data between threads.
    }];

    let arguments = (ins TT_Tensor:$src);

    let results = (outs TT_Tensor:$result);

    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";

    let hasCanonicalizer = 1;
    let hasFolder = 1;
    let hasVerifier = 1;
}

def TT_JoinOp : TT_Op<"join", [
    Pure, SameTypeOperands]> {
    let summary = "join two tensors along a new, minor dimension";
    let description = [{
        For example, if the two input tensors are 4x8xf32, returns a tensor of
        shape 4x8x2xf32.

        Because Triton tensors always have a power-of-two number of elements,
        the two input tensors must have the same shape.
    }];

    let builders = [
      OpBuilder<(ins "Value":$lhs, "Value":$rhs)>
    ];
    let arguments = (ins TT_Tensor:$lhs, TT_Tensor:$rhs);
    let results = (outs TT_Tensor:$result);
    let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `->` type($result)";
    let hasVerifier = 1;
    let hasFolder = 1;
}

def TT_SplitOp : TT_Op<"split", [
  Pure,
  SameResultsType,
  InferTypeOpAdaptorWithIsCompatible,
  TypesMatchWith<"outLHS and outRHS types match",
                  "outLHS", "outRHS", "$_self">,
]> {
    let summary = "splits a tensor into two, along its last dimension";
    let description = [{
        The input must be a tensor whose last dimension has size 2.  Returns two
        tensors, src[..., 0] and src[..., 1].

        For example, if the input shape is 4x8x2xf32, returns two tensors of
        shape 4x8xf32.
    }];

    let arguments = (ins TT_Tensor:$src);
    let results = (outs TT_Tensor:$outLHS, TT_Tensor:$outRHS);
    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($outLHS)";
    let hasFolder = 1;
}

def TT_TransOp : TT_Op<"trans", [Pure,
                                 TransposeOpInterface,
                                 InferTensorTypeOpWithLayoutEquivalence,
                                 SameOperandsAndResultElementType]> {

    let summary = "rearrange the dimensions of a tensor";
    let description = [{
      For example, given a tensor x with shape [1,2,4], transpose(x) with
      order=[2,0,1] rearranges the tensor to have shape [4,1,2].

      Although this op is called "trans", it implements both tl.trans() and
      tl.permute().  ("permute" might be a better name, but it's called "trans"
      because originally it only supported 2D tensors.)

      ## Implementation note on encodings:

      In the TritonGPU dialect (and probably others), an encoding is chosen for
      this op's output so it's a nop from the perspective of code generation.

      For example, suppose tensor x has an encoding such that GPU thread [i,j,k]
      has a register containing element [i,j,k] of the tensor.  Now we transpose
      x with order [2,1,0], i.e. we reverse the order of its dimensions.  In
      TritonGPU, we will choose a layout for the output of the transpose so that
      GPU thread [i,j,k] has element [k,j,i] of transpose(x).  But this is the
      same element it had before!  All we've done is "rename" the element that
      thread [i,j,k] has.

      The "real" transpose -- i.e. moving data between GPU threads -- occurs in
      convertLayout ops that appear before and/or after the operation.

      We do this so that you can chain multiple data-movement ops (e.g.
      transpose+reshape+concat) without going to shared memory after each one.
    }];

    let arguments = (
      ins TT_Tensor:$src,
      DenseI32ArrayAttr:$order
    );

    let results = (outs TT_Tensor:$result);

    let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";

    let hasFolder = 1;
    let hasVerifier = 1;
}

//
// SPMD Ops
//
def TT_GetProgramIdOp : TT_Op<"get_program_id", [Pure]> {
    let arguments = (ins TT_ProgramDim:$axis);

    let results = (outs I32:$result);

    let assemblyFormat = "$axis attr-dict `:` type($result)";

    let builders = [
      OpBuilder<(ins "int":$axis), [{
        build($_builder, $_state, $_builder.getI32Type(), ProgramIDDimAttr::get($_builder.getContext(), ProgramIDDim(axis)));
      }]>
    ];

    let extraClassDeclaration = [{
      int32_t getAxisAsInt() {
        return static_cast<int32_t>(getAxis());
      }
    }];
}

def TT_GetNumProgramsOp : TT_Op<"get_num_programs", [Pure]> {
    let arguments = (ins TT_ProgramDim:$axis);

    let results = (outs I32:$result);

    let assemblyFormat = "$axis attr-dict `:` type($result)";
    let builders = [
      OpBuilder<(ins "int":$axis), [{
        build($_builder, $_state, $_builder.getI32Type(), ProgramIDDimAttr::get($_builder.getContext(), ProgramIDDim(axis)));
      }]>
    ];

    let extraClassDeclaration = [{
      int32_t getAxisAsInt() {
        return static_cast<int32_t>(getAxis());
      }
    }];
}

//
// Dot Op
//
// Keep the dense C++ builders source-compatible. Each forwards to the
// corresponding generated builder with an absent sparsity metadata operand.
// Keep metadata last so nullptr for a dense attribute stays unambiguous.
class TT_DenseDotBuilders<dag result> {
  string forward = "build($_builder, $_state, " # !if(!size(result), "d, ", "") #
                   "a, b, c, precision, maxImprecise, Value());";
  list<OpBuilder> builders = [
    OpBuilder<!con(result, (ins "Value":$a, "Value":$b, "Value":$c,
              "InputPrecisionAttr":$precision, CArg<"IntegerAttr", "nullptr">:$maxImprecise)),
              forward>,
    OpBuilder<!con(result, (ins "Value":$a, "Value":$b, "Value":$c,
              CArg<"InputPrecision", "InputPrecision::IEEE">:$precision,
              CArg<"uint32_t", "0">:$maxImprecise)),
              forward>
  ];
}

def TT_DotOp : TT_Op<"dot", [Pure,
                             DeclareOpInterfaceMethods<InferTypeOpInterface>,
                             DeclareOpInterfaceMethods<DotOpInterface, ["verifyDims"]>,
                             TypesMatchWith<"result's type matches accumulator's type",
                                            "d", "c", "$_self">]> {
    let summary = "dot";

    let description = [{
        $d = matrix_multiply($a, $b) + $c. $inputPrecision describes how to exercise the TC
        when the inputs are f32. It can be one of: tf32, tf32x3, ieee, bf16x3, bf16x6.
        tf32: use TC with tf32 ops.
        tf32x3: implement the 3xTF32 trick. For more info see the pass in F32DotTC.cpp
        bf16x3: implement the 3xBF16 trick. For more info see the pass in F32DotTC.cpp
        bf16x6: implement the 6xBF16 trick. For more info see the pass in F32DotTC.cpp
        ieee: don't use TC, implement dot in software.
        If the GPU does not have Tensor cores or the inputs are not f32, this flag is ignored.
        With $sparsityMetadata, A stores half the K values. The packed selectors
        give their positions in the logical reduction dimension of B.
    }];

    let arguments = (
      ins
      TT_FpIntTensor:$a,
      TT_FpIntTensor:$b,
      TT_FpIntTensor:$c,
      DefaultValuedAttr<TT_InputPrecisionAttr, "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
      DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc,
      Optional<TT_IntTensor>:$sparsityMetadata
    );

    let builders = !listconcat(
      TT_DenseDotBuilders<(ins)>.builders,
      TT_DenseDotBuilders<(ins "Type":$d)>.builders,
      TT_DenseDotBuilders<(ins "TypeRange":$d)>.builders);

    let results = (outs TT_FpIntTensor:$d);

    // attr-dict prints enums as integers.  To get inputPrecision printed as a
    // string, we need to specify it explicitly.
    let assemblyFormat = [{
      $a`,` $b`,` $c (`sparsity` $sparsityMetadata^ `:` type($sparsityMetadata))?
      (`,` `inputPrecision` `=` $inputPrecision^)? attr-dict `:`
      type($a) `*` type($b) `->` type($d)
    }];
    let hasVerifier = 1;
}


//
// DotScaled Op
//
class TT_DenseDotScaledBuilders<string resultType> {
  string forward = "build($_builder, $_state, d, a, b, c, sa, sb, aType, bType, " #
                   "fastMath, lhsKPack, rhsKPack, Value());";
  list<OpBuilder> builders = [
    OpBuilder<(ins resultType:$d, "Value":$a, "Value":$b, "Value":$c, "Value":$sa, "Value":$sb,
              "ScaleDotElemTypeAttr":$aType, "ScaleDotElemTypeAttr":$bType, "BoolAttr":$fastMath,
              CArg<"BoolAttr", "nullptr">:$lhsKPack, CArg<"BoolAttr", "nullptr">:$rhsKPack), forward>,
    OpBuilder<(ins resultType:$d, "Value":$a, "Value":$b, "Value":$c, "Value":$sa, "Value":$sb,
              "ScaleDotElemType":$aType, "ScaleDotElemType":$bType, "bool":$fastMath,
              CArg<"bool", "true">:$lhsKPack, CArg<"bool", "true">:$rhsKPack), forward>
  ];
}

def TT_DotScaledOp : TT_Op<"dot_scaled", [Pure,
                             AttrSizedOperandSegments,
                             DeclareOpInterfaceMethods<DotOpInterface, ["verifyDims", "verifyOutputDims"]>,
                             TypesMatchWith<"result's type matches accumulator's type",
                                            "d", "c", "$_self">]> {
    let summary = "dot_scaled";

    let description = [{
        $d = matrix_multiply(scale($a, $a_scale), scale($b, $b_scale)) + $c.
        Where scale(x, s) is a function that applies the scale per block following microscaling spec.
        With $sparsityMetadata, A stores half the K values. The packed selectors
        give their positions in the logical reduction dimension of B.
    }];

    let arguments = (
      ins
      // FP4 inputs are packed pairs, with I8Tensor retained for compatibility.
      RankedTensorOf<[TT_Float, I8, TT_FP4E2M1x2]>:$a,
      RankedTensorOf<[TT_Float, I8, TT_FP4E2M1x2]>:$b,
      TT_FloatTensor:$c,
      Optional<RankedTensorOf<[TT_Float, I8]>>:$a_scale,
      Optional<RankedTensorOf<[TT_Float, I8]>>:$b_scale,
      TT_ScaleDotElemTypeAttr:$a_elem_type,
      TT_ScaleDotElemTypeAttr:$b_elem_type,
      BoolAttr:$fastMath,
      DefaultValuedAttr<BoolAttr, "true">:$lhs_k_pack,
      DefaultValuedAttr<BoolAttr, "true">:$rhs_k_pack,
      Optional<TT_IntTensor>:$sparsityMetadata
    );

    let builders = !listconcat(TT_DenseDotScaledBuilders<"Type">.builders,
                               TT_DenseDotScaledBuilders<"TypeRange">.builders);

    let results = (outs TT_FloatTensor:$d);

    let assemblyFormat = [{
      $a (`scale` $a_scale^)? `,` $b (`scale` $b_scale^)? `,` $c
      (`sparsity` $sparsityMetadata^ `:` type($sparsityMetadata))?
      `lhs` `=` $a_elem_type `rhs` `=` $b_elem_type attr-dict
      `:` type($a) (`,` type($a_scale)^)? `*` type($b) (`,` type($b_scale)^)? `->` type($d)
    }];
    let extraClassDeclaration = [{
      static LogicalResult deduceScaleFactor(Value lhs, Value lhsScale,
                                             ScaleDotElemType lhsFormat,
                                             bool lhsKPack, Value rhs,
                                             Value rhsScale,
                                             ScaleDotElemType rhsFormat,
                                             bool rhsKPack,
                                             int32_t &scaleFactor,
                                             std::string &errMsg);
      int32_t deduceScaleFactor();
    }];

    let hasVerifier = 1;
}

//
// Reduce Op
//
def TT_ReduceOp: TT_Op<"reduce",
                       [Pure,
                        SameOperandsShape,
                        SameOperandsEncoding,
                        SingleBlock,
                        DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
    let summary = "Reduction using generic combination algorithm";
    let description = [{
      The combiner and its callees may contain memory-effect-free operations,
      `llvm.intr.assume`, `tt.assert`, and `tt.print`.
      These operations must lower without shared-memory scratch.
    }];
    let arguments = (ins Variadic<TT_Tensor>:$srcs, I32Attr:$axis);
    let results = (outs Variadic<TT_Type>:$result);
    let regions = (region SizedRegion<1>:$combineOp);
    let hasVerifier = 1;
    let hasRegionVerifier = 1;
    let extraClassDeclaration = [{
      llvm::SmallVector<RankedTensorType> getInputTypes();
      llvm::SmallVector<Type> getElementTypes();

      // Returns the binary op on the block arguments whose result is returned
      // directly, or nullptr. The region may contain other operations.
      ::mlir::Operation *getSingleCombiner();

      // Proves that exchanging the two input tuples preserves every result,
      // comparing pure expression DAGs modulo commutative operand order.
      // Returns false when the proof fails or the region is unsupported.
      bool isCommutative();
    }];
}

def TT_ReduceReturnOp: TT_Op<"reduce.return",
                             [HasParent<"ReduceOp">, Pure, Terminator, ReturnLike]> {
    let summary = "terminator for reduce operator";
    let arguments = (ins Variadic<AnyType>:$result);
    let assemblyFormat = "$result attr-dict `:` type($result)";
}

//
// Scan Op
//
def TT_ScanOp: TT_Op<"scan",
                       [Pure,
                        SameOperandsAndResultEncoding,
                        SameOperandsAndResultShape,
                        SingleBlock,
                        DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
    let summary = "Associative scan using generic combination algorithm";
    let description = [{
      The combiner and its callees may contain memory-effect-free operations,
      `llvm.intr.assume`, `tt.assert`, and `tt.print`.
      These operations must lower without shared-memory scratch.
    }];
    let arguments = (ins Variadic<TT_Tensor>:$srcs, I32Attr:$axis, BoolAttr:$reverse);
    let results = (outs Variadic<TT_Tensor>:$result);
    let regions = (region SizedRegion<1>:$combineOp);
    let builders = [
        OpBuilder<(ins "ValueRange":$srcs, "int":$axis, "bool":$reverse)>,
    ];
    let hasVerifier = 1;
    let hasRegionVerifier = 1;
    let extraClassDeclaration = [{
      llvm::SmallVector<RankedTensorType> getInputTypes();
      llvm::SmallVector<Type> getElementTypes();
    }];
}

def TT_ScanReturnOp: TT_Op<"scan.return",
                             [HasParent<"ScanOp">, Pure, Terminator, ReturnLike]> {
    let summary = "terminator for scan operator";
    let arguments = (ins Variadic<AnyType>:$result);
    let assemblyFormat = "$result attr-dict `:` type($result)";
}

//
// Map Elementwise op
//
def TT_MapElementwiseOp: TT_Op<"map_elementwise", [SameOperandsAndResultEncoding,
                                                   SameOperandsAndResultShape,
                                                   RecursiveMemoryEffects]> {
    let summary = "Map a scalar subregion over a tensor";
    let description = [{
      The scalar function and its callees may contain memory-effect-free
      operations, `llvm.intr.assume`, `tt.assert`, and `tt.print`.
      These operations must lower without shared-memory scratch.
    }];
    let arguments = (ins Variadic<TT_Tensor>:$srcs, I32Attr:$pack);
    let results = (outs Variadic<TT_Tensor>:$result);
    let regions = (region AnyRegion:$scalarOp);
    let hasVerifier = 1;
    let hasRegionVerifier = 1;
}

def TT_MapElementwiseReturnOp: TT_Op<"map_elementwise.return",
                               [HasParent<"MapElementwiseOp">, Pure, Terminator, ReturnLike]> {
    let summary = "terminator for map elementwise operator";
    let arguments = (ins Variadic<AnyType>:$result);
    let assemblyFormat = "attr-dict ($result^ `:` type($result))?";
}

//
// External Elementwise op
//
def TT_ExternElementwiseOp : TT_Op<"extern_elementwise", [Elementwise,
                                                          SameOperandsAndResultEncoding,
                                                          SameVariadicOperandSize,
                                                          DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
                                                          ConditionallySpeculatable]> {

    let description = [{
        call an external function $symbol implemented in $libpath/$libname with $args
        return $libpath/$libname:$symbol($args...)
    }];

    let arguments = (ins Variadic<TT_Type>:$srcs, StrAttr:$libname, StrAttr:$libpath, StrAttr:$symbol, BoolAttr:$pure);

    let results = (outs TT_Type:$result);

    let assemblyFormat = "operands attr-dict `:` functional-type(operands, $result)";

    let extraClassDeclaration = [{
      // Interface method for ConditionallySpeculatable.
      Speculation::Speculatability getSpeculatability();
    }];

}

//
// Make Range Op
//
def TT_MakeRangeOp : TT_Op<"make_range", [Pure]> {
    let summary = "make range";

    let description = [{
        Returns an 1D int32 tensor.

        Values span from $start to $end (exclusive), with step = 1
    }];

    // WARNING: MLIR generates getStart()/getEnd() functions which return
    // uint32_t, even though these arguments are to be interpreted as *signed*
    // int32 values.  If this matters, use get{Start,End}Attr().getInt(), which
    // return int64_t.
    let arguments = (ins I32Attr:$start, I32Attr:$end);

    let results = (outs TT_IntTensor:$result);

    let assemblyFormat = "attr-dict `:` type($result)";

    let hasFolder = 1;
    let hasVerifier = 1;
    let hasCanonicalizer = 1;
}

//
// ElementwiseInlineAsm Op
//
def TT_ElementwiseInlineAsmOp : TT_Op<"elementwise_inline_asm", [
  Elementwise,
  SameOperandsAndResultEncoding,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<ConditionallySpeculatable>
]> {
  let summary = "inline assembly applying an elementwise operation to a group of packed elements.";
  let description = [{
    Runs an inline asm block to generate one or more tensors.

    The asm block is given `packed_element` elements at a time.  Exactly which
    elems it receives is unspecified.
  }];

  let arguments = (ins StrAttr:$asm_string, StrAttr:$constraints, BoolAttr:$pure, I32Attr:$packed_element, Variadic<AnyType>:$args);
  let results = (outs Variadic<TT_Type>:$result);

  let assemblyFormat = [{
    $asm_string attr-dict ($args^ `:` type($args))? `->` type($result)
  }];

  let hasVerifier = 1;
}

//
// Histogram Op
//
def TT_HistogramOp : TT_Op<"histogram", [Pure, FoldTruePredicate,
    TypesMatchWith<"mask type matches src type",
                 "src", "mask", "getI1SameShape($_self)",
                 "($_op.getOperands().size() <= 1) || std::equal_to<>()">]> {
  let summary = "return a histogram of the inputs.";
  let description = [{
    Return the histogram of the input tensor. The number of bins is equal to
    the dimension of the output tensor. Each bins has a width of 1 and bins
    start at 0.
  }];

  let arguments = (ins TT_IntTensor:$src,
    Optional<TT_BoolLike>:$mask);

  let results = (outs TT_IntTensor:$result);

  let assemblyFormat = [{
    $src (`,` $mask^)? attr-dict `:` type($src) `->` type($result)
  }];
}

//
// Gather Op
//
def TT_GatherOp : TT_Op<"gather", [Pure,
    DeclareOpInterfaceMethods<InferTypeOpInterface>,
    EfficientLayoutOpInterface]> {
  let summary = "local gather operation";
  let description = [{
    Gather elements from the input tensor using the indices tensor along a
    single specified axis. The output tensor has the same shape as the indices
    tensor. The input and indices tensors must have the same number of
    dimension, and each dimension of the indices tensor that is not the gather
    dimension cannot be greater than the corresponding dimension in the input
    tensor.

    The `efficient_layout` attribute is set when the compiler has determined an
    optimized layout for the operation, indicating that it should not be
    changed.
  }];

  let arguments = (ins
    TT_Tensor:$src,
    TT_IntTensor:$indices,
    I32Attr:$axis,
    UnitAttr:$efficient_layout
  );
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $src `[` $indices `]` attr-dict `:`
    functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

//
// Print Op
//
def TT_PrintOp : TT_Op<"print", [SameVariadicOperandSize, MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let arguments = (
    ins
    StrAttr:$prefix,
    BoolAttr:$hex,
    Variadic<AnyTypeOf<[TT_Type]>>:$args,
    DenseI32ArrayAttr:$isSigned
  );
  let summary = "Device-side print, as in CUDA for debugging";
  let description = [{
    `tt.print` takes a literal string prefix and an arbitrary number of scalar or tensor arguments that should be printed.
    format are generated automatically from the arguments.
  }];
  let assemblyFormat = [{
    $prefix attr-dict (`:` $args^ `:` type($args))?
  }];
}

//
// Assert Op
//
def TT_AssertOp : TT_Op<"assert", [MemoryEffects<[MemWrite<GlobalMemory>]>]> {
  let summary = "Device-side assert, as in CUDA for correctness checking";
  let description = [{
    `tt.assert` takes a condition tensor and a message string.
    If the condition is false, the message is printed, and the program is aborted.
  }];
  let arguments = (ins AnyTypeOf<[I1, I1Tensor]>:$condition, StrAttr:$message);
  let assemblyFormat = "$condition `,` $message attr-dict `:` type($condition)";
}

//
// Make Tensor Descriptor Op
//
def TT_MakeTensorDescOp : TT_Op<"make_tensor_descriptor", [
    Pure,
    SameVariadicOperandSize,
]> {
  let summary = "Make a tensor descriptor type with meta information of the parent tensor and block size";

  let description = [{
      `tt.make_tensor_descriptor` takes both meta information of the parent tensor and the block size,
      and returns a descriptor object which can be used to load/store from the tensor in global memory.
  }];

  let arguments = (ins
    TT_Ptr:$base,
    Variadic<I32>:$shape,
    Variadic<I64>:$strides,
    DefaultValuedAttr<TT_PaddingOptionAttr, "::mlir::triton::PaddingOption::PAD_ZERO">:$padding
  );

  let results = (outs TT_TensorDescType:$result);

  let assemblyFormat = "$base `,` `[` $shape `]` `,` `[` $strides `]` attr-dict `:` type($base) `,` type($result)";

  let builders = [
    OpBuilder<(ins "Value":$base, "ValueRange":$shape, "ValueRange":$strides, "ArrayRef<int32_t>":$blockShape, "bool":$isSignedInteger,
    "triton::PaddingOption":$padding)>
  ];

}

// The following ops, including `call`, `func`, and `return` are copied and modified from
// https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Func/IR/FuncOps.td
// We could revert it back once MLIR has a better inliner interface.
//
// Function Ops
//
def CallOp : TT_Op<"call", [CallOpInterface, /*MemRefsNormalizable, */DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "call operation";
  let description = [{
    The `tt.call` operation represents a direct call to a function that is
    within the same symbol scope as the call. The operands and result types of
    the call must match the specified function type. The callee is encoded as a
    symbol reference attribute named "callee".

    Example:

    ```mlir
    %2 = tt.call @my_add(%0, %1) : (f32, f32) -> f32
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$callee,
                   Variadic<AnyType>:$operands,
                   OptionalAttr<DictArrayAttr>:$arg_attrs,
                   OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyType>);

  let builders = [
    OpBuilder<(ins "FuncOp":$callee, CArg<"ValueRange", "{}">:$operands), [{
      $_state.addOperands(operands);
      $_state.addAttribute("callee", SymbolRefAttr::get(callee));
      $_state.addTypes(callee.getFunctionType().getResults());
    }]>,
    OpBuilder<(ins "SymbolRefAttr":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$operands), [{
      $_state.addOperands(operands);
      $_state.addAttribute("callee", callee);
      $_state.addTypes(results);
    }]>,
    OpBuilder<(ins "StringAttr":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$operands), [{
      build($_builder, $_state, SymbolRefAttr::get(callee), results, operands);
    }]>,
    OpBuilder<(ins "StringRef":$callee, "TypeRange":$results,
      CArg<"ValueRange", "{}">:$operands), [{
      build($_builder, $_state, StringAttr::get($_builder.getContext(), callee),
            results, operands);
    }]>];

  let extraClassDeclaration = [{
    FunctionType getCalleeType() {
      return FunctionType::get(getContext(), getOperandTypes(), getResultTypes());
    }

    /// Get the argument operands to the called function.
    operand_range getArgOperands() {
      return {arg_operand_begin(), arg_operand_end()};
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    /// Return the callee of this operation.
    CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<SymbolRefAttr>("callee");
    }

    /// Set the callee for this operation.
    void setCalleeFromCallable(CallInterfaceCallable callee) {
      (*this)->setAttr("callee", cast<SymbolRefAttr>(callee));
    }

    // Required by CallOpInterface.
    MutableOperandRange getArgOperandsMutable() {
      return getOperandsMutable();
    }

  }];

  let assemblyFormat = [{
    $callee `(` $operands `)` attr-dict `:` functional-type($operands, results)
  }];
}

def FuncOp : TT_Op<"func", [
    AffineScope, AutomaticAllocationScope, CallableOpInterface,
    SymbolName, SymbolVisibility, FunctionOpInterface, IsolatedFromAbove,
    OpAsmOpInterface, HasParent<"ModuleOp">
]> {
  let summary = "An operation with a name containing a single `SSACFG` region";
  let description = [{
    Operations within the function cannot implicitly capture values defined
    outside of the function, i.e. Functions are `IsolatedFromAbove`. All
    external references must use function arguments or attributes that establish
    a symbolic connection (e.g. symbols referenced by name via a string
    attribute like SymbolRefAttr). An external function declaration (used when
    referring to a function declared in some other module) has no body. While
    the MLIR textual form provides a nice inline syntax for function arguments,
    they are internally represented as “block arguments” to the first block in
    the region.

    Only dialect attribute names may be specified in the attribute dictionaries
    for function arguments, results, or the function itself.

    Example:

    ```mlir
    // External function definitions.
    tt.func @abort()
    tt.func @scribble(i32, i64, memref<? x 128 x f32, #layout_map0>) -> f64

    // A function that returns its argument twice:
    tt.func @count(%x: i64) -> (i64, i64)
      attributes {fruit: "banana"} {
      return %x, %x: i64, i64
    }

    // A function with an argument attribute
    tt.func @example_fn_arg(%x: i32 {swift.self = unit})

    // A function with a result attribute
    tt.func @example_fn_result() -> (f64 {dialectName.attrName = 0 : i64})

    // A function with an attribute
    tt.func @example_fn_attr() attributes {dialectName.attrName = false}
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name,
                       TypeAttrOf<FunctionType>:$function_type,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs);
  let regions = (region AnyRegion:$body);

  let builders = [OpBuilder<(ins
    "StringRef":$name, "FunctionType":$type,
    CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs,
    CArg<"ArrayRef<DictionaryAttr>", "{}">:$argAttrs)
  >];
  let extraClassDeclaration = [{
    //===------------------------------------------------------------------===//
    // CallableOpInterface
    //===------------------------------------------------------------------===//

    /// Returns the region on the current operation that is callable. This may
    /// return null in the case of an external callable object, e.g. an external
    /// function.
    ::mlir::Region *getCallableRegion() { return isExternal() ? nullptr : &getBody(); }

    /// Returns the results types that the callable region produces when
    /// executed.
    ArrayRef<Type> getCallableResults() { return getFunctionType().getResults(); }

    /// Returns the argument attributes for all callable region arguments or
    /// null if there are none.
    ::mlir::ArrayAttr getCallableArgAttrs() {
      return getArgAttrs().value_or(nullptr);
    }

    /// Returns the result attributes for all callable region results or
    /// null if there are none.
    ::mlir::ArrayAttr getCallableResAttrs() {
      return getResAttrs().value_or(nullptr);
    }

    //===------------------------------------------------------------------===//
    // FunctionOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Returns the argument types of this function.
    ArrayRef<Type> getArgumentTypes() { return getFunctionType().getInputs(); }

    /// Returns the result types of this function.
    ArrayRef<Type> getResultTypes() { return getFunctionType().getResults(); }

    //===------------------------------------------------------------------===//
    // SymbolOpInterface Methods
    //===------------------------------------------------------------------===//

    bool isDeclaration() { return isExternal(); }
  }];
  let hasCustomAssemblyFormat = 1;
}

def ReturnOp : TT_Op<"return", [Pure, HasParent<"FuncOp">, /*MemRefsNormalizable, */ReturnLike, Terminator]> {
  let summary = "Function return operation";
  let description = [{
    The `tt.return` operation represents a return operation within a function.
    The operation takes variable number of operands and produces no results.
    The operand number and types must match the signature of the function
    that contains the operation.

    Example:

    ```mlir
    tt.func @foo() : (i32, f8) {
      ...
      tt.return %0, %1 : i32, f8
    }
    ```
  }];

  let arguments = (ins Variadic<AnyType>:$srcs);

  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, mlir::ValueRange());
  }]>];

  let assemblyFormat = "attr-dict ($srcs^ `:` type($srcs))?";
  let hasVerifier = 1;
}


def TT_DescriptorLoadOp : TT_Op<"descriptor_load", [TT_DescriptorLoadLikeOpInterface]> {
  let summary = "Load from descriptor";
  let description = [{
    This operation will be lowered to Nvidia TMA load operation on targets supporting it.
    `desc` is a tensor descriptor object.
    The destination tensor type and shape must match the descriptor otherwise the result is undefined.
  }];
  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
    Variadic<I32>:$indices,
    OptionalAttr<AnyAttr>:$cachePolicy
  );

  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $desc `[` $indices `]`
    attr-dict `:` qualified(type($desc)) `->` type($result)
  }];

  let hasVerifier = 1;
}

def TT_DescriptorStoreOp : TT_Op<"descriptor_store", [TT_DescriptorStoreLikeOpInterface]> {
  let summary = "store value based on descriptor";
  let description = [{
    This operation will be lowered to Nvidia TMA store operation on targets supporting it.
    `desc` is a tensor descriptor object.
    The shape and types of `src` must match the descriptor otherwise the result is undefined.
  }];
  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
    TT_Tensor:$src,
    Variadic<I32>:$indices
  );

  let assemblyFormat = [{
    $desc `[` $indices `]` `,` $src
    attr-dict `:` qualified(type($desc)) `,` type($src)
  }];
  let hasVerifier = 1;
}

def TT_DescriptorReduceOp : TT_Op<"descriptor_reduce", [AtomicOpInterface, TT_DescriptorStoreLikeOpInterface]> {
  let summary = "performs a reducing store operation based on a descriptor";
  let description = [{
    This operation will be lowered to Nvidia TMA store operation on targets supporting it.
    `desc` is a tensor descriptor object.
    The shape and types of `src` must match the descriptor otherwise the result is undefined.
  }];
  let arguments = (ins
    TT_DescriptorReduceKindAttr:$kind,
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
    TT_Tensor:$src,
    Variadic<I32>:$indices
  );

  let assemblyFormat = [{
    $kind `,` $desc `[` $indices `]` `,` $src
    attr-dict `:` qualified(type($desc)) `,` type($src)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::mlir::Value getPtr() { return getDesc(); }
    ::mlir::triton::MemSemantic getMemSemantic() {
      return ::mlir::triton::MemSemantic::RELAXED;
    }
  }];
}

def TT_DescriptorGatherOp : TT_Op<"descriptor_gather", [TT_DescriptorLoadLikeOpInterface]> {
  let summary = "gather multiple rows from a descriptor into a single tensor";
  let description = [{
    The `tt.descriptor_gather` op will be lowered to NVIDIA TMA
    gather operations on targets that support it.

    `desc_ptr` is a pointer to the TMA descriptor allocated in global memory.
    The descriptor block must have 1 row and the indices must be a 1D tensor.
    Accordingly, the result is a 2D tensor multiple rows.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
    RankedTensorOf<[I16, I32]>:$x_offsets,
    I32:$y_offset
  );
  let results = (outs TT_Tensor:$result);

  let assemblyFormat = [{
    $desc `[` $x_offsets `,` $y_offset `]`
    attr-dict `:` functional-type(operands, results)
  }];

  let hasVerifier = 1;
}

def TT_DescriptorScatterOp : TT_Op<"descriptor_scatter", [TT_DescriptorStoreLikeOpInterface]> {
  let summary = "scatter multiple rows to a descriptor from a single tensor";
  let description = [{
    The `tt.descriptor_scatter` op will be lowered to NVIDIA TMA
    scatter operations on targets that support it.

    `desc_ptr` is a pointer to the TMA descriptor allocated in global memory.
    The descriptor block must have 1 row and the indices must be a 1D tensor.
    Accordingly, the result is a 2D tensor multiple rows.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$desc,
    RankedTensorOf<[I16, I32]>:$x_offsets,
    I32:$y_offset,
    TT_Tensor:$src
  );

  let assemblyFormat = [{
    $desc `[` $x_offsets `,` $y_offset `]` `,` $src
    attr-dict `:` type(operands)
  }];

  let hasVerifier = 1;
}


#endif // Triton_OPS

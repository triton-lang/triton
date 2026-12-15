/*
 * Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */


#ifndef TRITON_AMDGPU_OPS
#define TRITON_AMDGPU_OPS

include "mlir/IR/OpBase.td"
include "triton/Dialect/Triton/IR/TritonDialect.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonAttrDefs.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"
include "triton/Dialect/Triton/IR/TritonOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUTypes.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUOpInterfaces.td"
include "triton/Dialect/TritonGPU/IR/TritonGPUMemoryEffects.td"

include "mlir/IR/EnumAttr.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td" // Pure
include "TritonAMDGPUDialect.td"
include "TritonAMDGPUAttrDefs.td"
include "TritonAMDGPUTypes.td"
include "TritonAMDGPUOpInterfaces.td"


class TT_AMDGPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<TritonAMDGPU_Dialect, mnemonic, !listconcat(traits, [])>;

//
// Interfaces
//
def GlobalMemory : Resource<"::mlir::triton::GlobalMemory">;
def L2Cache : Resource<"::mlir::triton::amd::L2Cache">;

//===----------------------------------------------------------------------===//
// ExtractSliceOp
//===----------------------------------------------------------------------===//

def ExtractSliceOp : TT_AMDGPU_Op<"extract_slice", [Pure]> {
  let summary = "extract slice operation";
  let description = [{
    The "extract_slice" operation enables extracting a slice of a tensor in
    registers.

    The "extract_slice" operation supports the following arguments:

    * source: the base tensor on which to create a view tensor
    * offsets: offsets into the base tensor at which to create the view

    In distributed layouts, tensors are divided into CTA tiles.
    A CTA tile represents the smallest contiguous portion of a tensor that is
    distributed across all threads and warps within a workgroup.
    The ExtractSlice operation extracts a portion of the tensor that is a
    multiple of CTA tiles.

    The source and destination must have matching linear layouts at the CTA
    tile level. This ensures that the extract_slice is a no-op, meaning no data
    rearrangement between threads is required to extract the destination tensor
    with the given shape and layout.

      +-------+-------+
      |  W0   |  W1   |
      |       |       |
      |   +   |   +   |
      |  W2   |  W3   |  <-- Single CTA tile (distributed across warps W0-W3)
      |       |       |
      |   +   |   +   |
      |       |       |
      +-------+-------+
      |          Source Tensor                    Extracted Slice
      |             .                           +--------------+
      |             .                           |  W0  |  W1   |
      |             .                           |      |       |
      |                                         |  +   |   +   |
      |                                         |  W2  |  W3   |
      |                                         |      |       |
      |                                         |  +   |   +   |
      |                                         |      |       |
      |                                         +-------+------+
      |                                         |  W0  |   W1  |
      |                                         |      |       |
      |                                         |  +   |   +   |
      |                                         |  W2     W3   |
      |                                         |      |       |
      |                                         |  +   |   +   |
      |                                         |      |       |
      |                                         +--------------+


    This op is designed to work on logical tensors directly, avoiding the need
    for complex layout reinterpretation or reshaping. For example, the tt.split
    operation only supports splitting along the innermost dimension,
    and requires that the resulting innermost dimension provide 2 elements per thread,
    distributed across registers. In contrast, extract_slice op imposes no constraints
    on the extraction dimension or the size of dimensions.

    Example 1:

    ```mlir
    #blocked = #ttg.blocked<{sizePerThread = [1, 8],
        threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [0, 1]}>
    #blocked1 = #ttg.blocked<{sizePerThread = [1, 8],
        threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [0, 1]}>
    %1 = ttg.convert_layout %0 : tensor<128x128xf16, #blocked>
        -> tensor<128x128xf16, #blocked1>
    // create a slice of base tensor %1 with static offsets
    %2 = amdg.extract_slice %0 [0, 0] :
      tensor<128x128xf16, #blocked1> to tensor<128x32xf16, #blocked1>
    ```

    Example 1 shows how "extract_slice" operation may be used. In this example a
    new slice of 128x32 is created. "extract_slice" works on tensors
    where the desired slice has the same layout on a CTA tile as the source tensor.
    "%0" cannot be sliced directly as the resulting slice does not satisfy this condition.
    Therefore it needs to be converted to a layout suitable for slicing.
    "#blocked1" layout is appropriate for this as it keeps the
    sizePerThread the same thus keeping coalescing properties the same.
    In order to utilize all threads in a warp, "threadsPerWarp" is set to
    [16,4] for this new layout. This layout conversion carried out before
    using "extract_slice" ensures slicing still uses all threads efficiently. The
    size of the slice is determined by the result type.
    }];

  let arguments = (ins
    AnyRankedTensor:$source,
    DenseI64ArrayAttr:$static_offsets
  );
  let results = (outs AnyRankedTensor:$result);

  let extraClassDeclaration = [{
    std::array<unsigned, 3> getArrayAttrMaxRanks() {
      unsigned rank = getSource().getType().getRank();
      return {rank, rank, rank};
    }
  }];

  let assemblyFormat = [{
    $source $static_offsets attr-dict `:` type($source) `to` type($result)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def ConcatOp : TT_AMDGPU_Op<"concat", [Pure]> {
  let summary = "concat operation";
  let description = [{
    The "concat" operation combines a list of source n-dimensional tensors into a single larger destination tensor.

    All source tensors must have the same shape, element type, and encoding.
    The concatenation dimension is inferred from the source and destination shapes provided by the user.
    For example, two tensors of shape 64x128 can produce a destination shape of 128x128,
    indicating concatenation along dimension 0; or 64x256, indicating concatenation along dimension 1.

    Generally, source tensors passed as op arguments can be arranged into the resulting shape in multiple ways.
    For example, given four tensors of shape 64x64:
      concat s0<64x64>, s1<64x64>, s2<64x64>, s3<64x64> -> <128x128>

    They can be laid out in different configurations within the result tensor:
      1) s0 s1     2) s0 s2
         s2 s3        s1 s3

    From a logical tensor perspective, the source tensors are treated as elements of a tensor of tensors.
    In other words, the 1-D array of input tensors is conceptually reshaped into an n-D grid.
    The semantics of this op assume a row-major order (or its n-D generalization),
    meaning the fastest-varying dimension is filled first, and the slowest-varying dimension is filled last.
    In the example above, this corresponds to layout 1).

    The source and destination tensors must have identical linear layouts at the CTA tile level.
    That is, all base vectors for input dimensions must match, except for the register input dimension.
    The register basis must align on the subset that defines the logical tensor shape of a single CTA tile.

    This ensures that the concatenation is a no-op, meaning no data rearrangement among threads is required
    to assemble the destination tensor with the given shape and layout.
    However, the order of CTA tiles within the layout does not need to match between source and destination layouts.
    It is the responsibility of the op's lowering logic to handle this correctly.

    This op is designed to work on logical tensors directly, avoiding the need for complex layout reinterpretation or reshaping.
    For example, the `tt.join` operation only supports concatenation along the innermost dimension,
    and requires that the resulting innermost dimension provide 2 elements per thread, distributed across registers.
    In contrast, this `concat` op imposes no constraints on the concatenation dimension or the size of dimensions.

    * sources: a list of the input tensors.

    Example 1:

    ```mlir
    #blocked = #ttg.blocked<{sizePerThread = [1, 8],
        threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
    %0 = amdg.concat %arg0, %arg1: tensor<32x64xf32, #blocked>,tensor<32x64xf32, #blocked>,
      -> tensor<64x64xf32, #blocked>
    ```

    Example 2:
    ```mlir
    #src_layout = #ttg.linear<{register=[[0, 1], [0, 2], [0, 8], [0, 16], [0, 64], [64, 0]], lane=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]], warp=[[0, 32], [32, 0]], block=[]}>
    #dst_layout = #ttg.linear<{register=[[0, 1], [0, 2], [0, 8], [0, 16], [0, 64], [0, 128], [64, 0], [128, 0]], lane=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]], warp=[[0, 32], [32, 0]], block=[]}>
    %0 = amdg.concat %arg0, %arg1, %arg2, %arg3 : tensor<128x128xf16, #src_layout>, tensor<128x128xf16, #src_layout>, tensor<128x128xf16, #src_layout>,
                                                    tensor<128x128xf16, #src_layout> -> tensor<256x256xf16, #dst_layout>
    ```

    }];

  let arguments = (ins Variadic<TT_Tensor>:$sources);
  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $sources attr-dict `:` type($sources) `->` type($result)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// CondBarrierOp
//===----------------------------------------------------------------------===//

def CondBarrierOp : TT_AMDGPU_Op<"cond_barrier"> {
  let summary = "Conditionally set barriers to synchronize partial threads in a block";

  let description = [{
      condBarrierOp sets barrier instruction only when the given argument is true.
      This provides a way to synchronize partial threads in a block, deliberately
      diverges the execution sequences. However, user should guarantee all threads
      converge at the end by calling condBarrierOp(true) with the remaining threads.
      Conceptually, this is similar to having an execution barrier inside an if statement.
      This op allows us to avoid blocking the whole block when suitable to help scheduling.
      NB. This doesn't set any memory fence.
  }];

  let arguments = (ins I1:$pred);

  let assemblyFormat = "$pred attr-dict";
}

// The base of a buffer load or store: a scalar global pointer, from which the
// compiler builds a default descriptor, or an explicit buffer descriptor.
def TTAMDG_BufferBase : AnyTypeOf<[TT_Ptr, TritonAMDGPU_BufferDescType]>;

// The scalar offset of a buffer load or store: one i32 for every element, or
// an i32 tensor shaped like the offsets.
def TTAMDG_ScalarOffset : AnyTypeOf<[I32, I32Tensor]>;

//===----------------------------------------------------------------------===//
// MakeBufferDescOp
//===----------------------------------------------------------------------===//

def MakeBufferDescOp : TT_AMDGPU_Op<"make_buffer_desc", [
  Pure,
  TypesMatchWith<"result element type matches the pointee type of base", "base", "result",
                 "::mlir::triton::amdgpu::BufferDescType::get($_self.getContext(), "
                 "::mlir::cast<::mlir::triton::PointerType>($_self).getPointeeType())">,
]> {
  let summary = "Build a buffer resource descriptor";
  let description = [{
    Builds a buffer resource descriptor (V#) from the hardware fields the
    program controls. All operands are scalars, so the descriptor is uniform
    and lives in SGPRs.

    - `base`: the global base address.
    - `num_records`: the number of bytes accessible from `base`, read as an
      unsigned 32-bit value.

    The hardware checks each access, or each 4-byte piece of an access wider
    than 4 bytes, against `num_records`: in bytes from `base`, it is in bounds
    only if `soffset + offset + size <= num_records`.
    Out-of-bounds loads return zero and stores are dropped.

    The remaining descriptor bits (stride, data format, swizzling, thread-ID
    addressing, out-of-bounds mode) are set by the compiler for the target;
    the stride is zero, so accesses are raw (unstructured).
  }];
  let arguments = (ins
    TT_Ptr:$base,
    I32:$num_records
  );
  let results = (outs TritonAMDGPU_BufferDescType:$result);

  let hasVerifier = 1;

  let assemblyFormat = [{
    $base `,` $num_records attr-dict `:` qualified(type($base)) `->` qualified(type($result))
  }];
}

//===----------------------------------------------------------------------===//
// Cooperative atomic memory operations
//===----------------------------------------------------------------------===//

def CooperativeAtomicLoadOp : TT_AMDGPU_Op<"cooperative_atomic_load", [
  AtomicOpInterface,
  FoldTruePredicate,
  AttrSizedOperandSegments,
  SameLoadStoreOperandsAndResultEncoding,
  TypesMatchWith<"result element type matches the pointed type of ptr", "result", "ptr", "$_self", "::mlir::triton::elementTypeMatchesPointee">,
  TypesMatchWith<"result and offsets have the same shape", "result", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"result and mask have the same shape", "result", "mask", "getI1SameShape($_self)",
                 "(cast<CooperativeAtomicLoadOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
  TypesMatchWith<"result and other have the same type", "result", "other", "$_self",
                 "(cast<CooperativeAtomicLoadOp>($_op).getOther() == nullptr) || std::equal_to<>()">
]> {
  let summary = "Cooperatively load naturally aligned 128-byte lines from a scalar base pointer and a tensor offset";
  let description = [{
    Like `amdg.buffer_load`, the operation addresses global memory through a
    scalar base pointer and a tensor of element offsets. A line is a naturally
    aligned, contiguous 128-byte block of global memory. Each naturally aligned
    group of 32, 16, or 8 lanes of a wave32 loads one line atomically, 4, 8, or
    16 bytes per lane. The bytes per lane follow from the offsets layout: the
    register contiguity of each lane, capped at 16 bytes. Consecutive lanes must
    hold consecutive 4, 8, or 16 bytes in the dense row-major order of the
    tensor. Each lane is addressed by its first offset in register order; the
    remaining offsets are assumed to follow contiguously.

    The optional mask must be provably constant over each line. Masked-off
    lines perform no access and return `other`, or undefined values if it is
    absent. Accessed lines must be backed by global memory reachable through a
    bus supporting 128-byte requests, and byte offsets must fit in 32 bits.

    `sem` is `relaxed` or `acquire` and `scope` is the synchronization scope;
    they order the whole operation as for `tt.atomic_load`. The operation may
    synchronize only with other cooperative atomics.
  }];
  let arguments = (ins
    // Like tt.atomic_load, model the load as also writing so that
    // canonicalization and LICM keep polling loads.
    Arg<TT_Ptr, "Global memory scalar base pointer to load from", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
    I32Tensor:$offsets,
    Optional<TT_BoolTensor>:$mask,
    Optional<TT_FpIntTensor>:$other,
    TT_MemSemanticAttr:$sem,
    TT_MemSyncScopeAttr:$scope
  );
  let results = (outs TT_FpIntTensor:$result);
  let assemblyFormat = [{
    $sem `,` $scope `,` $ptr `[` $offsets `]` (`,` $mask^)? (`,` $other^)?
    attr-dict `:` qualified(type($ptr)) `->` type($result)
  }];
  let extraClassDeclaration = [{
    /// Bytes each lane accesses per instruction: 4, 8, or 16.
    unsigned getBytesPerLane();
  }];
  let hasVerifier = 1;
}

def CooperativeAtomicStoreOp : TT_AMDGPU_Op<"cooperative_atomic_store", [
  AtomicOpInterface,
  FoldTruePredicate,
  SameLoadStoreOperandsEncoding,
  TypesMatchWith<"value element type matches the pointed type of ptr", "value", "ptr", "$_self", "::mlir::triton::elementTypeMatchesPointee">,
  TypesMatchWith<"value and offsets have the same shape", "value", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"value and mask have the same shape", "value", "mask", "getI1SameShape($_self)",
                 "(cast<CooperativeAtomicStoreOp>($_op).getMask() == nullptr) || std::equal_to<>()">
]> {
  let summary = "Cooperatively store naturally aligned 128-byte lines to a scalar base pointer and a tensor offset";
  let description = [{
    The addressing, participation and layout requirements match
    `amdg.cooperative_atomic_load`. `sem` is `relaxed` or `release` and
    `scope` is the synchronization scope; they order the whole operation as
    for `tt.atomic_store`.
  }];
  let arguments = (ins
    TT_FpIntTensor:$value,
    Arg<TT_Ptr, "Global memory scalar base pointer to store to", [MemWrite<GlobalMemory>]>:$ptr,
    I32Tensor:$offsets,
    Optional<TT_BoolTensor>:$mask,
    TT_MemSemanticAttr:$sem,
    TT_MemSyncScopeAttr:$scope
  );
  let assemblyFormat = [{
    $sem `,` $scope `,` $value `,` $ptr `[` $offsets `]` (`,` $mask^)?
    attr-dict `:` qualified(type($ptr)) `->` type($value)
  }];
  let extraClassDeclaration = [{
    /// Bytes each lane accesses per instruction: 4, 8, or 16.
    unsigned getBytesPerLane();
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// BufferLoadOp
//===----------------------------------------------------------------------===//

def BufferLoadOp : TT_AMDGPU_Op<"buffer_load", [
  FoldTruePredicate,
  SameLoadStoreOperandsAndResultEncoding,
  AttrSizedOperandSegments,
  BufferOpInterface,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"result element type matches the element type of ptr", "result", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"result and offsets have the same shape", "result", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"result and mask have the same shape", "result", "mask", "getI1SameShape($_self)",
                 "(cast<BufferLoadOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
  TypesMatchWith<"result and other have the same type", "result", "other", "$_self",
                 "(cast<BufferLoadOp>($_op).getOther() == nullptr) || std::equal_to<>()">,
]>{
    let summary = "Load from a scalar base pointer and a tensor offset";
    let description = [{
      AMD Buffer load operation. Buffer store is similar to
      a normal store but it accesses global memory via a scalar base pointer
      and a tensor of offsets instead of a tensor of pointers. The other fields
      are similar to a normal load, i.e., the `mask` is a boolean vector that
      determines if a given element should be read from memory, and `other` is the
      element that should be returned on lane `i` when `mask[i] == 0`.
      Stride is the distance between the beginning of contiguous memory chunks.
      When performing a load of a block, the `stride` is the address difference between
      the first elements of each row in bytes. Compiler tries to obtain the `stride`
      when it converts to the buffer ops because it is important for optimizing
      the cache memory access.
      Contiguity is the maximum number of elements that can be loaded in a single vector
      with the given layout and mask.
      This allows to use buffer_load even if the alignment cannot be proven based on IR.

      `ptr` and `soffset` are described in BufferOpInterface.
      `scope` makes the loaded data visible at that scope (it is not atomic
      and orders nothing).
    }];
    let arguments = (ins
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to load from", [MemRead<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<I32>:$stride,
      OptionalAttr<AnyAttr>:$cachePolicy,
      Optional<TT_BoolTensor>:$mask,
      Optional<TT_Tensor>:$other,
      DefaultValuedAttr<I32Attr, "1">:$contiguity,
      Optional<TTAMDG_ScalarOffset>:$soffset,
      OptionalAttr<TT_MemSyncScopeAttr>:$scope
    );
    let results = (outs TT_Tensor:$result);

    let hasVerifier = 1;

    let assemblyFormat = [{
      $ptr `[` $offsets `]` (`,` $mask^)? (`,` $other^)?
      (`stride` `=` $stride^)? (`soffset` `=` $soffset^ `:` type($soffset))?
      attr-dict `:` qualified(type($ptr)) `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// BufferLoadToLocalOp
//===----------------------------------------------------------------------===//

def BufferLoadToLocalOp : TT_AMDGPU_Op<"buffer_load_to_local", [
  FoldTruePredicate,
  GlobalToLocalCopyTrait,
  AttrSizedOperandSegments,
  BufferOpInterface,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"dest element type matches the element type of ptr", "dest", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"infer mask shape from offsets",
                 "offsets", "mask", "getI1SameShape($_self)",
                 "(cast<BufferLoadToLocalOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
  TypesMatchWith<"other matches shape and layout of offsets and the element type matches the element type of ptr",
                 "offsets", "other", "cast<TensorType>($_self).clone(::mlir::triton::amdgpu::getBufferElementType($ptr.getType()))",
                 "(cast<BufferLoadToLocalOp>($_op).getOther() == nullptr) || std::equal_to<>()">,
]>{
    let summary = "Load from a scalar base pointer and a tensor offset to shared memory";
    let description = [{
      AMD Buffer load operation. Similar to amdg.buffer_load op but directly
      writes to shared memory instead of into registers.
      Contiguity is the maximum number of elements that can be loaded in a single vector with the given layout and mask.
      This allows to use buffer_load_to_local even if the alignment cannot be proven based on IR.

      `ptr` and `soffset` are described in BufferOpInterface; an
      out-of-bounds element writes zero to `dest`. `scope` makes the loaded
      data visible at that scope.
    }];
    let arguments = (ins
      Arg<TTG_MemDescType, "Shared memory slice to write to", GenericSharedWrite>:$dest,
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to load from", [MemRead<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<TT_BoolTensor>:$mask,
      Optional<TT_Tensor>:$other,
      Optional<I32>:$stride,
      OptionalAttr<AnyAttr>:$cachePolicy,
      DefaultValuedAttr<I32Attr, "1">:$contiguity,
      Optional<I32>:$soffset,
      OptionalAttr<TT_MemSyncScopeAttr>:$scope
    );
    let results = (outs TTG_AsyncToken:$token);

    let hasVerifier = 1;

    let assemblyFormat = [{
      $ptr `[` $offsets `]` (`mask` `=` $mask^)? (`other` `=` $other^)? (`stride` `=` $stride^)?
      (`soffset` `=` $soffset^)?
      oilist(`cachePolicy` `=` $cachePolicy) `into` $dest
      attr-dict `:` qualified(type($ptr)) `[` type($offsets) `]` type($other) `->` type($dest)
    }];
}

//===----------------------------------------------------------------------===//
// BufferAtomicRMWOp
//===----------------------------------------------------------------------===//

def BufferAtomicRMWOp : TT_AMDGPU_Op<"buffer_atomic_rmw", [
  AtomicOpInterface,
  FoldTruePredicate,
  AttrSizedOperandSegments,
  SameLoadStoreOperandsAndResultEncoding,
  BufferOpInterface,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"result element type matches the value type", "result", "value", "$_self">,
  TypesMatchWith<"result element type matches the element type of buffer base", "result", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"result and offsets have the same shape", "result", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"result and mask have the same shape", "result", "mask", "getI1SameShape($_self)",
                 "(cast<BufferAtomicRMWOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
  TypesMatchWith<"value element type matches the element type of buffer base", "value", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"value and offsets have the same shape", "value", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"value and mask have the same shape", "value", "mask", "getI1SameShape($_self)",
                 "(cast<BufferAtomicRMWOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
]>{
    let summary = "Atomic RMW op which reads, modifies, and writes to a scalar base pointer and a tensor offset";
    let description = [{
        AMD Buffer atomic RMW operation. Buffer atomics are similar to normal atomics, but access global memory via a
        scalar base pointer or buffer descriptor and a tensor of offsets instead of a tensor of pointers.
        Addressing and descriptor bounds follow BufferOpInterface; soffset counts elements.
        Similar to other buffer ops, the `mask` is a boolean vector that determines if a given element should be processed with
        the atomic RMW op. Elements with `mask[i] == 0` are dropped (i.e., the atomic is not executed).
        Similar to TT_AtomicRMWOp: Buffer atomic RMW ops load data at $ptr, do $rmw_op with $val, and store result to $ptr with
        the specified memory semantics and scope. Atomic RMW ops return the pre-op value if used, otherwise the value is implicitly dropped.
        Stride is the distance between the beginning of contiguous memory chunks. When performing a RMW, the `stride` is
        the address difference between the first elements of each row in bytes. Compiler tries to obtain the `stride`
        when it converts to the buffer ops because it is important for optimizing the cache memory access.
    }];
    let arguments = (ins
      TT_AtomicRMWAttr:$atomic_rmw_op,
      Arg<TTAMDG_BufferBase, "Global memory pointer or buffer descriptor", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      TT_Tensor:$value,
      Optional<I32>:$stride,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope,
      Optional<TT_BoolTensor>:$mask,
      Optional<TTAMDG_ScalarOffset>:$soffset
    );
    let results = (outs TT_Tensor:$result);

    let hasVerifier = 1;

    let assemblyFormat = [{
        $atomic_rmw_op `,` $sem `,` $scope `,` $value `,` $ptr `[` $offsets `]` (`,` $mask^)?
        (`stride` `=` $stride^)? (`soffset` `=` $soffset^ `:` type($soffset))?
        attr-dict `:` qualified(type($ptr)) `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// BufferAtomicCASOp
//===----------------------------------------------------------------------===//
def BufferAtomicCASOp : TT_AMDGPU_Op<"buffer_atomic_cas", [
  AtomicOpInterface,
  AttrSizedOperandSegments,
  SameLoadStoreOperandsAndResultEncoding,
  BufferOpInterface,
  TypesMatchWith<"result element type matches the val type", "result", "val", "$_self">,
  TypesMatchWith<"result element type matches the cmp type", "result", "cmp", "$_self">,
  TypesMatchWith<"result element type matches the element type of buffer base", "result", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"result and offsets have the same shape", "result", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"val and offsets have the same shape", "val", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"val and cmp have the same shape", "val", "cmp", "$_self">,
]>{
    let summary = "Atomic CAS op which does compare-exchange to a scalar base pointer and a tensor offset";
    let description = [{
        AMD Buffer Atomic CAS operation. Buffer atomics are similar to normal atomics, but access global memory via a
        scalar base pointer or buffer descriptor and a tensor of offsets instead of a tensor of pointers.
        Addressing and descriptor bounds follow BufferOpInterface; soffset counts elements.
        Similar to TT_AtomicCASOp: Buffer atomic CAS op loads data at $ptr, and stores $val to $ptr atomically if value at $ptr equals $cmp, with
        the specified memory semantics and scope. Atomic CAS ops return the pre-op value if used, otherwise the value is implicitly dropped.
        Stride is the distance between the beginning of contiguous memory chunks. When performing a CAS, the `stride` is
        the address difference between the first elements of each row in bytes. Compiler tries to obtain the `stride`
        when it converts to the buffer ops because it is important for optimizing the cache memory access.
    }];
    let arguments = (ins
      Arg<TTAMDG_BufferBase, "Global memory pointer or buffer descriptor", [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      TT_Tensor:$cmp,
      TT_Tensor:$val,
      Optional<I32>:$stride,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope,
      Optional<TTAMDG_ScalarOffset>:$soffset
    );
    let results = (outs TT_Tensor:$result);

    let hasVerifier = 1;

    let assemblyFormat = [{
        $sem `,` $scope `,` $cmp `,` $val `,` $ptr `[` $offsets `]`
        (`stride` `=` $stride^)? (`soffset` `=` $soffset^ `:` type($soffset))?
        attr-dict `:` qualified(type($ptr)) `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// BufferStoreOp
//===----------------------------------------------------------------------===//

def BufferStoreOp : TT_AMDGPU_Op<"buffer_store", [
  FoldTruePredicate,
  AttrSizedOperandSegments,
  SameLoadStoreOperandsEncoding,
  BufferOpInterface,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  TypesMatchWith<"value element type matches the element type of ptr", "value", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"value and offsets have the same shape", "value", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"value and mask have the same shape", "value", "mask", "getI1SameShape($_self)",
                 "(cast<BufferStoreOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
]>{
    let summary = "Store into scalar base pointer and a tensor offset";
    let description = [{
      AMD Buffer store operation. Buffer store is similar to
      normal store but it accesses global memory via a scalar base pointer
      and a tensor of offsets instead of a tensor of pointers. The other fields
      are similar to a normal store , i.e., the `mask` is a boolean vector that
      determines if a given element should be written to memory, and `value` is the
      tensor of elements that should be written on lane `i` when `mask[i] == 1`.
      Stride is the distance between the beginning of contiguous memory chunks.
      When performing a block store, the `stride` is the address difference between
      the first elements of each row in bytes. Compiler tries to obtain the `stride`
      when it converts to the buffer ops because it is important for optimizing
      the cache memory access.
      Contiguity is the maximum number of elements that can be loaded in a single vector
      with the given layout and mask.
      This allows to use buffer_store even if the alignment cannot be proven based on IR.

      `ptr` and `soffset` are described in BufferOpInterface; an
      out-of-bounds element is dropped. `scope` makes the stored data available at
      that scope (it is not atomic and orders nothing).
    }];
    let arguments = (ins
      TT_Tensor:$value,
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to write to", [MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<I32>:$stride,
      OptionalAttr<AnyAttr>:$cachePolicy,
      Optional<TT_BoolTensor>:$mask,
      DefaultValuedAttr<I32Attr, "1">:$contiguity,
      Optional<TTAMDG_ScalarOffset>:$soffset,
      OptionalAttr<TT_MemSyncScopeAttr>:$scope
    );

    let hasVerifier = 1;

    let assemblyFormat = [{
      $value `,` $ptr `[` $offsets `]` (`,` $mask^)?
      (`stride` `=` $stride^)? (`soffset` `=` $soffset^ `:` type($soffset))?
      attr-dict `:` qualified(type($ptr)) `->` type($value)
    }];
}

//===----------------------------------------------------------------------===//
// BufferAtomicLoadOp
//===----------------------------------------------------------------------===//

def BufferAtomicLoadOp : TT_AMDGPU_Op<"buffer_atomic_load", [
  FoldTruePredicate,
  AttrSizedOperandSegments,
  SameLoadStoreOperandsAndResultEncoding,
  AtomicOpInterface,
  TypesMatchWith<"result element type matches the element type of ptr", "result", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"result and offsets have the same shape", "result", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"result and mask have the same shape", "result", "mask", "getI1SameShape($_self)",
                 "(cast<BufferAtomicLoadOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
]>{
    let summary = "Atomically load from a buffer";
    let description = [{
      The buffer counterpart of `tt.atomic_load`: each element is loaded
      atomically, as a relaxed or acquire load at `scope`. Addressing and
      bounds follow `amdg.buffer_load` (`ptr` is a scalar pointer or a buffer
      descriptor; `offsets` and `soffset` count elements). Masked-off and
      out-of-bounds elements read zero. The load is never removed, merged or
      hoisted, so it can poll a flag.
    }];
    let arguments = (ins
      // Like tt.atomic_load, model the load as also writing so that
      // canonicalization and LICM keep polling loads.
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to load from",
          [MemRead<GlobalMemory>, MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<TT_BoolTensor>:$mask,
      Optional<TTAMDG_ScalarOffset>:$soffset,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope
    );
    let results = (outs TT_Tensor:$result);

    let hasVerifier = 1;

    let assemblyFormat = [{
      $sem `,` $scope `,` $ptr `[` $offsets `]` (`,` $mask^)? (`soffset` `=` $soffset^ `:` type($soffset))?
      attr-dict `:` qualified(type($ptr)) `->` type($result)
    }];
}

//===----------------------------------------------------------------------===//
// BufferAtomicStoreOp
//===----------------------------------------------------------------------===//

def BufferAtomicStoreOp : TT_AMDGPU_Op<"buffer_atomic_store", [
  FoldTruePredicate,
  AttrSizedOperandSegments,
  SameLoadStoreOperandsEncoding,
  AtomicOpInterface,
  TypesMatchWith<"value element type matches the element type of ptr", "value", "ptr", "$_self", "::mlir::triton::amdgpu::elementTypeMatchesBufferBase">,
  TypesMatchWith<"value and offsets have the same shape", "value", "offsets", "getI32SameShape($_self)">,
  TypesMatchWith<"value and mask have the same shape", "value", "mask", "getI1SameShape($_self)",
                 "(cast<BufferAtomicStoreOp>($_op).getMask() == nullptr) || std::equal_to<>()">,
]>{
    let summary = "Atomically store to a buffer";
    let description = [{
      The buffer counterpart of `tt.atomic_store`: each element is stored
      atomically, as a relaxed or release store at `scope`. Addressing and
      bounds follow `amdg.buffer_store`; masked-off and out-of-bounds elements
      are dropped.
    }];
    let arguments = (ins
      TT_Tensor:$value,
      Arg<TTAMDG_BufferBase, "Global memory scalar base pointer or buffer descriptor to store to",
          [MemWrite<GlobalMemory>]>:$ptr,
      I32Tensor:$offsets,
      Optional<TT_BoolTensor>:$mask,
      Optional<TTAMDG_ScalarOffset>:$soffset,
      TT_MemSemanticAttr:$sem,
      TT_MemSyncScopeAttr:$scope
    );

    let hasVerifier = 1;

    let assemblyFormat = [{
      $sem `,` $scope `,` $value `,` $ptr `[` $offsets `]` (`,` $mask^)? (`soffset` `=` $soffset^ `:` type($soffset))?
      attr-dict `:` qualified(type($ptr)) `->` type($value)
    }];
}

//===----------------------------------------------------------------------===//
// MaskedLoadOp
//===----------------------------------------------------------------------===//
def MaskedLoadOp : TT_AMDGPU_Op<"masked_load", []> {
  let summary = "Masked load operation";
  let description = [{
    Load operation with masking and multicast support. If the mask is true, loads from the given pointer. Works with LLVM types as a utility op for making LLVM conversion easier.
    On architectures supporting multicast, the `multicastMask`specifies which CTAs in the cluster request the same data. This allows the hardware to efficiently broadcast the
    data to multiple CTAs in the cluster.
  }];
  let arguments = (ins
    LLVM_AnyPointer:$ptr,
    I1:$mask,
    LLVM_Type:$falseVal,
    Optional<I32>:$multicastMask,
    DefaultValuedAttr<TT_CacheModifierAttr, "::mlir::triton::CacheModifier::NONE">:$cache,
    DefaultValuedAttr<BoolAttr, "false">:$isVolatile,
    DefaultValuedAttr<BoolAttr, "false">:$forceNoAlias
  );

  let results = (outs LLVM_Type:$result);

  let assemblyFormat = [{
    $ptr `,` $mask `,` $falseVal (`,` $multicastMask^)?
    oilist(`cacheModifier` `=` $cache)
    (`volatile` $isVolatile^)?
    (`forceNoAlias` $forceNoAlias^)?
    attr-dict `:` functional-type(operands, results)
  }];
}

//===----------------------------------------------------------------------===//
// MaskedStoreOp
//===----------------------------------------------------------------------===//
def MaskedStoreOp : TT_AMDGPU_Op<"masked_store", []> {
  let summary = "Masked Store operation";
  let description = [{
    Store operation with masking support. If the mask is true, Store from the given pointer. Works with LLVM types as a utility op for making LLVM conversion easier.
  }];
  let arguments = (ins
    LLVM_AnyPointer:$ptr,
    LLVM_Type:$value,
    I1:$mask,
    DefaultValuedAttr<TT_CacheModifierAttr, "::mlir::triton::CacheModifier::NONE">:$cache,
    DefaultValuedAttr<BoolAttr, "false">:$forceNoAlias
  );

  let assemblyFormat = [{
    $ptr `,` $value `,` $mask
    oilist(`cacheModifier` `=` $cache)
    (`forceNoAlias` $forceNoAlias^)?
    attr-dict `:` type(operands)
  }];
}

//===----------------------------------------------------------------------===//
// ScaledUpcastFp4Op
//===----------------------------------------------------------------------===//

def ScaledUpcastFp4Op : TT_AMDGPU_Op<"scaled_upcast_fp4", [Pure, EfficientLayoutOpInterface, DeclareOpInterfaceMethods<CastFpOpInterface>]> {
  let summary = "Upcast fp4 and then multiply scale";

  let description = [{
    Upcast fp4 (e2m1) values packed as i8 values and multiply with the given
    E8M0 scale encoded as BF16. This maps to `v_cvt_scalef32_*` intrinsics
    on the AMD CDNA4 architecture.

    The lower 4 bits of the i8s represent the first fp4 element, and the upper
    4 bits the second fp4 element.

    The `axis` attribute specifies the axis along which the fp4 elements are
    packed.

    The result encoding is always a layout constraint: the conversion consumes
    register-consecutive groups along `axis`, so layout conversion will not
    rewrite this op.
  }];

  let arguments = (ins
    RankedTensorOf<[I8, TT_FP4E2M1x2]>:$input,
    RankedTensorOf<[BF16, I8, F8E8M0FNU]>:$scale,
    I32Attr:$axis);
  let results = (outs RankedTensorOf<[AnyTypeOf<[F16, BF16]>]>:$output);

  let builders = [
      OpBuilder<(ins "Value":$input, "Value":$scale, "Type":$elemType, "int32_t":$axis), [{
        auto inputTy = cast<RankedTensorType>(input.getType());
        auto resultTy = mlir::triton::gpu::inferFp4ToFpResultType(
            inputTy, elemType, axis, $_state.location);
        assert(succeeded(resultTy));
        build($_builder, $_state, *resultTy, input, scale, axis);
      }]>
  ];

  let assemblyFormat = [{
    $input `scale` $scale attr-dict
        `:` type($input) `,` type($scale) `->` type($output)
  }];

  let extraClassDeclaration = [{
    bool getEfficientLayout() { return true; }

    static std::optional<mlir::triton::LinearLayout>
    computeScaleLayout(const mlir::triton::LinearLayout &outputLayout,
                       int64_t axis, int64_t elementsPerScale);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScaledUpcastFp8Op
//===----------------------------------------------------------------------===//

def ScaledUpcastFp8Op : TT_AMDGPU_Op<"scaled_upcast_fp8", [
    Pure,
    Elementwise,
    SameOperandsAndResultShape,
    SameOperandsAndResultEncoding,
    EfficientLayoutOpInterface,
    DeclareOpInterfaceMethods<CastFpOpInterface>]> {
  let summary = "Upcast Fp8 and then multiply scale";

  let description = [{
    Upcast fp8 (e4m3/e5m2) values and multiply with the given E8M0 scale
    encoded as BF16. This maps to `v_cvt_scalef32_*` intrinsics
    on the AMD CDNA4 architecture.

    The result encoding is always a layout constraint: the conversion consumes
    register-consecutive groups, so layout conversion will not rewrite this op.
  }];

  let arguments = (ins
    RankedTensorOf<[AnyTypeOf<[F8E4M3FN, F8E5M2]>]>:$input,
    RankedTensorOf<[AnyTypeOf<[BF16, I8, F8E8M0FNU]>]>:$scale);
  let results = (outs RankedTensorOf<[AnyTypeOf<[F16, BF16]>]>:$output);

  let extraClassDeclaration = [{
    bool getEfficientLayout() { return true; }
  }];

  let assemblyFormat = [{
    $input `scale` $scale attr-dict
        `:` type($input) `,` type($scale) `->` type($output)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScaledDowncastFp4Op
//===----------------------------------------------------------------------===//

def ScaledDowncastFp4Op : TT_AMDGPU_Op<"scaled_downcast_fp4", [
    Pure,
    DeclareOpInterfaceMethods<CastFpOpInterface>]> {
  let summary = "Scale and downcast floating-point values to packed FP4";

  let description = [{
    Divide FP16, BF16, or FP32 values by an E8M0 scale and convert them to
    packed e2m1 values. The result packs two consecutive fp4 values per i8
    along `axis`: the element at even position provides the low nibble and the
    following element the high nibble, so the result extent along `axis` is
    half the input extent (the inverse of `scaled_upcast_fp4`).

    The `axis` attribute identifies the dimension along which the fp4 elements
    are packed and along which scales are shared. Each raw E8M0 i8 scale covers
    a block of consecutive fp4 values along `axis`, so both values of a packed
    byte always share one scale (unlike :func:`scaled_upcast_fp4`, which also
    accepts one scale per fp4 value). Each block must cover a multiple of 8 fp4
    values (4 packed bytes) on CDNA5, or 2 fp4 values (1 packed byte) on CDNA4.

    This will be hardware accelerated on architectures supporting
    `v_cvt_scalef32_pk_*` instructions (e.g. CDNA4 and CDNA5).
  }];

  let arguments = (ins
    RankedTensorOf<[F16, BF16, F32]>:$input,
    RankedTensorOf<[I8, F8E8M0FNU]>:$scale,
    I32Attr:$axis);
  let results = (outs RankedTensorOf<[I8, TT_FP4E2M1x2]>:$output);

  let builders = [
      OpBuilder<(ins "Value":$input, "Value":$scale, "int32_t":$axis), [{
        auto inputTy = cast<RankedTensorType>(input.getType());
        auto resultTy = mlir::triton::gpu::inferFpToFp4ResultType(
            inputTy, axis, $_state.location);
        assert(succeeded(resultTy));
        build($_builder, $_state, *resultTy, input, scale, axis);
      }]>
  ];

  let assemblyFormat = [{
    $input `scale` $scale attr-dict
        `:` type($input) `,` type($scale) `->` type($output)
  }];

  let extraClassDeclaration = [{
    static std::optional<mlir::triton::LinearLayout>
    computeScaleLayout(const mlir::triton::LinearLayout &outputLayout,
                       int64_t axis, int64_t pairsPerScale);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScaledDowncastFp8Op
//===----------------------------------------------------------------------===//

def ScaledDowncastFp8Op : TT_AMDGPU_Op<"scaled_downcast_fp8", [
    Pure,
    DeclareOpInterfaceMethods<CastFpOpInterface>]> {
  let summary = "Scale and downcast floating-point values to fp8";

  let description = [{
    Divide FP16, BF16, or FP32 values by an E8M0 scale and convert them to
    fp8 (e4m3) or bf8 (e5m2) values. This is the elementwise inverse of
    `scaled_upcast_fp8`: input and result share the same shape and encoding,
    and each fp8 result occupies its own byte (no packing).

    The `axis` attribute identifies the dimension along which scales are
    shared. The scale must be compact along `axis`: one raw E8M0 i8 payload
    covers multiple consecutive output elements along that axis (unlike
    :func:`scaled_upcast_fp8`, expanded scales with one scale per output element
    are not supported). Each scale block along `axis` must cover a multiple of 8
    output elements on CDNA5, or 2 on CDNA4.

    This will be hardware accelerated on architectures supporting
    `v_cvt_scalef32_pk_{fp8,bf8}_*` instructions (e.g. CDNA4 and CDNA5).
  }];

  let arguments = (ins
    RankedTensorOf<[F16, BF16, F32]>:$input,
    RankedTensorOf<[I8, F8E8M0FNU]>:$scale,
    I32Attr:$axis);
  let results = (outs RankedTensorOf<[AnyTypeOf<[F8E4M3FN, F8E5M2]>]>:$output);

  let builders = [
      OpBuilder<(ins "Value":$input, "Value":$scale, "Type":$elemType,
                     "int32_t":$axis), [{
        auto inputTy = cast<RankedTensorType>(input.getType());
        auto resultTy = inputTy.clone(elemType);
        build($_builder, $_state, resultTy, input, scale, axis);
      }]>
  ];

  let assemblyFormat = [{
    $input `scale` $scale attr-dict
        `:` type($input) `,` type($scale) `->` type($output)
  }];

  let extraClassDeclaration = [{
    static std::optional<mlir::triton::LinearLayout>
    computeScaleLayout(const mlir::triton::LinearLayout &outputLayout,
                       int64_t axis, int64_t elementsPerScale);
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// InThreadTransposeOp
//===----------------------------------------------------------------------===//

def InThreadTransposeOp : TT_AMDGPU_Op<"in_thread_transpose", [Pure]> {
  let summary = "Perform transpose of register values belonging to each threads";

  let hasVerifier = 1;

  let description = [{
    This operation performs a layout transpose over values in registers per thread.
    Specifically, given the input layout's blocked layout, it transposes the two last dimensions(rank-1 and rank-2)
    along the register dimension of the underlying linear layout.

    Conversion example:
    * input layout: blocked layout with sizePerThread=[2, 2], order=[0, 1]. It's linear layout register bases = [[1, 0], [2, 0], [0, 1], [0, 2]]
    * output layout: same thread and warp bases as in input, register bases = [[0, 1], [0, 2], [1, 0], [2, 0]]

    This operation enables efficient coalesced loading from HBM with following vectorized writing to shared memory
    in cases when HBM and shared memory order differ and target AMD hardware does not natively support this transposition.
    This is a specific variant of ttg.convert_layout and will be converted to ttg.convert_layout when lowering to llvm.
    We do not want this conversion to be optimized out, because we need to explicitly materialize instructions
    to transpose within each thread after loading from HBM and before writing to shared memory.
  }];

  let arguments = (ins TT_Tensor:$src);

  let results = (outs TT_Tensor:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";

  let extraClassDeclaration = [{
    static mlir::triton::LinearLayout deduceOutputLayout(mlir::ArrayRef<int64_t> shape,
                                 mlir::triton::gpu::BlockedEncodingAttr srcEncoding);
  }];
}

//===----------------------------------------------------------------------===//
// LocalLoadPackedTransposedOp
//===----------------------------------------------------------------------===//

def LocalLoadPackedTransposedOp : TT_AMDGPU_Op<"local_load_packed_transposed", [LocalLoadTrait]> {
    let summary = "Load a transposed packed tensor from shared memory into a distributed tensor";
    let description = [{
      Requires a M/N packed and M/N contiguous tensor in shared memory and will yield a K packed K contiguous tensor in registers.
      The packing change will change the shape of the tensor by doubling the M/N dimension and halving the K dimension.
      For example if A is 16x64 in shared memory, the result of this operation will be 32x32.
    }];
  let arguments = (ins
    Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
    Optional<TTG_AsyncToken>:$token
  );
  let results = (outs TT_Tensor:$result);

  let builders = [
      OpBuilder<(ins "Type":$retType, "Value":$src),
      [{
      build($_builder, $_state, retType, src, /*token=*/static_cast<mlir::Value>(nullptr));
      }]>];

  // Use qualified() otherwise "!ttg.memdesc<X>" is printed as "<X>".
  let assemblyFormat = [{$src (`token` $token^)? attr-dict `:` qualified(type($src)) `->` type($result)}];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncCopyLocalToGlobalOp
//===----------------------------------------------------------------------===//

def AsyncCopyLocalToGlobalOp : TT_AMDGPU_Op<"async_copy_local_to_global", [
  FoldTruePredicate,
  DeclareOpInterfaceMethods<PredicatedOpInterface>,
  OptionalTypesMatchWith<"infer mask type from dst type",
                 "dst", "mask", "getI1SameShape($_self)">,
]> {
  let summary = "copy data from local memory to global memory asynchronously";

  let hasVerifier = 1;
  let description = [{
    This operation copies data from local memory to global memory asynchronously.
    This is analogue to tt.store except the data are copied from local memory pointed
    to by the memory descriptor instead of a distributed tensor.
    Contiguity is the maximum number of elements that can be stored in a single vector with
    the given layout and mask.
    This allows op to use async_copy_local_to_global even if the alignment cannot be proven based on IR.
    `scope` makes the stored data available at that scope (it is not atomic and
    orders nothing).
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
    Arg<TT_PtrTensor, "", [MemWrite<GlobalMemory>]>:$dst,
    Optional<I1Tensor>:$mask,
    OptionalAttr<AnyAttr>:$cachePolicy,
    DefaultValuedAttr<I32Attr, "1">:$contiguity,
    OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );

  let results = (outs TTG_AsyncToken:$token);

  let assemblyFormat = [{
    $src `,` $dst (`mask` $mask^)?
    oilist(`cachePolicy` `=` $cachePolicy)
    attr-dict `:` qualified(type($src)) `->` type($dst)
  }];
}

//===----------------------------------------------------------------------===//
// AsyncTDMCopyGlobalToLocalOp
//===----------------------------------------------------------------------===//

def AsyncTDMCopyGlobalToLocalOp : TT_AMDGPU_Op<"async_tdm_copy_global_to_local", [
    GlobalToLocalCopyTrait,
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    DeclareOpInterfaceMethods<TDMOpInterface>]> {
  let summary = "Copy data based on descriptor from global memory to local memory asynchronously";

  let description = [{
    This operation copies data from global memory to local memory
    asynchronously. This is analogue to tt.load except the data are copied to
    local memory pointed by `result` instead of a distributed tensor. The data
    copied depends on the global memory pointed to by `desc`. This operation
    does not support shared memory swizzling.

    The descriptor must be positioned beforehand by amdg.update_tensor_descriptor
    (global offset, bounds, pred); this op applies only the per-warp distribution
    and inherits `pred` from the descriptor.
    The operation can also take an optional 64bit LDS barrier address, in which case
    it sends an "LDS atomic arrive" to signal its completion.

    `warp_used_hint` is an optional i32 bitmask performance hint for
    partial TDM copy: bit `n` (LSB = warp 0) means warp `n` carries a
    real descriptor; bits above `num_warps - 1` must be zero. Same data
    lands in shared memory either way: `K = popcount(hint)` active warps
    cover the block, while inactive warps still issue the TDM instruction.
    Without a barrier, inactive warps use a null descriptor (`pred = 0`).
    With a barrier, they retain the descriptor's predicate and use a NOP
    descriptor (`tile_dim0 = 0`, workgroup mask cleared), so they copy no
    data but still arrive at the barrier when the predicate is enabled.

    For "all warps participate", omit the attribute (preferred) or pass
    a full bitmask `K = num_warps`; an explicit `warp_used_hint = 0` is
    rejected by the verifier.

    Restriction: the hint must be *axis-aligned*.  Pin some warpId bit
    positions to fixed values and leave the others free; the active
    warps are exactly those with the pinned bits set accordingly.
    K = `popcount(hint)` is therefore a power of two (= 2^(number of
    free bits)).  Legal: `0x0F` (warps 0..3), `0xF0` (warps 4..7),
    `0x55` / `0xAA` / `0xCC` (stride-by-`2^j`).  Rejected: non
    axis-aligned patterns like `0x69` or `0x1B`.

    Why this shape: power-of-two K keeps the per-warp tile recalc
    (`block / K`) integer-clean, and the bit-pinning shape lets the
    per-warp offset and active-mask predicate fall out of the same
    `getFreeVariableMasks` LL machinery the no-hint path uses.

    PartitionedSharedEncoding additionally requires `K = popcount(hint)`
    to be a multiple of `numLogicalPieces` (the hinted path doesn't
    support multi-instruction slicing).
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops; they can't be combined with a
    non-default `cache` modifier, which implies its own scope.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
    Arg<TTG_MemDescType, "", GenericSharedWrite>:$result,
    Arg<Optional<TTG_MemDescType>, "", BarrierSharedWrite>:$barrier,
    DefaultValuedAttr<TT_CacheModifierAttr, "triton::CacheModifier::NONE">:$cache,
    OptionalAttr<I32Attr>:$warp_used_hint,
    OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
    OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );

  let results = (outs TTG_AsyncToken:$token);

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$result), [{
      return build($_builder, $_state, desc, result,
                   /*barrier=*/static_cast<mlir::Value>(nullptr),
                   /*cache=*/triton::CacheModifier::NONE,
                   /*warp_used_hint=*/IntegerAttr(),
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>,
    OpBuilder<(ins "Value":$desc, "Value":$result, "Value":$barrier), [{
      return build($_builder, $_state, desc, result, barrier,
                   /*cache=*/triton::CacheModifier::NONE,
                   /*warp_used_hint=*/IntegerAttr(),
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>
  ];

  let assemblyFormat = [{
    $desc `into` $result (`,` `barrier` `=` $barrier^)?
    attr-dict `:` qualified(type($desc)) (`,` qualified(type($barrier))^)? `->` qualified(type($result))
  }];

  let hasVerifier = 1;
}

def AsyncTDMFusedCopyGlobalToLocalOp : TT_AMDGPU_Op<"async_tdm_fused_copy_global_to_local", [
    GlobalToLocalCopyTrait,
    SameVariadicOperandSize]> {
  let summary = "Fuse multiple TDM global-to-local copies into one async operation";

  let description = [{
    This operation represents an explicit 2-4 member fused TDM load.  Each
    member provides a tensor descriptor, destination shared-memory descriptor,
    and `warp_used_hint`.  Member hints must be legal and pairwise disjoint.
    Descriptors carry tile position and predicate state; destinations remain
    op-level operands.
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops; they can't be combined with a
    non-default `cache` modifier, which implies its own scope.
  }];

  let arguments = (ins
    Arg<Variadic<TT_TensorDescType>, "", [MemRead<GlobalMemory>]>:$descs,
    Arg<Variadic<TTG_MemDescType>, "", GenericSharedWrite>:$dests,
    DenseI32ArrayAttr:$warp_used_hints,
    DefaultValuedAttr<TT_CacheModifierAttr, "triton::CacheModifier::NONE">:$cache,
    OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
    OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );

  let results = (outs TTG_AsyncToken:$token);

  let assemblyFormat = [{
    $descs `into` $dests attr-dict `:` qualified(type($descs)) `->` qualified(type($dests))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMCopyLocalToGlobalOp
//===----------------------------------------------------------------------===//

def AsyncTDMCopyLocalToGlobalOp : TT_AMDGPU_Op<"async_tdm_copy_local_to_global", [
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    DeclareOpInterfaceMethods<TDMOpInterface>]> {
  let summary = "Copy data based on descriptor from local memory to global memory asynchronously";

  let description = [{
    This operation copies data from local memory to global memory
    asynchronously. This is analogue to tt.store except the data are copied from
    local memory pointed by `src` instead of a distributed tensor. The copy
    destination depends on the global memory pointed to by `desc`. This
    operation does not support shared memory padding or swizzling.

    The descriptor must be positioned beforehand by
    amdg.update_tensor_descriptor; this op applies only the per-warp distribution.
    The operation can also take an optional 64bit LDS barrier address, in which case
    it sends an "LDS atomic arrive" to signal its completion.
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops; they can't be combined with a
    non-default `cache` modifier, which implies its own scope.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemWrite<GlobalMemory>]>:$desc,
    Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
    Arg<Optional<TTG_MemDescType>, "", BarrierSharedWrite>:$barrier,
    DefaultValuedAttr<TT_CacheModifierAttr, "triton::CacheModifier::NONE">:$cache,
    OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
    OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );

  let results = (outs TTG_AsyncToken:$token);

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$src, "Value":$barrier), [{
      return build($_builder, $_state, desc, src, barrier,
                   /*cache=*/triton::CacheModifier::NONE,
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>
  ];

  let assemblyFormat = [{
    $desc `from` $src (`,` `barrier` `=` $barrier^)?
    attr-dict `:` qualified(type($src)) (`,` qualified(type($barrier))^)? `->` qualified(type($desc))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMScatterOp
//===----------------------------------------------------------------------===//

def AsyncTDMScatterOp : TT_AMDGPU_Op<"async_tdm_scatter", [
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    DeclareOpInterfaceMethods<TDMOpInterface>]> {
  let summary = "Scatter data from local memory to non-contiguous global memory rows asynchronously";

  let description = [{
    This operation scatters data from local memory to non-contiguous rows in global
    memory using TDM scatter mode.
    Unlike the regular async_tdm_copy_local_to_global which copies to contiguous memory,
    this operation uses dst_row_indices to specify which rows in global memory to write to.

    The descriptor must be 2D. The dst_row_indices specify which rows in global memory
    to write to. The element type of dst_row_indices determines the index size:
    - I16: 16-bit indices, up to 16 rows per instruction
    - I32: 32-bit indices, up to 8 rows per instruction
    If more rows are needed, multiple TDM instructions will be issued.

    The descriptor must be positioned beforehand by amdg.update_tensor_descriptor
    (global offset / column via add_offsets, bounds); this op only supplies the
    per-instruction row slices (dst_row_indices) and the LDS source.

    The dst_row_indices must be broadcast across the lanes of a warp (every lane holds
    all indices of the warp), since the TDM instruction reads them from SGPRs. Different
    warps may handle different rows. Each CTA only writes the part of the source held in
    its own LDS, so the dst_row_indices must be distributed across CTAs the same way as
    the source rows (the block bases of both layouts must have the same dim0 components).
    If the source is split across CTAs along columns, those CTAs write to the same rows
    and must hold the same indices.
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemWrite<GlobalMemory>]>:$desc,
    TensorOf<[I16, I32]>:$dst_row_indices,
    Arg<TTG_MemDescType, "", GenericSharedRead>:$src,
    Arg<Optional<TTG_MemDescType>, "", BarrierSharedWrite>:$barrier,
    OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
    OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );
  let results = (outs TTG_AsyncToken:$retToken);

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$dst_row_indices, "Value":$src,
                   "Value":$barrier), [{
      return build($_builder, $_state, desc, dst_row_indices, src, barrier,
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $dst_row_indices `]` `from` $src (`,` `barrier` `=` $barrier^)?
    attr-dict `:` qualified(type($dst_row_indices)) `,` qualified(type($src)) (`,` qualified(type($barrier))^)? `->` qualified(type($desc))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMGatherOp
//===----------------------------------------------------------------------===//

def AsyncTDMGatherOp : TT_AMDGPU_Op<"async_tdm_gather", [
    GlobalToLocalCopyTrait,
    DeclareOpInterfaceMethods<MBarrierOpInterface>,
    DeclareOpInterfaceMethods<TDMOpInterface>]> {
  let summary = "Gather data from non-contiguous global memory rows to local memory asynchronously";

  let description = [{
    This operation gathers data from non-contiguous rows in global memory to local
    memory using TDM gather mode.
    Unlike the regular async_tdm_copy_global_to_local which reads from contiguous memory,
    this operation uses src_row_indices to specify which rows in global memory to read from.

    The descriptor must be 2D. The src_row_indices specify which rows in global memory
    to read from. The element type of src_row_indices determines the index size:
    - I16: 16-bit indices, up to 16 rows per instruction
    - I32: 32-bit indices, up to 8 rows per instruction
    If more rows are needed, multiple TDM instructions will be issued.

    The descriptor must be positioned beforehand by amdg.update_tensor_descriptor
    (global offset / column via add_offsets, bounds, pred); this op only supplies the
    per-instruction row slices (src_row_indices) and the LDS destination, and inherits
    `pred` from the descriptor.
    `cachePolicy` and `scope` set the cache hints and coherence scope of the
    access like they do for buffer ops.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
    TensorOf<[I16, I32]>:$src_row_indices,
    Arg<TTG_MemDescType, "", GenericSharedWrite>:$dst,
    Arg<Optional<TTG_MemDescType>, "", BarrierSharedWrite>:$barrier,
    OptionalAttr<TritonAMDGPU_CachePolicyGfx12Attr>:$cachePolicy,
    OptionalAttr<TT_MemSyncScopeAttr>:$scope
  );
  let results = (outs TTG_AsyncToken:$token);

  let builders = [
    OpBuilder<(ins "Value":$desc, "Value":$src_row_indices, "Value":$dst), [{
      return build($_builder, $_state, desc, src_row_indices, dst, /*barrier=*/static_cast<mlir::Value>(nullptr),
                   /*cachePolicy=*/CachePolicyGfx12Attr(),
                   /*scope=*/triton::MemSyncScopeAttr());
    }]>
  ];

  let assemblyFormat = [{
    $desc `[` $src_row_indices `]` `to` $dst (`,` `barrier` `=` $barrier^)?
    attr-dict `:` qualified(type($src_row_indices)) `,` qualified(type($dst)) (`,` qualified(type($barrier))^)? `->` qualified(type($desc))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncTDMWait
//===----------------------------------------------------------------------===//

def AsyncTDMWait : TT_AMDGPU_Op<"async_tdm_wait", [MemWaitOpInterface]> {
  let summary = "Wait until there are less than or equal to the given number of outstanding TDM operations";
  let arguments = (ins Variadic<TTG_AsyncToken>:$asyncToken,
                       ConfinedAttr<I32Attr, [IntNonNegative]>:$num,
                       DefaultValuedAttr<BoolAttr, "true">:$may_complete_global_writes);
  let description = [{
    This operation waits until there are less than or equal to the given number
    of outstanding async TDM operations.
    This is necessary to ensure that data is available in the LDS (load, gather)
    or HBM (store, scatter) before it is used.

    This operation counts the number of TDM IR operations
    (AsyncTDMCopyGlobalToLocalOp, AsyncTDMFusedCopyGlobalToLocalOp,
    AsyncTDMCopyLocalToGlobalOp, AsyncTDMScatterOp, AsyncTDMGatherOp).
  }];
  let results = (outs TTG_AsyncToken:$retToken);
  let assemblyFormat = "$asyncToken attr-dict";
}

def AsyncTDMIntrinsicWait : TT_AMDGPU_Op<"async_tdm_intrinsic_wait", [MemWaitOpInterface]> {
  let summary = "Wait until there are less than or equal to the given number of outstanding TDM intrinsics";
  let arguments = (ins Variadic<TTG_AsyncToken>:$asyncToken,
                       ConfinedAttr<I32Attr, [IntNonNegative]>:$count,
                       DefaultValuedAttr<BoolAttr, "true">:$may_complete_global_writes);
  let description = [{
    This operation waits until there are less than or equal to the given number
    of outstanding TDM intrinsics (assembly instructions). This is necessary to
    ensure that data is available in LDS (load, gather) or HBM (store, scatter)
    before it is used.

    Unlike AsyncTDMWait which counts IR operations, this operation counts the
    actual number of TDM assembly instructions (e.g., tensor_load_to_lds,
    tensor_store_from_lds) that are emitted. Which is required for the lowering
    to LLVM.
  }];
  let results = (outs TTG_AsyncToken:$retToken);
  let assemblyFormat = "($asyncToken^)? attr-dict";
}

//===----------------------------------------------------------------------===//
// TDMPrefetchOp
//===----------------------------------------------------------------------===//

def TDMPrefetchOp : TT_AMDGPU_Op<"tdm_prefetch", [
    MemoryEffects<[MemWrite<L2Cache>]>,
    DeclareOpInterfaceMethods<InferTypeOpInterface>,
    DeclareOpInterfaceMethods<PredicatedOpInterface>
  ]> {
  let hasVerifier = 1;

  let summary = "Prefetch data based on a TDM descriptor from global memory to L2.";

  let description = [{
    This operation prefetches data from global memory to L2. It is analogous to the AsyncTDMCopyGlobalToLocalOp,
    but it does not copy the data to local memory and instead only prefetches the data into the L2 cache.
    Speculative prefetches can generate more efficient assembly because they do not require out of bounds checks.
    However, they are dropped by the hardware in case the virtual address translation is not already cached at CU level.
  }];

  let arguments = (ins
    Arg<TT_TensorDescType, "", [MemRead<GlobalMemory>]>:$desc,
    Variadic<I32>:$indices,
    I1:$pred,
    BoolAttr:$speculative,
    // Optional attribute (intended for testing) that, when set, causes the prefetch operation to return the computed offsets.
    // This should not be used in production code and is only for validation or debugging purposes.
    OptionalAttr<UnitAttr>:$returnOffsets
  );

  // Optional result type in case returnOffsets is set, see inferReturnTypes for more details (testing only).
  let results = (outs Optional<TT_Tensor>:$maybeOffsets);

  let assemblyFormat = [{
    $desc `[` $indices `]` `,` $pred `,` `speculative` `=` $speculative
    (`returnOffsets` $returnOffsets^)?
    attr-dict `:` qualified(type($desc))
    (`->` type($maybeOffsets)^)?
  }];
}

//===----------------------------------------------------------------------===//
// UpdateTensorDescriptorOp
//===----------------------------------------------------------------------===//

def UpdateTensorDescriptorOp : TT_AMDGPU_Op<"update_tensor_descriptor", [Pure,
    AttrSizedOperandSegments,
    TypesMatchWith<"result type matches desc type", "desc", "result", "$_self">]> {
  let summary = "Update selected fields of a TDM descriptor; produce a new descriptor SSA value";

  let description = [{
    Returns a new TDM descriptor with selected fields rewritten.  Each
    parameter is independently optional; only the fields the caller names
    are written.  Everything else is inherited from the input descriptor.

    | parameter      | kind        | effect on descriptor                                            |
    |----------------|-------------|-----------------------------------------------------------------|
    | `add_offsets`  | incremental | `global_addr += sum(add_offsets[i] * stride[i] * elem_size)`    |
    | `set_bounds`   | rewrite     | `tensor_dim[i] = set_bounds[i]` (absolute)                      |
    | `pred`         | rewrite     | `pred = pred`                                                   |
    | `clamp_bounds` | derive      | `tensor_dim[i] = max(0, tensor_dim[i] - add_offsets[i])`        |

    The LDS destination and the TDM barrier (mbarrier) are op-level operands
    on the async_tdm_copy ops, not descriptor fields, so they are not settable
    here.

    `add_offsets` is incremental (deltas in element units) and does not
    touch `tensor_dim` — for OOB-correct loops, set `set_bounds` once
    outside the loop (interior tiles see a loop-invariant tensor_dim
    that hoists), or set `set_bounds` per iteration when OOB must fire.

    `clamp_bounds` is a unit attribute that, when present, additionally
    shrinks `tensor_dim` by `add_offsets` so the descriptor carries the
    OOB extent of the advanced tile. It requires `add_offsets` and is
    mutually exclusive with `set_bounds`. It lets a descriptor derive its
    OOB bounds from the advance without a separate `set_bounds`, and works
    for host-built descriptors whose shape is only known at runtime.

    Examples:
    ```
    // K-loop interior: bump tile position only
    %d1 = amdg.update_tensor_descriptor %d, add_offsets=[%c0, %BLOCK_K]
            : !tt.tensordesc<64x64xf16, #shared>

    // Prologue: position at first tile + set the predicate
    %d1 = amdg.update_tensor_descriptor %d,
            add_offsets=[%pid_m_off, %c0],
            pred=%p
            : !tt.tensordesc<64x64xf16, #shared>

    // Peel epilogue: install real OOB extent for the partial last tile
    %d1 = amdg.update_tensor_descriptor %d, set_bounds=[%m_remain, %k_remain]
            : !tt.tensordesc<64x64xf16, #shared>
    ```
  }];

  let arguments = (ins
    TT_TensorDescType:$desc,
    Variadic<I32>:$add_offsets,
    Variadic<I32>:$set_bounds,
    Optional<I32>:$pred,
    UnitAttr:$clamp_bounds
  );

  let results = (outs TT_TensorDescType:$result);

  let assemblyFormat = [{
    $desc
    oilist(
        `add_offsets` `=` `[` $add_offsets `]`
      | `set_bounds` `=` `[` $set_bounds `]`
      | `pred` `=` $pred
    )
    attr-dict `:` qualified(type($desc))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncWait
//===----------------------------------------------------------------------===//

def AsyncWaitOp : TT_AMDGPU_Op<"async_wait", [MemWaitOpInterface]> {
  let summary = "Wait until there are less than or equal to the given number of outstanding async intrinsics";
  let description = [{
    Similar to ttg.async_wait but instead of waiting on outstanding
    ttg.async_commit_groups this op waits on the number of outstanding async
    instructions/intrinsics as required for the lowering to LLVM on the AMD
    backend.
  }];

  let arguments = (ins Variadic<TTG_AsyncToken>:$asyncToken, I32Attr:$num_inst,
                       DefaultValuedAttr<BoolAttr, "true">:$may_complete_global_writes);
  let results = (outs TTG_AsyncToken:$retToken);
  let assemblyFormat = "($asyncToken^)? attr-dict";
}

//===----------------------------------------------------------------------===//
// InitBarrierOp
//===----------------------------------------------------------------------===//

def InitBarrierOp : TT_AMDGPU_Op<"init_barrier", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "Initialize a barrier in the given shared memory allocation.";

  let description = [{
      Initializes a shared memory allocation with mbarrier information.
      `alloc` is a descriptor to the shared memory allocation. `count` is the
      number of arrives expected by the barrier.
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", GenericSharedWrite>:$alloc,
    I32Attr:$count
  );
  let assemblyFormat = "$alloc `,` $count attr-dict `:` qualified(type($alloc))";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// WaitBarrierOp
//===----------------------------------------------------------------------===//

def WaitBarrierOp : TT_AMDGPU_Op<"wait_barrier", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "wait until the mbarrier phase completes.";

  let description = [{
    Blocks the program progress until the mbarrier object in `alloc` completes
    its current phase.
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
    I32:$phase
  );

  let assemblyFormat = [{
    $alloc `,` $phase attr-dict `:` qualified(type($alloc))
  }];
}

//===----------------------------------------------------------------------===//
// ArriveBarrierOp
//===----------------------------------------------------------------------===//
def ArriveBarrierOp : TT_AMDGPU_Op<"arrive_barrier", [
    DeclareOpInterfaceMethods<MBarrierOpInterface, ["getBarrier"]>]> {
  let summary = "perform the arrive operation on an mbarrier";
  let description = [{
    Performs the "arrive" operation on an mbarrier object in shared memory. The operation requires a `count` attribute
    of at least 1, and decreases the pending arrival count of the mbarrier by the specific count. If the pending count reaches
    zero, the phase changes (is decremented in a wraparound manner) and the pending count is reloaded with the init count value. Returns the phase
    parity (0 for even, 1 for odd) of the mbarrier object prior to the "arrive" operation.

    Example:

    ```mlir
    ttag.arrive_barrier %barrier, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ```
  }];

  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$alloc,
    I32Attr:$count
  );

  let results = (outs I32:$result);

  let assemblyFormat = [{
    $alloc `,` $count attr-dict `:` qualified(type($alloc)) `->` type($result)
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AsyncCopyMbarrierArriveOp
//===----------------------------------------------------------------------===//

def AsyncCopyMbarrierArriveOp : TT_AMDGPU_Op<"async_copy_mbarrier_arrive", [
    DeclareOpInterfaceMethods<MBarrierOpInterface>]> {
  let summary = "arrive on mbarrier once all previously issued copies are completed";
  let description = [{
    Performs the "async arrive" operation by decrementing pending account by 1 when all previous async load to LDS (particularly, not TDM) have completed.
    The instruction itself is asynchronous; it returns immediately. Decrements the barrier pending count. The update value for decrementing is fixed at 1.
    If the pending count becomes zero, the phase changes (is decremented in a wraparound manner) and the pending count is reloaded with the init count value.
  }];
  let arguments = (ins
    Arg<TTG_MemDescType, "", BarrierSharedReadWrite>:$barrier
  );
  let assemblyFormat = "$barrier attr-dict `:` qualified(type($barrier))";
}

//===----------------------------------------------------------------------===//
// ClusterBarrierArriveOp
//===----------------------------------------------------------------------===//

def ClusterBarrierArriveOp : TT_AMDGPU_Op<"cluster_barrier_arrive"> {
  let summary = "Arrive at a cluster barrier";
  let description = [{
    Signals that the cluster has arrived at a barrier, used to synchronize
    CTAs within a cluster.

    See ClusterBarrierWaitOp for how to wait on the arrived cluster barrier.
  }];
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict";
}

//===----------------------------------------------------------------------===//
// ClusterBarrierWaitOp
//===----------------------------------------------------------------------===//

def ClusterBarrierWaitOp : TT_AMDGPU_Op<"cluster_barrier_wait"> {
  let summary = "Wait on a cluster barrier";
  let description = [{
    Waits for all CTAs of the same cluster to have arrived at a cluster barrier.
    Arrive and wait operations must come in pairs. Waiting before arriving or arriving
    more than once without a corresponding wait will result in undefined behavior.
  }];
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict";
}

#endif

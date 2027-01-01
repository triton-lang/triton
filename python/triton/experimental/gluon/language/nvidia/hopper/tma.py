from __future__ import annotations
from typing import List, Tuple, TYPE_CHECKING
from dataclasses import dataclass
from triton._utils import validate_fp6_box
from triton.language.core import base_type, base_value, _CachePolicy
from ..ampere import CachePolicy
import triton.experimental.gluon.language._core as ttgl
from triton.experimental.gluon.language._layouts import NVMMASharedLayout
from triton.experimental.gluon.language._core import builtin, _unwrap_if_constexpr

if TYPE_CHECKING:
    from triton._C import ir

__all__ = [
    "async_atomic_add",
    "async_atomic_and",
    "async_atomic_max",
    "async_atomic_min",
    "async_atomic_or",
    "async_atomic_xor",
    "async_copy_global_to_shared",
    "async_copy_global_to_shared_im2col",
    "async_copy_shared_to_global",
    "async_load",
    "async_load_im2col",
    "async_store",
    "store_wait",
    "tma_store_token",
    "tensor_descriptor",
    "tensor_descriptor_im2col",
    "tensor_descriptor_type",
    "tensor_descriptor_im2col_type",
    "make_tensor_descriptor",
]


class tma_store_token_type(base_type):

    def __eq__(self, other) -> bool:
        return type(self) is type(other)

    def __hash__(self) -> int:
        return hash(type(self))

    def __str__(self) -> str:
        return "tma_store_token"


class tma_store_token(base_value):
    """Handle for one issued TMA store, for use with ``store_wait``.

    The token names the store to wait for instead of a pending-group count.
    It doesn't keep the store's shared-memory source live, so pass the source
    in ``store_wait(..., deps=[src])`` as you would with a count.
    """

    def __init__(self, handle):
        self.handle = handle
        self.type = tma_store_token_type()

    def _set_name(self, builder: "ir.builder", name: str) -> None:
        self.handle.set_loc(builder.create_name_loc(name, self.handle.get_loc()))

    def _flatten_ir(self, handles: List["ir.value"]) -> None:
        handles.append(self.handle)


@dataclass(eq=True)
class _tensor_descriptor_type_base(base_type):
    """Base class for tensor descriptor types (tiled and im2col)."""
    block_type: ttgl.block_type
    shape_type: ttgl.tuple_type
    strides_type: ttgl.tuple_type
    layout: NVMMASharedLayout

    # Subclasses must override these
    _type_name: str = ""
    _mangle_prefix: str = ""

    def __str__(self) -> str:
        return f"{self._type_name}<{self.block_type}, {self.layout}>"

    @property
    def nbytes_per_cta(self) -> int:
        nbytes = self.block_type.nbytes
        if self.layout.padding in ("b6x16_p32", "b6p2x16"):
            nbytes = nbytes // 4 * 3
        cga_layout = self.layout.cga_layout
        num_cta_splits = 2**sum(any(x != 0 for x in basis) for basis in cga_layout)
        return nbytes // num_cta_splits

    def _to_ir(self, builder: ir.builder) -> ir.type:
        raise NotImplementedError

    def _unflatten_ir(self, handles: List[ir.value], cursor: int) -> Tuple[base_value, int]:
        raise NotImplementedError

    def _flatten_ir_types(self, builder: ir.builder, out: List[ir.type]) -> None:
        out.append(self._to_ir(builder))
        self.shape_type._flatten_ir_types(builder, out)
        self.strides_type._flatten_ir_types(builder, out)

    def mangle(self) -> str:
        return f"{self._mangle_prefix}{self.block_type.mangle()}_{self.layout.mangle()}{self._mangle_prefix}"


@dataclass(eq=True)
class tensor_descriptor_type(_tensor_descriptor_type_base):
    """Type for tiled tensor descriptors."""
    _type_name: str = "tensor_descriptor"
    _mangle_prefix: str = "TD"

    def _to_ir(self, builder: ir.builder) -> ir.type:
        is_signed = self.block_type.element_ty.is_int_signed()
        return builder.get_tensor_descriptor_layout_type(self.block_type.to_ir(builder), is_signed,
                                                         self.layout._to_ir(builder))

    def _unflatten_ir(self, handles: List[ir.value], cursor: int) -> Tuple[base_value, int]:
        handle = handles[cursor]
        cursor += 1
        shape, cursor = self.shape_type._unflatten_ir(handles, cursor)
        strides, cursor = self.strides_type._unflatten_ir(handles, cursor)
        value = tensor_descriptor(handle, shape, strides, self.block_type, layout=self.layout)
        return value, cursor


@dataclass(eq=True)
class tensor_descriptor_im2col_type(_tensor_descriptor_type_base):
    """Type for im2col tensor descriptors (convolution-friendly access patterns)."""
    _type_name: str = "tensor_descriptor_im2col"
    _mangle_prefix: str = "TDI"

    def _to_ir(self, builder: ir.builder) -> ir.type:
        is_signed = self.block_type.element_ty.is_int_signed()
        return builder.get_tensor_descriptor_im2col_layout_type(self.block_type.to_ir(builder), is_signed,
                                                                self.layout._to_ir(builder))

    def _unflatten_ir(self, handles: List[ir.value], cursor: int) -> Tuple[base_value, int]:
        handle = handles[cursor]
        cursor += 1
        shape, cursor = self.shape_type._unflatten_ir(handles, cursor)
        strides, cursor = self.strides_type._unflatten_ir(handles, cursor)
        value = tensor_descriptor_im2col(handle, shape, strides, self.block_type, layout=self.layout)
        return value, cursor


class _tensor_descriptor_value_base(base_value):

    def __init__(self, handle, shape: List[ttgl.tensor], strides: List[ttgl.tensor], block_type: ttgl.block_type,
                 layout: NVMMASharedLayout, type_cls):
        self.handle = handle
        self.shape = ttgl.tuple(shape)
        self.strides = ttgl.tuple(strides)
        self.type = type_cls(block_type, shape_type=self.shape.type, strides_type=self.strides.type, layout=layout)

    def _set_name(self, builder: ir.builder, name: str) -> None:
        self.handle.set_loc(builder.create_name_loc(name, self.handle.get_loc()))
        self.shape._set_name(builder, name + ".shape")
        self.strides._set_name(builder, name + ".stride")

    def _flatten_ir(self, handles: List[ir.value]) -> None:
        handles.append(self.handle)
        self.shape._flatten_ir(handles)
        self.strides._flatten_ir(handles)

    @property
    def nbytes_per_cta(self):
        return self.type.nbytes_per_cta

    @property
    def block_type(self):
        return self.type.block_type

    @property
    def block_shape(self):
        return self.type.block_type.shape

    @property
    def dtype(self):
        return self.type.block_type.element_ty

    @property
    def layout(self):
        return self.type.layout


class tensor_descriptor(_tensor_descriptor_value_base):

    def __init__(self, handle, shape: List[ttgl.tensor], strides: List[ttgl.tensor], block_type: ttgl.block_type,
                 layout: NVMMASharedLayout):
        super().__init__(handle, shape, strides, block_type, layout, tensor_descriptor_type)


class tensor_descriptor_im2col(_tensor_descriptor_value_base):

    def __init__(self, handle, shape: List[ttgl.tensor], strides: List[ttgl.tensor], block_type: ttgl.block_type,
                 layout: NVMMASharedLayout):
        super().__init__(handle, shape, strides, block_type, layout, tensor_descriptor_im2col_type)


def _emit_alignment_check(desc, coord, fn_name: str, arg_name: str, _semantic=None):
    coord = list(coord)[-1]
    align_bytes = 16
    if desc.layout.fp4_padded:
        align_bytes = 64
    if desc.layout.padding in ("b6x16_p32", "b6p2x16"):
        # FP6 tensor coordinates count logical values.
        align_bytes = min(desc.block_shape[-1], 128)
    dtype = desc.dtype
    assert dtype.primitive_bitwidth % 8 == 0, f"unexpected sub-byte dtype {dtype}"
    elem_bytes = dtype.primitive_bitwidth // 8
    align = align_bytes // elem_bytes

    coord = ttgl.to_tensor(coord, _semantic=_semantic)
    rem = coord.__mod__(align, _semantic=_semantic)
    is_zero = rem.__eq__(0, _semantic=_semantic)

    fp4_padded = "with fp4_padded=True " if desc.layout.fp4_padded else ""
    ttgl.device_assert(
        is_zero, f"{fn_name} {fp4_padded}{arg_name} must be {align_bytes}-byte aligned, "
        f"i.e. a multiple of {align} for dtype={dtype.codegen_name()}", _semantic=_semantic)


def _convert_im2col_offsets(offsets, _semantic):
    offsets_ir = []
    for offset in offsets:
        offset = _unwrap_if_constexpr(offset)
        if isinstance(offset, int):
            offsets_ir.append(_semantic.builder.get_int16(offset))
        elif hasattr(offset, "handle"):
            offsets_ir.append(offset.handle)
        else:
            raise ValueError(f"Unsupported offset type: {type(offset)}")
    return offsets_ir


def _tma_cache_policy(cache_policy, builder):
    policy = _unwrap_if_constexpr(cache_policy)
    if policy is None:
        policy = _CachePolicy()
    if not isinstance(policy, (_CachePolicy, CachePolicy)):
        raise TypeError("TMA cache_policy must be a CachePolicy")
    if policy.cache_modifier not in (None, "none"):
        raise ValueError("TMA operations do not support cache modifiers")
    if isinstance(policy, CachePolicy):
        if policy.l1 is not None:
            raise ValueError("TMA operations do not support L1 eviction policies")
        if policy.l2_prefetch_size is not None:
            raise ValueError("TMA operations do not support L2 prefetch size")
    return policy._to_ir(builder)


@builtin
def async_load(tensor_desc, coord, barrier, result, pred=True, multicast=False, cache_policy=None, _semantic=None):
    """
    Load data from global memory to shared memory using TMA.

    Args:
        tensor_desc: Tensor descriptor (tiled)
        coord: Coordinates in the source tensor
        barrier: Barrier for synchronization. In a two-CTA kernel, use a
            two-CTA barrier when this TMA load feeds a tcgen05 op; otherwise
            use a barrier allocated with ``two_ctas=False``.
        result: Destination memory descriptor
        pred: Predicate for conditional execution
        multicast: Enable multicast
        cache_policy: A compile-time ``CachePolicy`` containing only an L2
            eviction policy. None leaves the policy unspecified. Cache policies
            are performance hints and do not affect synchronization.
    """
    if _semantic.builder.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, "async_load", "innermost coordinate", _semantic=_semantic)

    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    pred = _semantic.to_tensor(pred)
    multicast = _unwrap_if_constexpr(multicast)
    cache_policy = _tma_cache_policy(cache_policy, _semantic.builder)

    _semantic.builder.create_async_tma_copy_global_to_local(
        tensor_desc.handle,
        coord,
        barrier.handle,
        result.handle,
        pred.handle,
        multicast,
        None,
        cache_policy,
    )


@builtin
def async_load_im2col(tensor_desc, coord, offsets, barrier, result, pred=True, multicast=False, cache_policy=None,
                      _semantic=None):
    """
    Load data from global memory to shared memory using TMA in im2col mode.

    Args:
        tensor_desc: Tensor descriptor (im2col)
        coord: Coordinates in the source tensor
        offsets: Im2col offsets (must be i16 values)
            - For 3D tensors: 1 offset
            - For 4D tensors: 2 offsets
            - For 5D tensors: 3 offsets
        barrier: Barrier for synchronization. In a two-CTA kernel, use a
            two-CTA barrier when this TMA load feeds a tcgen05 op; otherwise
            use a barrier allocated with ``two_ctas=False``.
        result: Destination memory descriptor
        pred: Predicate for conditional execution
        multicast: Enable multicast
        cache_policy: A compile-time ``CachePolicy`` containing only an L2
            eviction policy. None leaves the policy unspecified. Cache policies
            are performance hints and do not affect synchronization.
    """
    if _semantic.builder.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, "async_load", "innermost coordinate", _semantic=_semantic)

    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    pred = _semantic.to_tensor(pred)
    multicast = _unwrap_if_constexpr(multicast)
    cache_policy = _tma_cache_policy(cache_policy, _semantic.builder)
    offsets_ir = _convert_im2col_offsets(offsets, _semantic)

    _semantic.builder.create_async_tma_copy_global_to_local(
        tensor_desc.handle,
        coord,
        barrier.handle,
        result.handle,
        pred.handle,
        multicast,
        offsets_ir,
        cache_policy,
    )


@builtin
def async_store(tensor_desc, coord, src, cache_policy=None, _semantic=None):
    """
    Store data from shared memory to global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
        cache_policy: A compile-time ``CachePolicy`` containing only an L2
            eviction policy. None leaves the policy unspecified. Cache policies
            are performance hints and do not affect synchronization.

    Returns:
        tma_store_token: A token naming this store, which ``store_wait``
            accepts in place of a pending-group count. Callers who wait by
            count can ignore it.
    """
    if _semantic.builder.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, "async_store", "innermost coordinate", _semantic=_semantic)
    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    cache_policy = _tma_cache_policy(cache_policy, _semantic.builder)
    return tma_store_token(
        _semantic.builder.create_async_tma_copy_local_to_global(tensor_desc.handle, coord, src.handle, cache_policy))


@builtin
def async_copy_global_to_shared(*args, _semantic=None, **kwargs):
    raise RuntimeError("async_copy_global_to_shared has been removed; call async_load instead")


@builtin
def async_copy_global_to_shared_im2col(*args, _semantic=None, **kwargs):
    raise RuntimeError("async_copy_global_to_shared_im2col has been removed; call async_load_im2col instead")


@builtin
def async_copy_shared_to_global(*args, _semantic=None, **kwargs):
    raise RuntimeError("async_copy_shared_to_global has been removed; call async_store instead")


def _async_atomic_shared_to_global(kind, tensor_desc, coord, src, fn_name: str, _semantic=None):
    if _semantic.builder.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, fn_name, "innermost coordinate", _semantic=_semantic)
    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    return tma_store_token(_semantic.builder.create_async_tma_reduce(kind, tensor_desc.handle, coord, src.handle))


@builtin
def async_atomic_add(tensor_desc, coord, src, _semantic=None):
    """
    Atomically add data from shared memory into global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    return _async_atomic_shared_to_global(ttgl.ir.DESCRIPTOR_REDUCE_KIND.ADD, tensor_desc, coord, src,
                                          "async_atomic_add", _semantic=_semantic)


@builtin
def async_atomic_min(tensor_desc, coord, src, _semantic=None):
    """
    Atomically compute the minimum of shared memory data and global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    return _async_atomic_shared_to_global(ttgl.ir.DESCRIPTOR_REDUCE_KIND.MIN, tensor_desc, coord, src,
                                          "async_atomic_min", _semantic=_semantic)


@builtin
def async_atomic_max(tensor_desc, coord, src, _semantic=None):
    """
    Atomically compute the maximum of shared memory data and global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    return _async_atomic_shared_to_global(ttgl.ir.DESCRIPTOR_REDUCE_KIND.MAX, tensor_desc, coord, src,
                                          "async_atomic_max", _semantic=_semantic)


@builtin
def async_atomic_and(tensor_desc, coord, src, _semantic=None):
    """
    Atomically bitwise-and data from shared memory into global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    return _async_atomic_shared_to_global(ttgl.ir.DESCRIPTOR_REDUCE_KIND.AND, tensor_desc, coord, src,
                                          "async_atomic_and", _semantic=_semantic)


@builtin
def async_atomic_or(tensor_desc, coord, src, _semantic=None):
    """
    Atomically bitwise-or data from shared memory into global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    return _async_atomic_shared_to_global(ttgl.ir.DESCRIPTOR_REDUCE_KIND.OR, tensor_desc, coord, src, "async_atomic_or",
                                          _semantic=_semantic)


@builtin
def async_atomic_xor(tensor_desc, coord, src, _semantic=None):
    """
    Atomically bitwise-xor data from shared memory into global memory using TMA.

    Args:
        tensor_desc (tensor_descriptor): Tensor descriptor (tiled).
        coord (Sequence[int | ttgl.constexpr | ttgl.tensor]): Coordinates in the destination tensor.
        src (ttgl.shared_memory_descriptor): Source memory descriptor.
    """
    return _async_atomic_shared_to_global(ttgl.ir.DESCRIPTOR_REDUCE_KIND.XOR, tensor_desc, coord, src,
                                          "async_atomic_xor", _semantic=_semantic)


@builtin
def store_wait(pendings, read_only=True, deps=(), _semantic=None):
    """
    Wait for pending bulk and TMA stores in their shared completion queue.

    Args:
        pendings (int | ttgl.constexpr | tma_store_token): Maximum number of committed store groups allowed to
            remain pending, or a token returned by a TMA store operation, in which case the wait covers that
            store and lets later TMA stores stay pending.
        read_only (bool | ttgl.constexpr): If true, wait only until the pending stores have finished reading
            their shared-memory sources, but writes may not be visible in HBM. Defaults to true.
        deps (Sequence[shared_memory_descriptor]): Shared-memory sources to keep live through this wait.
            A token doesn't replace them.

    Notes:
        By default, ``tma.store_wait`` only waits for the TMA store to finish reading from the shared memory,
        however this does not mean that the write has been fully flushed to HBM. If your kernel uses TMA to pass
        messages between CTAs, or between nvlink devices then you will need to use ``read_only=False`` before any
        release operation.
    """
    read_only = _unwrap_if_constexpr(read_only)
    dep_handles = [src.handle for src in deps]
    if isinstance(pendings, tma_store_token):
        _semantic.builder.create_async_tma_store_wait(pendings.handle, read_only, dep_handles)
    else:
        pendings = _unwrap_if_constexpr(pendings)
        _semantic.builder.create_async_tma_store_wait(pendings, read_only, dep_handles)


@builtin
def make_tensor_descriptor(
    base: ttgl.tensor,
    shape: List[ttgl.tensor],
    strides: List[ttgl.tensor],
    block_shape: List[ttgl.constexpr],
    layout: NVMMASharedLayout,
    padding_option="zero",
    _semantic=None,
) -> tensor_descriptor:
    padding_option = _unwrap_if_constexpr(padding_option)
    block_shape = _unwrap_if_constexpr(block_shape)
    layout = _unwrap_if_constexpr(layout)
    if layout.padding in ("b6x16_p32", "b6p2x16"):
        if base.dtype.element_ty != ttgl.uint8:
            raise ValueError("FP6 tensor maps require uint8 storage")
        validate_fp6_box(block_shape[-1], _unwrap_if_constexpr(shape[-1]), map(_unwrap_if_constexpr, strides[:-1]),
                         padding_option)

    ndim = len(shape)
    if not (1 <= ndim <= 5):
        raise ValueError(f"Expected 1 <= ndim <= 5 but got {ndim} dimensions")
    if len(strides) != ndim:
        raise ValueError(f"Expected {ndim} strides but got {len(strides)}")
    if len(block_shape) != ndim:
        raise ValueError(f"Expected block_shape to have {ndim} dimensions but got {len(block_shape)}")
    assert isinstance(base.dtype, ttgl.pointer_type)
    elem_size = base.dtype.element_ty.primitive_bitwidth // 8
    contig_dim_size = ttgl._unwrap_if_constexpr(block_shape[-1])
    if contig_dim_size * elem_size < 16:
        raise ValueError(
            f"Descriptor block shape must have at least 16 bytes in the last dimension, but got {contig_dim_size} * {elem_size} = {contig_dim_size * elem_size} bytes"
        )

    last_stride = ttgl._unwrap_if_constexpr(strides[-1])
    if last_stride != 1:
        raise ValueError(f"Tensor descriptor last dim must be 1 but got {last_stride}")

    _semantic._check_tensor_descriptor_alignment_static(strides, elem_size)

    stride_sources = strides
    shape = [_semantic.make_scalar(x, ttgl.int32) for x in shape]
    strides = [_semantic.make_scalar(ttgl._unwrap_if_constexpr(x), ttgl.int64) for x in strides]

    if _semantic.builder.options.enable_iisan:
        _semantic._iisan_check_tensor_descriptor_alignment(base, strides, elem_size, stride_sources)

    # Check whether `block_shape` is static
    block_shape = ttgl._unwrap_shape(block_shape)

    assert isinstance(base.type, ttgl.pointer_type)
    block_type = ttgl.block_type(base.type.element_ty, block_shape)
    base_handle = base.handle

    padding = _semantic._str_to_padding_option(padding_option)

    layout = _unwrap_if_constexpr(layout)
    assert isinstance(layout, NVMMASharedLayout), \
        "Expected layout to be a NVMMASharedLayout"

    shape_type = ttgl.tuple(shape).type
    strides_type = ttgl.tuple(strides).type
    ty = tensor_descriptor_type(block_type, shape_type, strides_type, layout)

    if base.type.element_ty.is_int() and padding == ttgl.ir.PADDING_OPTION.PAD_NAN:
        raise ValueError("Padding option `nan` is not supported for integer blocks")
    handle = _semantic.builder.create_make_tensor_descriptor(
        ty._to_ir(_semantic.builder),
        base_handle,
        [s.handle for s in shape],
        [s.handle for s in strides],
        padding,
    )
    return tensor_descriptor(handle, shape, strides, block_type, layout)

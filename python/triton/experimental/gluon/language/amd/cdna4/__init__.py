from triton.runtime.jit import constexpr_function
from triton._C.libtriton.gluon_ir import (
    get_amd_mfma_scale_layout as _get_mfma_scale_layout,
    compute_amd_efficient_padded_shared_layout as _compute_efficient_padded_shared_layout,
)

from ..._core import builtin, int8, uint8, _unwrap_if_constexpr
from triton.language.core import _shape_check_impl
from ..._layouts import DotOperandLayout
from .._layouts import AMDMFMALayout
from .._ops import _load_shared_fp4_repacked, _mma_scaled, _scaled_upcast, scaled_downcast
from ..cdna3 import _buffer_atomic_rmw_impl, _check_cd_regclass, _set_cd_regclass
from ..cdna3 import *  # NOQA: F403
from ..cdna3 import __all__ as __cdna3_all
from . import async_copy
from . import buffer

__all__ = [
    *__cdna3_all,
    "async_copy",
    "buffer",
    "mfma_scaled",
    "scaled_upcast",
    "scaled_downcast",
    "load_shared_fp4_repacked",
    "get_mfma_scale_layout",
    "compute_efficient_padded_shared_layout",
]


@builtin
def mfma_scaled(a, a_scale, a_format, b, b_scale, b_format, acc, cd_regclass=None, _semantic=None):
    """
    AMD Scaled MFMA operation.

    .. code-block:: text

        c = a * a_scale @ b * b_scale + acc

    ``a`` and ``b`` use microscaling formats described in
    "OCP Microscaling Formats (MX) Specification":
    https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf.
    Currently supported only on CDNA4 hardware.

    FP6 (``e2m3``, ``e3m2``) operands are ``uint8`` with ``k_width=32``: each 32 bytes along K hold 32 values in the
    first 24 bytes, value ``i`` in bits ``[6i, 6i+6)`` of the little-endian 192-bit integer, followed by 8 padding bytes.

    Args:
        a (tensor): The operand A to be multiplied.
        a_scale (Optional[tensor]): Scale factor for operand A.
        a_format (str): Format of operand A. Available formats: ``e2m1``,
            ``e2m3``, ``e3m2``, ``e4m3``, ``e5m2``.
        b (tensor): The operand B to be multiplied.
        b_scale (Optional[tensor]): Scale factor for operand B.
        b_format (str): Format of operand B. Available formats: ``e2m1``,
            ``e2m3``, ``e3m2``, ``e4m3``, ``e5m2``.
        acc (tensor): Accumulator tensor.
        cd_regclass (str, optional): Experimental. Register class for the accumulator input (C)
            and result (D) of the scaled MFMA instructions, as for ``mfma``: ``"a"`` for AGPRs or
            ``"v"`` for VGPRs. ``None`` (default) leaves the choice to the compiler.
    """
    layout = acc.type.layout
    assert isinstance(layout, AMDMFMALayout), "Expected layout to be an instance of AMDMFMALayout"
    assert (isinstance(a.type.layout, DotOperandLayout) and a.type.layout.parent== layout), \
            "Expected lhs layout to be a DotOperandLayout with parent matching MFMA layout"
    assert (isinstance(b.type.layout, DotOperandLayout) and b.type.layout.parent == layout), \
            "Expected rhs layout to be a DotOperandLayout with parent matching MFMA layout"

    a_format = _unwrap_if_constexpr(a_format)
    b_format = _unwrap_if_constexpr(b_format)
    a_scale = _unwrap_if_constexpr(a_scale)
    b_scale = _unwrap_if_constexpr(b_scale)
    assert a_format in {"e2m1", "e2m3", "e3m2", "e4m3", "e5m2"}, f"Unsupported lhs_format: {a_format}"
    assert b_format in {"e2m1", "e2m3", "e3m2", "e4m3", "e5m2"}, f"Unsupported rhs_format: {b_format}"
    for operand, fmt in ((a, a_format), (b, b_format)):
        if fmt in ("e2m3", "e3m2"):
            assert operand.dtype == uint8 and operand.type.layout.k_width == 32, \
                "FP6 operands must be uint8 with k_width=32"

    cd_regclass = _check_cd_regclass(cd_regclass, acc)
    ret = _mma_scaled(a, a_scale, a_format, b, b_scale, b_format, acc, get_mfma_scale_layout, _semantic)
    _set_cd_regclass(ret.handle, cd_regclass, _semantic)
    return ret


@builtin
def scaled_upcast(src, scale, elem_type, axis=None, _semantic=None):
    """
    Upcast an fp4 or fp8 tensor and fold raw E8M0 scale payload into the
    CDNA4 scaled-upcast op.

    The ``scale`` tensor must use raw E8M0 payload in ``int8`` or ``uint8``, and must
    already have the expanded output shape and scaled-upcast result layout.
    For fp4 inputs, that is the canonical unpacked layout implied by ``src``
    and ``axis``. ``elem_type`` must be ``fp16`` or ``bf16``.
    """
    axis = _unwrap_if_constexpr(axis)
    elem_type = _unwrap_if_constexpr(elem_type)
    assert scale.dtype in (int8, uint8), \
        f"Expected scale to use raw E8M0 payload in int8/uint8 but got {scale.dtype}"
    return _scaled_upcast(src, scale, elem_type, axis, _semantic)


@builtin
def load_shared_fp4_repacked(mem_desc, layout, _semantic=None):
    """
    Load M/N-packed fp4 bytes from shared memory into a K-packed MFMA dot operand layout.

    The source shared memory descriptor must contain ``int8`` or ``uint8`` packed fp4
    values. The destination shape is inferred from the source shape and dot
    operand index in ``layout``.
    """
    layout = _unwrap_if_constexpr(layout)
    return _load_shared_fp4_repacked(mem_desc, layout, _semantic, parent_type=AMDMFMALayout)


def _get_mfma_scale_layout_impl(op_idx, shape, *args):
    return _get_mfma_scale_layout(op_idx, _shape_check_impl(shape), *args)


_get_mfma_scale_layout_impl.__triton_builtin__ = True


@constexpr_function
def get_mfma_scale_layout(dot_operand_layout, shape, scale_factor=32):
    """Get the scale layout for MFMA scaled operands.

    Args:
        dot_operand_layout (DotOperandLayout): The dot operand layout.
        shape (List[int]): The shape of the scale tensor.
        scale_factor (int): The scale factor.
    Returns:
        DistributedLinearLayout: The scale layout.
    """
    assert scale_factor == 32, "Only scale factor 32 is supported for CDNA4 Scaled MFMA"
    op_idx = dot_operand_layout.operand_index
    parent = dot_operand_layout.parent
    assert isinstance(parent, AMDMFMALayout), "Expected parent to be an instance of AMDMFMALayout"
    mdim = parent.instr_shape[0]
    tiles_per_warp = parent.tiles_per_warp
    warps_per_cta = parent.warps_per_cta
    return _get_mfma_scale_layout_impl(op_idx, shape, mdim, tiles_per_warp, warps_per_cta)


def _compute_efficient_padded_shared_layout_impl(*args, shape, bitwidth, is_k_contig):
    return _compute_efficient_padded_shared_layout(*args, _shape_check_impl(shape), bitwidth, is_k_contig)


_compute_efficient_padded_shared_layout_impl.__triton_builtin__ = True


@constexpr_function
def compute_efficient_padded_shared_layout(dot_operand_layout, shape, dtype, is_k_contig=True):
    """Compute an efficient padded shared layout that avoids bank conflicts.

    Args:
        dot_operand_layout (DotOperandLayout): The layout for the dot operand
            that will be copied to shared memory with padding. Must have an
            AMDMFMALayout v4 (CDNA4) parent.
        shape (List[int]): Shared memory tile shape for the dot operand —
            ``[BM, BK]`` for operand A or ``[BK, BN]`` for operand B. Each
            dimension must be a power of two.
        dtype (dtype): Element type of the tensor that will live in this
            shared memory allocation (e.g. ``ttgl.float16``, ``ttgl.float8e4nv``).
            Only types with bitwidth in {4, 8, 16} are supported. For packed
            fp4 (two values per byte), pass ``ttgl.uint8`` — at the LDS level
            4-bit shares the 8-bit padding pattern.
        is_k_contig (bool): K is the contiguous dim in shared memory.
    Returns:
        The layout, or ``None`` if the input falls outside the supported set.
        Common reasons for ``None``: ``k_width`` not in {4, 8, 16}, or 32 with 8-bit elements; element
        bitwidth not in {4, 8, 16}; or an MFMA instruction shape or kWidth
        combination not handled by the underlying algorithm.

    Raises:
        TypeError: if a ``shape`` dimension is not an integer.
        ValueError: if a ``shape`` dimension is not a power of two, or the
            shape exceeds Triton's maximum tensor size.
    """
    parent = dot_operand_layout.parent
    assert isinstance(parent, AMDMFMALayout), \
        "Expected dot operand's parent to be an AMDMFMALayout"
    assert parent.version == 4, \
        "compute_efficient_padded_shared_layout only supports MFMA v4 (CDNA4)"
    return _compute_efficient_padded_shared_layout_impl(
        dot_operand_layout.operand_index,
        dot_operand_layout.k_width,
        parent.version,
        list(parent.warps_per_cta),
        list(parent.instr_shape),
        parent.transposed,
        list(parent.tiles_per_warp),
        parent.element_bitwidth,
        list(parent.cga_layout),
        shape=shape,
        bitwidth=dtype.primitive_bitwidth,
        is_k_contig=is_k_contig,
    )


"""
buffer_atomic_rmw of cnda4 shares the same signature and functionalities as cdna3.buffer_atomic_rmw.
The cdna4 version additionally supports `fadd` with `bf16`.
"""


@builtin
def buffer_atomic_max(ptr, offsets, value, mask=None, sem=None, scope=None, _semantic=None):
    """
    Deprecated. Use :func:`buffer.atomic_max <triton.experimental.gluon.language.amd.cdna4.buffer.atomic_max>` with a descriptor from
    :func:`buffer.make_buffer_descriptor <triton.experimental.gluon.language.amd.cdna4.buffer.make_buffer_descriptor>` instead.
    """
    return _buffer_atomic_rmw_impl('max', ptr, offsets, value, "cdna4", mask=mask, sem=sem, scope=scope,
                                   _semantic=_semantic)


@builtin
def buffer_atomic_min(ptr, offsets, value, mask=None, sem=None, scope=None, _semantic=None):
    """
    Deprecated. Use :func:`buffer.atomic_min <triton.experimental.gluon.language.amd.cdna4.buffer.atomic_min>` with a descriptor from
    :func:`buffer.make_buffer_descriptor <triton.experimental.gluon.language.amd.cdna4.buffer.make_buffer_descriptor>` instead.
    """
    return _buffer_atomic_rmw_impl('min', ptr, offsets, value, "cdna4", mask=mask, sem=sem, scope=scope,
                                   _semantic=_semantic)


@builtin
def buffer_atomic_add(ptr, offsets, value, mask=None, sem=None, scope=None, _semantic=None):
    """
    Deprecated. Use :func:`buffer.atomic_add <triton.experimental.gluon.language.amd.cdna4.buffer.atomic_add>` with a descriptor from
    :func:`buffer.make_buffer_descriptor <triton.experimental.gluon.language.amd.cdna4.buffer.make_buffer_descriptor>` instead.
    """
    return _buffer_atomic_rmw_impl('add', ptr, offsets, value, "cdna4", mask=mask, sem=sem, scope=scope,
                                   _semantic=_semantic)


@builtin
def buffer_atomic_and(ptr, offsets, value, mask=None, sem=None, scope=None, _semantic=None):
    """
    Deprecated. Use :func:`buffer.atomic_and <triton.experimental.gluon.language.amd.cdna4.buffer.atomic_and>` with a descriptor from
    :func:`buffer.make_buffer_descriptor <triton.experimental.gluon.language.amd.cdna4.buffer.make_buffer_descriptor>` instead.
    """
    return _buffer_atomic_rmw_impl('and', ptr, offsets, value, "cdna4", mask=mask, sem=sem, scope=scope,
                                   _semantic=_semantic)


@builtin
def buffer_atomic_or(ptr, offsets, value, mask=None, sem=None, scope=None, _semantic=None):
    """
    Deprecated. Use :func:`buffer.atomic_or <triton.experimental.gluon.language.amd.cdna4.buffer.atomic_or>` with a descriptor from
    :func:`buffer.make_buffer_descriptor <triton.experimental.gluon.language.amd.cdna4.buffer.make_buffer_descriptor>` instead.
    """
    return _buffer_atomic_rmw_impl('or', ptr, offsets, value, "cdna4", mask=mask, sem=sem, scope=scope,
                                   _semantic=_semantic)


@builtin
def buffer_atomic_xor(ptr, offsets, value, mask=None, sem=None, scope=None, _semantic=None):
    """
    Deprecated. Use :func:`buffer.atomic_xor <triton.experimental.gluon.language.amd.cdna4.buffer.atomic_xor>` with a descriptor from
    :func:`buffer.make_buffer_descriptor <triton.experimental.gluon.language.amd.cdna4.buffer.make_buffer_descriptor>` instead.
    """
    return _buffer_atomic_rmw_impl('xor', ptr, offsets, value, "cdna4", mask=mask, sem=sem, scope=scope,
                                   _semantic=_semantic)


@builtin
def buffer_atomic_xchg(ptr, offsets, value, mask=None, sem=None, scope=None, _semantic=None):
    """
    Deprecated. Use :func:`buffer.atomic_xchg <triton.experimental.gluon.language.amd.cdna4.buffer.atomic_xchg>` with a descriptor from
    :func:`buffer.make_buffer_descriptor <triton.experimental.gluon.language.amd.cdna4.buffer.make_buffer_descriptor>` instead.
    """
    return _buffer_atomic_rmw_impl('xchg', ptr, offsets, value, "cdna4", mask=mask, sem=sem, scope=scope,
                                   _semantic=_semantic)

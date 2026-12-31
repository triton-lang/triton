from typing import TypeVar
from triton.runtime.jit import JITFunction
import triton.language.standard as tl_standard
from triton.language import target_info
from triton.language.extra.cuda.utils import _word_intrinsic, f32_to_e2m1x2_satfinite, f32_to_e4m3x2_satfinite
from .._runtime import GluonJITFunction, jit
from triton import knobs
from . import _core as ttgl

T = TypeVar("T")


def _import_from_triton(fn: JITFunction[T]) -> GluonJITFunction[T]:
    assert knobs.runtime.interpret or isinstance(fn, JITFunction)
    # Wrap the function and preserve its original docstring
    gluon_fn = jit(fn.fn)
    gluon_fn.__doc__ = fn.__doc__
    return gluon_fn


all = _import_from_triton(tl_standard.all)
any = _import_from_triton(tl_standard.any)
cdiv = _import_from_triton(tl_standard.cdiv)
cumprod = _import_from_triton(tl_standard.cumprod)
cumsum = _import_from_triton(tl_standard.cumsum)
sum = _import_from_triton(tl_standard.sum)
max = _import_from_triton(tl_standard.max)
min = _import_from_triton(tl_standard.min)
ravel = _import_from_triton(tl_standard.ravel)
reduce_or = _import_from_triton(tl_standard.reduce_or)
xor_sum = _import_from_triton(tl_standard.xor_sum)


@jit
def zeros(shape, dtype, layout=None):
    """
    Create a tensor filled with zeros.

    Args:
        shape (Sequence[int]): The shape of the tensor.
        dtype (dtype): The data type for the tensor.
        layout (Optional[DistributedLayout]): The distributed layout of the tensor, defaults to AutoLayout().

    Returns:
        tensor: A tensor where every element is zero.
    """
    return ttgl.full(shape, 0, dtype, layout)


@jit
def full_like(input, value, shape=None, dtype=None, layout=None):
    """
    Create a tensor with the same properties as a given tensor, filled with a specified value.

    Args:
        input (tensor): Reference tensor to infer default shape, dtype, and layout.
        value (int or float): The fill value.
        shape (Sequence[int], optional): Target shape. Defaults to input.shape.
        dtype (dtype, optional): Target data type. Defaults to input.dtype.
        layout (DistributedLayout, optional): Target layout. Defaults to input.layout.

    Returns:
        tensor: A tensor where every element equals value.
    """
    return ttgl.full(
        input.shape if shape is None else shape,
        value,
        input.dtype if dtype is None else dtype,
        input.type.layout if layout is None else layout,
    )


@jit
def zeros_like(input, shape=None, dtype=None, layout=None):
    """
    Create a tensor with the same properties as a given tensor, filled with zeros.

    Args:
        input (tensor): Reference tensor to infer default shape, dtype, and layout.
        shape (Sequence[int], optional): Target shape. Defaults to input.shape.
        dtype (dtype, optional): Target data type. Defaults to input.dtype.
        layout (DistributedLayout, optional): Target layout. Defaults to input.layout.

    Returns:
        tensor: A tensor where every element is zero.
    """
    return full_like(input, 0, shape=shape, dtype=dtype, layout=layout)


@jit
def dp4a_s32(a, b, acc):
    """Multiply corresponding signed bytes of a and b and add all four products to acc.

    The int32 or uint32 operands broadcast together. The int32 result wraps
    modulo ``2**32``. Requires NVIDIA compute capability 6.1 or higher.
    """
    ttgl.static_assert(target_info.cuda_capability_geq(6, 1), "dp4a_s32 requires NVIDIA SM61 or newer")
    return _word_intrinsic("llvm.nvvm.idp4a.s.s", [a, b, acc], ttgl.int32)


@jit
def pack_e4m3x4(a, b, c, d):
    """Round four broadcastable float32 operands to E4M3 and pack them into uint32.

    Requires NVIDIA compute capability 8.9 or higher.

    Round to nearest with ties to even and saturate overflow and infinities to
    the largest finite magnitude. Bytes run from ``a`` (least significant)
    through ``d`` (most significant).
    """
    ttgl.static_assert(target_info.cuda_capability_geq(8, 9), "pack_e4m3x4 requires NVIDIA SM89 or newer")
    a, b = ttgl.to_tensor(a), ttgl.to_tensor(b)
    c, d = ttgl.to_tensor(c), ttgl.to_tensor(d)
    ttgl.static_assert(
        a.dtype == ttgl.float32 and b.dtype == ttgl.float32 and c.dtype == ttgl.float32 and d.dtype == ttgl.float32,
        "pack_e4m3x4 requires float32 operands")
    lo = f32_to_e4m3x2_satfinite(b, a)
    hi = f32_to_e4m3x2_satfinite(d, c)
    # mov.b32 lets ptxas merge the halves in the second conversion on Hopper.
    return ttgl.inline_asm_elementwise("mov.b32 $0, {$1, $2};", "=r,h,h", [lo, hi], dtype=ttgl.uint32, is_pure=True,
                                       pack=1)


@jit
def pack_e2m1x2(a, b):
    """Pack two broadcastable float32 values as E2M1 into uint8, with a in the low nibble.

    Requires NVIDIA compute capability 10.0 or higher.
    Round to nearest with ties to even and saturate to finite values.
    """
    ttgl.static_assert(target_info.cuda_capability_geq(10, 0), "pack_e2m1x2 requires NVIDIA SM100 or newer")
    a, b = ttgl.to_tensor(a), ttgl.to_tensor(b)
    ttgl.static_assert(a.dtype == ttgl.float32 and b.dtype == ttgl.float32, "pack_e2m1x2 requires float32 operands")
    return f32_to_e2m1x2_satfinite(b, a).to(ttgl.uint8)

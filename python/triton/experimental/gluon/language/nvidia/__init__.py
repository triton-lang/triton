from triton.language.core import extern_elementwise
from .. import _core as ttgl
from . import ampere
from . import hopper
from . import blackwell
from . import rubin

__all__ = ["ampere", "blackwell", "dp4a_s32", "hopper", "prmt", "rubin"]


def _word_intrinsic(symbol, args, result_dtype, semantic):
    args = [semantic.to_tensor(arg) for arg in args]
    types = tuple(arg.dtype for arg in args)
    if any(dtype not in (ttgl.int32, ttgl.uint32) for dtype in types):
        raise TypeError("expected int32 or uint32 operands")
    return extern_elementwise("", "", args, {types: (symbol, result_dtype)}, is_pure=True, _semantic=semantic)


@ttgl.builtin
def prmt(a, b, selector, _semantic=None):
    """Permute bytes of broadcastable 32-bit words, returning uint32.

    Number bytes from least to most significant, 0–3 in ``a`` and 4–7 in
    ``b``. Each of the four low nibbles of ``selector`` controls the
    corresponding output byte. Bits 0–2 select a byte. Bit 3 replaces it
    with its sign bit replicated eight times.
    """
    return _word_intrinsic("llvm.nvvm.prmt", [a, b, selector], ttgl.uint32, _semantic)


@ttgl.builtin
def dp4a_s32(a, b, acc, _semantic=None):
    """Add the dot product of four signed int8 lanes in each word of ``a`` and ``b`` to ``acc``.

    The 32-bit operands broadcast together. The int32 result wraps modulo ``2**32``.
    """
    return _word_intrinsic("llvm.nvvm.idp4a.s.s", [a, b, acc], ttgl.int32, _semantic)

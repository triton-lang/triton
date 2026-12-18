"""Compile-only tests for RDNA1/RDNA2 (gfx10). No gfx10 hardware required.

gfx10 has no WMMA/MFMA, so tt.dot lowers to FMA. gfx1010 additionally lacks
the v_dot2_f32_f16 / v_dot4_i32_i8 instructions (gfx1011/1012/103x have them).
"""

import re

import pytest
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def add_kernel(x, y, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out + offs, tl.load(x + offs, mask=mask) + tl.load(y + offs, mask=mask), mask=mask)


@triton.jit
def dot_kernel(a, b, c, K: tl.constexpr, OUT: tl.constexpr):
    r = tl.arange(0, 16)
    k = tl.arange(0, K)
    A = tl.load(a + r[:, None] * K + k[None, :])
    B = tl.load(b + k[:, None] * 16 + r[None, :])
    tl.store(c + r[:, None] * 16 + r[None, :], tl.dot(A, B, out_dtype=OUT))


def _compile(fn, signature, constexprs, arch):
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    return triton.compile(src, target=GPUTarget("hip", arch, 32)).asm["amdgcn"]


@pytest.mark.parametrize("arch", ["gfx1010", "gfx1011", "gfx1012", "gfx1030"])
def test_elementwise_compiles(arch):
    sig = {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32", "BLOCK": "constexpr"}
    asm = _compile(add_kernel, sig, {"BLOCK": 1024}, arch)
    assert "global_load" in asm or "buffer_load" in asm


@pytest.mark.parametrize("arch", ["gfx1010", "gfx1011", "gfx1012", "gfx1030"])
@pytest.mark.parametrize("a_ty,out_ty,out_str", [("*fp16", tl.float32, "*fp32"), ("*bf16", tl.float32, "*fp32"),
                                                 ("*i8", tl.int32, "*i32")])
def test_dot_compiles(arch, a_ty, out_ty, out_str):
    sig = {"a": a_ty, "b": a_ty, "c": out_str, "K": "constexpr", "OUT": "constexpr"}
    asm = _compile(dot_kernel, sig, {"K": 16, "OUT": out_ty}, arch)
    assert "wmma" not in asm
    if arch == "gfx1010":
        assert "v_dot2" not in asm and "v_dot4" not in asm
    if a_ty == "*bf16":
        assert "v_dot2" not in asm


@triton.jit
def tiled_dot_kernel(a, b, c, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        A = tl.load(a + rm[:, None] * K + (k + rk)[None, :])
        B = tl.load(b + (k + rk)[:, None] * BN + rn[None, :])
        acc += tl.dot(A, B)
    tl.store(c + rm[:, None] * BN + rn[None, :], acc)


# gfx1010 has no v_dot2: fp16 operands are widened per element in the FMA
# lowering (v_fma_mix_f32); widening whole operand tensors spilled at 64x64.
def test_dot_fp16_widen_no_spill():
    arch, a_ty = "gfx1010", "*fp16"
    sig = {
        "a": a_ty, "b": a_ty, "c": "*fp32", "K": "constexpr", "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"
    }
    asm = _compile(tiled_dot_kernel, sig, {"K": 256, "BM": 64, "BN": 64, "BK": 32}, arch)
    assert "v_dot2" not in asm and "v_fma_mix_f32" in asm
    assert re.search(r"\.vgpr_spill_count:\s+0\b", asm)

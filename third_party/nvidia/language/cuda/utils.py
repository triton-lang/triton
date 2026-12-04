from triton.language import core


@core.extern
def globaltimer(_semantic=None):
    return core.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l", [], dtype=core.int64, is_pure=False, pack=1,
                                       _semantic=_semantic)


@core.extern
def smid(_semantic=None):
    return core.extern_elementwise("", "", [], {
        (): ("llvm.nvvm.read.ptx.sreg.smid", core.int32),
    }, is_pure=True, _semantic=_semantic)


@core.builtin
def num_threads(_semantic=None):
    return core.constexpr(_semantic.builder.options.num_warps * 32)


@core.builtin
def num_warps(_semantic=None):
    return core.constexpr(_semantic.builder.options.num_warps)


@core.extern
def round_f32_to_tf32(x, rounding: core.constexpr, _semantic=None):
    """Round float32 to TF32, with ties to even (rn) or away from zero (rna)."""
    rounding = core._unwrap_if_constexpr(rounding)
    assert rounding in ("rn", "rna"), 'rounding must be "rn" or "rna"'
    intrinsic = f"llvm.nvvm.f2tf32.{rounding}"
    return core.extern_elementwise("", "", [x], {
        (core.float32, ): (intrinsic, core.float32),
    }, is_pure=True, _semantic=_semantic)


@core.extern
def min_xorsign_abs_f32(a, b, propagate_nan: core.constexpr = core.PropagateNan.NONE, _semantic=None):
    """Minimum magnitude with XORed signs and optional NaN propagation."""
    propagate_nan = core._unwrap_if_constexpr(propagate_nan)
    if propagate_nan == core.PropagateNan.ALL:
        symbol = "llvm.nvvm.fmin.nan.xorsign.abs.f"
    elif propagate_nan == core.PropagateNan.NONE:
        symbol = "llvm.nvvm.fmin.xorsign.abs.f"
    else:
        raise ValueError(f"Unexpected propagate_nan {propagate_nan}")
    return core.extern_elementwise("", "", [a, b], {
        (core.float32, core.float32): (symbol, core.float32),
    }, is_pure=True, _semantic=_semantic)


@core.extern
def max_xorsign_abs_f32(a, b, propagate_nan: core.constexpr = core.PropagateNan.NONE, _semantic=None):
    """Maximum magnitude with XORed signs and optional NaN propagation."""
    propagate_nan = core._unwrap_if_constexpr(propagate_nan)
    if propagate_nan == core.PropagateNan.ALL:
        symbol = "llvm.nvvm.fmax.nan.xorsign.abs.f"
    elif propagate_nan == core.PropagateNan.NONE:
        symbol = "llvm.nvvm.fmax.xorsign.abs.f"
    else:
        raise ValueError(f"Unexpected propagate_nan {propagate_nan}")
    return core.extern_elementwise("", "", [a, b], {
        (core.float32, core.float32): (symbol, core.float32),
    }, is_pure=True, _semantic=_semantic)


@core.builtin
def _cuda_capability(_semantic=None):
    # Use the compilation target even when cross-compiling on another device.
    options = _semantic.builder.options
    return core.constexpr(int(options.arch[2:]) if options.backend_name == "cuda" else 0)


def _word_intrinsic(symbol, args, result_dtype, semantic):
    args = [semantic.to_tensor(arg) for arg in args]
    types = tuple(arg.dtype for arg in args)
    if any(dtype not in (core.int32, core.uint32) for dtype in types):
        raise TypeError("expected int32 or uint32 operands")
    return core.extern_elementwise("", "", args, {types: (symbol, result_dtype)}, is_pure=True, _semantic=semantic)


@core.extern
def prmt(a, b, selector, _semantic=None):
    """Permute bytes of broadcastable 32-bit words, returning uint32.

    Number bytes from least to most significant, 0–3 in ``a`` and 4–7 in
    ``b``. Each of the four low nibbles of ``selector`` controls the
    corresponding output byte. Bits 0–2 select a byte. Bit 3 replaces it
    with its sign bit replicated eight times.
    """
    return _word_intrinsic("llvm.nvvm.prmt", [a, b, selector], core.uint32, _semantic)


@core.extern
def dp4a_s32(a, b, acc, _semantic=None):
    """Add the dot product of four signed int8 lanes in each word of ``a`` and ``b`` to ``acc``.

    The 32-bit operands broadcast together. The int32 result wraps modulo ``2**32``.
    """
    return _word_intrinsic("llvm.nvvm.idp4a.s.s", [a, b, acc], core.int32, _semantic)


@core.extern
def f32_to_e4m3x2_satfinite(hi, lo, _semantic=None):
    """Round two float32 values to finite E4M3, with hi in the high byte."""
    return core.extern_elementwise("", "", [hi, lo, False], {
        (core.float32, core.float32, core.int1): ("llvm.nvvm.ff.to.e4m3x2.rn", core.uint16),
    }, is_pure=True, _semantic=_semantic)


@core.extern
def f32_to_e2m1x2_satfinite(hi, lo, _semantic=None):
    """Round two float32 values to finite E2M1, with hi in the high nibble."""
    return core.extern_elementwise("", "", [hi, lo, False], {
        (core.float32, core.float32, core.int1): ("llvm.nvvm.ff.to.e2m1x2.rn.satfinite", core.uint16),
    }, is_pure=True, _semantic=_semantic)


@core.builtin
def to_fp6(x, format: core.constexpr, _semantic=None):
    """Round FP32, FP16 or BF16 to finite FP6, returning one zero-padded uint8 code per element."""
    format = core._unwrap_if_constexpr(format)
    if format not in ("e2m3", "e3m2"):
        raise ValueError("FP6 format must be 'e2m3' or 'e3m2'")
    if x.dtype not in (core.float32, core.float16, core.bfloat16):
        raise ValueError("to_fp6 requires FP32, FP16 or BF16 input")
    if x.dtype != core.float32 and _semantic.builder.codegen_fns["get_ptx_version"]() >= 91:
        src = "f16x2" if x.dtype == core.float16 else "bf16x2"
        asm, constraints = f"cvt.rn.satfinite.{format}x2.{src} $0, $1;", "=h,r"
    else:
        x = _semantic.cast(x, core.float32)
        asm, constraints = f"cvt.rn.satfinite.{format}x2.f32 $0, $2, $1;", "=h,f,f"
    return core.inline_asm_elementwise(asm, constraints, [x], dtype=core.uint8, is_pure=True, pack=2,
                                       _semantic=_semantic)


@core.extern
def exp2_ftz(x, _semantic=None):
    """Approximate 2**x with flush-to-zero behavior."""
    return core.extern_elementwise("", "", [x], {
        (core.float32, ): ("llvm.nvvm.ex2.approx.ftz.f32", core.float32),
    }, is_pure=True, _semantic=_semantic)


# ----- FP8E4M3B15 ------
# This data-type is a variant of the standard FP8E4M3 format.
# It was designed for fast software conversion to FP16 on
# nvidia GPUs that do not support it natively.
# This is the same format as FP8E4M3Nv, but:
#   - the exponent bias is 15 instead of 7
#   - 0xff and 0x7f are mapped to +-1.750 instead of +-nan
@core.builtin
def convert_fp8e4b15_to_float16(arg, _semantic=None):
    return core.inline_asm_elementwise(
        "{                                      \n"
        ".reg .b32 a<2>, b<2>;                  \n"
        "prmt.b32 a0, 0, $2, 0x5746;            \n"
        "and.b32 b0, a0, 0x7f007f00;            \n"
        "and.b32 b1, a0, 0x00ff00ff;            \n"
        "and.b32 a1, a0, 0x00800080;            \n"
        "shr.b32  b0, b0, 1;                    \n"
        "add.u32 b1, b1, a1;                    \n"
        "lop3.b32 $0, b0, 0x80008000, a0, 0xf8; \n"
        "shl.b32 $1, b1, 7;                     \n"
        "}                                      \n", "=r,=r,r", [arg], dtype=core.float16, is_pure=True, pack=4,
        _semantic=_semantic)


@core.builtin
def convert_float16_to_fp8e4b15(arg, has_minx2, _semantic=None):
    asm = """{
            .reg .pred p<4>;
            .reg .b32 a<2>, b<2>;
            .reg .b16 c<4>;
            .reg .b16 max_val_f16;
            .reg .b32 max_val_f16x2;
            mov.b16 max_val_f16,   0x3F00;
            mov.b32 max_val_f16x2, 0x3F003F00;
            and.b32 a0, $1, 0x7fff7fff;
            and.b32 a1, $2, 0x7fff7fff;"""
    if has_minx2:
        asm += """min.f16x2 a0, a0, max_val_f16x2;
                  min.f16x2 a1, a1, max_val_f16x2;"""
    else:
        asm += """setp.lt.f16x2  p0|p1, a0, max_val_f16x2;
                  setp.lt.f16x2  p2|p3, a1, max_val_f16x2;
                  mov.b32 {c0, c1}, a0;
                  mov.b32 {c2, c3}, a1;
                  selp.b16  c0, c0, max_val_f16, p0;
                  selp.b16  c1, c1, max_val_f16, p1;
                  selp.b16  c2, c2, max_val_f16, p2;
                  selp.b16  c3, c3, max_val_f16, p3;
                  mov.b32 a0, {c0, c1};
                  mov.b32 a1, {c2, c3};"""
    asm += """mad.lo.u32 a0, a0, 2, 0x00800080;
              mad.lo.u32 a1, a1, 2, 0x00800080;
              lop3.b32 b0, $1, 0x80008000, a0, 0xea;
              lop3.b32 b1, $2, 0x80008000, a1, 0xea;
              prmt.b32 $0, b0, b1, 0x7531;
              }"""
    return core.inline_asm_elementwise(asm, "=r,r,r", [arg], dtype=core.float8e4b15, is_pure=True, pack=4,
                                       _semantic=_semantic)


@core.builtin
def convert_custom_float8(arg, dst_ty, fp_downcast_rounding, has_minx2, _semantic=None):
    if arg.type.scalar.is_fp8e4b15():
        if dst_ty.scalar in (core.float4e2m1x2, core.float8e8m0fnu):
            raise ValueError(f"Cannot cast {arg.type.scalar} to {dst_ty.scalar}")
        upcast_val = convert_fp8e4b15_to_float16(arg, _semantic=_semantic)
        return upcast_val.to(dst_ty.scalar, _semantic=_semantic)

    assert arg.type.scalar.is_fp16() or arg.type.scalar.is_fp32()
    downcast_val = arg
    if arg.type.scalar.is_fp32():
        downcast_val = downcast_val.to(core.float16, fp_downcast_rounding="rtz", _semantic=_semantic)
    downcast_val = convert_float16_to_fp8e4b15(downcast_val, has_minx2=has_minx2, _semantic=_semantic)
    return downcast_val


@core.builtin
def convert_custom_float8_sm80(arg, dst_ty, fp_downcast_rounding=None, _semantic=None):
    return convert_custom_float8(arg, dst_ty, fp_downcast_rounding, has_minx2=True, _semantic=_semantic)


@core.builtin
def convert_custom_float8_sm70(arg, dst_ty, fp_downcast_rounding=None, _semantic=None):
    return convert_custom_float8(arg, dst_ty, fp_downcast_rounding, has_minx2=False, _semantic=_semantic)

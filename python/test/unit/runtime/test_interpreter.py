import numpy as np
import pytest
import itertools

from triton._C.libtriton import interpreter as _interpreter
from triton._C.libtriton import ir
import triton.language as tl
from triton.runtime import interpreter


@pytest.mark.parametrize("value, expected_fp32", [
    (1.0, 1.0),
    (1.00000001, 1.0),
    (1.0000001, 1.0000001192092896),
    (0.99999999, 1.0),
    (2.0, 2.0),
])
def test_implicit_cvt_float_rounds_to_fp32(value, expected_fp32):
    result = interpreter._implicit_cvt(value)
    assert isinstance(result, tl.tensor)
    assert result.dtype == tl.float32
    assert result.handle.data.dtype == np.float32
    np.testing.assert_equal(result.handle.data[0], np.float32(expected_fp32))


@pytest.mark.parametrize("annotation, dtype", [
    ("fp16", tl.float16),
    ("bf16", tl.bfloat16),
    ("fp32", tl.float32),
    ("fp64", tl.float64),
])
def test_implicit_cvt_float_follows_annotation(annotation, dtype):
    result = interpreter._implicit_cvt(1.00000001, annotation)
    assert result.dtype == dtype
    assert result.handle.data.dtype == interpreter._get_np_dtype(dtype)


def test_implicit_cvt_bf16_truncates_like_launcher():
    # fp32 bits 0x3F80C000: keeping the upper half gives 0x3F80 (1.0); rounding would give 0x3F81.
    result = interpreter._implicit_cvt(1.005859375, "bf16")
    assert result.dtype == tl.bfloat16
    assert result.handle.data[0] == np.uint16(0x3F80)


def test_float_arg_precision_follows_annotation():
    import torch

    def default_fp32(out, x):
        tl.store(out, x > 1.0)

    def annotated_fp64(out, x: tl.float64):
        tl.store(out, x > 1.0)

    out = torch.zeros(2, dtype=torch.int32)
    interpreter.InterpretedFunction(default_fp32)[(1, )](out, 1.00000001)
    interpreter.InterpretedFunction(annotated_fp64)[(1, )](out[1:], 1.00000001)
    # 1.00000001 rounds to 1.0 in fp32 but stays above 1.0 in fp64, as in compiled kernels.
    assert out.tolist() == [0, 1]


def _element_ptrs(array: np.ndarray) -> np.ndarray:
    base = np.uint64(array.ctypes.data)
    offsets = np.arange(array.size, dtype=np.uint64) * np.uint64(array.itemsize)
    return (base + offsets).reshape(array.shape)


@pytest.mark.parametrize("dtype, prefix", [
    (tl.float16, "fcmpO"),
    (tl.float32, "fcmpO"),
    (tl.float64, "fcmpO"),
    (tl.float32, "fcmpU"),
    (tl.int32, "icmpS"),
    (tl.uint32, "icmpU"),
    (tl.int1, "icmpU"),
])
@pytest.mark.parametrize("op, expected", [
    ("LT", [True, False, False, False]),
    ("LE", [True, True, False, True]),
    ("GT", [False, False, True, False]),
    ("GE", [False, True, True, True]),
    ("EQ", [False, True, False, True]),
    ("NE", [True, False, True, False]),
])
def test_compare_op_return_type(dtype, prefix, op, expected):
    builder = interpreter.InterpreterBuilder()
    np_dtype = interpreter._get_np_dtype(dtype)
    lhs = interpreter.TensorHandle(np.array([0, 1, 2, 3], dtype=np_dtype), dtype)
    rhs = interpreter.TensorHandle(np.array([1, 1, 0, 3], dtype=np_dtype), dtype)
    if dtype.is_int() and op in ("EQ", "NE"):
        prefix = "icmp"
    result = getattr(builder, f"create_{prefix}{op}")(lhs, rhs)
    assert result.dtype == tl.int1
    assert result.data.dtype == np.bool_
    np.testing.assert_array_equal(result.data, expected)
    converted = builder.create_ui_to_fp(result, tl.float16)
    np.testing.assert_array_equal(converted.data, np.array(expected, dtype=np.float16))


def test_bf16_to_fp16_rounding_and_overflow():
    # Signed zeros, finite values, overflow, subnormal rounding, and infinities.
    bits = np.array([0x0000, 0x8000, 0x3F80, 0xBF80, 0x4781, 0xC781, 0x3300, 0x3301, 0x33C0, 0xB3C0, 0x7F80, 0xFF80],
                    dtype=np.uint16)
    expected = np.array(
        [0x0000, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x0000, 0x0001, 0x0002, 0x8002, 0x7C00, 0xFC00],
        dtype=np.uint16)
    src = interpreter.TensorHandle(bits, tl.bfloat16)
    with np.errstate(over="ignore"):
        result = interpreter.InterpreterBuilder().create_fp_to_fp(src, tl.float16, ir.ROUNDING_MODE.RTNE)
    np.testing.assert_array_equal(result.data.view(np.uint16), expected)


@pytest.mark.parametrize("method, value, expected", [
    # Just above a tie between two 16-bit values: rounding to fp32 first drops
    # the 2**-30 that breaks the tie, and the tie rounds down.
    ("get_fp16", 1 + 2**-11 + 2**-30, 0x3C01),
    ("get_bf16", 1 + 2**-8 + 2**-30, 0x3F81),
])
def test_16bit_float_constant_rounded_once(method, value, expected):
    result = getattr(interpreter.InterpreterBuilder(), method)(value)
    assert result.data.view(np.uint16)[0] == expected


def test_fp16_to_bf16_exact_values():
    bits = np.array([0x0000, 0x8000, 0x3C00, 0xBC00, 0x3C08, 0x0001, 0x7C00, 0xFC00, 0x7E00], dtype=np.uint16)
    expected = np.array([0x0000, 0x8000, 0x3F80, 0xBF80, 0x3F81, 0x3380, 0x7F80, 0xFF80, 0x7FC0], dtype=np.uint16)
    src = interpreter.TensorHandle(bits.view(np.float16), tl.float16)
    result = interpreter.InterpreterBuilder().create_fp_to_fp(src, tl.bfloat16, ir.ROUNDING_MODE.RTNE)
    np.testing.assert_array_equal(result.data, expected)


@pytest.mark.parametrize("src_dtype, dst_dtype, bits, expected", [
    (tl.float32, tl.bfloat16, [0x00008000, 0x00018000, 0x007F8000, 0x80008000], [0x0000, 0x0002, 0x0080, 0x8000]),
    (tl.float16, tl.bfloat16, [0x0001, 0x8001], [0x3380, 0xB380]),
    (tl.float8e4nv, tl.float8e5, [0x01, 0x02, 0x07], [0x18, 0x1C, 0x23]),
])
def test_float_conversion_subnormal_rounding(src_dtype, dst_dtype, bits, expected):
    uint_dtype = getattr(np, f"uint{src_dtype.primitive_bitwidth}")
    data = np.array(bits, dtype=uint_dtype).view(interpreter._get_np_dtype(src_dtype))
    result = interpreter._convert_float(data, src_dtype, dst_dtype, ir.ROUNDING_MODE.RTNE)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("src_dtype, codes, expected", [
    (tl.float8e4nv, [0x7F, 0xFF, 0x7E], [float('nan'), float('nan'), 448.0]),
    (tl.float8e5, [0x7C, 0xFC, 0x7D], [float('inf'), float('-inf'), float('nan')]),
    (tl.float8e4b8, [0x80, 0x7F], [float('nan'), 240.0]),
    (tl.float8e5b16, [0x80, 0x7F], [float('nan'), 57344.0]),
    (tl.float8e4b15, [0x7F], [1.875]),
])
def test_fp8_upcast_special_codes(src_dtype, codes, expected):
    # The FP8 Inf/NaN encodings must decode as such, not as finite numbers.
    data = np.array(codes, dtype=np.uint8)
    result = interpreter._convert_float(data, src_dtype, tl.float32, ir.ROUNDING_MODE.RTNE)
    for got, want in zip(result.view(np.float32).tolist(), expected):
        assert (np.isnan(got) and np.isnan(want)) or got == want


def test_atomic_poll_tensor_shares_timeout(monkeypatch) -> None:
    builder = interpreter.InterpreterBuilder()
    data = np.array([0, 0, 1], dtype=np.int32)
    addresses = _element_ptrs(data)
    ptr = interpreter.TensorHandle(addresses, tl.pointer_type(tl.int32))
    expected = interpreter.TensorHandle(np.ones(3, dtype=np.int32), tl.int32)
    timeout = interpreter.TensorHandle(np.array(2, dtype=np.uint64), tl.uint64)
    clock = itertools.count()
    monkeypatch.setattr(interpreter.time, "perf_counter_ns", lambda: next(clock))
    loads = []
    original_load = builder.create_load

    def load(element_ptr, *args):
        loads.append(element_ptr.data.item())
        return original_load(element_ptr, *args)

    monkeypatch.setattr(builder, "create_load", load)
    result = builder.create_atomic_poll(ptr, expected, timeout, None, None)

    np.testing.assert_array_equal(result.data, [False, False, True])
    # The first element exhausts the budget; later elements still get one load.
    assert loads == [addresses[0], addresses[0], addresses[1], addresses[2]]


def test_load_accepts_non_contiguous_ndarray_views() -> None:
    data = np.arange(12, dtype=np.int32).reshape(3, 4)
    ptrs = _element_ptrs(data)[:, ::2]
    mask = np.array([[True, False, True, False], [False, True, False, True], [True, True, False, False]])[:, ::2]
    other = (np.arange(12, dtype=np.int32).reshape(3, 4) + 100)[:, ::2]

    loaded = _interpreter.load(ptrs, mask, other, np.int32)

    np.testing.assert_array_equal(loaded, np.where(mask, data[:, ::2], other))


def test_store_accepts_non_contiguous_ndarray_views() -> None:
    dst = np.zeros((3, 4), dtype=np.int32)
    ptrs = _element_ptrs(dst)[:, 1::2]
    values = (np.arange(12, dtype=np.int32).reshape(3, 4) + 10)[:, 1::2]
    mask = np.array([[True, False, False, True], [False, True, True, False], [True, False, True, False]])[:, 1::2]

    _interpreter.store(ptrs, values, mask)

    expected = np.zeros((3, 4), dtype=np.int32)
    expected[:, 1::2] = np.where(mask, values, expected[:, 1::2])
    np.testing.assert_array_equal(dst, expected)


def test_atomic_rmw_accepts_non_contiguous_ndarray_views() -> None:
    dst = np.arange(12, dtype=np.int32).reshape(3, 4)
    ptrs = _element_ptrs(dst)[:, ::2]
    values = (np.arange(12, dtype=np.int32).reshape(3, 4) + 1)[:, ::2]
    mask = np.ones((3, 4), dtype=bool)[:, ::2]

    old = _interpreter.atomic_rmw(_interpreter.RMW_OP.ADD, ptrs, values, mask, _interpreter.MEM_SEMANTIC.RELAXED)

    original = np.arange(12, dtype=np.int32).reshape(3, 4)
    np.testing.assert_array_equal(old, original[:, ::2])
    original[:, ::2] += values
    np.testing.assert_array_equal(dst, original)


def test_atomic_cas_accepts_non_contiguous_ndarray_views() -> None:
    dst = np.arange(12, dtype=np.int32).reshape(3, 4)
    ptrs = _element_ptrs(dst)[:, ::2]
    expected = dst.copy()[:, ::2]
    desired = (np.arange(12, dtype=np.int32).reshape(3, 4) + 200)[:, ::2]

    old = _interpreter.atomic_cas(ptrs, expected, desired, _interpreter.MEM_SEMANTIC.RELAXED)

    original = np.arange(12, dtype=np.int32).reshape(3, 4)
    np.testing.assert_array_equal(old, original[:, ::2])
    original[:, ::2] = desired
    np.testing.assert_array_equal(dst, original)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_fma_broadcast_and_strides(dtype):
    x = np.arange(12, dtype=dtype).reshape(3, 4)[:, ::2]
    y = np.array(2, dtype=dtype)
    z = np.arange(2, dtype=dtype)
    handles = [interpreter.TensorHandle(value, getattr(tl, dtype)) for value in (x, y, z)]
    result = interpreter.InterpreterBuilder().create_fma(*handles)
    assert result.data.shape == x.shape
    assert result.data.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(result.data, x * y + z)


@pytest.mark.parametrize("compute_type", [tl.bfloat16, tl.float16])
@pytest.mark.parametrize("signed_scale", [False, True])
@pytest.mark.parametrize("rhs_scale", [False, True])
def test_dot_scaled_e8m0_boundaries(compute_type, signed_scale, rhs_scale):
    scales = np.repeat(np.array([0, 127, 128, 255], dtype=np.uint8), 8)[:, None]
    if signed_scale:
        scales = scales.view(np.int8)
    scales = interpreter.TensorHandle(scales, tl.int8 if signed_scale else tl.uint8)
    # Each packed byte contains two FP4 values of one.
    values = np.full((32, 16), 0x22, dtype=np.uint8)
    values = interpreter.TensorHandle(values.T if rhs_scale else values, tl.uint8)
    normal_bits = 0x3F80 if compute_type == tl.bfloat16 else 0x3C00
    normal = interpreter.TensorHandle(np.full((32, 32), normal_bits, dtype=np.uint16), compute_type)
    normal_format = ir.ScaleDotElemTypeTY.BF16 if compute_type == tl.bfloat16 else ir.ScaleDotElemTypeTY.FP16
    scaled_operand = (values, scales, ir.ScaleDotElemTypeTY.E2M1)
    normal_operand = (normal, None, normal_format)
    lhs, rhs = (normal_operand, scaled_operand) if rhs_scale else (scaled_operand, normal_operand)
    acc = interpreter.TensorHandle(np.zeros((32, 32), dtype=np.float32), tl.float32)
    result = interpreter.InterpreterBuilder().create_dot_scaled(*lhs, *rhs, False, True, True, acc)

    minimum = 2.0**-122 if compute_type == tl.bfloat16 else 0.0
    expected = np.repeat(np.array([minimum, 32.0, 64.0, np.nan], dtype=np.float32), 8)[:, None]
    expected = np.broadcast_to(expected, (32, 32))
    np.testing.assert_array_equal(result.data, expected.T if rhs_scale else expected)


@pytest.mark.parametrize("compute_type", [tl.bfloat16, tl.float16])
def test_dot_scaled_e4m3_scale_decoding(compute_type):
    # Cover +0.0, -0.0, positive/negative subnormals, normal values, max finite, and NaN.
    raw = np.array([0x00, 0x80, 0x01, 0x07, 0x81, 0x38, 0x3C, 0x40, 0xB8, 0x7E, 0xFE, 0x7F, 0xFF], dtype=np.uint8)
    expected = np.array(
        [0.0, -0.0, 2.0**-9, 7.0 * 2.0**-9, -(2.0**-9), 1.0, 1.5, 2.0, -1.0, 448.0, -448.0, np.nan, np.nan],
        dtype=np.float32,
    )
    got = interpreter._dot_scaled_scale_to_f32(interpreter.TensorHandle(raw, tl.float8e4nv), compute_type)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(np.signbit(got[:2]), np.array([False, True]))

    # Explicit E8M0 float8 dtype must still decode as unsigned E8M0 exponent bytes.
    e8m0_raw = np.array([0, 127, 128, 255], dtype=np.uint8)
    e8m0_got = interpreter._dot_scaled_scale_to_f32(interpreter.TensorHandle(e8m0_raw, tl.float8e8m0fnu), compute_type)
    e8m0_min = 2.0**-127 if compute_type == tl.bfloat16 else 0.0
    np.testing.assert_array_equal(e8m0_got, np.array([e8m0_min, 1.0, 2.0, np.nan], dtype=np.float32))


@pytest.mark.parametrize("vec_size", [16, 32])
@pytest.mark.parametrize("with_a_scale, with_b_scale", [(True, True), (True, False), (False, True)])
def test_dot_scaled_nvfp4_e4m3_scales(vec_size, with_a_scale, with_b_scale):
    import torch
    from triton.tools.mxfp import MXFP4Tensor

    def kernel(a_ptr, b_ptr, a_scale_ptr, b_scale_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               VEC_SIZE: tl.constexpr):
        offs_m = tl.arange(0, M)
        offs_n = tl.arange(0, N)
        offs_k_packed = tl.arange(0, K // 2)
        offs_scale_k = tl.arange(0, K // VEC_SIZE)
        a = tl.load(a_ptr + offs_m[:, None] * (K // 2) + offs_k_packed[None, :])
        b = tl.load(b_ptr + offs_k_packed[:, None] * N + offs_n[None, :])
        if a_scale_ptr is not None:
            a_scale = tl.load(a_scale_ptr + offs_m[:, None] * (K // VEC_SIZE) + offs_scale_k[None, :])
        else:
            a_scale = None
        if b_scale_ptr is not None:
            b_scale = tl.load(b_scale_ptr + offs_n[:, None] * (K // VEC_SIZE) + offs_scale_k[None, :])
        else:
            b_scale = None
        out = tl.dot_scaled(a, a_scale, "e2m1", b, b_scale, "e2m1")
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out)

    torch.manual_seed(0)
    M, N, K = 16, 16, 32
    a_fp4 = MXFP4Tensor(size=(M, K), device="cpu").random()
    b_fp4 = MXFP4Tensor(size=(N, K), device="cpu").random()
    a = a_fp4.to_packed_tensor(dim=1)
    b = b_fp4.to_packed_tensor(dim=1).T.contiguous()

    # Include normal, subnormal, zero, negative, and NaN E4M3 scale values.
    a_scale = torch.linspace(-2.0, 2.0, M * (K // vec_size),
                             dtype=torch.float32).reshape(M, K // vec_size).to(torch.float8_e4m3fn)
    b_scale = torch.linspace(0.0, 3.0, N * (K // vec_size),
                             dtype=torch.float32).reshape(N, K // vec_size).to(torch.float8_e4m3fn)
    a_scale[0, 0] = torch.tensor(2.0**-9, dtype=torch.float8_e4m3fn)
    a_scale[-1, 0] = torch.tensor(float("nan"), dtype=torch.float8_e4m3fn)
    b_scale[-1, 0] = torch.tensor(float("nan"), dtype=torch.float8_e4m3fn)

    a_scale_ref = a_scale.to(torch.float32).repeat_interleave(vec_size, dim=1) if with_a_scale else 1.0
    b_scale_ref = b_scale.to(torch.float32).repeat_interleave(vec_size, dim=1).T if with_b_scale else 1.0
    expected = torch.matmul(a_fp4.to(torch.float32) * a_scale_ref, b_fp4.to(torch.float32).T * b_scale_ref)

    out = torch.empty((M, N), dtype=torch.float32)
    interpreter.InterpretedFunction(kernel)[(1, )](
        a,
        b,
        a_scale if with_a_scale else None,
        b_scale if with_b_scale else None,
        out,
        M,
        N,
        K,
        vec_size,
    )
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4, equal_nan=True)


@pytest.mark.parametrize("shape", [(), (4, )])
def test_fpsan_namespace_normal_execution(shape):

    def kernel(shape: tl.constexpr):
        x = tl.full(shape, 1.0001, tl.float32)
        return tl.fpsan.barrier(x), tl.fpsan.homomorphic_cast(x, tl.float16)

    barrier = tl.fpsan.barrier
    cast = tl.fpsan.homomorphic_cast
    unchanged, narrowed = interpreter.InterpretedFunction(kernel)(shape)
    expected = np.full(shape, 1.0001, dtype=np.float32)
    np.testing.assert_array_equal(unchanged.handle.data, expected)
    np.testing.assert_array_equal(narrowed.handle.data, expected.astype(np.float16))
    assert unchanged.dtype == tl.float32
    assert narrowed.dtype == tl.float16
    assert tl.fpsan.barrier is barrier
    assert tl.fpsan.homomorphic_cast is cast


@pytest.mark.parametrize("fail", [False, True])
def test_nested_helper_restores_language(tmp_path, monkeypatch, fail):
    import importlib.util
    import torch

    source = tmp_path / "core_helper.py"
    source.write_text("import triton.language.core as core\n"
                      "def helper(out, fail):\n"
                      "    core.store(out, core.full((), 7, core.int32))\n"
                      "    if fail:\n"
                      "        raise ValueError('helper failed')\n")
    spec = importlib.util.spec_from_file_location("core_helper", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    helper = interpreter.InterpretedFunction(module.helper)

    def caller(out, helper: tl.constexpr, fail: tl.constexpr):
        helper(out, fail)
        tl.store(out, tl.load(out) + 1)

    original = tl.core.full
    # Restore module attributes even if the regression assertion fails.
    for name, value in vars(tl.core).copy().items():
        monkeypatch.setattr(tl.core, name, value)
    output = torch.zeros((), dtype=torch.int32)
    kernel = interpreter.InterpretedFunction(caller)
    if fail:
        with pytest.raises(interpreter.InterpreterError, match="helper failed"):
            kernel[(1, )](output, helper, fail)
    else:
        kernel[(1, )](output, helper, fail)
    assert output.item() == (7 if fail else 8)
    assert tl.core.full is original
    with pytest.raises(ValueError, match="_semantic"):
        tl.core.full((), 7, tl.int32)

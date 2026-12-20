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


@pytest.mark.parametrize("annotation, dtype, value, expected", [
    ("i8", tl.int8, 200, -56),
    ("u8", tl.uint8, 300, 44),
    ("i16", tl.int16, 40000, -25536),
    ("u16", tl.uint16, 70000, 4464),
    ("i32", tl.int32, 2**31, -2**31),
    ("u32", tl.uint32, 2**32 + 5, 5),
    ("i64", tl.int64, 100000, 100000),
    ("u64", tl.uint64, 1 << 40, 1 << 40),
    ("i64", tl.int64, True, 1),
    ("u32", tl.uint32, False, 0),
])
def test_implicit_cvt_int_follows_annotation(annotation, dtype, value, expected):
    result = interpreter._implicit_cvt(value, annotation)
    assert result.dtype == dtype
    np_dtype = interpreter._get_np_dtype(dtype)
    assert result.handle.data.dtype == np_dtype
    assert result.handle.data[0] == np_dtype.type(expected)


@pytest.mark.parametrize("value, annotation, expected", [
    (0, "u1", False),
    (1, "u1", True),
    (2, "u1", False),
    (3, "u1", True),
    (2**32 + 1, "u1", True),
    (True, "u1", True),
    (False, "u1", False),
    (True, None, True),
    (True, "typing.Optional[bool]", True),
])
def test_implicit_cvt_bool_and_u1(value, annotation, expected):
    result = interpreter._implicit_cvt(value, annotation)
    assert result.dtype == tl.int1
    assert result.handle.data.dtype == np.bool_
    assert bool(result.handle.data[0]) is expected


@pytest.mark.parametrize("value, annotation, dtype, expected", [
    (3, "fp16", tl.float16, np.float16(3.0)),
    (1, "bf16", tl.bfloat16, np.uint16(0x3F80)),
    (16777217, "fp32", tl.float32, np.float32(16777216.0)),
    (16777217, "fp64", tl.float64, np.float64(16777217.0)),
    (True, "fp32", tl.float32, np.float32(1.0)),
    (False, "fp64", tl.float64, np.float64(0.0)),
])
def test_implicit_cvt_int_to_float_annotation(value, annotation, dtype, expected):
    result = interpreter._implicit_cvt(value, annotation)
    assert result.dtype == dtype
    assert result.handle.data.dtype == interpreter._get_np_dtype(dtype)
    assert result.handle.data[0] == expected


@pytest.mark.parametrize("value, annotation", [
    (-1, "u8"),
    (-1, "u32"),
    (-1, "u64"),
    (-1, "u1"),
    (2**63, "i32"),
    (2**63, "i64"),
    (-2**63 - 1, "i64"),
    (2**64, "u32"),
    (2**64, "u64"),
    (2**64, "u1"),
    (10**400, "fp32"),
])
def test_implicit_cvt_overflow_errors(value, annotation):
    with pytest.raises(OverflowError):
        interpreter._implicit_cvt(value, annotation)


@pytest.mark.parametrize("annotation", ["i8", "i32", "i64", "u32", "u64", "u1"])
def test_implicit_cvt_rejects_float_for_int_annotation(annotation):
    with pytest.raises(TypeError):
        interpreter._implicit_cvt(1.5, annotation)


@pytest.mark.parametrize("annotation", [None, "typing.Optional[int]", "int | None", "Tensor"])
def test_implicit_cvt_int_fallback_and_int64_promotion(annotation):
    small = interpreter._implicit_cvt(7, annotation)
    assert small.dtype == tl.int32
    assert small.handle.data.dtype == np.int32

    promoted = interpreter._implicit_cvt(2**31, annotation)
    assert promoted.dtype == tl.int64
    assert promoted.handle.data.dtype == np.int64
    assert int(promoted.handle.data[0]) == 2**31


def test_scalar_arg_annotations_end_to_end():
    import torch

    IDX = tl.int64

    def scalar_kernel(out_i64, out_f32, stride: IDX, mask: tl.uint32, seed: tl.uint64, n: int, flag: bool,
                      scale: tl.float32, unannotated):
        tl.store(out_i64 + 0, stride * 100000)
        tl.store(out_i64 + 1, (mask - 2).to(tl.int64))
        tl.store(out_i64 + 2, seed.to(tl.int64))
        tl.store(out_i64 + 3, n.to(tl.int64))
        tl.store(out_i64 + 4, tl.where(flag, 7, 9).to(tl.int64))
        tl.store(out_i64 + 5, unannotated + unannotated)
        tl.store(out_f32, tl.exp(scale))

    def runtime_ann_kernel(out_i64, stride):
        tl.store(out_i64, stride * 100000)

    runtime_ann_kernel.__annotations__ = {"stride": tl.int64}

    out_i64 = torch.zeros(6, dtype=torch.int64)
    out_f32 = torch.zeros(1, dtype=torch.float32)
    interpreter.InterpretedFunction(scalar_kernel)[(1, )](out_i64, out_f32, 100000, 1, 1 << 40, 2**31, 2, 0, 2**31)
    assert out_i64.tolist() == [10000000000, 4294967295, 1 << 40, -2**31, 9, 2**32]
    assert out_f32.tolist() == [1.0]

    out_flag = torch.zeros(6, dtype=torch.int64)
    interpreter.InterpretedFunction(scalar_kernel)[(1, )](out_flag, out_f32, 1, 2, 0, 0, 1, 0, 1)
    assert out_flag[4].item() == 7

    out_runtime = torch.zeros(1, dtype=torch.int64)
    interpreter.InterpretedFunction(runtime_ann_kernel)[(1, )](out_runtime, 100000)
    assert out_runtime.tolist() == [10000000000]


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

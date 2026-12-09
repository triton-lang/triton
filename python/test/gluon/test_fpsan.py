# ruff: noqa: F821
import itertools
import re
import numpy as np
import pytest
import torch

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton import language as tl
from triton._internal_testing import is_blackwell, is_cuda, is_hip, is_hip_cdna3, is_hip_cdna4, is_hip_cdna5, is_hopper, is_interpreter
from triton._internal_testing import is_blackwell_ultra
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2
from triton.experimental.gluon.language.nvidia import hopper
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    TensorMemoryScalesLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_commit,
    tcgen05_copy,
    tcgen05_mma,
    tcgen05_mma_scaled,
)

THREADS_PER_WARP = triton.runtime.driver.active.get_current_target().warp_size


def _hip_device_supports_fpsan():
    return is_hip_cdna3() or is_hip_cdna4() or is_hip_cdna5()


def _require_cuda_backend(device: str):
    # CUDA and HIP both use torch device 'cuda'. fpsan is plumbed through both CUDAOptions and HIPOptions.
    if device != "cuda":
        pytest.skip("fpsan tests require torch device 'cuda'")
    if is_interpreter():
        pytest.skip("fpsan tests require a real backend (not the interpreter)")
    if not (is_cuda() or is_hip()):
        pytest.skip("fpsan tests require CUDA or HIP")
    if is_hip() and not _hip_device_supports_fpsan():
        pytest.skip("fpsan is not supported on this HIP device")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")


def _as_u32(x_i32: np.ndarray) -> np.ndarray:
    assert x_i32.dtype == np.int32
    return x_i32.view(np.uint32)


def _u32_to_i32(x_u32: np.ndarray) -> np.ndarray:
    assert x_u32.dtype == np.uint32
    return x_u32.view(np.int32)


def _low_mask_u64(bitwidth: int) -> np.uint64:
    return np.uint64(2**bitwidth - 1)


def _inv_odd_u64(a: np.uint64) -> np.uint64:
    with np.errstate(over="ignore"):
        x = np.uint64(2) - a
        for _ in range(5):
            x = np.uint64(x * (np.uint64(2) - np.uint64(a * x)))
        return x


def _mix_config(bitwidth: int, one_bits: int) -> tuple[np.uint64, np.uint64, np.uint64, int, np.uint64, np.uint64]:
    with np.errstate(over="ignore"):
        full_mask = _low_mask_u64(bitwidth)
        sign_mask = np.uint64(1 << (bitwidth - 1))
        mag_mask = sign_mask - np.uint64(1)
        shift = int((one_bits & -one_bits).bit_length() - 1)
        y = (np.uint64(one_bits) * np.uint64(14940041)) & mag_mask
        z = y ^ (y >> np.uint64(shift))
        mul_b_pos = _inv_odd_u64(z) & full_mask
        mul_b_neg = (mul_b_pos * mag_mask) & full_mask
        return full_mask, sign_mask, mag_mask, shift, mul_b_pos, mul_b_neg


def _xor_shift_right_u64(x: np.ndarray, shift: int) -> np.ndarray:
    return x ^ (x >> np.uint64(shift))


def _inverse_xor_shift_right_u64(x: np.ndarray, shift: int, bitwidth: int) -> np.ndarray:
    while shift < bitwidth:
        x = _xor_shift_right_u64(x, shift)
        shift *= 2
    return x


def _mix_float_bits_to_payload_u64(bits, bitwidth: int, one_bits: int) -> np.ndarray:
    full_mask, sign_mask, mag_mask, shift, mul_b_pos, mul_b_neg = _mix_config(bitwidth, one_bits)
    x = bits.astype(np.uint64) & full_mask
    neg = (x & sign_mask) != 0
    sign = np.where(neg, sign_mask, np.uint64(0))
    y = (((x ^ sign) * np.uint64(14940041)) & mag_mask)
    z = _xor_shift_right_u64(y, shift)
    factor = np.where(neg, mul_b_neg, mul_b_pos)
    return (((z * factor) & mag_mask) ^ sign) & full_mask


def _unmix_payload_u64_to_float_bits(payload, bitwidth: int, one_bits: int) -> np.ndarray:
    full_mask, sign_mask, mag_mask, shift, mul_b_pos, mul_b_neg = _mix_config(bitwidth, one_bits)
    v = payload.astype(np.uint64) & full_mask
    neg = (v & sign_mask) != 0
    sign = np.where(neg, sign_mask, np.uint64(0))
    factor = np.where(neg, _inv_odd_u64(mul_b_neg), _inv_odd_u64(mul_b_pos))
    z = (((v ^ sign) * factor) & mag_mask)
    y = _inverse_xor_shift_right_u64(z, shift, bitwidth)
    x = (y * _inv_odd_u64(np.uint64(14940041))) & mag_mask
    return (x ^ sign) & full_mask


def _mix_f32_bits_to_payload_u32(x_i32: np.ndarray) -> np.ndarray:
    return _mix_float_bits_to_payload_u64(_as_u32(x_i32), 32, 0x3F800000).astype(np.uint32)


def _unmix_payload_u32_to_f32_bits_i32(v_u32: np.ndarray) -> np.ndarray:
    assert v_u32.dtype == np.uint32
    return _u32_to_i32(_unmix_payload_u64_to_float_bits(v_u32, 32, 0x3F800000).astype(np.uint32))


@pytest.mark.parametrize(("constant", "trailing_zeros"), [
    (240.0, 0),
    (448.0, 0),
    (57344.0, 2),
    (1 / 240, 0),
    (1 / 448, 0),
    (1.702, 0),
    (2.5, 1),
    (2.827, 0),
    (1e-5, 0),
    (1e-6, 0),
])
def test_float_payload_common_constant_valuation(constant, trailing_zeros):
    bits = np.asarray([constant], dtype=np.float32).view(np.int32)
    payload = int(_mix_f32_bits_to_payload_u32(bits)[0])
    assert payload & -payload == 1 << trailing_zeros


def _cast_float_payload_u64(payload, src_bitwidth: int, dst_bitwidth: int) -> np.ndarray:
    src_mask = _low_mask_u64(src_bitwidth)
    x = payload.astype(np.uint64) & src_mask
    if dst_bitwidth == src_bitwidth:
        return x

    sign = np.uint64(1 << (src_bitwidth - 1))
    if dst_bitwidth > src_bitwidth:
        extension = _low_mask_u64(dst_bitwidth) ^ _low_mask_u64(src_bitwidth)
        return np.where((x & sign) != 0, x | extension, x) & _low_mask_u64(dst_bitwidth)

    dst_mask = _low_mask_u64(dst_bitwidth)
    low = x & dst_mask
    low_sign = np.uint64(1 << (dst_bitwidth - 1))
    extension = src_mask ^ dst_mask
    canonical = np.where((low & low_sign) != 0, low | extension, low)
    residual = x ^ canonical
    multiplier = (np.uint64(3511) & dst_mask) * (src_mask // dst_mask)
    with np.errstate(over="ignore"):
        high = ((residual * multiplier) & src_mask) >> np.uint64(src_bitwidth - dst_bitwidth)
    high ^= high >> np.uint64(dst_bitwidth // 2)
    return (low ^ high) & dst_mask


@pytest.mark.parametrize(("src_bitwidth", "dst_bitwidth"), [(8, 16), (8, 32), (16, 32), (16, 64), (32, 64)])
def test_float_payload_upcast_downcast_identity(src_bitwidth, dst_bitwidth):
    rs = np.random.RandomState(src_bitwidth * 257 + dst_bitwidth)
    payload = rs.randint(0, 1 << src_bitwidth, size=1024, dtype=np.uint64)
    payload[:3] = np.asarray([0, 1, _low_mask_u64(src_bitwidth)], dtype=np.uint64)
    widened = _cast_float_payload_u64(payload, src_bitwidth, dst_bitwidth)
    narrowed = _cast_float_payload_u64(widened, dst_bitwidth, src_bitwidth)
    np.testing.assert_array_equal(narrowed, payload)


@pytest.mark.parametrize(("src_bitwidth", "dst_bitwidth"), [(16, 8), (32, 8), (32, 16), (64, 8), (64, 16), (64, 32)])
def test_float_payload_downcast_mixes_every_discarded_bit(src_bitwidth, dst_bitwidth):
    rng = np.random.default_rng(src_bitwidth * 257 + dst_bitwidth)
    src_mask = _low_mask_u64(src_bitwidth)
    payload = rng.integers(0, np.iinfo(np.uint64).max, size=512, dtype=np.uint64) & src_mask
    payload[:5] = np.asarray([0, 1, src_mask, 1 << (src_bitwidth - 1), 1 << (dst_bitwidth - 1)], dtype=np.uint64)
    expected = _cast_float_payload_u64(payload, src_bitwidth, dst_bitwidth)

    for bit in range(dst_bitwidth, src_bitwidth):
        flipped = payload ^ (np.uint64(1) << np.uint64(bit))
        actual = _cast_float_payload_u64(flipped, src_bitwidth, dst_bitwidth)
        assert np.all(actual != expected), f"{src_bitwidth}-to-{dst_bitwidth} discarded bit {bit}"


@pytest.mark.parametrize(("src_bitwidth", "dst_bitwidth", "x", "y"), [
    (16, 8, 0x0003, 0x0101),
    (32, 16, 0x00000003, 0x00023456),
])
def test_float_payload_downcast_is_not_multiplicative(src_bitwidth, dst_bitwidth, x, y):
    src_mask = _low_mask_u64(src_bitwidth)
    dst_mask = _low_mask_u64(dst_bitwidth)
    x = np.asarray([x], dtype=np.uint64)
    y = np.asarray([y], dtype=np.uint64)
    with np.errstate(over="ignore"):
        product = (x * y) & src_mask
        downcast_product = _cast_float_payload_u64(product, src_bitwidth, dst_bitwidth)
        product_downcasts = (_cast_float_payload_u64(x, src_bitwidth, dst_bitwidth) *
                             _cast_float_payload_u64(y, src_bitwidth, dst_bitwidth)) & dst_mask
    assert downcast_product[0] != product_downcasts[0]


_FLOAT_DTYPE_INFO = {
    "f64": (64, 0x3FF0000000000000, np.int64, torch.int64, torch.float64, gl.float64),
    "f32": (32, 0x3F800000, np.int32, torch.int32, torch.float32, gl.float32),
    "f16": (16, 0x3C00, np.int16, torch.int16, torch.float16, gl.float16),
    "bf16": (16, 0x3F80, np.int16, torch.int16, torch.bfloat16, gl.bfloat16),
    "e4m3": (8, 0x38, np.int8, torch.int8, torch.float8_e4m3fn, gl.float8e4nv),
    "e5m2": (8, 0x3C, np.int8, torch.int8, torch.float8_e5m2, gl.float8e5),
    "e4m3fnuz": (8, 0x40, np.int8, torch.int8, torch.float8_e4m3fnuz, gl.float8e4b8),
    "e5m2fnuz": (8, 0x40, np.int8, torch.int8, torch.float8_e5m2fnuz, gl.float8e5b16),
}


def _float_dtype_info(dtype: str):
    return _FLOAT_DTYPE_INFO[dtype]


def _float_payload_edges(bitwidth: int) -> np.ndarray:
    assert bitwidth in (8, 16, 32, 64)
    boundaries = [8]
    if bitwidth > 16:
        boundaries.append(bitwidth // 2)
    edges = [0, 1]
    for boundary in boundaries:
        if boundary < bitwidth:
            edges.extend([(1 << boundary) - 1, 1 << boundary])
    sign = 1 << (bitwidth - 1)
    edges.extend([sign - 1, sign, sign + 1, (1 << bitwidth) - 1])
    return np.asarray(edges, dtype=np.uint64)


def _random_float_bits(rs: np.random.RandomState, shape, dtype: str) -> np.ndarray:
    bitwidth, one_bits, np_storage_dtype, _, _, _ = _float_dtype_info(dtype)
    high = np.iinfo(np.uint64).max if bitwidth == 64 else 1 << bitwidth
    payload = rs.randint(0, high, size=shape, dtype=np.uint64)
    edges = _float_payload_edges(bitwidth)
    edge_count = min(payload.size, len(edges))
    payload.reshape(-1)[:edge_count] = edges[:edge_count]
    bits = _unmix_payload_u64_to_float_bits(payload, bitwidth, one_bits)
    np_unsigned_dtype = np.dtype(f"u{bitwidth // 8}")
    return bits.astype(np_unsigned_dtype).view(np_storage_dtype)


def _as_float_bits_tensor(bits: np.ndarray, dtype: str):
    _, _, _, torch_storage_dtype, torch_dtype, _ = _float_dtype_info(dtype)
    storage = torch.tensor(bits, device="cuda", dtype=torch_storage_dtype)
    return storage, triton.TensorWrapper(storage, dtype=torch_dtype)


def _mix_float_bits(bits: np.ndarray, dtype: str) -> np.ndarray:
    bitwidth, one_bits, _, _, _, _ = _float_dtype_info(dtype)
    return _mix_float_bits_to_payload_u64(bits, bitwidth, one_bits)


def _unmix_payload_to_float_bits(payload: np.ndarray, dtype: str) -> np.ndarray:
    bitwidth, one_bits, np_storage_dtype, _, _, _ = _float_dtype_info(dtype)
    bits = _unmix_payload_u64_to_float_bits(payload, bitwidth, one_bits)
    np_unsigned_dtype = np.dtype(f"u{bitwidth // 8}")
    return bits.astype(np_unsigned_dtype).view(np_storage_dtype)


def _cast_float_bits(bits: np.ndarray, src_dtype: str, dst_dtype: str) -> np.ndarray:
    src_width = _float_dtype_info(src_dtype)[0]
    dst_width = _float_dtype_info(dst_dtype)[0]
    payload = _cast_float_payload_u64(_mix_float_bits(bits, src_dtype), src_width, dst_width)
    return _unmix_payload_to_float_bits(payload, dst_dtype)


def _mul_float_bits(x_bits: np.ndarray, y_bits: np.ndarray, dtype: str) -> np.ndarray:
    bitwidth = _float_dtype_info(dtype)[0]
    with np.errstate(over="ignore"):
        payload = _mix_float_bits(x_bits, dtype) * _mix_float_bits(y_bits, dtype)
    return _unmix_payload_to_float_bits(payload & _low_mask_u64(bitwidth), dtype)


def _payload_u32_to_f32_bits_i32(x_u64: np.ndarray) -> np.ndarray:
    return _unmix_payload_u32_to_f32_bits_i32((x_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32))


def _expected_add_i32(x_i32: np.ndarray, y_i32: np.ndarray) -> np.ndarray:
    x_u32 = _mix_f32_bits_to_payload_u32(x_i32).astype(np.uint64)
    y_u32 = _mix_f32_bits_to_payload_u32(y_i32).astype(np.uint64)
    return _payload_u32_to_f32_bits_i32(x_u32 + y_u32)


def _expected_sub_i32(x_i32: np.ndarray, y_i32: np.ndarray) -> np.ndarray:
    x_u32 = _mix_f32_bits_to_payload_u32(x_i32).astype(np.uint64)
    y_u32 = _mix_f32_bits_to_payload_u32(y_i32).astype(np.uint64)
    return _payload_u32_to_f32_bits_i32(x_u32 - y_u32)


def _expected_neg_i32(x_i32: np.ndarray) -> np.ndarray:
    x_u32 = _mix_f32_bits_to_payload_u32(x_i32).astype(np.uint64)
    return _payload_u32_to_f32_bits_i32(np.uint64(0) - x_u32)


def _expected_mul_i32(x_i32: np.ndarray, y_i32: np.ndarray) -> np.ndarray:
    x_u32 = _mix_f32_bits_to_payload_u32(x_i32).astype(np.uint64)
    y_u32 = _mix_f32_bits_to_payload_u32(y_i32).astype(np.uint64)
    return _payload_u32_to_f32_bits_i32(x_u32 * y_u32)


def _expected_min_i32(x_i32: np.ndarray, y_i32: np.ndarray) -> np.ndarray:
    x = _u32_to_i32(_mix_f32_bits_to_payload_u32(x_i32))
    y = _u32_to_i32(_mix_f32_bits_to_payload_u32(y_i32))
    return _unmix_payload_u32_to_f32_bits_i32(np.minimum(x, y).astype(np.int32).view(np.uint32))


def _expected_max_i32(x_i32: np.ndarray, y_i32: np.ndarray) -> np.ndarray:
    x = _u32_to_i32(_mix_f32_bits_to_payload_u32(x_i32))
    y = _u32_to_i32(_mix_f32_bits_to_payload_u32(y_i32))
    return _unmix_payload_u32_to_f32_bits_i32(np.maximum(x, y).astype(np.int32).view(np.uint32))


def _expected_clamp_i32(x_i32: np.ndarray, lo_i32: np.ndarray, hi_i32: np.ndarray) -> np.ndarray:
    x = _u32_to_i32(_mix_f32_bits_to_payload_u32(x_i32))
    lo = _u32_to_i32(_mix_f32_bits_to_payload_u32(lo_i32))
    hi = _u32_to_i32(_mix_f32_bits_to_payload_u32(hi_i32))
    clamped = np.minimum(np.maximum(x, lo), hi)
    return _unmix_payload_u32_to_f32_bits_i32(clamped.astype(np.int32).view(np.uint32))


def _expected_srem_i32(x_i32: np.ndarray, y_i32: np.ndarray) -> np.ndarray:
    # Match LLVM srem semantics: remainder after trunc-toward-zero division.
    # NOTE: Python/NumPy '%' uses floor division for negatives, so we implement explicitly.
    #
    # In fpsan mode we force denominator non-zero using `den | 1` in the *payload* domain.
    x = _u32_to_i32(_mix_f32_bits_to_payload_u32(x_i32)).astype(np.int64)
    y_safe_u32 = (_mix_f32_bits_to_payload_u32(y_i32) | np.uint32(1)).astype(np.uint32)
    y = _u32_to_i32(y_safe_u32).astype(np.int64)
    q = (np.sign(x) * np.sign(y) * (np.abs(x) // np.abs(y))).astype(np.int64)
    r = (x - q * y).astype(np.int32).view(np.uint32)
    return _unmix_payload_u32_to_f32_bits_i32(r)


def murmur64Mixer(h: np.uint64) -> np.uint64:
    with np.errstate(over="ignore"):
        h = np.uint64(h)
        h ^= h >> np.uint64(33)
        h = np.uint64(h * np.uint64(0xff51afd7ed558ccd))
        h ^= h >> np.uint64(33)
        h = np.uint64(h * np.uint64(0xc4ceb9fe1a85ec53))
        h ^= h >> np.uint64(33)
        return np.uint64(h)


OP_TO_ID_U64 = {
    "exp": np.uint64(0),
    "log": np.uint64(1),
    "exp2": np.uint64(2),
    "log2": np.uint64(3),
    "cos": np.uint64(4),
    "sin": np.uint64(5),
    "sqrt": np.uint64(6),
    "rsqrt": np.uint64(7),
    "erf": np.uint64(8),
    "floor": np.uint64(9),
    "ceil": np.uint64(10),
    "sqrt_rn": np.uint64(11),
    "barrier": np.uint64(12),
}

OP_TO_TAG_U32 = {name: np.uint32(murmur64Mixer(op_id) & np.uint64(0xFFFFFFFF)) for name, op_id in OP_TO_ID_U64.items()}
UNARY_TAG_MULTIPLIER_U64 = np.uint64(314159)


def _expected_unary_tag_payload_u32(x_u32: np.ndarray, op: str) -> np.ndarray:
    tag = OP_TO_TAG_U32[op].astype(np.uint64)
    x = x_u32.astype(np.uint64)
    out_u64 = (((x * UNARY_TAG_MULTIPLIER_U64) & np.uint64(0xFFFFFFFF)) ^ tag) * UNARY_TAG_MULTIPLIER_U64
    return (out_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def _expected_barrier_payload_u64(payload: np.ndarray, bitwidth: int) -> np.ndarray:
    mask = _low_mask_u64(bitwidth)
    x = payload.astype(np.uint64) ^ (murmur64Mixer(OP_TO_ID_U64["barrier"]) & mask)
    shift = np.uint64(bitwidth // 2)
    with np.errstate(over="ignore"):
        for multiplier in (0xff51afd7ed558ccd, 0xc4ceb9fe1a85ec53):
            x ^= x >> shift
            x = (x * np.uint64(multiplier)) & mask
    return x ^ (x >> shift)


def _expected_u32_inv(x_u32: np.ndarray) -> np.ndarray:

    def inv(d):
        d = int(d)
        if d == 0:
            return 0
        scale = d & -d
        return scale * pow(d // scale, -1, 2**32 // scale)

    return np.vectorize(inv, otypes=[np.uint32])(x_u32)


def _expected_div_payload_i32(x_i32: np.ndarray, y_i32: np.ndarray) -> np.ndarray:
    # fpsan division is defined as num_bits * u32_inv(den_bits) mod 2^32.
    num = _mix_f32_bits_to_payload_u32(x_i32).astype(np.uint64)
    inv = _expected_u32_inv(_mix_f32_bits_to_payload_u32(y_i32)).astype(np.uint64)
    return _payload_u32_to_f32_bits_i32(num * inv)


def _expected_exp2_i32(x_i32: np.ndarray) -> np.ndarray:
    x = _mix_f32_bits_to_payload_u32(x_i32)
    return _unmix_payload_u32_to_f32_bits_i32(np.power(np.uint32(3), x))


def _expected_exp2_i64(x_i64: np.ndarray) -> np.ndarray:
    x = _mix_float_bits(x_i64, "f64")
    return _unmix_payload_to_float_bits(np.power(np.uint64(3), x), "f64")


def _expected_exp_i32(x_i32: np.ndarray) -> np.ndarray:
    x = _mix_f32_bits_to_payload_u32(x_i32).astype(np.uint64)
    rcp_log2 = np.uint64(0x26a29a75)
    scaled = ((x * rcp_log2) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return _expected_exp2_i32(_unmix_payload_u32_to_f32_bits_i32(scaled))


def _expected_trig(x_bits: np.ndarray, dtype: str, op: str) -> np.ndarray:
    # Reference via complex exponentiation by squaring, wrapping in uint64.
    x = _mix_float_bits(x_bits, dtype)
    rcp5 = _inv_odd_u64(np.uint64(5))
    c, s = np.ones_like(x), np.zeros_like(x)
    with np.errstate(over="ignore"):
        a = -np.uint64(3) * rcp5
        b = np.uint64(4) * rcp5
        for bit in reversed(range(_float_dtype_info(dtype)[0])):
            c_double = c * c - s * s
            s_double = np.uint64(2) * c * s
            inc = (x & np.uint64(1 << bit)) != 0
            c = np.where(inc, a * c_double - b * s_double, c_double)
            s = np.where(inc, a * s_double + b * c_double, s_double)
    return _unmix_payload_to_float_bits(s if op == "sin" else c, dtype)


def _expected_unary_tag_i32(x_i32: np.ndarray, op: str) -> np.ndarray:
    # Keep this mapping in sync with UnaryOpId in FpSanitizer.cpp.
    out_u32 = _expected_unary_tag_payload_u32(_mix_f32_bits_to_payload_u32(x_i32), op)
    return _unmix_payload_u32_to_f32_bits_i32(out_u32)


def stable_string_hash_u64(s: str) -> np.uint64:
    with np.errstate(over="ignore"):
        h = np.uint64(14695981039346656037)
        for c in s.encode("utf-8"):
            h ^= np.uint64(c)
            h = np.uint64(h * np.uint64(1099511628211))
        return h


def _expected_extern_unary_tag_i32(x_i32: np.ndarray, symbol: str) -> np.ndarray:
    return _expected_extern_variadic_tag_i32([x_i32], symbol)


def _expected_extern_binary_tag_i32(x_i32: np.ndarray, y_i32: np.ndarray, symbol: str) -> np.ndarray:
    return _expected_extern_variadic_tag_i32([x_i32, y_i32], symbol)


def _rotl_u32(x_u32: np.ndarray, amount: int) -> np.ndarray:
    amount = amount & 31
    if amount == 0:
        return x_u32
    x = x_u32.astype(np.uint64)
    out_u32 = ((x << np.uint64(amount)) | (x >> np.uint64(32 - amount))) & np.uint64(0xFFFFFFFF)
    return out_u32.astype(np.uint32)


def _expected_extern_variadic_tag_i32(args_i32: list[np.ndarray], symbol: str, float_args=None) -> np.ndarray:
    if float_args is None:
        float_args = [True] * len(args_i32)
    tag = np.uint64(stable_string_hash_u64(symbol) & np.uint64(0xFFFFFFFF))
    total_u64 = np.zeros_like(_as_u32(args_i32[0]), dtype=np.uint64)
    for i, (arg, is_float) in enumerate(zip(args_i32, float_args)):
        arg_u32 = _mix_f32_bits_to_payload_u32(arg) if is_float else _as_u32(arg)
        rotated = _rotl_u32(arg_u32, i).astype(np.uint64)
        total_u64 = (total_u64 + rotated) & np.uint64(0xFFFFFFFF)
    out_u32 = (total_u64 ^ tag).astype(np.uint32)
    return _unmix_payload_u32_to_f32_bits_i32(out_u32)


UNARY_EXTERN_SYMBOLS = {
    "cuda": [
        ("tan", "__nv_tanf"),
        ("tanh", "__nv_tanhf"),
        ("log1p", "__nv_log1pf"),
        ("cbrt", "__nv_cbrtf"),
        ("round", "__nv_roundf"),
    ],
    "hip": [
        ("tan", "__ocml_tan_f32"),
        ("tanh", "__ocml_tanh_f32"),
        ("log1p", "__ocml_log1p_f32"),
        ("round", "__ocml_round_f32"),
    ],
}

BINARY_EXTERN_SYMBOLS = {
    "cuda": [
        ("atan2", "__nv_atan2f"),
        ("hypot", "__nv_hypotf"),
        ("pow", "__nv_powf"),
    ],
    "hip": [
        ("atan2", "__ocml_atan2_f32"),
        ("hypot", "__ocml_hypot_f32"),
        ("pow", "__ocml_pow_f32"),
    ],
}

TERNARY_EXTERN_SYMBOLS = {
    "cuda": [
        ("fma_rz", "__nv_fmaf_rz"),
    ],
    "hip": [],
}

MIXED_EXTERN_SYMBOLS = {
    "cuda": [
        ("ldexp", "__nv_ldexpf"),
    ],
    "hip": [
        ("ldexp", "__ocml_ldexp_f32"),
    ],
}


def _extern_backend_name() -> str:
    if is_hip():
        return "hip"
    return "cuda"


EXTERN_UNARY_CASES = UNARY_EXTERN_SYMBOLS[_extern_backend_name()]
EXTERN_BINARY_CASES = BINARY_EXTERN_SYMBOLS[_extern_backend_name()]
EXTERN_TERNARY_CASES = TERNARY_EXTERN_SYMBOLS[_extern_backend_name()]
EXTERN_MIXED_CASES = MIXED_EXTERN_SYMBOLS[_extern_backend_name()]


def _as_payload_np_unsigned(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if not isinstance(x, np.ndarray):
        raise TypeError(f"unsupported input type: {type(x)}")
    if x.dtype.kind in "iuf" and x.dtype.itemsize in (1, 2, 4, 8):
        return x.view(np.dtype(f"u{x.dtype.itemsize}"))
    raise TypeError(f"unsupported dtype for payload comparison: {x.dtype}")


def _assert_payload_equal(actual, expected) -> None:
    np.testing.assert_array_equal(_as_payload_np_unsigned(actual), _as_payload_np_unsigned(expected))


def _payload_equal(a, b) -> bool:
    return np.array_equal(_as_payload_np_unsigned(a), _as_payload_np_unsigned(b))


@gluon.jit
def _binop_kernel(x_ptr, y_ptr, out_ptr, n_elements, OP: gl.constexpr, BLOCK: gl.constexpr,
                  THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0.0)

    if OP == "add":
        z = x + y
    elif OP == "sub":
        z = x - y
    elif OP == "mul":
        z = x * y
    elif OP == "min":
        z = gl.minimum(x, y)
    elif OP == "max":
        z = gl.maximum(x, y)
    elif OP == "truediv":
        z = x / y
    elif OP == "fdiv":
        z = gl.fdiv(x, y)
    elif OP == "mod":
        z = x % y
    else:
        gl.static_assert(False, "unsupported OP")

    gl.store(out_ptr + offs, z, mask=mask)


@triton.jit
def _clamp_kernel(x_ptr, lo_ptr, hi_ptr, out_ptr, n_elements, PROPAGATE_NAN: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    lo = tl.load(lo_ptr + offs, mask=mask, other=0.0)
    hi = tl.load(hi_ptr + offs, mask=mask, other=0.0)
    if PROPAGATE_NAN:
        out = tl.clamp(x, lo, hi, propagate_nan=tl.PropagateNan.ALL)
    else:
        out = tl.clamp(x, lo, hi, propagate_nan=tl.PropagateNan.NONE)
    tl.store(out_ptr + offs, out, mask=mask)


@gluon.jit
def _constant_identity_kernel(x_ptr, out_ptr, n_elements, OP: gl.constexpr, BLOCK: gl.constexpr,
                              THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)

    if OP == "mul_one":
        z = x * 1.0
    elif OP == "add_zero":
        z = x + 0.0
    else:
        gl.static_assert(False, "unsupported OP")

    gl.store(out_ptr + offs, z, mask=mask)


@gluon.jit
def _reciprocal_involution_kernel(x_ptr, out_ptr, n_elements, BLOCK: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    z = 1.0 / (1.0 / x)
    gl.store(out_ptr + offs, z, mask=mask)


@gluon.jit
def _expect_zero_upper_triangle_kernel(x_ptr, out_ptr, N: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [THREADS_PER_WARP, 1], [4, 1], [1, 0])
    row = gl.arange(0, N, layout=gl.SliceLayout(1, layout))[:, None]
    col = gl.arange(0, N, layout=gl.SliceLayout(0, layout))[None, :]
    upper_triangle = col > row
    x = gl.load(x_ptr + row * N + col)
    x = gl.where(upper_triangle, x - 1.0e30, x)
    y = gl.exp(x)
    y = gl.expect_zero(y, upper_triangle)
    gl.store(out_ptr + row * N + col, y)


def test_expect_zero_upper_triangle_exp(device, fresh_knobs):
    _require_cuda_backend(device)

    N = 32
    torch.manual_seed(0)
    x = torch.randn((N, N), dtype=torch.float32, device="cuda")
    regular_out = torch.empty_like(x)
    fpsan_out = torch.empty_like(x)
    upper_triangle = torch.triu(torch.ones_like(x, dtype=torch.bool), diagonal=1)

    fresh_knobs.compilation.instrumentation_mode = ""
    _expect_zero_upper_triangle_kernel[(1, )](x, regular_out, N=N, THREADS_PER_WARP=THREADS_PER_WARP)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    _expect_zero_upper_triangle_kernel[(1, )](x, fpsan_out, N=N, THREADS_PER_WARP=THREADS_PER_WARP)

    assert torch.equal(regular_out[upper_triangle], torch.zeros_like(regular_out[upper_triangle]))
    assert torch.equal(fpsan_out[upper_triangle], torch.zeros_like(fpsan_out[upper_triangle]))
    assert not torch.equal(regular_out, fpsan_out)


@pytest.mark.parametrize("op", ["mul_one", "add_zero"])
def test_constant_identity_noop(device, op, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(2)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    grid = (triton.cdiv(n_elements, BLOCK), )
    _constant_identity_kernel[grid](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        n_elements,
        OP=op,
        BLOCK=BLOCK,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )

    _assert_payload_equal(out, x)


def test_reciprocal_involution(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(3)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    grid = (triton.cdiv(n_elements, BLOCK), )
    _reciprocal_involution_kernel[grid](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        n_elements,
        BLOCK=BLOCK,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )

    _assert_payload_equal(out, x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fpsan_softmax_shift_invariance(device, fresh_knobs, dtype):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit
    def kernel(Logits, Raw, Shifted):
        offsets = 2 * tl.program_id(0) + tl.arange(0, 2)
        x = tl.load(Logits + offsets)
        weights = tl.exp(x)
        tl.store(Raw + offsets, weights / tl.sum(weights, 0))
        tl.store(Shifted + offsets, tl.softmax(x))

    # Each row sums two odd exponential payloads to an even denominator.
    logits = torch.tensor([[1.0, 1.0], [1.0, 2.0]], device=device, dtype=dtype)
    raw = torch.empty_like(logits)
    shifted = torch.empty_like(logits)
    kernel[(logits.shape[0], )](logits, raw, shifted)
    _assert_payload_equal(raw, shifted)


@pytest.mark.parametrize(
    "op,expected_fn",
    [
        ("add", _expected_add_i32),
        ("sub", _expected_sub_i32),
        ("mul", _expected_mul_i32),
        ("min", _expected_min_i32),
        ("max", _expected_max_i32),
        ("truediv", _expected_div_payload_i32),
        ("fdiv", _expected_div_payload_i32),
        ("mod", _expected_srem_i32),
    ],
)
def test_binops_payload_semantics(device, op, expected_fn, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    # Use int32 storage but treat it as float32 via TensorWrapper so fpsan operates on payload bits.
    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(0)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    yw = triton.TensorWrapper(y, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _binop_kernel[grid](xw, yw, outw, n_elements, OP=op, BLOCK=BLOCK, THREADS_PER_WARP=THREADS_PER_WARP)

    out_np = out.cpu().numpy().astype(np.int32, copy=False)
    exp_np = expected_fn(x.cpu().numpy().astype(np.int32, copy=False), y.cpu().numpy().astype(np.int32, copy=False))
    _assert_payload_equal(out_np, exp_np)


@pytest.mark.parametrize("propagate_nan", [False, True], ids=["none", "all"])
def test_clamp_payload_semantics(device, propagate_nan, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(17)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    a = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    b = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)

    # Exercise payload carriers whose raw float representation is a NaN.
    nan_bits = np.array([0x7FC00000, 0x7F800001, 0xFFC12345, 0xFF800001], dtype=np.uint32).view(np.int32)
    x[:len(nan_bits)] = torch.from_numpy(nan_bits.copy()).to(device="cuda")

    x_np = x.cpu().numpy().astype(np.int32, copy=False)
    a_np = a.cpu().numpy().astype(np.int32, copy=False)
    b_np = b.cpu().numpy().astype(np.int32, copy=False)
    a_payload = _u32_to_i32(_mix_f32_bits_to_payload_u32(a_np))
    b_payload = _u32_to_i32(_mix_f32_bits_to_payload_u32(b_np))
    a_is_lower = a_payload <= b_payload
    lo_np = np.where(a_is_lower, a_np, b_np).astype(np.int32)
    hi_np = np.where(a_is_lower, b_np, a_np).astype(np.int32)

    lo = torch.from_numpy(lo_np).to(device="cuda")
    hi = torch.from_numpy(hi_np).to(device="cuda")
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    grid = (triton.cdiv(n_elements, BLOCK), )
    _clamp_kernel[grid](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(lo, dtype=torch.float32),
        triton.TensorWrapper(hi, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        n_elements,
        PROPAGATE_NAN=propagate_nan,
        BLOCK=BLOCK,
    )

    out_np = out.cpu().numpy().astype(np.int32, copy=False)
    exp_np = _expected_clamp_i32(x_np, lo_np, hi_np)
    _assert_payload_equal(out_np, exp_np)


@pytest.mark.parametrize(
    "op,expected_fn",
    [
        ("truediv", _expected_div_payload_i32),
        ("fdiv", _expected_div_payload_i32),
        ("mod", _expected_srem_i32),
    ],
)
def test_binops_payload_semantics_zero_denominator(device, op, expected_fn, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(123)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y[::7] = 0

    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    yw = triton.TensorWrapper(y, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _binop_kernel[grid](xw, yw, outw, n_elements, OP=op, BLOCK=BLOCK, THREADS_PER_WARP=THREADS_PER_WARP)

    out_np = out.cpu().numpy().astype(np.int32, copy=False)
    exp_np = expected_fn(x.cpu().numpy().astype(np.int32, copy=False), y.cpu().numpy().astype(np.int32, copy=False))
    _assert_payload_equal(out_np, exp_np)


@gluon.jit
def _unary_math_kernel(x_ptr, out_ptr, n_elements, OP: gl.constexpr, BLOCK: gl.constexpr,
                       THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    if OP == "neg":
        z = -x
    else:
        z = getattr(gl, OP)(x)
    gl.store(out_ptr + offs, z, mask=mask)


@gluon.jit
def _exp_binary_identity_kernel(x_ptr, y_ptr, out_ptr, n_elements, MODE: gl.constexpr, BLOCK: gl.constexpr,
                                THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0.0)
    if MODE == "exp_add":
        z = gl.exp(x + y)
    elif MODE == "exp_mul":
        z = gl.exp(x) * gl.exp(y)
    else:
        gl.static_assert(False, "unsupported MODE")
    gl.store(out_ptr + offs, z, mask=mask)


@gluon.jit
def _exp_scaled_identity_kernel(x_ptr, out_ptr, n_elements, MODE: gl.constexpr, BLOCK: gl.constexpr,
                                THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    if MODE == "exp":
        z = gl.exp(x)
    elif MODE == "exp2_scaled":
        z = gl.exp2(x * 1.44269504)
    else:
        gl.static_assert(False, "unsupported MODE")
    gl.store(out_ptr + offs, z, mask=mask)


@gluon.jit
def _exp_inverse_identity_kernel(x_ptr, out_ptr, n_elements, MODE: gl.constexpr, BLOCK: gl.constexpr,
                                 THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    if MODE == "exp_neg":
        z = gl.exp(-x)
    elif MODE == "exp_recip":
        z = 1.0 / gl.exp(x)
    else:
        gl.static_assert(False, "unsupported MODE")
    gl.store(out_ptr + offs, z, mask=mask)


@gluon.jit
def _cossin_identity_kernel(x_ptr, y_ptr, lhs_ptr, rhs_ptr, n_elements, MODE: gl.constexpr, BLOCK: gl.constexpr,
                            THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0.0)
    sx = gl.sin(x)
    sy = gl.sin(y)
    cx = gl.cos(x)
    cy = gl.cos(y)

    if MODE == "sin_add":
        lhs = gl.sin(x + y)
        rhs = sx * cy + cx * sy
    elif MODE == "sin_sub":
        lhs = gl.sin(x - y)
        rhs = sx * cy - cx * sy
    elif MODE == "cos_add":
        lhs = gl.cos(x + y)
        rhs = cx * cy - sx * sy
    elif MODE == "cos_sub":
        lhs = gl.cos(x - y)
        rhs = cx * cy + sx * sy
    elif MODE == "unit":
        lhs = cx * cx + sx * sx
        rhs = x * 0.0 + 1.0
    else:
        gl.static_assert(False, "unsupported MODE")

    gl.store(lhs_ptr + offs, lhs, mask=mask)
    gl.store(rhs_ptr + offs, rhs, mask=mask)


@pytest.mark.parametrize(
    "op",
    [
        "exp",
        "exp2",
        "neg",
        "log",
        "log2",
        "cos",
        "sin",
        "sqrt",
        "sqrt_rn",
        "rsqrt",
        "erf",
        "floor",
        "ceil",
    ],
)
def test_unary_math_identity(device, op, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256
    rs = np.random.RandomState(0)
    # Includes negative values for log/sqrt on purpose; fpsan works on payload bits.
    xf = rs.randn(n_elements).astype(np.float32)
    x_bits = xf.view(np.int32)

    x = torch.tensor(x_bits, dtype=torch.int32, device="cuda")
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    grid = (triton.cdiv(n_elements, BLOCK), )
    _unary_math_kernel[grid](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        n_elements,
        OP=op,
        BLOCK=BLOCK,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )

    if op == "exp":
        exp_bits = _expected_exp_i32(x_bits)
    elif op == "exp2":
        exp_bits = _expected_exp2_i32(x_bits)
    elif op == "neg":
        exp_bits = _expected_neg_i32(x_bits)
    elif op in ("cos", "sin"):
        exp_bits = _expected_trig(x_bits, "f32", op)
    else:
        exp_bits = _expected_unary_tag_i32(x_bits, op)
    _assert_payload_equal(out, exp_bits)


@pytest.mark.parametrize("frontend", ["triton", "gluon"])
@pytest.mark.parametrize("expression", ["multiply", "fma"])
def test_fpsan_barrier_expression_structure(device, fresh_knobs, frontend, expression):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    jit, lang = (triton.jit, tl) if frontend == "triton" else (gluon.jit, gl)

    @jit
    def kernel(A, B, C, Out, ANNOTATE: tl.constexpr, RHS: tl.constexpr, EXPR: tl.constexpr, GLUON: tl.constexpr,
               WARP_SIZE: tl.constexpr):
        if GLUON:
            offsets = gl.arange(0, 256, layout=gl.BlockedLayout([1], [WARP_SIZE], [4], [0]))
        else:
            offsets = tl.arange(0, 256)
        a = lang.load(A + offsets)
        b = lang.load(B + offsets)
        c = lang.load(C + offsets)
        if RHS:
            if EXPR == "multiply":
                bc = b * c
                if ANNOTATE:
                    bc = lang.fpsan.barrier(bc)
                out = a * bc
            else:
                out = lang.fma(a, b, c)
        else:
            ab = a * b
            if ANNOTATE:
                ab = lang.fpsan.barrier(ab)
            if EXPR == "multiply":
                out = ab * c
            else:
                out = ab + c
        lang.store(Out + offsets, out)

    rng = np.random.RandomState(17)
    bits = [rng.randn(256).astype(np.float32).view(np.int32) for _ in range(3)]
    inputs = [triton.TensorWrapper(torch.tensor(x, device=device), dtype=torch.float32) for x in bits]
    outputs = {}
    for annotate, rhs in itertools.product([False, True], repeat=2):
        output = torch.empty(256, dtype=torch.int32, device=device)
        kernel[(1, )](*inputs, triton.TensorWrapper(output, dtype=torch.float32), annotate, rhs, expression,
                      frontend == "gluon", THREADS_PER_WARP, enable_fp_fusion=False)
        outputs[annotate, rhs] = output.cpu().numpy()

    np.testing.assert_array_equal(outputs[False, False], outputs[False, True])
    assert np.any(outputs[True, False] != outputs[True, True])

    a, b, c = [_mix_f32_bits_to_payload_u32(x) for x in bits]
    product = _expected_barrier_payload_u64(a * b, 32).astype(np.uint32)
    expected = product * c if expression == "multiply" else product + c
    np.testing.assert_array_equal(outputs[True, False], _unmix_payload_u32_to_f32_bits_i32(expected))
    if expression == "multiply":
        expected = a * _expected_barrier_payload_u64(b * c, 32).astype(np.uint32)
        np.testing.assert_array_equal(outputs[True, True], _unmix_payload_u32_to_f32_bits_i32(expected))
    else:
        np.testing.assert_array_equal(outputs[True, True], outputs[False, True])


@pytest.mark.parametrize("frontend", ["triton", "gluon"])
@pytest.mark.parametrize("src, dst", [("f64", "f32"), ("f32", "f16"), ("f16", "e5m2"), ("f64", "e5m2"),
                                      ("f16", "bf16")])
@pytest.mark.parametrize("op", ["add", "mul"])
def test_fpsan_homomorphic_cast_barrier_placement(device, fresh_knobs, frontend, src, dst, op):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    fresh_knobs.compilation.fpsan_homomorphic_casts = False
    jit, lang = (triton.jit, tl) if frontend == "triton" else (gluon.jit, gl)

    @jit
    def kernel(A, B, Cast, After, Before, BarrierAfter, BarrierBefore, BarrierRoundtrip, SRC: tl.constexpr,
               DST: tl.constexpr, OP: tl.constexpr, GLUON: tl.constexpr, WARP_SIZE: tl.constexpr):
        if GLUON:
            offsets = gl.arange(0, 256, layout=gl.BlockedLayout([1], [WARP_SIZE], [4], [0]))
        else:
            offsets = tl.arange(0, 256)
        a = lang.load(A + offsets)
        b = lang.load(B + offsets)
        narrow_a = lang.fpsan.homomorphic_cast(a, DST)
        narrow_b = lang.fpsan.homomorphic_cast(b, DST)
        if OP == "add":
            wide = a + b
            early = narrow_a.to(SRC) + narrow_b.to(SRC)
        else:
            wide = a * b
            early = narrow_a.to(SRC) * narrow_b.to(SRC)
        lang.store(Cast + offsets, narrow_a)
        lang.store(After + offsets, lang.fpsan.homomorphic_cast(wide, DST))
        lang.store(Before + offsets, lang.fpsan.homomorphic_cast(early, DST))
        lang.store(BarrierAfter + offsets, lang.fpsan.homomorphic_cast(lang.fpsan.barrier(a), DST))
        lang.store(BarrierBefore + offsets, lang.fpsan.barrier(narrow_a))
        lang.store(BarrierRoundtrip + offsets, lang.fpsan.homomorphic_cast(lang.fpsan.barrier(narrow_a.to(SRC)), DST))

    rng = np.random.RandomState(19)
    a_bits, b_bits = [_random_float_bits(rng, (256, ), src) for _ in range(2)]
    src_width, _, _, _, _, src_dtype = _float_dtype_info(src)
    dst_width, _, _, storage_dtype, torch_dtype, dst_dtype = _float_dtype_info(dst)
    _, a = _as_float_bits_tensor(a_bits, src)
    _, b = _as_float_bits_tensor(b_bits, src)
    outputs = [torch.empty(256, dtype=storage_dtype, device=device) for _ in range(6)]
    kernel[(1, )](a, b, *[triton.TensorWrapper(out, dtype=torch_dtype) for out in outputs], src_dtype, dst_dtype, op,
                  frontend == "gluon", THREADS_PER_WARP)

    a_payload, b_payload = _mix_float_bits(a_bits, src), _mix_float_bits(b_bits, src)
    mask = _low_mask_u64(dst_width)
    narrow = a_payload & mask
    with np.errstate(over="ignore"):
        arithmetic = (a_payload + b_payload if op == "add" else a_payload * b_payload) & mask
    after_barrier = _expected_barrier_payload_u64(a_payload, src_width) & mask
    before_barrier = _expected_barrier_payload_u64(narrow, dst_width)
    widened = _cast_float_payload_u64(narrow, dst_width, src_width)
    roundtrip_barrier = _expected_barrier_payload_u64(widened, src_width) & mask
    expected = [narrow, arithmetic, arithmetic, after_barrier, before_barrier, roundtrip_barrier]
    for output, payload in zip(outputs, expected):
        np.testing.assert_array_equal(output.cpu().numpy(), _unmix_payload_to_float_bits(payload, dst))
    if src_width > dst_width:
        assert np.any(after_barrier != before_barrier)
        assert np.any(after_barrier != roundtrip_barrier)


def test_absf_payload_semantics(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256
    rs = np.random.RandomState(0)
    x_bits = rs.randint(-(2**31), 2**31 - 1, n_elements, dtype=np.int32)
    # Zero, a subnormal, one, infinity, and signaling/quiet NaNs.
    edges = np.array([0, 1, 0x3F800000, 0x7F800000, 0x7F800001, 0x7FC00001], dtype=np.uint32)
    # Set the sign bit to add negative versions. The int32 view preserves the bits.
    x_bits[:2 * len(edges)] = np.concatenate([edges, edges | np.uint32(0x80000000)]).view(np.int32)
    x = torch.tensor(x_bits, dtype=torch.int32, device=device)
    out = torch.empty_like(x)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _unary_math_kernel[grid](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        n_elements,
        OP="abs",
        BLOCK=BLOCK,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )

    # Clear only the sign bit, including for NaNs and negative zero.
    _assert_payload_equal(out, x_bits & np.int32(0x7FFFFFFF))


@pytest.mark.parametrize("op", ["exp2", "cos", "sin"])
def test_unary_math_payload_f64(device, op, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 256
    block = 256
    rs = np.random.RandomState(31)
    x_bits = _random_float_bits(rs, (n_elements, ), "f64")
    _, x = _as_float_bits_tensor(x_bits, "f64")
    out = torch.empty((n_elements, ), dtype=torch.int64, device="cuda")

    _unary_math_kernel[(1, )](
        x,
        triton.TensorWrapper(out, dtype=torch.float64),
        n_elements,
        OP=op,
        BLOCK=block,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )

    expected = _expected_exp2_i64(x_bits) if op == "exp2" else _expected_trig(x_bits, "f64", op)
    _assert_payload_equal(out, expected)


def test_exp_add_mul_identity(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(0)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out_add = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")
    out_mul = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    yw = triton.TensorWrapper(y, dtype=torch.float32)
    out_add_w = triton.TensorWrapper(out_add, dtype=torch.float32)
    out_mul_w = triton.TensorWrapper(out_mul, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _exp_binary_identity_kernel[grid](xw, yw, out_add_w, n_elements, MODE="exp_add", BLOCK=BLOCK,
                                      THREADS_PER_WARP=THREADS_PER_WARP)
    _exp_binary_identity_kernel[grid](xw, yw, out_mul_w, n_elements, MODE="exp_mul", BLOCK=BLOCK,
                                      THREADS_PER_WARP=THREADS_PER_WARP)

    _assert_payload_equal(out_add, out_mul)


def test_exp_add_mul_identity_f64(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 256
    block = 256
    rs = np.random.RandomState(29)
    x_bits = _random_float_bits(rs, (n_elements, ), "f64")
    y_bits = _random_float_bits(rs, (n_elements, ), "f64")
    _, x = _as_float_bits_tensor(x_bits, "f64")
    _, y = _as_float_bits_tensor(y_bits, "f64")
    out_add = torch.empty((n_elements, ), dtype=torch.int64, device="cuda")
    out_mul = torch.empty_like(out_add)

    grid = (1, )
    _exp_binary_identity_kernel[grid](
        x,
        y,
        triton.TensorWrapper(out_add, dtype=torch.float64),
        n_elements,
        MODE="exp_add",
        BLOCK=block,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )
    _exp_binary_identity_kernel[grid](
        x,
        y,
        triton.TensorWrapper(out_mul, dtype=torch.float64),
        n_elements,
        MODE="exp_mul",
        BLOCK=block,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )

    _assert_payload_equal(out_add, out_mul)


def test_exp2_homomorphic_cast_fp8(device, fresh_knobs):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(out_ptr, WARP_SIZE: gl.constexpr):
        offsets = gl.arange(0, 256, layout=gl.BlockedLayout([1], [WARP_SIZE], [4], [0]))
        x = gl.fpsan.unembed(offsets, gl.float32)
        p = gl.fpsan.homomorphic_cast(gl.exp2(x), gl.float8e5)
        gl.store(out_ptr + offsets, gl.fpsan.embed(p))

    out = torch.empty(256, dtype=torch.int8, device=device)
    kernel[(1, )](out, THREADS_PER_WARP)
    expected = np.power(np.uint8(3), np.arange(256, dtype=np.uint8))
    np.testing.assert_array_equal(out.cpu().numpy().view(np.uint8), expected)


def test_exp_exp2_scaled_identity(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(1)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out_exp = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")
    out_exp2 = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    out_exp_w = triton.TensorWrapper(out_exp, dtype=torch.float32)
    out_exp2_w = triton.TensorWrapper(out_exp2, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _exp_scaled_identity_kernel[grid](xw, out_exp_w, n_elements, MODE="exp", BLOCK=BLOCK,
                                      THREADS_PER_WARP=THREADS_PER_WARP)
    _exp_scaled_identity_kernel[grid](xw, out_exp2_w, n_elements, MODE="exp2_scaled", BLOCK=BLOCK,
                                      THREADS_PER_WARP=THREADS_PER_WARP)

    _assert_payload_equal(out_exp, out_exp2)


def test_exp_neg_reciprocal_identity(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(4)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out_neg = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")
    out_recip = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    out_neg_w = triton.TensorWrapper(out_neg, dtype=torch.float32)
    out_recip_w = triton.TensorWrapper(out_recip, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _exp_inverse_identity_kernel[grid](xw, out_neg_w, n_elements, MODE="exp_neg", BLOCK=BLOCK,
                                       THREADS_PER_WARP=THREADS_PER_WARP)
    _exp_inverse_identity_kernel[grid](xw, out_recip_w, n_elements, MODE="exp_recip", BLOCK=BLOCK,
                                       THREADS_PER_WARP=THREADS_PER_WARP)

    _assert_payload_equal(out_neg, out_recip)


@pytest.mark.parametrize("mode", ["sin_add", "sin_sub", "cos_add", "cos_sub", "unit"])
def test_cossin_angle_identities(device, mode, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(5)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    lhs = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")
    rhs = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    yw = triton.TensorWrapper(y, dtype=torch.float32)
    lhsw = triton.TensorWrapper(lhs, dtype=torch.float32)
    rhsw = triton.TensorWrapper(rhs, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _cossin_identity_kernel[grid](xw, yw, lhsw, rhsw, n_elements, MODE=mode, BLOCK=BLOCK,
                                  THREADS_PER_WARP=THREADS_PER_WARP)

    _assert_payload_equal(lhs, rhs)


@gluon.jit
def _extern_unary_math_kernel(x_ptr, out_ptr, n_elements, OP: gl.constexpr, BLOCK: gl.constexpr,
                              THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    if OP == "tan":
        z = gl.extra.libdevice.tan(x)
    elif OP == "tanh":
        z = gl.extra.libdevice.tanh(x)
    elif OP == "log1p":
        z = gl.extra.libdevice.log1p(x)
    elif OP == "cbrt":
        z = gl.extra.libdevice.cbrt(x)
    elif OP == "round":
        z = gl.extra.libdevice.round(x)
    else:
        gl.static_assert(False, "unsupported OP")
    gl.store(out_ptr + offs, z, mask=mask)


@pytest.mark.parametrize(
    "op,symbol",
    EXTERN_UNARY_CASES,
)
def test_extern_unary_payload_semantics(device, op, symbol, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256
    rs = np.random.RandomState(11)
    xf = rs.randn(n_elements).astype(np.float32)
    x_bits = xf.view(np.int32)

    x = torch.tensor(x_bits, dtype=torch.int32, device="cuda")
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    grid = (triton.cdiv(n_elements, BLOCK), )
    _extern_unary_math_kernel[grid](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        n_elements,
        OP=op,
        BLOCK=BLOCK,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )

    exp_bits = _expected_extern_unary_tag_i32(x_bits, symbol)
    _assert_payload_equal(out, exp_bits)


@gluon.jit
def _extern_binary_math_kernel(x_ptr, y_ptr, out_ptr, n_elements, OP: gl.constexpr, BLOCK: gl.constexpr,
                               THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0.0)
    if OP == "atan2":
        z = gl.extra.libdevice.atan2(x, y)
    elif OP == "hypot":
        z = gl.extra.libdevice.hypot(x, y)
    elif OP == "pow":
        z = gl.extra.libdevice.pow(x, y)
    else:
        gl.static_assert(False, "unsupported OP")
    gl.store(out_ptr + offs, z, mask=mask)


@gluon.jit
def _extern_ternary_math_kernel(x_ptr, y_ptr, z_ptr, out_ptr, n_elements, OP: gl.constexpr, BLOCK: gl.constexpr,
                                THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0.0)
    z = gl.load(z_ptr + offs, mask=mask, other=0.0)
    if OP == "fma_rz":
        out = gl.extra.libdevice.fma_rz(x, y, z)
    else:
        gl.static_assert(False, "unsupported OP")
    gl.store(out_ptr + offs, out, mask=mask)


@gluon.jit
def _extern_mixed_math_kernel(x_ptr, y_ptr, out_ptr, n_elements, OP: gl.constexpr, BLOCK: gl.constexpr,
                              THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0)
    if OP == "ldexp":
        out = gl.extra.libdevice.ldexp(x, y)
    else:
        gl.static_assert(False, "unsupported OP")
    gl.store(out_ptr + offs, out, mask=mask)


@pytest.mark.parametrize(
    "op,symbol",
    EXTERN_BINARY_CASES,
)
def test_extern_binary_payload_semantics(device, op, symbol, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256
    g = torch.Generator(device="cuda")
    g.manual_seed(23)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    yw = triton.TensorWrapper(y, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _extern_binary_math_kernel[grid](xw, yw, outw, n_elements, OP=op, BLOCK=BLOCK, THREADS_PER_WARP=THREADS_PER_WARP)

    exp_bits = _expected_extern_binary_tag_i32(
        x.cpu().numpy().astype(np.int32, copy=False),
        y.cpu().numpy().astype(np.int32, copy=False),
        symbol,
    )
    _assert_payload_equal(out, exp_bits)


@pytest.mark.parametrize(
    "op,symbol",
    EXTERN_TERNARY_CASES,
)
def test_extern_ternary_payload_semantics(device, op, symbol, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256
    g = torch.Generator(device="cuda")
    g.manual_seed(29)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    z = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    yw = triton.TensorWrapper(y, dtype=torch.float32)
    zw = triton.TensorWrapper(z, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _extern_ternary_math_kernel[grid](xw, yw, zw, outw, n_elements, OP=op, BLOCK=BLOCK,
                                      THREADS_PER_WARP=THREADS_PER_WARP)

    input_bits = [
        x.cpu().numpy().astype(np.int32, copy=False),
        y.cpu().numpy().astype(np.int32, copy=False),
        z.cpu().numpy().astype(np.int32, copy=False),
    ]
    exp_bits = _expected_extern_variadic_tag_i32(input_bits, symbol)
    _assert_payload_equal(out, exp_bits)


@pytest.mark.parametrize(
    "op,symbol",
    EXTERN_MIXED_CASES,
)
def test_extern_mixed_payload_semantics(device, op, symbol, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256
    g = torch.Generator(device="cuda")
    g.manual_seed(31)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _extern_mixed_math_kernel[grid](xw, y, outw, n_elements, OP=op, BLOCK=BLOCK, THREADS_PER_WARP=THREADS_PER_WARP)

    exp_bits = _expected_extern_variadic_tag_i32(
        [
            x.cpu().numpy().astype(np.int32, copy=False),
            y.cpu().numpy().astype(np.int32, copy=False),
        ],
        symbol,
        float_args=[True, False],
    )
    _assert_payload_equal(out, exp_bits)


@gluon.jit
def _inline_asm_math_kernel(x_ptr, y_ptr, out_ptr, n_elements, ASM: gl.constexpr, BLOCK: gl.constexpr,
                            THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0.0)
    out = gl.inline_asm_elementwise(ASM, "=r,r,r", [x, y], dtype=gl.float32, is_pure=True, pack=1)
    gl.store(out_ptr + offs, out, mask=mask)


@pytest.mark.parametrize("asm", ["add.f32 $0, $1, $2;", "sub.f32 $0, $1, $2;"])
def test_inline_asm_payload_semantics(device, asm, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256
    g = torch.Generator(device="cuda")
    g.manual_seed(43)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    grid = (triton.cdiv(n_elements, BLOCK), )
    _inline_asm_math_kernel[grid](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(y, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        n_elements,
        ASM=asm,
        BLOCK=BLOCK,
        THREADS_PER_WARP=THREADS_PER_WARP,
    )

    exp_bits = _expected_extern_variadic_tag_i32(
        [x.cpu().numpy().astype(np.int32, copy=False),
         y.cpu().numpy().astype(np.int32, copy=False)], asm)
    _assert_payload_equal(out, exp_bits)


@gluon.jit
def _inline_asm_ue8m0_payload_kernel(scale_ptr, out_ptr, ASM: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([2], [THREADS_PER_WARP], [4], [0])
    offsets = gl.arange(0, 256, layout=layout)
    scale = gl.load(scale_ptr + offsets)
    out = gl.inline_asm_elementwise(ASM, "=r,h", [scale], dtype=gl.bfloat16, is_pure=True, pack=2)
    gl.store(out_ptr + offsets, gl.fpsan.embed(out))


@pytest.mark.parametrize("asm", ["cvt.rn.bf16x2.ue8m0x2 $0, $1;", "cvt.rn.bf16x2.ue8m0x2 $0,$1;"])
def test_inline_asm_ue8m0_payload_semantics(device, asm, fresh_knobs):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    scales = torch.arange(256, device=device, dtype=torch.int32).to(torch.uint8)
    out = torch.empty(256, device=device, dtype=torch.int16)
    _inline_asm_ue8m0_payload_kernel[(1, )](scales, out, asm, THREADS_PER_WARP)

    # Integer operands are sign-extended before applying the assembly's tag.
    tag = np.uint16(stable_string_hash_u64(asm) & np.uint64(0xFFFF))
    expected = scales.cpu().numpy().view(np.int8).astype(np.int16).view(np.uint16) ^ tag
    _assert_payload_equal(out, expected)


@gluon.jit
def _swiglu_tanh_kernel(gate_ptr, linear_ptr, out_ptr, BLOCK: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = gl.arange(0, BLOCK, layout=layout)
    gate = gl.load(gate_ptr + offs)
    linear = gl.load(linear_ptr + offs)
    tanh = gl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [0.851 * gate], dtype=gl.float32, is_pure=True,
                                     pack=1)
    sig = gate * gl.fma(tanh, 0.5, 0.5)
    gl.store(out_ptr + offs, gl.fma(sig, linear, sig))


def test_swiglu_tanh_payload_semantics(device, fresh_knobs):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    g = torch.Generator(device="cuda")
    g.manual_seed(44)
    gate = torch.randint(-(2**31), 2**31 - 1, (128, ), dtype=torch.int32, device="cuda", generator=g)
    linear = torch.randint(-(2**31), 2**31 - 1, (128, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty_like(gate)
    _swiglu_tanh_kernel[(1, )](triton.TensorWrapper(gate, dtype=torch.float32),
                               triton.TensorWrapper(linear, dtype=torch.float32),
                               triton.TensorWrapper(out, dtype=torch.float32), BLOCK=128,
                               THREADS_PER_WARP=THREADS_PER_WARP)
    gate_bits = gate.cpu().numpy()
    half = np.full_like(gate_bits, np.float32(0.5).view(np.int32))
    arg = _expected_mul_i32(gate_bits, np.full_like(gate_bits, np.float32(0.851).view(np.int32)))
    tanh = _expected_extern_unary_tag_i32(arg, "tanh.approx.f32 $0, $1;")
    sig = _expected_mul_i32(gate_bits, _expected_fma_i32(tanh, half, half))
    _assert_payload_equal(out, _expected_fma_i32(sig, linear.cpu().numpy(), sig))


def _expected_fma_i32(x_i32: np.ndarray, y_i32: np.ndarray, z_i32: np.ndarray) -> np.ndarray:
    return _expected_add_i32(_expected_mul_i32(x_i32, y_i32), z_i32)


def _expected_trunc_ext_roundtrip_i32(x_i32: np.ndarray) -> np.ndarray:
    x_u32 = _mix_f32_bits_to_payload_u32(x_i32)
    trunc_u16 = _cast_float_payload_u64(x_u32, 32, 16)
    out_u32 = _cast_float_payload_u64(trunc_u16, 16, 32).astype(np.uint32)
    return _unmix_payload_u32_to_f32_bits_i32(out_u32)


def _expected_ext_f16_to_f32_i32(x_i16: np.ndarray) -> np.ndarray:
    payload_u16 = _mix_float_bits_to_payload_u64(x_i16.view(np.uint16), 16, 0x3C00)
    out_u32 = _cast_float_payload_u64(payload_u16, 16, 32).astype(np.uint32)
    return _unmix_payload_u32_to_f32_bits_i32(out_u32)


@gluon.jit
def _fma_kernel(x_ptr, y_ptr, z_ptr, out_ptr, n_elements, BLOCK: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0.0)
    z = gl.load(z_ptr + offs, mask=mask, other=0.0)
    out = gl.fma(x, y, z)
    gl.store(out_ptr + offs, out, mask=mask)


def test_fma_payload_semantics(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(7)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    y = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    z = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    yw = triton.TensorWrapper(y, dtype=torch.float32)
    zw = triton.TensorWrapper(z, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _fma_kernel[grid](xw, yw, zw, outw, n_elements, BLOCK=BLOCK, THREADS_PER_WARP=THREADS_PER_WARP)

    out_np = out.cpu().numpy().astype(np.int32, copy=False)
    exp_np = _expected_fma_i32(
        x.cpu().numpy().astype(np.int32, copy=False),
        y.cpu().numpy().astype(np.int32, copy=False),
        z.cpu().numpy().astype(np.int32, copy=False),
    )
    _assert_payload_equal(out_np, exp_np)


@gluon.jit
def _cast_trunc_ext_kernel(x_ptr, out_ptr, n_elements, BLOCK: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = x.to(gl.float16)
    z = y.to(gl.float32)
    gl.store(out_ptr + offs, z, mask=mask)


def test_cast_trunc_ext_payload_semantics(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(17)
    x = torch.randint(-(2**31), 2**31 - 1, (n_elements, ), dtype=torch.int32, device="cuda", generator=g)
    special_f32_bits = np.asarray([-1.0, 0.0, 1.0], dtype=np.float32).view(np.int32)
    x[:3] = torch.tensor(special_f32_bits, dtype=torch.int32, device="cuda")
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _cast_trunc_ext_kernel[grid](xw, outw, n_elements, BLOCK=BLOCK, THREADS_PER_WARP=THREADS_PER_WARP)

    out_np = out.cpu().numpy().astype(np.int32, copy=False)
    exp_np = _expected_trunc_ext_roundtrip_i32(x.cpu().numpy().astype(np.int32, copy=False))
    _assert_payload_equal(out_np, exp_np)
    _assert_payload_equal(out_np[:3], special_f32_bits)


@gluon.jit
def _cast_ext_kernel(x_ptr, out_ptr, n_elements, BLOCK: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    z = x.to(gl.float32)
    gl.store(out_ptr + offs, z, mask=mask)


def test_cast_ext_payload_semantics(device, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256

    g = torch.Generator(device="cuda")
    g.manual_seed(19)
    x = torch.randint(-(2**15), 2**15 - 1, (n_elements, ), dtype=torch.int16, device="cuda", generator=g)
    special_f16_bits = np.asarray([-1.0, 0.0, 1.0], dtype=np.float16).view(np.int16)
    special_f32_bits = np.asarray([-1.0, 0.0, 1.0], dtype=np.float32).view(np.int32)
    x[:3] = torch.tensor(special_f16_bits, dtype=torch.int16, device="cuda")
    out = torch.empty((n_elements, ), dtype=torch.int32, device="cuda")

    xw = triton.TensorWrapper(x, dtype=torch.float16)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    grid = (triton.cdiv(n_elements, BLOCK), )
    _cast_ext_kernel[grid](xw, outw, n_elements, BLOCK=BLOCK, THREADS_PER_WARP=THREADS_PER_WARP)

    out_np = out.cpu().numpy().astype(np.int32, copy=False)
    exp_np = _expected_ext_f16_to_f32_i32(x.cpu().numpy().astype(np.int16, copy=False))
    _assert_payload_equal(out_np, exp_np)
    _assert_payload_equal(out_np[:3], special_f32_bits)


@gluon.jit
def _downcast_placement_kernel(x_ptr, y_ptr, after_ptr, before_ptr, n_elements, BLOCK: gl.constexpr,
                               THREADS_PER_WARP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout(size_per_thread=[2], threads_per_warp=[THREADS_PER_WARP], warps_per_cta=[4],
                                            order=[0])
    offs = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n_elements
    x = gl.load(x_ptr + offs, mask=mask, other=0.0)
    y = gl.load(y_ptr + offs, mask=mask, other=0.0)
    after = (x * y).to(gl.bfloat16)
    before = x.to(gl.bfloat16) * y.to(gl.bfloat16)
    gl.store(after_ptr + offs, after, mask=mask)
    gl.store(before_ptr + offs, before, mask=mask)


def test_downcast_placement_payload_semantics(device, fresh_knobs):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    n_elements = 1024
    BLOCK = 256
    rs = np.random.RandomState(41)
    x_bits = _random_float_bits(rs, (n_elements, ), "f32")
    y_bits = _random_float_bits(rs, (n_elements, ), "f32")
    _, xw = _as_float_bits_tensor(x_bits, "f32")
    _, yw = _as_float_bits_tensor(y_bits, "f32")
    after, afterw = _as_float_bits_tensor(np.empty((n_elements, ), dtype=np.int16), "bf16")
    before, beforew = _as_float_bits_tensor(np.empty((n_elements, ), dtype=np.int16), "bf16")

    grid = (triton.cdiv(n_elements, BLOCK), )
    _downcast_placement_kernel[grid](xw, yw, afterw, beforew, n_elements, BLOCK=BLOCK,
                                     THREADS_PER_WARP=THREADS_PER_WARP)

    expected_after = _cast_float_bits(_mul_float_bits(x_bits, y_bits, "f32"), "f32", "bf16")
    expected_before = _mul_float_bits(_cast_float_bits(x_bits, "f32", "bf16"), _cast_float_bits(y_bits, "f32", "bf16"),
                                      "bf16")
    _assert_payload_equal(after, expected_after)
    _assert_payload_equal(before, expected_before)
    assert torch.any(after != before)


def _mm_payload_bits(a_bits: np.ndarray, b_bits: np.ndarray, c_bits: np.ndarray, type_a: str, type_b: str,
                     acc_type: str) -> np.ndarray:
    # Computes: c + a @ b in Z/(2^acc_width) on mixed float payload bits.
    a_width = _float_dtype_info(type_a)[0]
    b_width = _float_dtype_info(type_b)[0]
    acc_width = _float_dtype_info(acc_type)[0]
    a_u = _cast_float_payload_u64(_mix_float_bits(a_bits, type_a), a_width, acc_width)
    b_u = _cast_float_payload_u64(_mix_float_bits(b_bits, type_b), b_width, acc_width)
    c_u = _mix_float_bits(c_bits, acc_type) if c_bits is not None else None
    assert a_u.shape[-1] == b_u.shape[-2]
    with np.errstate(over="ignore"):
        out = a_u @ b_u
        if c_u is not None:
            out += c_u
        out &= _low_mask_u64(acc_width)
    return _unmix_payload_to_float_bits(out, acc_type)


def _mm_payload_u32(a_i32: np.ndarray, b_i32: np.ndarray, c_i32: np.ndarray = None) -> np.ndarray:
    return _mm_payload_bits(a_i32, b_i32, c_i32, "f32", "f32", "f32")


def _unpack_element(data: np.ndarray, row: int, col: int, pack: int, pack_axis: int = 1) -> np.uint64:
    if pack_axis == 1:
        raw = np.uint64(data[row, col // pack])
        nibble_idx = col
    else:
        raw = np.uint64(data[row // pack, col])
        nibble_idx = row
    if pack == 2:
        return (raw >> np.uint64(4 * (nibble_idx % pack))) & np.uint64(0x0F)
    return raw


def _mix_float_scalar(val: np.uint64, bitwidth: int, one_bits: int) -> np.uint64:
    mixed = _mix_float_bits_to_payload_u64(np.asarray([val], dtype=np.uint64), bitwidth, one_bits)
    return np.uint64(mixed[0])


def _mix_dot_scaled_elem(val: np.uint64, elem_type: str) -> np.uint64:
    if elem_type in ("e4m3", "e5m2"):
        one_bits = 0x38 if elem_type == "e4m3" else 0x3C
        return _mix_float_scalar(val, 8, one_bits)
    if elem_type == "bf16":
        return _mix_float_scalar(val, 16, 0x3F80)
    return val


def _cast_float_payload_scalar(payload: np.uint64, src_bitwidth: int, dst_bitwidth: int) -> np.uint64:
    casted = _cast_float_payload_u64(np.asarray([payload], dtype=np.uint64), src_bitwidth, dst_bitwidth)
    return np.uint64(casted[0])


def _dot_scaled_compute_payload_elem(val: np.uint64, elem_type: str, compute_type: str) -> np.uint64:
    assert compute_type in ("bf16", "fp16")
    compute_width = 16
    if elem_type in ("e4m3", "e5m2"):
        payload = _mix_dot_scaled_elem(val, elem_type)
        return _cast_float_payload_scalar(payload, 8, compute_width)
    if elem_type == "bf16":
        payload = _mix_float_scalar(val, 16, 0x3F80)
        return _cast_float_payload_scalar(payload, 16, compute_width)
    if elem_type == "fp16":
        payload = _mix_float_scalar(val, 16, 0x3C00)
        return _cast_float_payload_scalar(payload, 16, compute_width)

    # Match sanitized fp4_to_fp: unpacked e2m1 bits are zero-extended into the
    # destination floating-point payload.  Float6 formats use the same fallback
    # until the sanitizer has dtype-specific float6 mixing.
    return val & np.uint64(0xFFFF)


def _dot_scaled_scale_payload(raw_scale: np.uint64, compute_type: str) -> np.uint64:
    if compute_type == "bf16":
        raw_bf16 = np.maximum((raw_scale & np.uint64(0xFF)) << np.uint64(7), np.uint64(0x0040))
        return _mix_float_scalar(raw_bf16, 16, 0x3F80)
    if compute_type == "fp16":
        raw_f32 = (raw_scale & np.uint64(0xFF)) << np.uint64(23)
        payload_f32 = _mix_float_scalar(raw_f32, 32, 0x3F800000)
        return _cast_float_payload_scalar(payload_f32, 32, 16)
    raise ValueError(f"unsupported dot_scaled compute type: {compute_type}")


def _dot_scaled_payload_u32(a_data: np.ndarray, b_data: np.ndarray, a_scale, b_scale, a_pack: int, b_pack: int,
                            type_a: str, type_b: str) -> np.ndarray:
    M, N = a_data.shape[0], b_data.shape[1]
    K = a_data.shape[1] * a_pack
    compute_type = "fp16" if "fp16" in (type_a, type_b) else "bf16"
    # CDNA4 converts raw E8M0 scale bytes to bf16 before scaled-upcast, even
    # when the scaled-upcast result uses fp16.
    scale_compute_type = "bf16" if is_hip_cdna4() else compute_type
    compute_mask = np.uint64(0xFFFF)
    mask = np.uint64(0xFFFFFFFF)
    out = np.zeros((M, N), dtype=np.uint64)
    for i, j in itertools.product(range(M), range(N)):
        s = np.uint64(0)
        for kk in range(K):
            a_val = _unpack_element(a_data, i, kk, a_pack, pack_axis=1)
            b_val = _unpack_element(b_data, kk, j, b_pack, pack_axis=0)
            a_val = _dot_scaled_compute_payload_elem(a_val, type_a, compute_type)
            b_val = _dot_scaled_compute_payload_elem(b_val, type_b, compute_type)
            if a_scale is not None:
                a_scale_val = _dot_scaled_scale_payload(np.uint64(a_scale[i, kk // 32]), scale_compute_type)
                a_val = (a_val * a_scale_val) & compute_mask
            if b_scale is not None:
                b_scale_val = _dot_scaled_scale_payload(np.uint64(b_scale[j, kk // 32]), scale_compute_type)
                b_val = (b_val * b_scale_val) & compute_mask
            a_val = _cast_float_payload_scalar(a_val, 16, 32)
            b_val = _cast_float_payload_scalar(b_val, 16, 32)
            s = (s + a_val * b_val) & mask
        out[i, j] = s
    return _unmix_payload_u32_to_f32_bits_i32(out.astype(np.uint32))


def _mm_scaled_payload_u32(a_u8: np.ndarray, b_u8: np.ndarray, a_scale_u8: np.ndarray, b_scale_u8: np.ndarray,
                           c_i32: np.ndarray = None, a_pack: int = 1, b_pack: int = 1, type_a: str = "e2m1",
                           type_b: str = "e2m1", scale_factor: int = 32, scale_type: str = "e8m0") -> np.ndarray:
    a_scale = a_scale_u8.astype(np.uint64)
    b_scale = b_scale_u8.astype(np.uint64)
    c_u = _mix_f32_bits_to_payload_u32(c_i32).astype(np.uint64) if c_i32 is not None else None

    m = a_u8.shape[0]
    n = b_u8.shape[1]
    k = a_u8.shape[1] * a_pack
    assert k == b_u8.shape[0] * b_pack
    assert a_scale.shape == (m, k // scale_factor)
    assert b_scale.shape == (n, k // scale_factor)

    def unpack_payload_matrix(data: np.ndarray, pack: int, pack_axis: int) -> np.ndarray:
        if pack == 1:
            return data.astype(np.uint64)
        assert pack == 2
        if pack_axis == 1:
            out = np.empty((data.shape[0], data.shape[1] * pack), dtype=np.uint64)
            out[:, 0::2] = data.astype(np.uint64) & np.uint64(0x0F)
            out[:, 1::2] = (data.astype(np.uint64) >> np.uint64(4)) & np.uint64(0x0F)
            return out
        out = np.empty((data.shape[0] * pack, data.shape[1]), dtype=np.uint64)
        out[0::2, :] = data.astype(np.uint64) & np.uint64(0x0F)
        out[1::2, :] = (data.astype(np.uint64) >> np.uint64(4)) & np.uint64(0x0F)
        return out

    def compute_payload_matrix(data: np.ndarray, elem_type: str) -> np.ndarray:
        if elem_type in ("e4m3", "e5m2"):
            one_bits = 0x38 if elem_type == "e4m3" else 0x3C
            payload = _mix_float_bits_to_payload_u64(data, 8, one_bits)
            return _cast_float_payload_u64(payload, 8, 16)
        return data & np.uint64(0xFFFF)

    def scale_payload_matrix(raw_scale: np.ndarray) -> np.ndarray:
        if scale_type == "e4m3":
            payload = _mix_float_bits_to_payload_u64(raw_scale, 8, 0x38)
            return _cast_float_payload_u64(payload, 8, 16)
        assert scale_type == "e8m0"
        raw_bf16 = np.maximum((raw_scale & np.uint64(0xFF)) << np.uint64(7), np.uint64(0x0040))
        return _mix_float_bits_to_payload_u64(raw_bf16, 16, 0x3F80)

    a_payload = compute_payload_matrix(unpack_payload_matrix(a_u8, a_pack, pack_axis=1), type_a)
    b_payload = compute_payload_matrix(unpack_payload_matrix(b_u8, b_pack, pack_axis=0), type_b)
    a_scale_payload = scale_payload_matrix(a_scale)
    b_scale_payload = scale_payload_matrix(b_scale)

    out = c_u.copy() if c_u is not None else np.zeros((m, n), dtype=np.uint64)
    compute_mask = np.uint64(0xFFFF)
    mask32 = np.uint64(0xFFFFFFFF)
    for group in range(k // scale_factor):
        start = group * scale_factor
        end = start + scale_factor
        lhs = (a_payload[:, start:end] * a_scale_payload[:, group:group + 1]) & compute_mask
        rhs = (b_payload[start:end, :] * b_scale_payload[:, group][None, :]) & compute_mask
        lhs = _cast_float_payload_u64(lhs, 16, 32)
        rhs = _cast_float_payload_u64(rhs, 16, 32)
        out = (out + (lhs @ rhs)) & mask32
    return _unmix_payload_u32_to_f32_bits_i32(out.astype(np.uint32))


_DOT_FLOAT_DTYPES = [
    ("f32", "f32", "f32"),
    ("bf16", "bf16", "f32"),
    ("f16", "f16", "f16"),
    ("f16", "f16", "f32"),
    *[(type_a, type_b, acc_type)
      for type_a, type_b, acc_type in itertools.product(("e4m3", "e5m2"), ("e4m3", "e5m2"), ("f16", "f32"))],
]

_DOT_FMA_DTYPES = [
    *_DOT_FLOAT_DTYPES,
    ("f64", "f64", "f64"),
]

_TCGEN05_FLOAT_DTYPES = [
    *_DOT_FLOAT_DTYPES,
    ("f16", "bf16", "f32"),
    ("bf16", "f16", "f32"),
]

_TCGEN05_SCALED_DTYPES = list(itertools.product(("e2m1", "e4m3", "e5m2"), repeat=2))

_MFMA_FP8_DTYPES = ("e4m3fnuz", "e5m2fnuz") if is_hip_cdna3() else ("e4m3", "e5m2")

_MFMA_DOT_CASES = [
    pytest.param("f32", "f32", "f32", 16, 16, 32, 32, 32, 8 if is_hip_cdna3() else 16, 4 if is_hip_cdna3() else 8,
                 id="f32-f32-f32-broad"),
    pytest.param("f64", "f64", "f64", 16, 16, 4, 16, 16, 4, 1, id="f64-f64-f64-minimum"),
    pytest.param("f32", "f32", "f32", 16, 16, 4, 16, 16, 4, 1, id="f32-f32-f32-minimum"),
    pytest.param("f16", "f16", "f32", 16, 16, 16, 16, 16, 16, 4, id="f16-f16-f32-minimum"),
    pytest.param("bf16", "bf16", "f32", 16, 16, 16, 16, 16, 16, 4, id="bf16-bf16-f32-minimum"),
    *[
        pytest.param(type_a, type_b, "f32", 16, 16, 32, 16, 16, 32, 8, id=f"{type_a}-{type_b}-f32-minimum")
        for type_a, type_b in itertools.product(_MFMA_FP8_DTYPES, repeat=2)
    ],
]

_WMMA_DOT_CASES = [
    pytest.param("f32", "f32", "f32", 32, 32, 32, 4, 2, id="f32-f32-f32-broad"),
    pytest.param("f32", "f32", "f32", 16, 16, 4, 4, 2, id="f32-f32-f32-minimum"),
    pytest.param("f16", "f16", "f32", 16, 16, 32, 32, 8, id="f16-f16-f32-minimum"),
    pytest.param("bf16", "bf16", "f32", 16, 16, 32, 32, 8, id="bf16-bf16-f32-minimum"),
    *[
        pytest.param(type_a, type_b, "f32", 16, 16, 64, 64, 8, id=f"{type_a}-{type_b}-f32-minimum")
        for type_a, type_b in itertools.product(("e4m3", "e5m2"), repeat=2)
    ],
]


def _native_mma_k(type_a: str) -> int:
    return 256 // _float_dtype_info(type_a)[0]


_DOT_FMA_CASES = [
    *[pytest.param(*dtypes, 32, 32, 32, id=f"{'-'.join(dtypes)}-broad") for dtypes in _DOT_FMA_DTYPES],
    *[
        pytest.param(*dtypes, 1, 1, _native_mma_k(dtypes[0]), id=f"{'-'.join(dtypes)}-minimum")
        for dtypes in _DOT_FMA_DTYPES
    ],
]

_MMA_V2_CASES = [
    pytest.param(*dtypes, 8 if dtypes[0] == "f64" else 16, 8, _native_mma_k(dtypes[0]), 8 if dtypes[0] == "f64" else 16,
                 id="-".join(dtypes)) for dtypes in _DOT_FMA_DTYPES
]

_WARP_GROUP_MMA_CASES = [
    *[pytest.param(*dtypes, 64, 64, 64, 32, id=f"{'-'.join(dtypes)}-broad") for dtypes in _DOT_FLOAT_DTYPES],
    *[
        pytest.param(*dtypes, 64, 8, _native_mma_k(dtypes[0]), 8, id=f"{'-'.join(dtypes)}-minimum")
        for dtypes in _DOT_FLOAT_DTYPES
    ],
]

_TCGEN05_MMA_CASES = [
    *[pytest.param(*dtypes, 64, 64, 64, False, id=f"{'-'.join(dtypes)}-broad") for dtypes in _TCGEN05_FLOAT_DTYPES],
    *[
        pytest.param(*dtypes, 64, 8, _native_mma_k(dtypes[0]), False, id=f"{'-'.join(dtypes)}-minimum")
        for dtypes in _TCGEN05_FLOAT_DTYPES
    ],
    # Exercise the short byte MMA with both narrow and multi-byte accumulations.
    pytest.param("f16", "f16", "f16", 64, 64, 16, False, id="k16-f16-acc"),
    pytest.param("f32", "f32", "f32", 64, 64, 16, False, id="k16-f32-inputs"),
    pytest.param("bf16", "bf16", "f32", 64, 64, 64, True, id="nonzero-shared-subviews"),
    # FPSan tiles A in M but loads the entire transposed B subview.
    pytest.param("bf16", "bf16", "f32", 128, 64, 32, True, id="whole-and-tiled-subviews"),
]

_TCGEN05_MMA_SCALED_CASES = [
    *[
        pytest.param(type_a, type_b, 128, 128, 128, 32, "e8m0", id=f"{type_a}-{type_b}-broad")
        for type_a, type_b in _TCGEN05_SCALED_DTYPES
    ],
    *[
        pytest.param(type_a, type_b, 128, 128, 64 if type_a == type_b == "e2m1" else 32, 32, "e8m0",
                     id=f"{type_a}-{type_b}-mxfp-minimum") for type_a, type_b in _TCGEN05_SCALED_DTYPES
    ],
    pytest.param("e2m1", "e2m1", 128, 128, 64, 16, "e4m3", id="e2m1-e2m1-nvfp4-minimum"),
    pytest.param("e2m1", "e2m1", 128, 128, 256, 16, "e4m3", id="e2m1-e2m1-nvfp4-wide-scales"),
]


@pytest.mark.parametrize(("type_a", "type_b", "acc_type", "m", "n", "k"), _DOT_FMA_CASES)
def test_dot_fma(device, type_a, type_b, acc_type, m, n, k, fresh_knobs):
    _require_cuda_backend(device)
    if is_cuda() and torch.cuda.get_device_capability()[0] < 9 and "e4m3" in (type_a, type_b):
        pytest.skip("E4M3 requires Hopper or newer")

    M = gl.constexpr(m)
    N = gl.constexpr(n)
    K = gl.constexpr(k)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(a_ptr, b_ptr, c_ptr, out_ptr, THREADS_PER_WARP: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [THREADS_PER_WARP, 1], [4, 1], [1, 0])
        lhs_layout: gl.constexpr = gl.DotOperandLayout(parent=layout, operand_index=0, k_width=0)
        rhs_layout: gl.constexpr = gl.DotOperandLayout(parent=layout, operand_index=1, k_width=0)

        offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        offs_n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))[None, :]
        offs_k_row = gl.arange(0, K, layout=gl.SliceLayout(1, layout))[:, None]
        offs_k_col = gl.arange(0, K, layout=gl.SliceLayout(0, layout))[None, :]
        a_offs = offs_m * K + offs_k_col
        b_offs = offs_n * K + offs_k_row
        out_offs = offs_m * N + offs_n

        a = gl.convert_layout(gl.load(a_ptr + a_offs), lhs_layout)
        b = gl.convert_layout(gl.load(b_ptr + b_offs), rhs_layout)
        c = gl.load(c_ptr + out_offs)
        out = gl.dot_fma(a, b, c)
        gl.store(out_ptr + out_offs, out)

    rs = np.random.RandomState(0)
    a_bits = _random_float_bits(rs, (m, k), type_a)
    b_bits = _random_float_bits(rs, (n, k), type_b)
    c_bits = _random_float_bits(rs, (m, n), acc_type)
    exp_bits = _mm_payload_bits(a_bits, b_bits.T, c_bits, type_a, type_b, acc_type)

    _, aw = _as_float_bits_tensor(a_bits, type_a)
    _, bw = _as_float_bits_tensor(b_bits, type_b)
    _, cw = _as_float_bits_tensor(c_bits, acc_type)
    out, outw = _as_float_bits_tensor(np.empty((m, n), dtype=_float_dtype_info(acc_type)[2]), acc_type)

    compiled = kernel[(1, )](aw, bw, cw, outw, THREADS_PER_WARP=THREADS_PER_WARP)
    ttgir = compiled.asm["ttgir"]
    assert "ttng.tc_gen5_mma" not in ttgir
    assert "ttng.warp_group_dot" not in ttgir

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA dot acceleration")
@pytest.mark.parametrize(("src_type", "mid_type"), [
    pytest.param("f16", "f32", id="f16-f32"),
    pytest.param("e4m3", "bf16", id="e4m3-bf16"),
])
@pytest.mark.parametrize("m", [
    pytest.param(16, id="mma-v2"),
    pytest.param(64, id="tcgen05", marks=pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")),
])
def test_dot_explicit_and_implicit_upcasts_match(device, src_type, mid_type, m, fresh_knobs):
    _require_cuda_backend(device)
    capability = torch.cuda.get_device_capability()[0]
    if capability < 8:
        pytest.skip("dot acceleration requires Ampere or newer")
    if src_type == "e4m3" and capability < 9:
        pytest.skip("E4M3 requires Hopper or newer")

    M = m
    N = 16
    K = 32
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit
    def kernel(a, b, out, EXPLICIT: tl.constexpr, UPCAST_TYPE: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
               K: tl.constexpr):
        rows = tl.arange(0, M)[:, None]
        cols = tl.arange(0, N)[None, :]
        kk_a = tl.arange(0, K)[None, :]
        kk_b = tl.arange(0, K)[:, None]
        av = tl.load(a + rows * K + kk_a)
        bv = tl.load(b + kk_b * N + cols)
        if EXPLICIT:
            av = av.to(UPCAST_TYPE)
            bv = bv.to(UPCAST_TYPE)
        tl.store(out + rows * N + cols, tl.dot(av, bv))

    rs = np.random.RandomState(37)
    a_bits = _random_float_bits(rs, (M, K), src_type)
    b_bits = _random_float_bits(rs, (K, N), src_type)
    _, aw = _as_float_bits_tensor(a_bits, src_type)
    _, bw = _as_float_bits_tensor(b_bits, src_type)
    implicit, implicitw = _as_float_bits_tensor(np.empty((M, N), dtype=np.int32), "f32")
    explicit, explicitw = _as_float_bits_tensor(np.empty((M, N), dtype=np.int32), "f32")
    upcast_type = tl.bfloat16 if mid_type == "bf16" else tl.float32

    kernel[(1, )](aw, bw, implicitw, EXPLICIT=False, UPCAST_TYPE=upcast_type, M=M, N=N, K=K, num_warps=4)
    kernel[(1, )](aw, bw, explicitw, EXPLICIT=True, UPCAST_TYPE=upcast_type, M=M, N=N, K=K, num_warps=4)

    implicit_expected = _mm_payload_bits(a_bits, b_bits, None, src_type, src_type, "f32")
    explicit_expected = _mm_payload_bits(_cast_float_bits(a_bits, src_type, mid_type),
                                         _cast_float_bits(b_bits, src_type, mid_type), None, mid_type, mid_type, "f32")
    np.testing.assert_array_equal(implicit_expected, explicit_expected)
    _assert_payload_equal(implicit, implicit_expected)
    _assert_payload_equal(explicit, explicit_expected)


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA dot acceleration")
@pytest.mark.parametrize("homomorphic_casts", [
    pytest.param(False, id="non-homomorphic", marks=pytest.mark.xfail(
        strict=True, reason="FPSan downcasts are non-homomorphic by default")),
    pytest.param(True, id="homomorphic"),
])
def test_bf16_dot_sharding(device, homomorphic_casts, fresh_knobs):
    _require_cuda_backend(device)
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("dot acceleration requires Ampere or newer")

    M = N = K = 64
    HALF = K // 2
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit
    def dot(a, b, out, K_START: tl.constexpr, BLOCK_K: tl.constexpr):
        rows = tl.arange(0, 64)[:, None]
        cols = tl.arange(0, 64)[None, :]
        ka = tl.arange(0, BLOCK_K)[None, :] + K_START
        kb = tl.arange(0, BLOCK_K)[:, None] + K_START
        av = tl.load(a + rows * 64 + ka)
        bv = tl.load(b + kb * 64 + cols)
        tl.store(out + rows * 64 + cols, tl.dot(av, bv).to(tl.bfloat16))

    @triton.jit
    def add(left, right, out):
        offsets = tl.arange(0, 4096)
        tl.store(out + offsets, tl.load(left + offsets) + tl.load(right + offsets))

    # The two non-zero products are 0x00ff * 0x0101 = 0xffff and 1.
    # The whole dot therefore narrows 0x00010000 once, while sharding narrows
    # 0xffff and 1 separately and adds them in the BF16 payload ring.
    a_payload = np.zeros((M, K), dtype=np.uint64)
    b_payload = np.zeros((K, N), dtype=np.uint64)
    a_payload[:, 0] = 0x00FF
    b_payload[0, :] = 0x0101
    a_payload[:, HALF] = 1
    b_payload[HALF, :] = 1
    a_bits = _unmix_payload_to_float_bits(a_payload, "bf16")
    b_bits = _unmix_payload_to_float_bits(b_payload, "bf16")
    _, aw = _as_float_bits_tensor(a_bits, "bf16")
    _, bw = _as_float_bits_tensor(b_bits, "bf16")
    whole, wholew = _as_float_bits_tensor(np.empty((M, N), dtype=np.int16), "bf16")
    left, leftw = _as_float_bits_tensor(np.empty((M, N), dtype=np.int16), "bf16")
    right, rightw = _as_float_bits_tensor(np.empty((M, N), dtype=np.int16), "bf16")
    split, splitw = _as_float_bits_tensor(np.empty((M, N), dtype=np.int16), "bf16")

    # Ensure toggling the knob cannot reuse an in-process cached kernel.
    fresh_knobs.compilation.fpsan_homomorphic_casts = False
    dot[(1, )](aw, bw, wholew, K_START=0, BLOCK_K=K, num_warps=4)
    fresh_knobs.compilation.fpsan_homomorphic_casts = homomorphic_casts

    dot[(1, )](aw, bw, wholew, K_START=0, BLOCK_K=K, num_warps=4)
    dot[(1, )](aw, bw, leftw, K_START=0, BLOCK_K=HALF, num_warps=4)
    dot[(1, )](aw, bw, rightw, K_START=HALF, BLOCK_K=HALF, num_warps=4)
    add[(1, )](leftw, rightw, splitw, num_warps=4)
    torch.testing.assert_close(whole, split, atol=0, rtol=0)


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA MMA v2")
@pytest.mark.parametrize(("type_a", "type_b", "acc_type", "m", "n", "k", "instr_m"), _MMA_V2_CASES)
def test_mma_v2(device, type_a, type_b, acc_type, m, n, k, instr_m, fresh_knobs):
    _require_cuda_backend(device)
    if torch.cuda.get_device_capability()[0] < 9 and "e4m3" in (type_a, type_b):
        pytest.skip("E4M3 requires Hopper or newer")

    M = gl.constexpr(m)
    N = gl.constexpr(n)
    K = gl.constexpr(k)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(a_ptr, b_ptr, c_ptr, out_ptr, A_K_WIDTH: gl.constexpr, B_K_WIDTH: gl.constexpr, INSTR_M: gl.constexpr,
               PRECISION: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [THREADS_PER_WARP, 1], [4, 1], [1, 0])
        acc_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1],
                                                             instr_shape=[INSTR_M, 8])
        lhs_layout: gl.constexpr = gl.DotOperandLayout(parent=acc_layout, operand_index=0, k_width=A_K_WIDTH)
        rhs_layout: gl.constexpr = gl.DotOperandLayout(parent=acc_layout, operand_index=1, k_width=B_K_WIDTH)

        offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        offs_n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))[None, :]
        offs_k_row = gl.arange(0, K, layout=gl.SliceLayout(1, layout))[:, None]
        offs_k_col = gl.arange(0, K, layout=gl.SliceLayout(0, layout))[None, :]
        a_offs = offs_m * K + offs_k_col
        b_offs = offs_k_row * N + offs_n
        out_offs = offs_m * N + offs_n

        a = gl.convert_layout(gl.load(a_ptr + a_offs), lhs_layout)
        b = gl.convert_layout(gl.load(b_ptr + b_offs), rhs_layout)
        c = gl.convert_layout(gl.load(c_ptr + out_offs), acc_layout)
        out = mma_v2(a, b, c, input_precision=PRECISION)
        gl.store(out_ptr + out_offs, gl.convert_layout(out, layout))

    rs = np.random.RandomState(0)
    a_bits = _random_float_bits(rs, (m, k), type_a)
    b_bits = _random_float_bits(rs, (k, n), type_b)
    c_bits = _random_float_bits(rs, (m, n), acc_type)
    exp_bits = _mm_payload_bits(a_bits, b_bits, c_bits, type_a, type_b, acc_type)

    _, aw = _as_float_bits_tensor(a_bits, type_a)
    _, bw = _as_float_bits_tensor(b_bits, type_b)
    _, cw = _as_float_bits_tensor(c_bits, acc_type)
    out, outw = _as_float_bits_tensor(np.empty((m, n), dtype=_float_dtype_info(acc_type)[2]), acc_type)

    a_width = _float_dtype_info(type_a)[0]
    b_width = _float_dtype_info(type_b)[0]
    precision = "tf32" if type_a == "f32" else "ieee"
    kernel[(1, )](aw, bw, cw, outw, A_K_WIDTH=max(32 // a_width, 1), B_K_WIDTH=max(32 // b_width, 1), INSTR_M=instr_m,
                  PRECISION=precision, THREADS_PER_WARP=THREADS_PER_WARP)

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA MMA v2")
@pytest.mark.parametrize("m,n,k,dtype", [(8, 4, 16, "bf16"), (32, 16, 32, "f16"), (32, 8, 32, "e5m2")])
def test_mma_v2_batched_payload(device, fresh_knobs, m, n, k, dtype):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(A, B, C, Out, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr, KW: gl.constexpr):
        blocked: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, 4, 8], [2, 2, 1], [2, 1, 0])
        mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[2, 2, 1], instr_shape=[1, 16, 8])
        batch_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, blocked))
        row: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, blocked))
        col: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, blocked))
        batch = gl.arange(0, 4, layout=batch_layout)[:, None, None]
        i = gl.arange(0, M, layout=row)[None, :, None]
        j = gl.arange(0, N, layout=col)[None, None, :]
        a = gl.load(A + (batch * M + i) * K + gl.arange(0, K, layout=col)[None, None, :])
        b = gl.load(B + (batch * K + gl.arange(0, K, layout=row)[None, :, None]) * N + j)
        idx = (batch * M + i) * N + j
        c = gl.convert_layout(gl.load(C + idx), mma)
        a = gl.convert_layout(a, gl.DotOperandLayout(operand_index=0, parent=mma, k_width=KW))
        b = gl.convert_layout(b, gl.DotOperandLayout(operand_index=1, parent=mma, k_width=KW))
        gl.store(Out + idx, gl.convert_layout(mma_v2(a, b, c), blocked))

    rs = np.random.RandomState(79)
    a = _random_float_bits(rs, (4, m, k), dtype)
    b = _random_float_bits(rs, (4, k, n), dtype)
    c = _random_float_bits(rs, (4, m, n), "f32")
    _, aw = _as_float_bits_tensor(a, dtype)
    _, bw = _as_float_bits_tensor(b, dtype)
    _, cw = _as_float_bits_tensor(c, "f32")
    out, outw = _as_float_bits_tensor(np.empty_like(c), "f32")
    kernel[(1, )](aw, bw, cw, outw, m, n, k, 32 // _float_dtype_info(dtype)[0], num_warps=4)
    _assert_payload_equal(out, _mm_payload_bits(a, b, c, dtype, dtype, "f32"))


def test_dot_fma_batched(device, fresh_knobs):
    _require_cuda_backend(device)

    BATCH_SIZE = 2
    B = 16
    BATCH = gl.constexpr(BATCH_SIZE)
    BLOCK = gl.constexpr(B)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(a_ptr, b_ptr, c_ptr, out_ptr, THREADS_PER_WARP: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1, 1], [1, THREADS_PER_WARP, 1], [1, 4, 1], [2, 1, 0])
        lhs_layout: gl.constexpr = gl.DotOperandLayout(parent=layout, operand_index=0, k_width=0)
        rhs_layout: gl.constexpr = gl.DotOperandLayout(parent=layout, operand_index=1, k_width=0)

        offs_batch = gl.arange(0, BATCH, layout=gl.SliceLayout(1, parent=gl.SliceLayout(2, layout)))[:, None, None]
        offs_m = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, parent=gl.SliceLayout(2, layout)))[None, :, None]
        offs_n = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, parent=gl.SliceLayout(1, layout)))[None, None, :]
        offs_k_a = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, parent=gl.SliceLayout(1, layout)))[None, None, :]
        offs_k_b = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, parent=gl.SliceLayout(2, layout)))[None, :, None]

        a_offs = offs_batch * BLOCK * BLOCK + offs_m * BLOCK + offs_k_a
        b_offs = offs_batch * BLOCK * BLOCK + offs_k_b * BLOCK + offs_n
        out_offs = offs_batch * BLOCK * BLOCK + offs_m * BLOCK + offs_n

        a = gl.convert_layout(gl.load(a_ptr + a_offs), lhs_layout)
        b = gl.convert_layout(gl.load(b_ptr + b_offs), rhs_layout)
        c = gl.load(c_ptr + out_offs)
        out = gl.dot_fma(a, b, c)
        gl.store(out_ptr + out_offs, out)

    rs = np.random.RandomState(1)
    a_bits = rs.randint(-(2**31), 2**31 - 1, size=(BATCH_SIZE, B, B), dtype=np.int32)
    b_bits = rs.randint(-(2**31), 2**31 - 1, size=(BATCH_SIZE, B, B), dtype=np.int32)
    c_bits = rs.randint(-(2**31), 2**31 - 1, size=(BATCH_SIZE, B, B), dtype=np.int32)
    exp_bits = _mm_payload_u32(a_bits, b_bits, c_bits)

    a = torch.tensor(a_bits, device="cuda", dtype=torch.int32)
    b = torch.tensor(b_bits, device="cuda", dtype=torch.int32)
    c = torch.tensor(c_bits, device="cuda", dtype=torch.int32)
    out = torch.empty((BATCH_SIZE, B, B), device="cuda", dtype=torch.int32)

    aw = triton.TensorWrapper(a, dtype=torch.float32)
    bw = triton.TensorWrapper(b, dtype=torch.float32)
    cw = triton.TensorWrapper(c, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    compiled = kernel[(1, )](aw, bw, cw, outw, THREADS_PER_WARP=THREADS_PER_WARP)
    ttgir = compiled.asm["ttgir"]
    assert "ttng.tc_gen5_mma" not in ttgir
    assert "ttng.warp_group_dot" not in ttgir

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_hopper(), reason="Requires Hopper")
@pytest.mark.parametrize(("use_acc", "is_async"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize(("type_a", "type_b", "acc_type", "m", "n", "k", "instr_n"), _WARP_GROUP_MMA_CASES)
def test_warpgroup_mma(device, use_acc, is_async, type_a, type_b, acc_type, m, n, k, instr_n, fresh_knobs):
    _require_cuda_backend(device)

    M = gl.constexpr(m)
    N = gl.constexpr(n)
    K = gl.constexpr(k)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(a_ptr, b_ptr, c_ptr, out_ptr, USE_ACC: gl.constexpr, IS_ASYNC: gl.constexpr, A_DTYPE: gl.constexpr,
               B_DTYPE: gl.constexpr, INSTR_N: gl.constexpr, INSTR_K: gl.constexpr, PRECISION: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0])
        acc_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1],
                                                             instr_shape=[16, INSTR_N, INSTR_K])

        offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        offs_n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))[None, :]
        offs_k_row = gl.arange(0, K, layout=gl.SliceLayout(1, layout))[:, None]
        offs_k_col = gl.arange(0, K, layout=gl.SliceLayout(0, layout))[None, :]

        a_tile = gl.load(a_ptr + offs_m * K + offs_k_col)
        b_tile = gl.load(b_ptr + offs_k_row * N + offs_n)
        c_tile = gl.load(c_ptr + offs_m * N + offs_n)

        smem_layout_a: gl.constexpr = gl.NVMMASharedLayout.get_default_for([M, K], A_DTYPE)
        smem_layout_b: gl.constexpr = gl.NVMMASharedLayout.get_default_for([K, N], B_DTYPE)
        smem_a = gl.allocate_shared_memory(A_DTYPE, [M, K], smem_layout_a, a_tile)
        smem_b = gl.allocate_shared_memory(B_DTYPE, [K, N], smem_layout_b, b_tile)

        acc = gl.convert_layout(c_tile, acc_layout)
        acc = hopper.warpgroup_mma(smem_a, smem_b, acc, use_acc=USE_ACC, precision=PRECISION, is_async=IS_ASYNC)
        if IS_ASYNC:
            acc = hopper.warpgroup_mma_wait(num_outstanding=0, deps=[acc])
        out = gl.convert_layout(acc, layout)
        gl.store(out_ptr + offs_m * N + offs_n, out)

    rs = np.random.RandomState(0)
    a_bits = _random_float_bits(rs, (m, k), type_a)
    b_bits = _random_float_bits(rs, (k, n), type_b)
    c_bits = _random_float_bits(rs, (m, n), acc_type)
    exp_bits = _mm_payload_bits(a_bits, b_bits, c_bits if use_acc else None, type_a, type_b, acc_type)

    _, aw = _as_float_bits_tensor(a_bits, type_a)
    _, bw = _as_float_bits_tensor(b_bits, type_b)
    _, cw = _as_float_bits_tensor(c_bits, acc_type)
    out, outw = _as_float_bits_tensor(np.empty((m, n), dtype=_float_dtype_info(acc_type)[2]), acc_type)

    a_width, _, _, _, _, a_dtype = _float_dtype_info(type_a)
    _, _, _, _, _, b_dtype = _float_dtype_info(type_b)
    precision = "tf32" if type_a == "f32" else "ieee"
    kernel[(1, )](aw, bw, cw, outw, USE_ACC=use_acc, IS_ASYNC=is_async, A_DTYPE=a_dtype, B_DTYPE=b_dtype,
                  INSTR_N=instr_n, INSTR_K=256 // a_width, PRECISION=precision)

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="Requires DotScaledOp support (CDNA4, or CDNA5)")
@pytest.mark.parametrize("type_a", ["e2m1", "e4m3", "e5m2", "bf16", "fp16"])
@pytest.mark.parametrize("type_b", ["e2m1", "e4m3", "e5m2", "bf16", "fp16"])
def test_dot_scaled(device, type_a, type_b, fresh_knobs):
    _require_cuda_backend(device)

    B = 32
    K = 64
    SCALE_K = K // 32

    def allocator(size: int, alignment: int, stream):
        return torch.empty(size, device="cuda", dtype=torch.int32)

    triton.set_allocator(allocator)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit
    def kernel(a_ptr, a_scale_ptr, b_ptr, b_scale_ptr, out_ptr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
               BLOCK_K: tl.constexpr, TYPE_A: tl.constexpr, TYPE_B: tl.constexpr):
        DIV_FACTOR_A: tl.constexpr = 2 if TYPE_A == "e2m1" else 1
        DIV_FACTOR_B: tl.constexpr = 2 if TYPE_B == "e2m1" else 1
        PACKED_BLOCK_K_A: tl.constexpr = BLOCK_K // DIV_FACTOR_A
        PACKED_BLOCK_K_B: tl.constexpr = BLOCK_K // DIV_FACTOR_B
        SCALE_BLOCK_K: tl.constexpr = BLOCK_K // 32

        offs_am = tl.arange(0, BLOCK_M)[:, None]
        offs_bn = tl.arange(0, BLOCK_N)[None, :]
        offs_ak = tl.arange(0, PACKED_BLOCK_K_A)[None, :]
        offs_bk = tl.arange(0, PACKED_BLOCK_K_B)[:, None]

        a = tl.load(a_ptr + offs_am * PACKED_BLOCK_K_A + offs_ak)
        b = tl.load(b_ptr + offs_bk * BLOCK_N + offs_bn)

        offs_scale_ak = tl.arange(0, SCALE_BLOCK_K)[None, :]
        offs_scale_bk = tl.arange(0, SCALE_BLOCK_K)[None, :]
        a_scale = tl.load(a_scale_ptr + offs_am * SCALE_BLOCK_K + offs_scale_ak)
        b_scale = tl.load(b_scale_ptr + tl.arange(0, BLOCK_N)[:, None] * SCALE_BLOCK_K + offs_scale_bk)

        c = tl.dot_scaled(a, a_scale, TYPE_A, b, b_scale, TYPE_B)
        tl.store(out_ptr + offs_am * BLOCK_N + offs_bn, c)

    a_pack = 2 if type_a == "e2m1" else 1
    b_pack = 2 if type_b == "e2m1" else 1
    packed_k_a = K // a_pack
    packed_k_b = K // b_pack

    rs = np.random.RandomState(1)
    a_bits = rs.randint(0, 256, size=(B, packed_k_a)).astype(np.uint8)
    b_bits = rs.randint(0, 256, size=(packed_k_b, B)).astype(np.uint8)
    a_scale_bits = rs.randint(0, 255, size=(B, SCALE_K)).astype(np.uint8)
    b_scale_bits = rs.randint(0, 255, size=(B, SCALE_K)).astype(np.uint8)

    a = torch.tensor(a_bits, device="cuda", dtype=torch.uint8)
    b = torch.tensor(b_bits, device="cuda", dtype=torch.uint8)
    a_scale = torch.tensor(a_scale_bits, device="cuda", dtype=torch.uint8)
    b_scale = torch.tensor(b_scale_bits, device="cuda", dtype=torch.uint8)

    if type_a in ("bf16", "fp16"):
        a_bits = rs.randint(0, 65536, size=(B, packed_k_a)).astype(np.uint16)
        a = torch.tensor(a_bits, device="cuda",
                         dtype=torch.uint16).view(torch.bfloat16 if type_a == "bf16" else torch.float16)
    if type_b in ("bf16", "fp16"):
        b_bits = rs.randint(0, 65536, size=(packed_k_b, B)).astype(np.uint16)
        b = torch.tensor(b_bits, device="cuda",
                         dtype=torch.uint16).view(torch.bfloat16 if type_b == "bf16" else torch.float16)

    exp_bits = _dot_scaled_payload_u32(a_bits, b_bits, None if type_a in ("bf16", "fp16") else a_scale_bits,
                                       None if type_b in ("bf16", "fp16") else b_scale_bits, a_pack, b_pack, type_a,
                                       type_b)

    out = torch.empty((B, B), device="cuda", dtype=torch.int32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    kernel[(1, )](a, a_scale, b, b_scale, outw, BLOCK_M=B, BLOCK_N=B, BLOCK_K=K, TYPE_A=type_a, TYPE_B=type_b)

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("use_acc", [False, True])
@pytest.mark.parametrize(("type_a", "type_b", "acc_type", "m", "n", "k", "subview"), _TCGEN05_MMA_CASES)
def test_tcgen05_mma(device, use_acc, type_a, type_b, acc_type, m, n, k, subview, fresh_knobs):
    _require_cuda_backend(device)

    M = gl.constexpr(m)
    N = gl.constexpr(n)
    K = gl.constexpr(k)
    SUBVIEW = gl.constexpr(subview)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(a_ptr, b_ptr, c_ptr, out_ptr, USE_ACC: gl.constexpr, A_DTYPE: gl.constexpr, B_DTYPE: gl.constexpr,
               ACC_DTYPE: gl.constexpr, ACC_BITWIDTH: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0])

        offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        offs_n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))[None, :]
        offs_n_row = gl.arange(0, N, layout=gl.SliceLayout(1, layout))[:, None]
        offs_k_col = gl.arange(0, K, layout=gl.SliceLayout(0, layout))[None, :]

        a_offs = offs_m * K + offs_k_col
        b_offs = offs_n_row * K + offs_k_col
        out_offs = offs_m * N + offs_n

        a_tile = gl.load(a_ptr + a_offs)
        b_tile = gl.load(b_ptr + b_offs)

        smem_layout_a: gl.constexpr = gl.NVMMASharedLayout.get_default_for([M, K], A_DTYPE)
        smem_layout_b: gl.constexpr = gl.NVMMASharedLayout.get_default_for([N, K], B_DTYPE)
        if SUBVIEW:
            # Both the parent's offset and the dynamic MMA tile offset contribute
            # to the shared address, including after the RHS transpose.
            parent_a = gl.allocate_shared_memory(A_DTYPE, [2 * M, K], smem_layout_a)
            parent_b = gl.allocate_shared_memory(B_DTYPE, [N, 2 * K], smem_layout_b)
            smem_a = parent_a.slice(M, M, dim=0)
            smem_b = parent_b.slice(K, K, dim=1)
        else:
            smem_a = gl.allocate_shared_memory(A_DTYPE, [M, K], smem_layout_a)
            smem_b = gl.allocate_shared_memory(B_DTYPE, [N, K], smem_layout_b)
        smem_a.store(a_tile)
        smem_b.store(b_tile)

        tmem_layout: gl.constexpr = TensorMemoryLayout((M, N), col_stride=32 // ACC_BITWIDTH)
        acc_tmem = allocate_tensor_memory(ACC_DTYPE, [M, N], layout=tmem_layout)
        acc_reg_layout: gl.constexpr = acc_tmem.get_reg_layout()
        if USE_ACC:
            c_tile = gl.load(c_ptr + out_offs)
            acc_init = gl.convert_layout(c_tile, acc_reg_layout)
            acc_tmem.store(acc_init)

        bar = gl.allocate_shared_memory(gl.int64, [1], gl.constexpr(mbarrier.MBarrierLayout()))
        mbarrier.init(bar, count=1)

        smem_b_T = smem_b.permute((1, 0))
        tcgen05_mma(smem_a, smem_b_T, acc_tmem, use_acc=USE_ACC, pred=True, mbarriers=[bar])

        mbarrier.wait(bar, phase=0, deps=[smem_a, smem_b])
        mbarrier.invalidate(bar)

        out = acc_tmem.load()
        out = gl.convert_layout(out, layout)
        gl.store(out_ptr + out_offs, out)

    rs = np.random.RandomState(0)
    a_bits = _random_float_bits(rs, (m, k), type_a)
    b_bits = _random_float_bits(rs, (n, k), type_b)
    c_bits = _random_float_bits(rs, (m, n), acc_type)
    exp_bits = _mm_payload_bits(a_bits, b_bits.T, c_bits if use_acc else None, type_a, type_b, acc_type)

    _, aw = _as_float_bits_tensor(a_bits, type_a)
    _, bw = _as_float_bits_tensor(b_bits, type_b)
    _, cw = _as_float_bits_tensor(c_bits, acc_type)
    out, outw = _as_float_bits_tensor(np.empty((m, n), dtype=_float_dtype_info(acc_type)[2]), acc_type)

    a_dtype = _float_dtype_info(type_a)[5]
    b_dtype = _float_dtype_info(type_b)[5]
    acc_bitwidth, _, _, _, _, acc_dtype = _float_dtype_info(acc_type)
    kernel[(1, )](aw, bw, cw, outw, USE_ACC=use_acc, A_DTYPE=a_dtype, B_DTYPE=b_dtype, ACC_DTYPE=acc_dtype,
                  ACC_BITWIDTH=acc_bitwidth)

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("block_k", [16, 32, 64])
@pytest.mark.parametrize("steps", [0, 1, 3, 19])
def test_tcgen05_mma_loop_payload(device, fresh_knobs, block_k, steps):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit
    def kernel(A, B, C, OUT, STEPS, BK: tl.constexpr, LD: tl.constexpr):
        i = tl.arange(0, 128)
        j = tl.arange(0, 128)
        k = tl.arange(0, BK)
        idx = i[:, None] * 128 + j[None, :]
        acc = tl.load(C + idx)
        # Barrier phases follow the iteration number. Cross zero with a
        # non-unit stride and, for BK=64, drain a partial second group.
        for index in range(-7, -7 + 3 * STEPS, 3):
            t = (index + 7) // 3
            a = tl.load(A + i[:, None] * LD + t * BK + k[None, :])
            b = tl.load(B + j[None, :] * LD + t * BK + k[:, None])
            acc = tl.dot(a, b, acc)
        tl.store(OUT + idx, acc)

    rs = np.random.RandomState(27)
    ld = max(1, steps) * block_k
    a = _random_float_bits(rs, (128, ld), "bf16")
    b = _random_float_bits(rs, (128, ld), "bf16")
    c = _random_float_bits(rs, (128, 128), "f32")
    # Repeat the extrema of the low byte, signed high byte and their sum
    # across K. Cross every pair and exercise wraparound with a nonzero C.
    edges = np.array([0x0000, 0x00FF, 0x7FFF, 0x8000, 0x80FF, 0xFFFF], dtype=np.uint64)
    rows = _unmix_payload_to_float_bits(edges, "bf16")[:, None]
    a[:len(rows)] = rows
    b[:len(rows)] = rows
    c[:len(rows), :len(rows)] = _unmix_payload_to_float_bits(np.array([0x7FFFFFFF], dtype=np.uint64), "f32")[0]
    _, aw = _as_float_bits_tensor(a, "bf16")
    _, bw = _as_float_bits_tensor(b, "bf16")
    _, cw = _as_float_bits_tensor(c, "f32")
    out, outw = _as_float_bits_tensor(np.empty_like(c), "f32")
    compiled = kernel[(1, )](aw, bw, cw, outw, steps, block_k, ld, num_warps=4, num_stages=1)
    end = steps * block_k
    expected = _mm_payload_bits(a[:, :end], b[:, :end].T, c, "bf16", "bf16", "f32")
    _assert_payload_equal(out, expected)
    if steps == 3:
        # The dynamic loop carries its accumulator without emulated TMEM.
        assert compiled.metadata.profile_scratch_size == 0
    if is_blackwell_ultra():
        # STEPS=1 specializes away the loop, leaving a single emulated dot.
        if steps == 1:
            assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in compiled.asm["ptx"]
        else:
            assert compiled.asm["ttgir"].count("ttng.tc_gen5_mma ") == 4
    elif block_k == 16:
        assert "mma.sync.aligned.m16n8k16.row.col.s32" in compiled.asm["ptx"]


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("partition_warps,n,reinterpret", [(4, 32, False), (2, 32, False), (1, 32, False),
                                                           (1, 128, False), (2, 128, False), (1, 128, True)])
def test_tcgen05_mma_warp_specialize_partition(device, partition_warps, n, reinterpret, fresh_knobs):
    _require_cuda_backend(device)

    M = gl.constexpr(64)
    N = gl.constexpr(n)
    K = gl.constexpr(32)
    PARTITION_WARPS = gl.constexpr(partition_warps)
    REUSE = gl.constexpr(n == 128)
    REINTERPRET = gl.constexpr(reinterpret)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def default_partition():
        pass

    @gluon.jit
    def mma_partition(smem_a, smem_b, acc_tmem, bar):
        if REINTERPRET:
            smem_a = smem_a.reinterpret(dtype=gl.float32)
        tcgen05_mma(smem_a, smem_b.permute((1, 0)), acc_tmem, use_acc=False, pred=True, mbarriers=[bar])
        if REUSE:
            mbarrier.wait(bar, phase=0, deps=[smem_a, smem_b])
            tcgen05_mma(smem_a, smem_b.permute((1, 0)), acc_tmem, use_acc=True, pred=True, mbarriers=[bar])

    @gluon.jit
    def kernel(a_ptr, b_ptr, out_ptr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0])
        offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        offs_n = gl.arange(0, N, layout=gl.SliceLayout(1, layout))[:, None]
        offs_k = gl.arange(0, K, layout=gl.SliceLayout(0, layout))[None, :]
        out_offs_n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))[None, :]

        a = gl.load(a_ptr + offs_m * K + offs_k)
        b = gl.load(b_ptr + offs_n * K + offs_k)
        smem_a = gl.allocate_shared_memory(gl.float32, [M, K], gl.NVMMASharedLayout.get_default_for([M, K], gl.float32),
                                           a)
        smem_b = gl.allocate_shared_memory(gl.float32, [N, K], gl.NVMMASharedLayout.get_default_for([N, K], gl.float32),
                                           b)
        acc_tmem = allocate_tensor_memory(gl.float32, [M, N], layout=TensorMemoryLayout((M, N), col_stride=1))
        bar = mbarrier.allocate_mbarrier()
        mbarrier.init(bar, count=1)

        # A descriptor view in the worker does not fix its warp count.
        worker_a = smem_a.reinterpret(dtype=gl.int32) if REINTERPRET else smem_a
        gl.warp_specialize([
            (default_partition, ()),
            (mma_partition, (worker_a, smem_b, acc_tmem, bar)),
        ], [PARTITION_WARPS])

        mbarrier.wait(bar, phase=1 if REUSE else 0, deps=[smem_a, smem_b])
        mbarrier.invalidate(bar)
        out = gl.convert_layout(acc_tmem.load(), layout)
        gl.store(out_ptr + offs_m * N + out_offs_n, out)

    rs = np.random.RandomState(0)
    a_bits = rs.randint(-(2**31), 2**31 - 1, size=(M.value, K.value), dtype=np.int32)
    b_bits = rs.randint(-(2**31), 2**31 - 1, size=(N.value, K.value), dtype=np.int32)
    exp_bits = _mm_payload_u32(a_bits, b_bits.T)
    if n == 128:
        exp_bits = _mm_payload_u32(a_bits, b_bits.T, exp_bits)
    a = torch.tensor(a_bits, device=device, dtype=torch.int32)
    b = torch.tensor(b_bits, device=device, dtype=torch.int32)
    out = torch.empty((M.value, N.value), device=device, dtype=torch.int32)

    compiled = kernel[(1, )](
        triton.TensorWrapper(a, dtype=torch.float32),
        triton.TensorWrapper(b, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        num_warps=4,
    )
    _assert_payload_equal(out, exp_bits)
    if is_blackwell_ultra():
        # Four default warps, plus worker partitions padded to a warp group.
        assert compiled.metadata.num_warps == (12 if partition_warps == 1 and n == 128 else 8)


@pytest.mark.skipif(not is_blackwell_ultra(), reason="Requires SM103 native FPSan products")
@pytest.mark.parametrize("k, reader", [(64, "each"), (128, "each"), (256, "each"), (512, "each"), (256, "final"),
                                       (256, "relay")])
def test_tcgen05_partition_publication(device, fresh_knobs, k, reader):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    M = gl.constexpr(64)
    K = gl.constexpr(k)
    STEPS = gl.constexpr(5)
    observe_steps = reader != "final"
    OBSERVE = gl.constexpr(observe_steps)
    RELAY = gl.constexpr(reader == "relay")

    @gluon.jit
    def produce(a, acc, ready, ack):
        use_acc = False
        for i in range(STEPS):
            tcgen05_mma(a, a.permute((1, 0)), acc, use_acc=use_acc, mbarriers=[ready])
            use_acc = True
            mbarrier.wait(ack if OBSERVE else ready, phase=i % 2)
        if not OBSERVE:
            tcgen05_commit(ack)

    # This worker makes an intermediate result observable even when the
    # default partition never touches the issuer's completion barrier.
    @gluon.jit
    def relay(ready, forwarded):
        for i in range(STEPS):
            mbarrier.wait(ready, phase=i % 2)
            mbarrier.arrive(forwarded, count=1)

    @gluon.jit
    def consume(out, acc, ready, ack):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [gl.num_warps(), 1], [1, 0])
        row = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        col = gl.arange(0, M, layout=gl.SliceLayout(0, layout))[None, :]
        for i in range(STEPS if OBSERVE else 1):
            mbarrier.wait(ready if OBSERVE else ack, phase=i % 2)
            gl.store(out + (i * M + row) * M + col, gl.convert_layout(acc.load(), layout))
            if OBSERVE:
                mbarrier.arrive(ack, count=1)

    @gluon.jit
    def kernel(x, out):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [gl.num_warps(), 1], [1, 0])
        row = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        col = gl.arange(0, K, layout=gl.SliceLayout(0, layout))[None, :]
        shared: gl.constexpr = gl.NVMMASharedLayout.get_default_for([M, K], gl.float16)
        a = gl.allocate_shared_memory(gl.float16, [M, K], shared, gl.load(x + row * K + col))
        acc = allocate_tensor_memory(gl.float32, [M, M], layout=TensorMemoryLayout((M, M), col_stride=1))
        ready = mbarrier.allocate_mbarrier()
        ack = mbarrier.allocate_mbarrier()
        mbarrier.init(ready, count=1)
        mbarrier.init(ack, count=1)
        if RELAY:
            forwarded = mbarrier.allocate_mbarrier()
            mbarrier.init(forwarded, count=1)
            gl.warp_specialize([(consume, (out, acc, forwarded, ack)), (produce, (a, acc, ready, ack)),
                                (relay, (ready, forwarded))], [1, 1])
            mbarrier.invalidate(forwarded)
        else:
            gl.warp_specialize([(consume, (out, acc, ready, ack)), (produce, (a, acc, ready, ack))], [1])
        mbarrier.invalidate(ready)
        mbarrier.invalidate(ack)

    # The digits of 0x7f80 are -128 and +128. At K=256 their products
    # hit both ends of the exact biased conversion range. Mix in random
    # rows to exercise values that would round outside that range.
    payload = np.random.RandomState(0).randint(0, 65536, size=(M.value, k), dtype=np.uint16)
    payload[:2] = 0x7f80
    payload[1, 0] = 0x7e81  # Odd square above the biased range when K=512.
    # At K=64 a low byte of 255 can be squared K times and still fit.
    # At K=128 the low digit must be signed for the biased conversion.
    payload[2] = 0x7fff
    payload[3] = 0x80ff
    a = _unmix_payload_to_float_bits(payload, "f16")
    out = torch.empty((STEPS.value if observe_steps else 1, M.value, M.value), device=device, dtype=torch.int32)
    compiled = kernel[(1, )](torch.tensor(a, device=device).view(torch.float16), out.view(torch.float32))
    assert "ttng.tc_gen5_mma " in compiled.asm["ttgir"]
    partition = compiled.asm["ttgir"].split("partition0(", 1)[1]
    grouped = partition.index("ttng.tmem_alloc") < partition.index("scf.for")
    assert grouped == (not observe_steps)
    expected = None
    for i in range(STEPS.value):
        expected = _mm_payload_bits(a, a.T, expected, "f16", "f16", "f32")
        if observe_steps:
            _assert_payload_equal(out[i], expected)
    _assert_payload_equal(out[-1], expected)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_tcgen05_partition_tma_reuse(device, fresh_knobs):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan,consan"
    M = gl.constexpr(64)
    K = gl.constexpr(64)
    layout = gl.NVMMASharedLayout.get_default_for([M.value, K.value], gl.float16)

    @gluon.jit
    def fill(desc, a, ready, done):
        for i in range(2):
            mbarrier.expect(ready, M * K * 2)
            hopper.tma.async_load(desc, [i * M, 0], ready, a)
            mbarrier.wait(done, phase=i)

    @gluon.jit
    def multiply(a, acc, ready, done):
        for i in range(2):
            mbarrier.wait(ready, phase=i)
            # Hardware reads A through the async proxy. FPSan's generic
            # reads must be fenced before the other partition refills A.
            tcgen05_mma(a, a.permute((1, 0)), acc, use_acc=i != 0, mbarriers=[done])

    @gluon.jit
    def kernel(desc, out):
        a = gl.allocate_shared_memory(gl.float16, [M, K], desc.layout)
        acc = allocate_tensor_memory(gl.float32, [M, M], layout=TensorMemoryLayout((M, M), col_stride=1))
        ready = mbarrier.allocate_mbarrier()
        done = mbarrier.allocate_mbarrier()
        mbarrier.init(ready, count=1)
        mbarrier.init(done, count=1)
        # Two worker warps exercise the software tile loop even on SM103.
        gl.warp_specialize([(fill, (desc, a, ready, done)), (multiply, (a, acc, ready, done))], [2])
        mbarrier.invalidate(ready)
        mbarrier.invalidate(done)
        row = gl.arange(0, M)[:, None]
        col = gl.arange(0, M)[None, :]
        gl.store(out + row * M + col, acc.load())

    bits = np.random.RandomState(0).randint(0, 65536, size=(2 * M.value, K.value), dtype=np.uint16)
    x = torch.tensor(bits, device=device).view(torch.float16)
    desc = gluon.nvidia.hopper.TensorDescriptor.from_tensor(x, [M.value, K.value], layout)
    out = torch.empty((M.value, M.value), device=device, dtype=torch.int32)
    kernel[(1, )](desc, out.view(torch.float32))
    expected = None
    for a in np.split(bits, 2):
        expected = _mm_payload_bits(a, a.T, expected, "f16", "f16", "f32")
    _assert_payload_equal(out, expected)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("m, separate_last, stages", [(64, False, 4), (64, True, 4), (128, False, 4), (128, True, 4),
                                                      (128, False, 26)])
def test_tcgen05_unrolled_partition(device, fresh_knobs, m, separate_last, stages):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    M = gl.constexpr(m)
    STAGES = gl.constexpr(stages)
    K = gl.constexpr(32)
    STEPS = gl.constexpr(4)
    SEPARATE_LAST = gl.constexpr(separate_last)

    @gluon.jit
    def idle():
        pass

    @gluon.jit
    def multiply(a, tail, b, acc, ready, step, done, last):
        for i in gl.static_range(STEPS):
            mbarrier.wait(ready, phase=0)
            lhs = tail.index(0) if SEPARATE_LAST and i == STEPS - 1 else a.index(i)
            tcgen05_mma(lhs, b, acc, use_acc=i != 0, pred=last if i == STEPS - 1 else True)
            if i + 1 < STEPS:
                tcgen05_commit(step)
                mbarrier.wait(step, phase=i % 2)
            else:
                tcgen05_commit(done)

    @gluon.jit
    def kernel(a_ptr, b_ptr, out_ptr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [gl.num_warps(), 1], [1, 0])
        rows = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        cols = gl.arange(0, K, layout=gl.SliceLayout(0, layout))[None, :]
        offsets = rows * K + cols
        shared: gl.constexpr = gl.NVMMASharedLayout.get_default_for([M, K], gl.float16)
        a = gl.allocate_shared_memory(gl.float16, [STAGES, M, K], shared)
        for i in gl.static_range(STEPS):
            a.index(i).store(gl.load(a_ptr + i * M * K + offsets))
        tail = gl.allocate_shared_memory(gl.float16, [1, M, K], shared)
        tail.index(0).store(gl.load(a_ptr + offsets))
        b = gl.allocate_shared_memory(gl.float16, [M, K], shared, gl.load(b_ptr + offsets))
        acc = allocate_tensor_memory(gl.float32, [M, M], layout=TensorMemoryLayout((M, M), col_stride=1))
        ready = mbarrier.allocate_mbarrier()
        step = mbarrier.allocate_mbarrier()
        done = mbarrier.allocate_mbarrier()
        mbarrier.init(ready, count=1)
        mbarrier.init(step, count=1)
        mbarrier.init(done, count=1)
        mbarrier.arrive(ready, count=1)
        # Program 1 skips only the last MMA. Both programs commit and
        # must observe all earlier writes, including after rerolling.
        args = (a, tail, b.permute((1, 0)), acc, ready, step, done, gl.program_id(0) == 0)
        gl.warp_specialize([(idle, ()), (multiply, args)], [1])
        mbarrier.wait(done, phase=0, deps=[a, tail, b])
        mbarrier.invalidate(ready)
        mbarrier.invalidate(step)
        mbarrier.invalidate(done)
        # Exercise both paths through a predicated write to a column slice.
        # The partition, slices and whole-buffer load must agree on storage.
        left = acc.slice(0, M // 2)
        right = acc.slice(M // 2, M // 2)
        right.store(left.load(), pred=gl.program_id(0) == 1)
        if M == 128 and SEPARATE_LAST:
            # A second slice must still use the original matrix stride.
            right.slice(M // 4, M // 4).store(left.slice(0, M // 4).load())
        out_cols = gl.arange(0, M, layout=gl.SliceLayout(0, layout))[None, :]
        gl.store(out_ptr + gl.program_id(0) * M * M + rows * M + out_cols, gl.convert_layout(acc.load(), layout))

    rs = np.random.RandomState(0)
    a = rs.randint(-32768, 32768, size=(STEPS.value, M.value, K.value), dtype=np.int16)
    b = rs.randint(-32768, 32768, size=(M.value, K.value), dtype=np.int16)
    expected = None
    for tile in a[:-1]:
        expected = _mm_payload_bits(tile, b.T, expected, "f16", "f16", "f32")
    before_last = expected
    expected = _mm_payload_bits(a[0] if separate_last else a[-1], b.T, before_last, "f16", "f16", "f32")
    out = torch.empty((2, M.value, M.value), device=device, dtype=torch.int32)
    compiled = kernel[(2, )](torch.tensor(a, device=device).view(torch.float16),
                             torch.tensor(b, device=device).view(torch.float16), out.view(torch.float32))
    skipped = np.tile(before_last[:, :m // 2], (1, 2))
    if m == 128 and separate_last:
        for reference in (expected, skipped):
            reference[:, -m // 4:] = reference[:, :m // 4]
    _assert_payload_equal(out[0], expected)
    _assert_payload_equal(out[1], skipped)
    # Reserving 26 input stages leaves room for emulation, but adding
    # native digit planes would exceed the SM103 shared memory limit.
    ir = compiled.asm["ttgir"]
    copies = STEPS.value if separate_last else 1
    if is_blackwell_ultra() and stages == 4:
        # One product for each pair of low and high digits.
        assert ir.count("ttng.tc_gen5_mma ") == 4 * copies
        assert "tti.dot_i16" not in ir
    else:
        assert ir.count("tti.dot_i16") == copies


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("num_ctas,async_uses", [(1, 0), (2, 0), (4, 0), (1, 1), (1, 2), (2, 2)])
def test_tcgen05_mma_independent_ctas(device, num_ctas, async_uses, fresh_knobs):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    m, n, k = 64, 64 * num_ctas, 32
    replicated = tuple((0, 0) for _ in range(num_ctas.bit_length() - 1))
    columns = tuple((0, 1 << i) for i in range(num_ctas.bit_length() - 1))
    b_rows = tuple((1 << i, 0) for i in range(num_ctas.bit_length() - 1))

    @gluon.jit
    def kernel(a_ptr, b_ptr, out_ptr, N: gl.constexpr, ACGA: gl.constexpr, BCGA: gl.constexpr, DCGA: gl.constexpr,
               ASYNC_USES: gl.constexpr):
        al: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0], cga_layout=ACGA)
        bl: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0], cga_layout=BCGA)
        am = gl.arange(0, 64, gl.SliceLayout(1, al))
        ak = gl.arange(0, 32, gl.SliceLayout(0, al))
        bn = gl.arange(0, N, gl.SliceLayout(1, bl))
        bk = gl.arange(0, 32, gl.SliceLayout(0, bl))
        a_ptrs = a_ptr + am[:, None] * 32 + ak[None, :]
        b = gl.load(b_ptr + bn[:, None] * 32 + bk[None, :])
        ash: gl.constexpr = gl.NVMMASharedLayout.get_default_for((64, 32), gl.bfloat16, cga_layout=ACGA)
        bsh: gl.constexpr = gl.NVMMASharedLayout.get_default_for((N, 32), gl.bfloat16, cga_layout=BCGA)
        if ASYNC_USES:
            stages = gl.allocate_shared_memory(gl.bfloat16, (2, 64, 32), ash)
            smem_a = stages.index(0)
            async_copy.async_load(smem_a, a_ptrs)
            async_copy.commit_group()
            async_copy.wait_group(0)
        else:
            smem_a = gl.allocate_shared_memory(gl.bfloat16, (64, 32), ash, gl.load(a_ptrs))
        smem_b = gl.allocate_shared_memory(gl.bfloat16, (N, 32), bsh, b)
        tmem_layout: gl.constexpr = TensorMemoryLayout((64, 64), col_stride=1, cga_layout=DCGA)
        acc = allocate_tensor_memory(gl.float32, (64, N), tmem_layout)
        layout: gl.constexpr = acc.get_reg_layout()
        rows = gl.arange(0, 64, gl.SliceLayout(1, layout))
        cols = gl.arange(0, N, gl.SliceLayout(0, layout))
        offsets = rows[:, None] * N + cols[None, :]
        bar = mbarrier.allocate_mbarrier()
        mbarrier.init(bar, count=1)
        # Independent MMAs own columns; FPSan may compute using a row partition.
        for i in gl.static_range(ASYNC_USES if ASYNC_USES else 1):
            tcgen05_mma(smem_a, smem_b.permute((1, 0)), acc, use_acc=i != 0, multicast=False, mbarriers=[bar])
            mbarrier.wait(bar, phase=i % 2, deps=[smem_a, smem_b])
        mbarrier.invalidate(bar)
        gl.store(out_ptr + offsets, acc.load())

    rs = np.random.RandomState(0)
    a_bits = _random_float_bits(rs, (m, k), "bf16")
    b_bits = _random_float_bits(rs, (n, k), "bf16")
    expected = None
    for _ in range(async_uses or 1):
        expected = _mm_payload_bits(a_bits, b_bits.T, expected, "bf16", "bf16", "f32")
    _, a = _as_float_bits_tensor(a_bits, "bf16")
    _, b = _as_float_bits_tensor(b_bits, "bf16")
    out, output = _as_float_bits_tensor(np.empty((m, n), dtype=np.int32), "f32")
    compiled = kernel[(1, )](a, b, output, n, replicated, b_rows, columns, async_uses, num_warps=4, num_ctas=num_ctas)
    if async_uses:
        # Only a reused single-CTA stage should give up cp.async.
        assert ("ttg.async_copy_global_to_local" in compiled.asm["ttgir"]) == (async_uses == 1 or num_ctas > 1)
    _assert_payload_equal(out, expected)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("use_acc", [False, True])
def test_tcgen05_mma_two_ctas(device, use_acc, fresh_knobs):
    _require_cuda_backend(device)

    M = 256
    N = 128
    K = 64
    BLOCK_M = gl.constexpr(M)
    BLOCK_N = gl.constexpr(N)
    BLOCK_K = gl.constexpr(K)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(a_ptr, b_ptr, c_ptr, out_ptr, USE_ACC: gl.constexpr):
        a_layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0], cga_layout=((1, 0), ))
        b_layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0], cga_layout=((0, 1), ))
        out_layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0], cga_layout=((1, 0), ))

        offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, a_layout))[:, None]
        offs_k_a = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, a_layout))[None, :]
        offs_k_b = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, b_layout))[:, None]
        offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, b_layout))[None, :]
        out_offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, out_layout))[:, None]
        out_offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, out_layout))[None, :]

        a_tile = gl.load(a_ptr + offs_m * BLOCK_K + offs_k_a)
        b_tile = gl.load(b_ptr + offs_k_b * BLOCK_N + offs_n)

        smem_layout_a: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float32,
                                                                           cga_layout=((1, 0), ))
        smem_layout_b: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_K, BLOCK_N], gl.float32,
                                                                           transposed=True, cga_layout=((0, 1), ))
        smem_a = gl.allocate_shared_memory(gl.float32, [BLOCK_M, BLOCK_K], smem_layout_a, a_tile)
        smem_b = gl.allocate_shared_memory(gl.float32, [BLOCK_K, BLOCK_N], smem_layout_b, b_tile)

        tmem_layout: gl.constexpr = TensorMemoryLayout((128, BLOCK_N), col_stride=1, cga_layout=((1, 0), ),
                                                       two_ctas=True)
        acc_tmem = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], layout=tmem_layout)
        if USE_ACC:
            c_tile = gl.load(c_ptr + out_offs_m * BLOCK_N + out_offs_n)
            acc_tmem.store(gl.convert_layout(c_tile, acc_tmem.get_reg_layout()))

        bar = mbarrier.allocate_mbarrier()
        mbarrier.init(bar, count=1)
        tcgen05_mma(smem_a, smem_b, acc_tmem, use_acc=USE_ACC, pred=True, mbarriers=[bar])
        mbarrier.wait(bar, phase=0, deps=[smem_a, smem_b])
        mbarrier.invalidate(bar)

        out = gl.convert_layout(acc_tmem.load(), out_layout)
        store_offs_m = gl.arange(0, BLOCK_M)[:, None]
        store_offs_n = gl.arange(0, BLOCK_N)[None, :]
        gl.store(out_ptr + store_offs_m * BLOCK_N + store_offs_n, out)

    rs = np.random.RandomState(0)
    a_bits = rs.randint(-(2**31), 2**31 - 1, size=(M, K), dtype=np.int32)
    b_bits = rs.randint(-(2**31), 2**31 - 1, size=(K, N), dtype=np.int32)
    c_bits = rs.randint(-(2**31), 2**31 - 1, size=(M, N), dtype=np.int32)
    exp_bits = _mm_payload_u32(a_bits, b_bits, c_bits if use_acc else None)

    a = torch.tensor(a_bits, device="cuda", dtype=torch.int32)
    b = torch.tensor(b_bits, device="cuda", dtype=torch.int32)
    c = torch.tensor(c_bits, device="cuda", dtype=torch.int32)
    out = torch.empty((M, N), device="cuda", dtype=torch.int32)

    kernel[(1, )](
        triton.TensorWrapper(a, dtype=torch.float32),
        triton.TensorWrapper(b, dtype=torch.float32),
        triton.TensorWrapper(c, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        USE_ACC=use_acc,
        num_warps=4,
        num_ctas=2,
    )

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize(("type_a", "type_b", "m", "n", "k", "scale_factor", "scale_type"), _TCGEN05_MMA_SCALED_CASES)
def test_tcgen05_mma_scaled(device, type_a, type_b, m, n, k, scale_factor, scale_type, fresh_knobs):
    _check_tcgen05_mma_scaled(device, type_a, type_b, m, n, k, scale_factor, scale_type, fresh_knobs)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize(("a_scale", "b_scale", "conditional"), [
    (127, None, False),
    (None, 127, False),
    (127, 127, False),
    (126, None, False),
    (None, None, True),
])
def test_tcgen05_mma_scaled_constant(device, fresh_knobs, a_scale, b_scale, conditional):
    compiled = _check_tcgen05_mma_scaled(device, "e4m3", "e4m3", 128, 128, 128, 32, "e8m0", fresh_knobs, a_scale,
                                         b_scale, conditional)
    if is_blackwell_ultra():
        dots = [line for line in compiled.asm["ttgir"].splitlines() if "tti.dot_i" in line]
        assert dots
        narrow = int(a_scale == 127) + int(b_scale == 127)
        assert all(line.count("xi8,") == narrow for line in dots)


def _check_tcgen05_mma_scaled(device, type_a, type_b, m, n, k, scale_factor, scale_type, fresh_knobs, const_a=None,
                              const_b=None, conditional=False):
    _require_cuda_backend(device)

    M = gl.constexpr(m)
    N = gl.constexpr(n)
    K = gl.constexpr(k)
    SCALE_K = gl.constexpr(k // scale_factor)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(a_ptr, b_ptr, a_scale_ptr, b_scale_ptr, c_ptr, out_ptr, TYPE_A: gl.constexpr, TYPE_B: gl.constexpr,
               SCALE_DTYPE: gl.constexpr, CONST_A: gl.constexpr, CONST_B: gl.constexpr, CONDITIONAL: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0])
        IS_FP4_A: gl.constexpr = TYPE_A == "e2m1"
        IS_FP4_B: gl.constexpr = TYPE_B == "e2m1"
        PACK_FACTOR_A: gl.constexpr = 2 if IS_FP4_A else 1
        PACK_FACTOR_B: gl.constexpr = 2 if IS_FP4_B else 1
        PACKED_K_A: gl.constexpr = K // PACK_FACTOR_A
        PACKED_K_B: gl.constexpr = K // PACK_FACTOR_B
        ELEM_DTYPE_A: gl.constexpr = gl.uint8 if IS_FP4_A else (gl.float8e4nv if TYPE_A == "e4m3" else gl.float8e5)
        ELEM_DTYPE_B: gl.constexpr = gl.uint8 if IS_FP4_B else (gl.float8e4nv if TYPE_B == "e4m3" else gl.float8e5)
        a_nvmma_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([M, PACKED_K_A], ELEM_DTYPE_A)
        b_nvmma_layout: gl.constexpr = (gl.NVMMASharedLayout.get_default_for([N, PACKED_K_B], ELEM_DTYPE_B)
                                        if IS_FP4_B else gl.NVMMASharedLayout(swizzle_byte_width=128, transposed=False,
                                                                              element_bitwidth=8, rank=2))
        scale_layout: gl.constexpr = TensorMemoryScalesLayout()

        offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, layout))[:, None]
        offs_n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))[None, :]
        offs_n_row = gl.arange(0, N, layout=gl.SliceLayout(1, layout))[:, None]
        offs_bk_row = gl.arange(0, PACKED_K_B, layout=gl.SliceLayout(1, layout))[:, None]
        offs_ak_col = gl.arange(0, PACKED_K_A, layout=gl.SliceLayout(0, layout))[None, :]
        offs_bk_col = gl.arange(0, PACKED_K_B, layout=gl.SliceLayout(0, layout))[None, :]

        a_tile = gl.load(a_ptr + offs_m * PACKED_K_A + offs_ak_col)
        c_tile = gl.load(c_ptr + offs_m * N + offs_n)
        a_smem = gl.allocate_shared_memory(ELEM_DTYPE_A, [M, PACKED_K_A], a_nvmma_layout, a_tile)
        if IS_FP4_B:
            b_tile = gl.load(b_ptr + offs_n_row * PACKED_K_B + offs_bk_col)
            b_smem = gl.allocate_shared_memory(ELEM_DTYPE_B, [N, PACKED_K_B], b_nvmma_layout, b_tile)
            b_mma = b_smem.permute((1, 0))
        else:
            b_tile = gl.load(b_ptr + offs_bk_row * N + offs_n)
            b_smem = gl.allocate_shared_memory(ELEM_DTYPE_B, [PACKED_K_B, N], b_nvmma_layout, b_tile)
            b_mma = b_smem

        tmem_layout: gl.constexpr = TensorMemoryLayout((M, N), col_stride=1)
        acc_tmem = allocate_tensor_memory(gl.float32, [M, N], layout=tmem_layout)
        acc_tmem.store(gl.convert_layout(c_tile, acc_tmem.get_reg_layout()))

        a_scale_tmem = allocate_tensor_memory(SCALE_DTYPE, [M, SCALE_K], layout=scale_layout)
        b_scale_tmem = allocate_tensor_memory(SCALE_DTYPE, [N, SCALE_K], layout=scale_layout)
        a_scale_reg_layout: gl.constexpr = a_scale_tmem.get_reg_layout()
        b_scale_reg_layout: gl.constexpr = b_scale_tmem.get_reg_layout()
        scale_offs_k = gl.arange(0, SCALE_K, layout=gl.SliceLayout(0, a_scale_reg_layout))[None, :]
        scale_offs_m = gl.arange(0, M, layout=gl.SliceLayout(1, a_scale_reg_layout))[:, None]
        scale_offs_n = gl.arange(0, N, layout=gl.SliceLayout(1, b_scale_reg_layout))[:, None]
        if CONST_A is None:
            a_scale_tmem.store(gl.load(a_scale_ptr + scale_offs_m * SCALE_K + scale_offs_k))
        else:
            a_scale_tmem.store(gl.full([M, SCALE_K], CONST_A, SCALE_DTYPE, layout=a_scale_reg_layout))
        if CONDITIONAL:
            # The predicated store must not hide the preceding dynamic scale.
            a_scale_tmem.store(gl.full([M, SCALE_K], 127, SCALE_DTYPE, layout=a_scale_reg_layout), pred=gl.program_id(0)
                               != 0)
        if CONST_B is None:
            b_scale_tmem.store(gl.load(b_scale_ptr + scale_offs_n * SCALE_K + scale_offs_k))
        else:
            b_scale_tmem.store(gl.full([N, SCALE_K], CONST_B, SCALE_DTYPE, layout=b_scale_reg_layout))

        bar = gl.allocate_shared_memory(gl.int64, [1], gl.constexpr(mbarrier.MBarrierLayout()))
        mbarrier.init(bar, count=1)
        tcgen05_mma_scaled(a_smem, b_mma, acc_tmem, a_scale_tmem, b_scale_tmem, TYPE_A, TYPE_B, use_acc=True,
                           mbarriers=[bar])
        mbarrier.wait(bar, phase=0)
        mbarrier.invalidate(bar)

        out = gl.convert_layout(acc_tmem.load(), layout)
        gl.store(out_ptr + offs_m * N + offs_n, out)

    rs = np.random.RandomState(0)
    pack_factor_a = 2 if type_a == "e2m1" else 1
    pack_factor_b = 2 if type_b == "e2m1" else 1
    packed_k_a = k // pack_factor_a
    packed_k_b = k // pack_factor_b
    a_bits = rs.randint(0 if type_a == "e2m1" else 20, 256 if type_a == "e2m1" else 40, size=(m, packed_k_a),
                        dtype=np.uint8)
    if type_b == "e2m1":
        b_bits = rs.randint(0, 256, size=(n, packed_k_b), dtype=np.uint8)
        b_ref_bits = b_bits.T
    else:
        b_bits = rs.randint(20, 40, size=(packed_k_b, n), dtype=np.uint8)
        b_ref_bits = b_bits
    a_scale_bits = rs.randint(0, 4, size=(m, k // scale_factor), dtype=np.int8)
    b_scale_bits = rs.randint(0, 4, size=(n, k // scale_factor), dtype=np.int8)
    if scale_type == "e4m3":
        a_scale_bits = rs.randint(1, 0x40, size=(m, k // scale_factor), dtype=np.uint8)
        b_scale_bits = rs.randint(1, 0x40, size=(n, k // scale_factor), dtype=np.uint8)
    if const_a is not None or const_b is not None or conditional:
        # Exercise signed bytes, including sign-bit-only and NaN encodings.
        a_bits = rs.randint(0, 256, size=a_bits.shape, dtype=np.uint8)
        b_ref_bits = b_bits = rs.randint(0, 256, size=b_bits.shape, dtype=np.uint8)
        a_scale_bits = rs.randint(-128, 128, size=a_scale_bits.shape, dtype=np.int8)
        b_scale_bits = rs.randint(-128, 128, size=b_scale_bits.shape, dtype=np.int8)
    if const_a == 127 and const_b is None:
        # Repeat the extreme signed byte (-128) across K. E8M0 129 embeds
        # to 32767, so scaling +1 and -1 gives 0x7fff and 0x8001. This
        # exercises both signs of the high product and the largest low byte.
        a_bits[0, :] = 0x80
        b_bits[:, :2] = [0x38, 0xb8]
        b_scale_bits[:2, :] = -127  # raw byte 129
    if const_a is not None:
        a_scale_bits.fill(const_a)
    if const_b is not None:
        b_scale_bits.fill(const_b)
    c_bits = rs.randint(-(2**31), 2**31 - 1, size=(m, n), dtype=np.int32)
    exp_bits = _mm_scaled_payload_u32(a_bits, b_ref_bits, a_scale_bits.view(np.uint8), b_scale_bits.view(np.uint8),
                                      c_bits, a_pack=pack_factor_a, b_pack=pack_factor_b, type_a=type_a, type_b=type_b,
                                      scale_factor=scale_factor, scale_type=scale_type)

    if type_a == "e2m1":
        a = torch.tensor(a_bits, device="cuda", dtype=torch.uint8)
    else:
        a = torch.tensor(a_bits, device="cuda", dtype=torch.uint8).view(_float_dtype_info(type_a)[4])
    if type_b == "e2m1":
        b = torch.tensor(b_bits, device="cuda", dtype=torch.uint8)
    else:
        b = torch.tensor(b_bits, device="cuda", dtype=torch.uint8).view(_float_dtype_info(type_b)[4])
    if scale_type == "e4m3":
        a_scale = torch.tensor(a_scale_bits, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
        b_scale = torch.tensor(b_scale_bits, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
        scale_dtype = gl.float8e4nv
    else:
        a_scale = torch.tensor(a_scale_bits, device="cuda", dtype=torch.int8)
        b_scale = torch.tensor(b_scale_bits, device="cuda", dtype=torch.int8)
        scale_dtype = gl.int8
    c = torch.tensor(c_bits, device="cuda", dtype=torch.int32)
    out = torch.empty((m, n), device="cuda", dtype=torch.int32)

    cw = triton.TensorWrapper(c, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    compiled = kernel[(1, )](a, b, a_scale, b_scale, cw, outw, TYPE_A=type_a, TYPE_B=type_b, SCALE_DTYPE=scale_dtype,
                             CONST_A=const_a, CONST_B=const_b, CONDITIONAL=conditional)

    _assert_payload_equal(out, exp_bits)
    return compiled


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("num_ctas, partition, copy_enabled", [(2, False, None), (1, True, None), (2, True, None),
                                                               (1, True, True), (1, True, False)])
def test_tcgen05_mma_scaled_copy(device, fresh_knobs, num_ctas, partition, copy_enabled):
    _require_cuda_backend(device)

    M = 128 * num_ctas
    N = 128
    K = 128
    BLOCK_M = gl.constexpr(M)
    BLOCK_N = gl.constexpr(N)
    BLOCK_K = gl.constexpr(K)
    SCALE_K = gl.constexpr(K // 32)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    PAIR = gl.constexpr(num_ctas == 2)
    ROWS = gl.constexpr(((1, 0), ) if num_ctas == 2 else ())
    REPLICATED = gl.constexpr(((0, 0), ) if num_ctas == 2 else ())
    PARTITION = gl.constexpr(partition)
    CONDITIONAL = gl.constexpr(copy_enabled is not None)
    INIT_SCALE = gl.constexpr(copy_enabled is False)

    @gluon.jit
    def idle():
        pass

    @gluon.jit
    def issue(a, b, acc, sa, sb, src, bar, enable):
        tcgen05_copy(src, sb if PAIR else sa, pred=enable > 0 if CONDITIONAL else True)
        tcgen05_mma_scaled(a, b, acc, sa, sb, "e5m2", "e5m2", use_acc=True, mbarriers=[bar])

    @gluon.jit
    def kernel(a_ptr, b_ptr, a_scale_ptr, b_scale_ptr, c_ptr, out_ptr, enable):
        a_layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0], cga_layout=ROWS)
        b_layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0], cga_layout=ROWS)
        out_layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0], cga_layout=ROWS)

        offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, a_layout))[:, None]
        offs_k_a = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, a_layout))[None, :]
        offs_n_b = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, b_layout))[:, None]
        offs_k_b = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, b_layout))[None, :]
        out_offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, out_layout))[:, None]
        out_offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, out_layout))[None, :]

        a_tile = gl.load(a_ptr + offs_m * BLOCK_K + offs_k_a)
        b_tile = gl.load(b_ptr + offs_n_b * BLOCK_K + offs_k_b)
        c_tile = gl.load(c_ptr + out_offs_m * BLOCK_N + out_offs_n)

        a_smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_M, BLOCK_K], gl.float8e5,
                                                                           cga_layout=ROWS)
        b_smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BLOCK_N, BLOCK_K], gl.float8e5,
                                                                           cga_layout=ROWS)
        a_smem = gl.allocate_shared_memory(gl.float8e5, [BLOCK_M, BLOCK_K], a_smem_layout, a_tile)
        b_smem = gl.allocate_shared_memory(gl.float8e5, [BLOCK_N, BLOCK_K], b_smem_layout, b_tile)

        acc_layout: gl.constexpr = TensorMemoryLayout((128, BLOCK_N), col_stride=1, cga_layout=ROWS, two_ctas=PAIR)
        acc = allocate_tensor_memory(gl.float32, [BLOCK_M, BLOCK_N], acc_layout)
        acc.store(gl.convert_layout(c_tile, acc.get_reg_layout()))

        a_scale_layout: gl.constexpr = TensorMemoryScalesLayout(cga_layout=ROWS)
        b_scale_layout: gl.constexpr = TensorMemoryScalesLayout(cga_layout=REPLICATED)
        a_scale = allocate_tensor_memory(gl.int8, [BLOCK_M, SCALE_K], a_scale_layout)
        b_scale = allocate_tensor_memory(gl.int8, [BLOCK_N, SCALE_K], b_scale_layout)
        a_scale_reg_layout: gl.constexpr = a_scale.get_reg_layout()
        b_scale_reg_layout: gl.constexpr = b_scale.get_reg_layout()
        a_scale_offs_k = gl.arange(0, SCALE_K, layout=gl.SliceLayout(0, a_scale_reg_layout))[None, :]
        b_scale_offs_k = gl.arange(0, SCALE_K, layout=gl.SliceLayout(0, b_scale_reg_layout))[None, :]
        scale_offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, a_scale_reg_layout))[:, None]
        scale_offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, b_scale_reg_layout))[:, None]
        a_scale_values = gl.load(a_scale_ptr + scale_offs_m * SCALE_K + a_scale_offs_k)
        b_scale_values = gl.load(b_scale_ptr + scale_offs_n * SCALE_K + b_scale_offs_k)
        scale_smem_offset_bases: gl.constexpr = [
            [0, 1],
            [0, 2],
            [32, 0],
            [64, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
        ]
        a_scale_smem_layout: gl.constexpr = gl.SharedLinearLayout(
            offset_bases=scale_smem_offset_bases,
            block_bases=((128, 0), ) if PAIR else (),
        )
        b_scale_smem_layout: gl.constexpr = gl.SharedLinearLayout(
            offset_bases=scale_smem_offset_bases,
            block_bases=REPLICATED,
        )
        a_scale_smem = gl.allocate_shared_memory(gl.int8, [BLOCK_M, SCALE_K], a_scale_smem_layout)
        b_scale_smem = gl.allocate_shared_memory(gl.int8, [BLOCK_N, SCALE_K], b_scale_smem_layout)
        a_scale_smem.store(a_scale_values)
        b_scale_smem.store(b_scale_values)
        bar = mbarrier.allocate_mbarrier()
        mbarrier.init(bar, count=1)
        b = b_smem.permute((1, 0))
        if PARTITION:
            # Keep one scale at E8M0 one and copy the other in the issuing
            # partition. Exercise both operand orders and replicated scales.
            if PAIR:
                a_scale.store(gl.full([BLOCK_M, SCALE_K], 127, gl.int8, layout=a_scale_reg_layout))
            else:
                b_scale.store(gl.full([BLOCK_N, SCALE_K], 127, gl.int8, layout=b_scale_reg_layout))
            if INIT_SCALE:
                a_scale.store(gl.full([BLOCK_M, SCALE_K], 5, gl.int8, layout=a_scale_reg_layout))
            src = b_scale_smem if PAIR else a_scale_smem
            gl.warp_specialize([(idle, ()), (issue, (a_smem, b, acc, a_scale, b_scale, src, bar, enable))], [1])
        else:
            tcgen05_copy(a_scale_smem, a_scale)
            tcgen05_copy(b_scale_smem, b_scale)
            tcgen05_mma_scaled(a_smem, b, acc, a_scale, b_scale, "e5m2", "e5m2", use_acc=True, mbarriers=[bar])
        mbarrier.wait(bar, phase=0, deps=[a_smem, b_smem, a_scale_smem, b_scale_smem])
        mbarrier.invalidate(bar)

        out = gl.convert_layout(acc.load(), out_layout)
        store_offs_m = gl.arange(0, BLOCK_M)[:, None]
        store_offs_n = gl.arange(0, BLOCK_N)[None, :]
        gl.store(out_ptr + store_offs_m * BLOCK_N + store_offs_n, out)

    rs = np.random.RandomState(0)
    a_bits = rs.randint(20, 40, size=(M, K), dtype=np.uint8)
    b_bits = rs.randint(20, 40, size=(N, K), dtype=np.uint8)
    a_scale_bits = rs.randint(1, 4, size=(M, K // 32), dtype=np.int8)
    b_scale_bits = rs.randint(1, 4, size=(N, K // 32), dtype=np.int8)
    if partition:
        (a_scale_bits if num_ctas == 2 else b_scale_bits).fill(127)
    c_bits = rs.randint(-(2**31), 2**31 - 1, size=(M, N), dtype=np.int32)
    expected_a_scale = np.full_like(a_scale_bits, 5) if copy_enabled is False else a_scale_bits
    exp_bits = _mm_scaled_payload_u32(a_bits, b_bits.T, expected_a_scale.view(np.uint8), b_scale_bits.view(np.uint8),
                                      c_bits, a_pack=1, b_pack=1, type_a="e5m2", type_b="e5m2")

    a = torch.tensor(a_bits, device="cuda", dtype=torch.uint8).view(torch.float8_e5m2)
    b = torch.tensor(b_bits, device="cuda", dtype=torch.uint8).view(torch.float8_e5m2)
    a_scale = torch.tensor(a_scale_bits, device="cuda", dtype=torch.int8)
    b_scale = torch.tensor(b_scale_bits, device="cuda", dtype=torch.int8)
    c = torch.tensor(c_bits, device="cuda", dtype=torch.int32)
    out = torch.empty((M, N), device="cuda", dtype=torch.int32)

    compiled = kernel[(1, )](
        a,
        b,
        a_scale,
        b_scale,
        triton.TensorWrapper(c, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        -128 if copy_enabled is False else 128,
        num_warps=4,
        num_ctas=num_ctas,
    )

    _assert_payload_equal(out, exp_bits)
    if is_blackwell_ultra() and partition:
        assert ("ttng.tc_gen5_mma " in compiled.asm["ttgir"]) == (copy_enabled is None)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_tmem_index_subslice(device, fresh_knobs):
    _require_cuda_backend(device)

    B = 64
    BLOCK = gl.constexpr(B)
    SLICE_N = gl.constexpr(32)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(x_ptr, out_ptr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0])
        offs_m = gl.arange(0, BLOCK, layout=gl.SliceLayout(1, layout))[:, None]
        offs_n = gl.arange(0, SLICE_N, layout=gl.SliceLayout(0, layout))[None, :]
        offs = offs_m * SLICE_N + offs_n

        x = gl.load(x_ptr + offs)

        tmem_layout: gl.constexpr = TensorMemoryLayout((BLOCK, BLOCK), col_stride=1)
        tmem = allocate_tensor_memory(gl.float32, [2, BLOCK, BLOCK], layout=tmem_layout)
        view = tmem.index(1)
        sub = view.slice(0, SLICE_N)

        sub_reg_layout: gl.constexpr = sub.get_reg_layout()
        x_reg = gl.convert_layout(x, sub_reg_layout)
        sub.store(x_reg)
        out = sub.load()
        out = gl.convert_layout(out, layout)
        gl.store(out_ptr + offs, out)

    rs = np.random.RandomState(0)
    x_bits = rs.randint(-(2**31), 2**31 - 1, size=(B, 32), dtype=np.int32)
    exp_bits = x_bits.copy()

    x = torch.tensor(x_bits, device="cuda", dtype=torch.int32)
    out = torch.empty((B, 32), device="cuda", dtype=torch.int32)

    xw = triton.TensorWrapper(x, dtype=torch.float32)
    outw = triton.TensorWrapper(out, dtype=torch.float32)

    kernel[(1, )](xw, outw)

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("operation,pred", [("store", False), ("store", True), ("copy", False), ("copy", True)])
@pytest.mark.parametrize("column_slice", [False, True])
def test_tmem_row_subslice(device, operation, pred, column_slice, fresh_knobs):
    _require_cuda_backend(device)

    m, n = 256, 128
    view_m = m // 2
    view_n = n // 2 if column_slice else n

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit(do_not_specialize=["pred"])
    def kernel(parent_ptr, value_ptr, view_out_ptr, parent_out_ptr, pred, OPERATION: gl.constexpr,
               COLUMN_SLICE: gl.constexpr, VIEW_N: gl.constexpr):
        parent = allocate_tensor_memory(gl.float32, [256, 128], TensorMemoryLayout([128, 64], col_stride=1))
        parent_layout: gl.constexpr = parent.get_reg_layout()
        parent_rows = gl.arange(0, 256, layout=gl.SliceLayout(1, parent_layout))[:, None]
        parent_cols = gl.arange(0, 128, layout=gl.SliceLayout(0, parent_layout))[None, :]
        parent.store(gl.load(parent_ptr + parent_rows * 128 + parent_cols))

        view = parent.slice(128, 128, dim=0)
        if COLUMN_SLICE:
            view = view.slice(64, 64)
        view_layout: gl.constexpr = view.get_reg_layout()
        view_rows = gl.arange(0, 128, layout=gl.SliceLayout(1, view_layout))[:, None]
        view_cols = gl.arange(0, VIEW_N, layout=gl.SliceLayout(0, view_layout))[None, :]
        values = gl.load(value_ptr + view_rows * VIEW_N + view_cols)

        if OPERATION == "copy":
            smem_layout: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=32, rank=2)
            smem = gl.allocate_shared_memory(gl.float32, [128, VIEW_N], layout=smem_layout)
            smem.store(values)
            bar = mbarrier.allocate_mbarrier()
            mbarrier.init(bar, count=1)
            tcgen05_copy(smem, view, pred=pred)
            tcgen05_commit(bar)
            mbarrier.wait(bar, phase=0)
        else:
            view.store(values, pred=pred)

        gl.store(view_out_ptr + view_rows * VIEW_N + view_cols, view.load(view_layout))
        gl.store(parent_out_ptr + parent_rows * 128 + parent_cols, parent.load(parent_layout))

    rs = np.random.RandomState(0)
    parent_bits = rs.randint(-(2**31), 2**31 - 1, size=(m, n), dtype=np.int32)
    value_bits = rs.randint(-(2**31), 2**31 - 1, size=(view_m, view_n), dtype=np.int32)
    expected_parent = parent_bits.copy()
    if pred:
        expected_parent[view_m:, n - view_n:] = value_bits
    expected_view = expected_parent[view_m:, n - view_n:]

    parent = torch.tensor(parent_bits, device=device, dtype=torch.int32)
    value = torch.tensor(value_bits, device=device, dtype=torch.int32)
    view_out = torch.empty((view_m, view_n), device=device, dtype=torch.int32)
    parent_out = torch.empty_like(parent)
    kernel[(1, )](triton.TensorWrapper(parent, dtype=torch.float32), triton.TensorWrapper(value, dtype=torch.float32),
                  triton.TensorWrapper(view_out, dtype=torch.float32),
                  triton.TensorWrapper(parent_out, dtype=torch.float32), pred, operation, column_slice, view_n,
                  num_warps=4)

    _assert_payload_equal(view_out, expected_view)
    _assert_payload_equal(parent_out, expected_parent)


@pytest.mark.skipif(not is_blackwell_ultra(), reason="Requires Blackwell Ultra")
@pytest.mark.parametrize("red_op,use_abs", [("min", False), ("max", True)])
def test_tmem_load_reduce(device, red_op, use_abs, fresh_knobs):
    _require_cuda_backend(device)

    m = 128
    n = 128
    M = gl.constexpr(m)
    N = gl.constexpr(n)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(x_ptr, out_ptr, RED_OP: gl.constexpr, USE_ABS: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0])
        red_layout: gl.constexpr = gl.SliceLayout(1, layout)
        offs_m = gl.arange(0, M, layout=red_layout)
        offs_n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))
        offs = offs_m[:, None] * N + offs_n[None, :]

        value = gl.load(x_ptr + offs)
        tmem_layout: gl.constexpr = TensorMemoryLayout((M, N), col_stride=1)
        tmem = allocate_tensor_memory(gl.float32, [M, N], layout=tmem_layout)
        tmem.store(gl.convert_layout(value, tmem.get_reg_layout()))

        if RED_OP == "min":
            _, reduced = tmem.load_min(abs=USE_ABS)
        else:
            _, reduced = tmem.load_max(abs=USE_ABS)
        gl.store(out_ptr + offs_m, gl.convert_layout(reduced, red_layout))

    rs = np.random.RandomState(0)
    x_bits = rs.uniform(-100.0, 100.0, size=(m, n)).astype(np.float32).view(np.int32)
    reduction_bits = x_bits
    if use_abs:
        reduction_bits = _u32_to_i32(_as_u32(x_bits) & np.uint32(0x7FFFFFFF))
    payload = _u32_to_i32(_mix_f32_bits_to_payload_u32(reduction_bits))
    reduced_payload = (payload.min(axis=1) if red_op == "min" else payload.max(axis=1)).astype(np.int32)
    exp_bits = _unmix_payload_u32_to_f32_bits_i32(reduced_payload.view(np.uint32))

    x = torch.tensor(x_bits, device=device, dtype=torch.int32)
    out = torch.empty((m, ), device=device, dtype=torch.int32)
    kernel[(1, )](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        RED_OP=red_op,
        USE_ABS=use_abs,
        num_warps=4,
    )

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("scale_shape", [(64, 16), (256, 4)])
@pytest.mark.parametrize("two_ctas", [False, True])
def test_tmem_copy_scales_in_warp_specialize_partition(device, scale_shape, two_ctas, fresh_knobs):
    _require_cuda_backend(device)

    smem_h, smem_w = scale_shape
    SMEM_H = gl.constexpr(smem_h)
    SMEM_W = gl.constexpr(smem_w)
    tmem_rows = 128
    tmem_cols = 32
    TMEM_ROWS = gl.constexpr(tmem_rows)
    TMEM_COLS = gl.constexpr(tmem_cols)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def copy_partition(smem, tmem, bar):
        tcgen05_copy(smem, tmem)
        tcgen05_commit(bar)

    @gluon.jit
    def load_partition(physical, bar, out_ptr):
        mbarrier.wait(bar, phase=0)
        mbarrier.invalidate(bar)
        physical_reg_layout: gl.constexpr = physical.get_reg_layout()
        copied = physical.load(physical_reg_layout)
        out_ptrs = out_ptr + gl.arange(0, TMEM_ROWS)[:, None] * TMEM_COLS + gl.arange(0, TMEM_COLS)[None, :]
        gl.store(gl.set_auto_layout(out_ptrs, physical_reg_layout), copied)

    @gluon.jit
    def default_partition():
        pass

    @gluon.jit
    def kernel(in_ptr, out_ptr, TWO_CTAS: gl.constexpr):
        if TWO_CTAS:
            mma_a_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([256, 64], gl.float32,
                                                                              cga_layout=((1, 0), ))
            mma_b_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 128], gl.float32, transposed=True,
                                                                              cga_layout=((0, 1), ))
            mma_a = gl.allocate_shared_memory(gl.float32, [256, 64], mma_a_layout)
            mma_b = gl.allocate_shared_memory(gl.float32, [64, 128], mma_b_layout)
            mma_acc_layout: gl.constexpr = TensorMemoryLayout((128, 128), col_stride=1, cga_layout=((1, 0), ),
                                                              two_ctas=True)
            mma_acc = allocate_tensor_memory(gl.float32, [256, 128], mma_acc_layout)
            tcgen05_mma(mma_a, mma_b, mma_acc, use_acc=False)

        cga_layout: gl.constexpr = ((0, 0), ) if TWO_CTAS else ()
        blocked: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [gl.num_warps(), 1], [1, 0], cga_layout=cga_layout)
        in_ptrs = (in_ptr + gl.arange(0, SMEM_H)[:, None] * SMEM_W + gl.arange(0, SMEM_W)[None, :])
        value = gl.load(gl.set_auto_layout(in_ptrs, blocked))

        if SMEM_H == 64:
            smem_offset_bases: gl.constexpr = [
                [0, 1],
                [0, 2],
                [32, 0],
                [0, 4],
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
                [16, 0],
                [0, 8],
            ]
        else:
            smem_offset_bases: gl.constexpr = [
                [0, 1],
                [0, 2],
                [32, 0],
                [64, 0],
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
                [16, 0],
                [128, 0],
            ]
        smem_layout: gl.constexpr = gl.SharedLinearLayout(
            offset_bases=smem_offset_bases,
            block_bases=cga_layout,
        )
        smem = gl.allocate_shared_memory(gl.int8, (SMEM_H, SMEM_W), layout=smem_layout)
        smem.store(value)

        tmem_layout: gl.constexpr = TensorMemoryScalesLayout(cga_layout=cga_layout)
        tmem = allocate_tensor_memory(gl.int8, (SMEM_H, SMEM_W), layout=tmem_layout)
        bar = mbarrier.allocate_mbarrier()
        mbarrier.init(bar, count=1)
        physical_layout: gl.constexpr = TensorMemoryLayout((TMEM_ROWS, TMEM_COLS), col_stride=1, cga_layout=cga_layout)
        physical = tmem.reinterpret(shape=(TMEM_ROWS, TMEM_COLS), layout=physical_layout)

        gl.warp_specialize(
            [
                (default_partition, ()),
                (copy_partition, (smem, tmem, bar)),
                (load_partition, (physical, bar, out_ptr)),
            ],
            [1, 4],
            [32, 32],
        )

    rs = np.random.RandomState(0)
    x_np = rs.randint(-100, 100, size=(smem_h, smem_w), dtype=np.int8)
    warp_tile = x_np.reshape(smem_h // 32, 32, smem_w // 4, 4).transpose(1, 2, 0, 3).reshape(32, -1)
    expected = np.tile(warp_tile, (4, 1))

    x = torch.tensor(x_np, device=device, dtype=torch.int8)
    out = torch.empty((tmem_rows, tmem_cols), device=device, dtype=torch.int8)
    kernel[(1, )](x, out, TWO_CTAS=two_ctas, num_warps=4, num_ctas=2 if two_ctas else 1)
    torch.testing.assert_close(out, torch.tensor(expected, device=device))


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_tmem_store_in_warp_specialize_partition_visible_to_parent(device, fresh_knobs):
    _require_cuda_backend(device)

    B = 64
    BLOCK = gl.constexpr(B)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def store_one_partition(tmem, bar):
        reg_layout: gl.constexpr = tmem.get_reg_layout()
        one = gl.full((BLOCK, BLOCK), 1.0, gl.float32, reg_layout)
        tmem.store(one)
        mbarrier.arrive(bar, count=1)

    @gluon.jit
    def default_partition():
        pass

    @gluon.jit
    def kernel(out_ptr):
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [gl.num_warps(), 1], [1, 0])
        offs_m = gl.arange(0, BLOCK, layout=gl.SliceLayout(1, layout))[:, None]
        offs_n = gl.arange(0, BLOCK, layout=gl.SliceLayout(0, layout))[None, :]
        offs = offs_m * BLOCK + offs_n

        tmem_layout: gl.constexpr = TensorMemoryLayout((BLOCK, BLOCK), col_stride=1)
        tmem = allocate_tensor_memory(gl.float32, [BLOCK, BLOCK], layout=tmem_layout)
        reg_layout: gl.constexpr = tmem.get_reg_layout()
        zero = gl.full((BLOCK, BLOCK), 0.0, gl.float32, reg_layout)
        tmem.store(zero)

        bar = gl.allocate_shared_memory(gl.int64, [1], gl.constexpr(mbarrier.MBarrierLayout()))
        mbarrier.init(bar, count=1)
        gl.warp_specialize([
            (default_partition, ()),
            (store_one_partition, (tmem, bar)),
        ], [4], [32])
        mbarrier.wait(bar, phase=0, deps=[tmem])
        mbarrier.invalidate(bar)

        out = tmem.load()
        out = gl.convert_layout(out, layout)
        gl.store(out_ptr + offs, out)

    out = torch.empty((B, B), device=device, dtype=torch.float32)
    kernel[(1, )](out, num_warps=4)

    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)


def test_reduction(device, fresh_knobs):
    _require_cuda_backend(device)

    @triton.jit
    def reduce_kernel(a_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, stride_ak: tl.constexpr, stride_am: tl.constexpr,
                      stride_an: tl.constexpr, ORDER: tl.constexpr):

        a_ptr += tl.program_id(0).to(tl.int64) * stride_ak
        c_ptr += tl.program_id(0).to(tl.int64)
        a_ptrs = a_ptr + (tl.arange(0, M)[:, None] * stride_am + (tl.arange(0, N)[None, :]) * stride_an)
        a = tl.load(a_ptrs)
        r1 = tl.sum(a, axis=ORDER)
        r2 = tl.sum(r1, axis=0)
        tl.store(c_ptr, r2)

    # we run K parallel tests so as to make non-associativity much more
    # likely to manifest:
    K, M, N = 100, 128, 128
    torch.manual_seed(0)
    a = torch.randn((K, M, N), dtype=torch.float32, device="cuda")
    c1 = torch.empty((K, ), dtype=torch.float32).to('cuda')
    c2 = torch.empty((K, ), dtype=torch.float32).to('cuda')

    reduce_kernel[(K, )](a, c1, M, N, a.stride(0), a.stride(1), a.stride(2), ORDER=0)
    reduce_kernel[(K, )](a, c2, M, N, a.stride(0), a.stride(1), a.stride(2), ORDER=1)
    assert not _payload_equal(c1, c2)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    reduce_kernel[(K, )](a, c1, M, N, a.stride(0), a.stride(1), a.stride(2), ORDER=0)
    reduce_kernel[(K, )](a, c2, M, N, a.stride(0), a.stride(1), a.stride(2), ORDER=1)
    assert _payload_equal(c1, c2)


def test_reduction_matches_loop(device, fresh_knobs):
    _require_cuda_backend(device)

    @triton.jit
    def reduce_sum_kernel(x_ptr, out_ptr, N: tl.constexpr):
        x = tl.load(x_ptr + tl.arange(0, N))
        tl.store(out_ptr, tl.sum(x, axis=0))

    @triton.jit
    def loop_sum_kernel(x_ptr, out_ptr, N: tl.constexpr):
        acc = tl.full([], 0.0, tl.float32)
        for i in tl.static_range(0, N):
            acc += tl.load(x_ptr + i)
        tl.store(out_ptr, acc)

    N = 256
    pattern = torch.tensor([1e20, 1.0, -1e20, 1.0], dtype=torch.float32, device="cuda")
    x = pattern.repeat(N // pattern.numel())
    reduce_out = torch.empty((1, ), dtype=torch.float32, device="cuda")
    loop_out = torch.empty((1, ), dtype=torch.float32, device="cuda")

    reduce_sum_kernel[(1, )](x, reduce_out, N=N)
    loop_sum_kernel[(1, )](x, loop_out, N=N)
    assert not _payload_equal(reduce_out, loop_out)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    reduce_sum_kernel[(1, )](x, reduce_out, N=N)
    loop_sum_kernel[(1, )](x, loop_out, N=N)
    _assert_payload_equal(reduce_out, loop_out)


def test_f32_loop_preserves_snan_payload(device, fresh_knobs):
    _require_cuda_backend(device)
    if not is_cuda():
        pytest.skip("regression is specific to NVPTX fabs lowering")

    @triton.jit
    def sum_kernel(x_ptr, out_ptr, steps, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        acc = tl.load(x_ptr + offsets)
        for i in range(steps):
            acc += tl.load(x_ptr + (i + 1) * BLOCK + offsets)
        tl.store(out_ptr + offsets, acc)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    fresh_knobs.compilation.always_compile = True

    block = 128
    # The first two finite values sum to an sNaN. The zero row carries it through another iteration.
    input_bits = np.zeros((3, block), dtype=np.int32)
    input_bits[0].fill(0x1B0F5789)
    input_bits[1].fill(0x4EBA6F3C)
    assert np.isfinite(input_bits.view(np.float32)).all()
    x = torch.tensor(input_bits, dtype=torch.int32, device="cuda")
    out = torch.empty((block, ), dtype=torch.int32, device="cuda")
    sum_kernel[(1, )](
        triton.TensorWrapper(x, dtype=torch.float32),
        triton.TensorWrapper(out, dtype=torch.float32),
        2,
        BLOCK=block,
        num_warps=1,
    )

    expected = _expected_add_i32(input_bits[0], input_bits[1])
    expected = _expected_add_i32(expected, input_bits[2])
    assert np.all(_as_u32(expected) == np.uint32(0x7FA12345))
    _assert_payload_equal(out, expected)

    # A zero-trip loop must return the initial sNaN bit for bit.
    initial = out.view(torch.float32)
    result = torch.empty_like(initial)
    sum_kernel[(1, )](initial, result, 0, BLOCK=block, num_warps=1)
    _assert_payload_equal(result.view(torch.int32), expected)


@pytest.mark.skipif(not (is_hip_cdna3() or is_hip_cdna4()), reason="Requires CDNA3 or CDNA4")
@pytest.mark.parametrize(("type_a", "type_b", "acc_type", "m", "n", "k", "instr_m", "instr_n", "instr_k", "k_width"),
                         _MFMA_DOT_CASES)
def test_mfma_dot(device, type_a, type_b, acc_type, m, n, k, instr_m, instr_n, instr_k, k_width, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    cdna_version = 3 if is_hip_cdna3() else 4

    blocked = gl.BlockedLayout([4, 4], [4, 16], [4, 1], [1, 0])
    mfma_layout = gl.amd.AMDMFMALayout(cdna_version, [instr_m, instr_n, instr_k], True, [4, 1],
                                       element_bitwidth=_float_dtype_info(acc_type)[0])

    @gluon.jit
    def kernel(a_ptr, b_ptr, c_ptr, out_ptr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr,
               blocked: gl.constexpr, k_width: gl.constexpr, mfma_layout: gl.constexpr):
        dot_a_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma_layout, k_width=k_width)
        dot_b_layout: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma_layout, k_width=k_width)

        offs_am = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blocked))
        offs_bn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, blocked))
        offs_ak = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, blocked))
        offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, blocked))

        a = gl.load(a_ptr + offs_am[:, None] * BLOCK_K + offs_ak[None, :])
        b = gl.load(b_ptr + offs_bk[:, None] * BLOCK_N + offs_bn[None, :])
        c = gl.load(c_ptr + offs_am[:, None] * BLOCK_N + offs_bn[None, :])

        a1 = gl.convert_layout(a, layout=dot_a_layout)
        b1 = gl.convert_layout(b, layout=dot_b_layout)
        c_acc = gl.convert_layout(c, layout=mfma_layout)

        result = gl.amd.cdna3.mfma(a1, b1, c_acc)
        result = gl.convert_layout(result, layout=blocked)
        gl.store(out_ptr + offs_am[:, None] * BLOCK_N + offs_bn[None, :], result)

    rs = np.random.RandomState(0)
    a_bits = _random_float_bits(rs, (m, k), type_a)
    b_bits = _random_float_bits(rs, (k, n), type_b)
    c_bits = _random_float_bits(rs, (m, n), acc_type)
    exp_bits = _mm_payload_bits(a_bits, b_bits, c_bits, type_a, type_b, acc_type)

    _, aw = _as_float_bits_tensor(a_bits, type_a)
    _, bw = _as_float_bits_tensor(b_bits, type_b)
    _, cw = _as_float_bits_tensor(c_bits, acc_type)
    out, outw = _as_float_bits_tensor(np.empty((m, n), dtype=_float_dtype_info(acc_type)[2]), acc_type)

    kernel[(1, )](aw, bw, cw, outw, BLOCK_M=m, BLOCK_N=n, BLOCK_K=k, blocked=blocked, k_width=k_width,
                  mfma_layout=mfma_layout)

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Requires CDNA5")
@pytest.mark.parametrize(("type_a", "type_b", "acc_type", "m", "n", "k", "instr_k", "k_width"), _WMMA_DOT_CASES)
def test_wmma_dot(device, type_a, type_b, acc_type, m, n, k, instr_k, k_width, fresh_knobs):
    _require_cuda_backend(device)

    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(a_ptr, b_ptr, c_ptr, out_ptr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_K: gl.constexpr,
               INSTR_SHAPE_K: gl.constexpr, K_WIDTH: gl.constexpr):
        blocked: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
        wmma: gl.constexpr = gl.amd.AMDWMMALayout(3, True, [[0, 1], [1, 0]], [], [16, 16, INSTR_SHAPE_K])

        offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blocked))[:, None]
        offs_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, blocked))[None, :]
        offs_bk = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, blocked))[:, None]
        offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, blocked))[None, :]

        a = gl.load(a_ptr + offs_m * BLOCK_K + offs_k)
        b = gl.load(b_ptr + offs_bk * BLOCK_N + offs_n)
        c = gl.load(c_ptr + offs_m * BLOCK_N + offs_n)
        c = gl.convert_layout(c, wmma)

        a = gl.convert_layout(a, gl.DotOperandLayout(0, wmma, K_WIDTH))
        b = gl.convert_layout(b, gl.DotOperandLayout(1, wmma, K_WIDTH))
        acc = gl.amd.cdna5.wmma(a, b, c)

        out_layout: gl.constexpr = gl.SliceLayout(1, wmma)
        offs_cm = gl.arange(0, BLOCK_M, layout=out_layout)[:, None]
        offs_cn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, wmma))[None, :]
        gl.store(out_ptr + offs_cm * BLOCK_N + offs_cn, acc)

    rs = np.random.RandomState(0)
    a_bits = _random_float_bits(rs, (m, k), type_a)
    b_bits = _random_float_bits(rs, (k, n), type_b)
    c_bits = _random_float_bits(rs, (m, n), acc_type)
    exp_bits = _mm_payload_bits(a_bits, b_bits, c_bits, type_a, type_b, acc_type)

    _, aw = _as_float_bits_tensor(a_bits, type_a)
    _, bw = _as_float_bits_tensor(b_bits, type_b)
    _, cw = _as_float_bits_tensor(c_bits, acc_type)
    out, outw = _as_float_bits_tensor(np.empty((m, n), dtype=_float_dtype_info(acc_type)[2]), acc_type)

    kernel[(1, )](aw, bw, cw, outw, BLOCK_M=m, BLOCK_N=n, BLOCK_K=k, INSTR_SHAPE_K=instr_k, K_WIDTH=k_width)

    _assert_payload_equal(out, exp_bits)


@pytest.mark.skipif(not _hip_device_supports_fpsan(), reason="Requires AMD target")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_factor", [32, 64])
def test_scaled_upcast_fp4_compact_scales(device, dtype, scale_factor, fresh_knobs):
    _require_cuda_backend(device)
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    amd = gl.amd.cdna5 if is_hip_cdna5() else gl.amd.cdna4 if is_hip_cdna4() else gl.amd.cdna3

    @gluon.jit
    def kernel(src_ptr, scale_ptr, out_ptr, SCALE_FACTOR: gl.constexpr, THREADS_PER_WARP: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([32], [THREADS_PER_WARP], [1], [0])
        src = gl.load(src_ptr + gl.arange(0, 256, layout=layout))
        scale_layout: gl.constexpr = amd.get_scaled_upcast_fp4_scale_layout(src, SCALE_FACTOR, out_ptr.dtype.element_ty,
                                                                            axis=0)
        scale = gl.load(scale_ptr + gl.arange(0, 512 // SCALE_FACTOR, layout=scale_layout))
        out = amd.scaled_upcast(src, scale, out_ptr.dtype.element_ty, axis=0)
        gl.store(out_ptr + gl.arange(0, 512, layout=out.type.layout), out)

    src = torch.arange(256, device=device).to(torch.uint8)
    scale = (torch.arange(512 // scale_factor, device=device) * 17).to(torch.uint8)
    out = torch.empty(512, dtype=dtype, device=device)
    kernel[(1, )](src, scale, out, scale_factor, THREADS_PER_WARP, num_warps=1)

    # Split each byte into two 4-bit values, low bits first.
    # FPSan uses these values as integers.
    src_bits = src.cpu().numpy()
    unpacked = np.stack((src_bits & 0xF, src_bits >> 4), axis=1).reshape(-1)

    # Convert each scale to the integer value used by FPSan.
    compute_type = "bf16" if dtype == torch.bfloat16 else "fp16"
    scale_payload = np.array([_dot_scaled_scale_payload(np.uint64(s), compute_type) for s in scale.cpu().numpy()],
                             dtype=np.uint64)

    # Repeat each scale for its group, multiply, and keep the low 16 bits.
    payload = (unpacked * np.repeat(scale_payload, scale_factor)) & 0xFFFF

    # Encode the integer results as FP16/BF16 bits and compare the bits.
    expected = _unmix_payload_to_float_bits(payload, "bf16" if dtype == torch.bfloat16 else "f16")
    _assert_payload_equal(out.view(torch.int16), expected)


@gluon.jit
def _probability_cast_partial(Scores, Values, Partial, Maxima, WIDTH: gl.constexpr, MUTATION: gl.constexpr,
                              STORAGE: gl.constexpr):
    M: gl.constexpr = 128
    N: gl.constexpr = 128
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    rows = gl.arange(0, M, layout=gl.SliceLayout(1, layout))
    keys = gl.arange(0, WIDTH, layout=gl.SliceLayout(0, layout))
    cols = gl.arange(0, N, layout=gl.SliceLayout(0, layout))
    shard = gl.program_id(0)
    score = gl.load(Scores + shard * WIDTH + keys)
    maximum = gl.max(score, 0)
    centered = (score - maximum)[None, :].broadcast_to((M, WIDTH))
    p = gl.fpsan.compact_exp2(centered)
    mask = ((shard * WIDTH + keys) % 11 == 2)[None, :]
    if MUTATION == "drop_token":
        mask = mask | ((shard * WIDTH + keys)[None, :] == 0)

    if MUTATION == "narrow_math":
        p = p.to(gl.float8e5).to(gl.float32)
    if MUTATION == "ordinary_cast":
        p = gl.expect_zero(p.to(gl.float8e5), mask)
    else:
        p = gl.fpsan.probability_cast(p, gl.float8e5, expect_zero=mask)
    smem: gl.constexpr = gl.NVMMASharedLayout.get_default_for([M, WIDTH], gl.float8e5)
    if STORAGE == "tmem" or STORAGE == "scaled_tmem":
        tmem: gl.constexpr = TensorMemoryLayout((M, WIDTH), col_stride=1)
        scores = allocate_tensor_memory(gl.float32, (M, WIDTH), tmem)
        pmem = scores.reinterpret(gl.float8e5, (M, WIDTH), tmem)
        pmem.store(gl.convert_layout(p, pmem.get_reg_layout()))
        if MUTATION == "overwrite":
            scores.store(gl.full((M, WIDTH), 0, gl.float32, layout=scores.get_reg_layout()))
    else:
        pmem = gl.allocate_shared_memory(gl.float8e5, (M, WIDTH), smem)
        pmem.store(p)
        if MUTATION == "overwrite":
            pmem.store(gl.full((M, WIDTH), 0, gl.float8e5, layout=layout))
    vrows = gl.arange(0, N, layout=gl.SliceLayout(1, layout))
    v = gl.load(Values + vrows[:, None] * 128 + shard * WIDTH + keys[None, :])
    vmem = gl.allocate_shared_memory(gl.float8e5, (N, WIDTH), smem, v)
    acc = allocate_tensor_memory(gl.float32, (M, N), TensorMemoryLayout((M, N), col_stride=1))
    bar = mbarrier.allocate_mbarrier()
    mbarrier.init(bar, count=1)
    hopper.fence_async_shared()
    fmt: gl.constexpr = None if MUTATION == "missing_tag" else "fpsan_probability"
    if STORAGE == "scaled_tmem":
        p_scale = allocate_tensor_memory(gl.uint8, (M, 4), TensorMemoryScalesLayout())
        v_scale = allocate_tensor_memory(gl.uint8, (N, 4), TensorMemoryScalesLayout())
        groups = gl.arange(0, 4, layout=gl.SliceLayout(0, layout))
        scales = (127 + (shard * (WIDTH // 32) + groups) % 2).to(gl.uint8)
        p_scale.store(gl.convert_layout(scales[None, :].broadcast_to((M, 4)), p_scale.get_reg_layout()))
        v_scale.store(gl.full((N, 4), 127, gl.uint8, layout=v_scale.get_reg_layout()))
        tcgen05_mma_scaled(pmem, vmem.permute(
            (1, 0)), acc, p_scale.slice(0, WIDTH // 32), v_scale.slice(0, WIDTH // 32), "e5m2" if fmt is None else fmt,
                           "e5m2", use_acc=False, mbarriers=[bar])
    elif STORAGE == "smem_rhs":
        tcgen05_mma(vmem, pmem.permute((1, 0)), acc, b_type=fmt, use_acc=False, mbarriers=[bar])
    else:
        tcgen05_mma(pmem, vmem.permute((1, 0)), acc, a_type=fmt, use_acc=False, mbarriers=[bar])
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)
    out = gl.convert_layout(acc.load(), layout)
    if STORAGE == "smem_rhs":
        out = gl.convert_layout(out.permute(1, 0), layout)
    gl.store(Partial + (shard * M + rows[:, None]) * N + cols[None, :], out)
    gl.store(Maxima + shard, maximum)


@triton.jit
def _probability_cast_merge(Partial, Maxima, Out, SHARDS: tl.constexpr, MUTATION: tl.constexpr):
    offsets = tl.program_id(0) * 128 + tl.arange(0, 128)
    maximum = tl.load(Maxima)
    acc = tl.load(Partial + offsets)
    for shard in tl.static_range(1, SHARDS):
        next_max = tl.load(Maxima + shard)
        merged = tl.maximum(maximum, next_max)
        alpha = tl.fpsan.compact_exp2(maximum - merged)
        if MUTATION == "missing_alpha":
            alpha = tl.fpsan.compact_exp2(maximum - maximum)
        elif MUTATION == "reversed_alpha":
            alpha = tl.fpsan.compact_exp2(merged - maximum)
        elif MUTATION == "ordinary_alpha":
            alpha = tl.exp2(maximum - merged)
        rhs = tl.load(Partial + shard * 128 * 128 + offsets)
        acc = tl.fma(acc, alpha, rhs * tl.fpsan.compact_exp2(next_max - merged))
        maximum = merged
    tl.store(Out + offsets, acc)


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.parametrize("storage", ["tmem", "smem_lhs", "smem_rhs", "scaled_tmem"])
def test_fpsan_probability_cast_shard_identity(device, fresh_knobs, storage):
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    # Successive maxima differ by 33, so alpha and its inverse differ.
    scores = np.arange(128, dtype=np.uint64)
    scores += scores // 32
    score_bits = _unmix_payload_to_float_bits(scores, "f32")
    _, s = _as_float_bits_tensor(score_bits, "f32")
    rng = np.random.default_rng(2037)
    v = rng.integers(-8, 9, size=(128, 128), dtype=np.int8)
    v[-1, :] = 1  # The last PV column is the unnormalized denominator.
    vbits = _unmix_payload_to_float_bits(v.astype(np.uint64), "e5m2")
    _, vals = _as_float_bits_tensor(vbits, "e5m2")
    weights = [pow(1 + 2**25, int(s) - int(scores[-1]), 2**32) if i % 11 != 2 else 0 for i, s in enumerate(scores)]
    if storage == "scaled_tmem":
        scales = [_dot_scaled_scale_payload(np.uint64(raw), "bf16") for raw in (127, 128)]
        scales = np.array(scales, dtype=np.uint16).view(np.int16)
        weights = [w * int(scales[(i // 32) % 2]) for i, w in enumerate(weights)]
    expected = np.array([sum(w * int(x) for w, x in zip(weights, row)) % 2**32 for row in v], dtype=np.uint64)
    unmarked_bits = _unmix_payload_to_float_bits(expected, "f32").view(np.uint32)
    # Full-width unchunked reference with one E5M2 cast marker per live weight.
    expected_bits = _unmix_payload_to_float_bits(expected * np.uint64(0x71b39a53), "f32").view(np.uint32)
    for mutation in ("none", "missing_alpha", "reversed_alpha", "drop_token", "narrow_math", "overwrite", "missing_tag",
                     "ordinary_cast", "ordinary_alpha"):
        for shards in ((1, 2, 4) if mutation == "none" else (4, )):
            partial = torch.empty((shards, 128, 128), device=device, dtype=torch.float32)
            maxima = torch.empty((shards, ), device=device, dtype=torch.float32)
            out = torch.empty_like(partial[0])
            _probability_cast_partial[(shards, )](s, vals, partial, maxima, 128 // shards, mutation, storage)
            _probability_cast_merge[(128, )](partial, maxima, out, shards, mutation)
            actual = out.view(torch.int32).cpu().numpy().view(np.uint32)
            if mutation == "overwrite":
                assert np.all(actual == 0)
            if mutation == "none":
                np.testing.assert_array_equal(actual, np.broadcast_to(expected_bits, actual.shape))
                assert np.any(actual[:, :-1] != unmarked_bits[:-1])
                assert np.all(actual[:, -1] != unmarked_bits[-1])
            else:
                assert np.any(actual[:, :-1] != expected_bits[:-1])
                assert np.all(actual[:, -1] != expected_bits[-1])


@gluon.jit
def _probability_roundtrip(X, Out, OrdinaryExp, DST: gl.constexpr, TAGGED: gl.constexpr, WARP: gl.constexpr):
    i = gl.arange(0, 256, layout=gl.BlockedLayout([2], [WARP], [4], [0]))
    x = gl.load(X + i)
    ordinary = gl.exp2(x)
    gl.store(OrdinaryExp + i, ordinary)
    if TAGGED:
        p = gl.fpsan.probability_cast(gl.fpsan.compact_exp2(x), DST, expect_zero=i == 0)
        wide = gl.fpsan.probability_cast(p, gl.float32)
    else:
        wide = ordinary.to(DST).to(gl.float32)
    gl.store(Out + i, wide)


@pytest.mark.parametrize("dst, tag", [(gl.float8e5, 0x71b39a53), (gl.float8e4nv, 0x5b7a9d23)])
def test_fpsan_probability_roundtrip(device, fresh_knobs, dst, tag):
    _require_cuda_backend(device)
    if dst == gl.float8e4nv and is_cuda() and torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("E4M3 requires SM90 or newer")
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    scores = np.arange(-128, 128, dtype=np.int32)
    bits = _unmix_payload_to_float_bits(scores.astype(np.uint64), "f32")
    _, x = _as_float_bits_tensor(bits, "f32")
    out = torch.empty((256, ), dtype=torch.float32, device=device)
    ordinary_exp = torch.empty_like(out)
    _probability_roundtrip[(1, )](x, out, ordinary_exp, dst, True, THREADS_PER_WARP)
    np.testing.assert_array_equal(ordinary_exp.cpu().numpy().view(np.int32), _expected_exp2_i32(bits.view(np.int32)))
    expected = np.array([tag * pow(1 + 2**25, int(s), 2**32) % 2**32 for s in scores], dtype=np.uint64)
    expected[0] = 0
    np.testing.assert_array_equal(_mix_float_bits(out.cpu().numpy().view(np.uint32), "f32"), expected)

    fresh_knobs.compilation.instrumentation_mode = ""
    x = torch.linspace(-20, 4, 256, device=device)
    ordinary = torch.empty_like(out)
    _probability_roundtrip[(1, )](x, out, ordinary_exp, dst, True, THREADS_PER_WARP, debug=True)
    _probability_roundtrip[(1, )](x, ordinary, ordinary_exp, dst, False, THREADS_PER_WARP)
    assert torch.equal(out, ordinary)


@pytest.mark.parametrize("dtype", ["e4m3", "e5m2", "f16", "bf16", "f32"])
@pytest.mark.parametrize(("vector", "block"), [(1, 128), (1, 512), (4, 512)])
def test_fpsan_payload_lanes(device, fresh_knobs, dtype, vector, block):
    _require_cuda_backend(device)
    if not is_cuda() or (dtype == "e4m3" and torch.cuda.get_device_capability()[0] < 9):
        pytest.skip("NVIDIA packed payload lowering")
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @gluon.jit
    def kernel(X, I, Encoded, Decoded, N: gl.constexpr, TY: gl.constexpr, V: gl.constexpr, BLOCK: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([V], [32], [4], [0])
        i = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
        x = gl.load(X + i, mask=i < N)
        bits = gl.load(I + i, mask=i < N)
        gl.store(Encoded + i, gl.fpsan.embed(x), mask=i < N)
        gl.store(Decoded + i, gl.fpsan.unembed(bits, TY), mask=i < N)

    width, _, storage, _, torch_type, ty = _float_dtype_info(dtype)
    # Exercise every 8/16-bit value in each packed position, with independently
    # shuffled neighbours. Include a final partial word with masked-off lanes.
    rng = np.random.default_rng(572)
    count = 1 << min(width, 16)
    unsigned = np.dtype(f"u{width // 8}")
    if width < 32:
        lanes = np.stack([rng.permutation(count) for _ in range(32 // width)], axis=1)
    else:
        lanes = rng.integers(0, 1 << width, size=count, dtype=np.uint32)
    bits = np.append(lanes.ravel(), [0, 1, (1 << width) - 1]).astype(unsigned).view(storage)
    raw, x = _as_float_bits_tensor(bits, dtype)
    encoded = torch.empty_like(raw)
    decoded = torch.empty_like(raw)
    output = triton.TensorWrapper(decoded, dtype=torch_type)
    kernel[(triton.cdiv(len(bits), block), )](x, raw, encoded, output, len(bits), ty, vector, block)
    expected = _mix_float_bits(bits, dtype).astype(unsigned).view(storage)
    np.testing.assert_array_equal(encoded.cpu().numpy(), expected)
    np.testing.assert_array_equal(decoded.cpu().numpy(), _unmix_payload_to_float_bits(bits.astype(np.uint64), dtype))


@pytest.mark.skipif(not is_blackwell(), reason="TCGen5")
@pytest.mark.parametrize("stages,bk,k", [(1, 16, 48), (1, 64, 192), (3, 64, 128), (3, 64, 288)])
@pytest.mark.parametrize("dtype", ["bf16", "e4m3"])
def test_fpsan_pipelined_dot_payload(device, fresh_knobs, stages, bk, k, dtype):
    fresh_knobs.compilation.instrumentation_mode = "fpsan"
    if dtype == "e4m3" and bk < 32:
        pytest.skip("FP8 TCGen5 uses a K multiple of 32")

    @triton.jit
    def kernel(A, B, Out, K: tl.constexpr, BK: tl.constexpr):
        row = tl.arange(0, 128)
        acc = tl.full((128, 128), 1, tl.float32)
        for i in range(tl.cdiv(K, BK)):
            r = i * BK + tl.arange(0, BK)
            a = tl.load(A + row[:, None] * K + r[None, :], mask=r[None, :] < K, other=0.0)
            b = tl.load(B + row[:, None] * K + r[None, :], mask=r[None, :] < K, other=0.0)
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(Out + row[:, None] * 128 + row[None, :], acc)

    rng = np.random.RandomState(711)
    a, b = [_random_float_bits(rng, (128, k), dtype) for _ in range(2)]
    _, x = _as_float_bits_tensor(a, dtype)
    _, y = _as_float_bits_tensor(b, dtype)
    out = torch.empty((128, 128), dtype=torch.float32, device=device)
    kernel[(1, )](x, y, out, k, bk, num_stages=stages)
    initial = np.ones((128, 128), dtype=np.float32).view(np.int32)
    _assert_payload_equal(out, _mm_payload_bits(a, b.T, initial, dtype, dtype, "f32"))


@pytest.mark.skipif(not is_blackwell_ultra(), reason="SM103 exact FP8 accumulation")
@pytest.mark.parametrize("k,load_init,stages,native", [
    (1024, False, None, True),
    (991, False, None, True),
    (1152, False, None, True),
    (1024, True, None, True),
    (1024, False, 3, False),
])
def test_fpsan_fp8_accumulation_bound(device, fresh_knobs, k, load_init, stages, native):
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit
    def kernel(A, B, Out, K: tl.constexpr, LOAD_INIT: tl.constexpr, STAGES: tl.constexpr):
        row = tl.arange(0, 128)
        offsets = row[:, None] * 128 + row[None, :]
        acc = tl.load(Out + offsets) if LOAD_INIT else tl.full((128, 128), 0., tl.float32)
        for i in tl.range(0, K, 128, num_stages=STAGES):
            r = i + tl.arange(0, 128)
            a = tl.load(A + row[:, None] * K + r[None, :], r[None, :] < K, 0.)
            b = tl.load(B + row[None, :] * K + r[:, None], r[:, None] < K, 0.)
            acc = tl.dot(a, b, acc)
        tl.store(Out + offsets, acc)

    rng = np.random.RandomState(90)
    a = _random_float_bits(rng, (128, k), "e4m3")
    b = _random_float_bits(rng, (128, k), "e5m2")
    # The first output accumulates (-128) * (-128) at every step.
    for bits, dtype in [(a, "e4m3"), (b, "e5m2")]:
        bits[0, :] = _unmix_payload_to_float_bits(np.array([128], dtype=np.uint64), dtype)[0]
    _, x = _as_float_bits_tensor(a, "e4m3")
    _, y = _as_float_bits_tensor(b, "e5m2")
    # Load -0 from memory so accumulator initialization cannot fold it to +0.
    initial = -0. if load_init else 0.
    out = torch.full((128, 128), initial, dtype=torch.float32, device=device)
    compiled = kernel[(1, )](x, y, out, k, load_init, stages, num_stages=3)
    assert ("ttng.tc_gen5_mma " in compiled.asm["ttgir"]) == native
    c = np.full((128, 128), initial, dtype=np.float32).view(np.int32)
    _assert_payload_equal(out, _mm_payload_bits(a, b.T, c, "e4m3", "e5m2", "f32"))


@pytest.mark.skipif(not is_blackwell_ultra(), reason="SM103 exact payload products")
@pytest.mark.parametrize("dtype,load_init,stages", [("f16", True, 1), ("bf16", False, 3)])
def test_fpsan_grouped_dot(device, fresh_knobs, dtype, load_init, stages):
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit(do_not_specialize=["K"])
    def kernel(A, B, Out, K, STRIDE: tl.constexpr, LOAD_INIT: tl.constexpr):
        row = tl.arange(0, 128)
        offsets = row[:, None] * 128 + row[None, :]
        acc = tl.load(Out + offsets) if LOAD_INIT else tl.full((128, 128), 0., tl.float32)
        for i in range(0, K, 64):
            r = i + tl.arange(0, 64)
            a = tl.load(A + row[:, None] * STRIDE + r[None, :], r[None, :] < K, 0.)
            b = tl.load(B + row[None, :] * STRIDE + r[:, None], r[:, None] < K, 0.)
            acc = tl.dot(a, b, acc)
        tl.store(Out + offsets, acc)

    rng = np.random.RandomState(732)
    stride = 2112
    a, b = [_random_float_bits(rng, (128, stride), dtype) for _ in range(2)]
    # Repeated extremal digits reach both signs of the exact f32 bound.
    edges = np.array([0x7f80, 0x8000, 0x8080, 0x7fff, 0xff80, 0xffff], dtype=np.uint64)
    for matrix in (a, b):
        matrix[:len(edges)] = _unmix_payload_to_float_bits(edges, dtype)[:, None]
    _, x = _as_float_bits_tensor(a, dtype)
    _, y = _as_float_bits_tensor(b, dtype)
    initial = _random_float_bits(rng, (128, 128), "f32")
    for k in (0, 1024, 1025, 2097):
        raw, out = _as_float_bits_tensor(initial, "f32")
        compiled = kernel[(1, )](x, y, out, k, stride, load_init, num_stages=stages)
        assert compiled.asm["ttgir"].count("ttng.tc_gen5_mma ") == 4
        expected = _mm_payload_bits(a[:, :k], b[:, :k].T, initial if load_init else None, dtype, dtype, "f32")
        _assert_payload_equal(raw.view(torch.float32), expected)


@pytest.mark.skipif(not is_blackwell_ultra(), reason="SM103 exact scaled products")
@pytest.mark.parametrize("type_a,type_b", [("e2m1", "e2m1"), ("e4m3", "e5m2"), ("e2m1", "e4m3"), ("e5m2", "e2m1")])
def test_fpsan_grouped_scaled_dot(device, fresh_knobs, type_a, type_b):
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit
    def kernel(A, B, SA, SB, Out, K: tl.constexpr, TA: tl.constexpr, TB: tl.constexpr):
        PA: tl.constexpr = 2 if TA == "e2m1" else 1
        PB: tl.constexpr = 2 if TB == "e2m1" else 1
        row = tl.arange(0, 128)
        offsets = row[:, None] * 128 + row[None, :]
        acc = tl.load(Out + offsets)
        for i in range(0, K, 128):
            ka = i // PA + tl.arange(0, 128 // PA)
            kb = i // PB + tl.arange(0, 128 // PB)
            groups = row[:, None] * (K // 32) + i // 32 + tl.arange(0, 4)[None, :]
            a = tl.load(A + row[:, None] * (K // PA) + ka[None, :])
            b = tl.load(B + row[None, :] * (K // PB) + kb[:, None])
            acc = tl.dot_scaled(a, tl.load(SA + groups), TA, b, tl.load(SB + groups), TB, acc)
        tl.store(Out + offsets, acc)

    rng = np.random.RandomState(379)
    k = 1152
    pa, pb = [2 if t == "e2m1" else 1 for t in (type_a, type_b)]
    a, b, sa, sb = [rng.randint(256, size=(128, cols), dtype=np.uint8) for cols in (k // pa, k // pb, k // 32, k // 32)]
    initial = rng.randint(-(2**31), 2**31, size=(128, 128), dtype=np.int32)
    out = torch.tensor(initial, device=device).view(torch.float32)
    inputs = [torch.tensor(x, device=device) for x in (a, b, sa, sb)]
    compiled = kernel.warmup(*inputs, out, k, type_a, type_b, grid=(1, ), num_stages=1)
    ir = compiled.asm["ttgir"]
    assert ir.count("ttng.tc_gen5_mma ") == 4
    # Check the loop scope before launching. Invalidating inside the scale
    # loop with initialization outside can hang on the next iteration.
    assert re.search(r"^( +)ttng.init_barrier (\S+),.*?^\1ttng.inval_barrier \2 ", ir, re.M | re.S)
    kernel[(1, )](*inputs, out, k, type_a, type_b, num_stages=1)
    expected = _mm_scaled_payload_u32(a, b.T, sa, sb, initial, pa, pb, type_a, type_b)
    _assert_payload_equal(out, expected)


@pytest.mark.skipif(not is_blackwell(), reason="TCGen5 accumulator promotion")
def test_fpsan_rescaled_accumulator(device, fresh_knobs):
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit(do_not_specialize=["split"])
    def kernel(A, B, Scale, Out, split):
        row = tl.arange(0, 128)
        col = tl.arange(0, 64)
        offsets = row[:, None] * 64 + col[None, :]
        acc = tl.load(Out + offsets)
        for i in range(0, split, 32):
            k = i + tl.arange(0, 32)
            a = tl.load(A + row[:, None] * 96 + k[None, :])
            b = tl.load(B + col[None, :] * 96 + k[:, None])
            acc = tl.dot(a, b, acc)
        acc *= tl.load(Scale + offsets)
        for j in range(split, 96, 32):
            k = j + tl.arange(0, 32)
            a = tl.load(A + row[:, None] * 96 + k[None, :])
            b = tl.load(B + col[None, :] * 96 + k[:, None])
            acc = tl.dot(a, b, acc)
        tl.store(Out + offsets, acc)

    rng = np.random.RandomState(2026)
    a = _random_float_bits(rng, (128, 96), "bf16")
    b = _random_float_bits(rng, (64, 96), "bf16")
    scale, initial = [_random_float_bits(rng, (128, 64), "f32") for _ in range(2)]
    _, x = _as_float_bits_tensor(a, "bf16")
    _, y = _as_float_bits_tensor(b, "bf16")
    _, s = _as_float_bits_tensor(scale, "f32")
    for split in (0, 32, 96):
        raw, out = _as_float_bits_tensor(initial, "f32")
        compiled = kernel[(1, )](x, y, s, out, split, num_stages=1)
        assert "ttg.global_scratch_alloc" not in compiled.asm["ttgir"]
        first = _mm_payload_bits(a[:, :split], b[:, :split].T, initial, "bf16", "bf16", "f32")
        product = _mix_float_bits(first, "f32") * _mix_float_bits(scale, "f32")
        seed = _unmix_payload_to_float_bits(product & _low_mask_u64(32), "f32")
        expected = _mm_payload_bits(a[:, split:], b[:, split:].T, seed, "bf16", "bf16", "f32")
        _assert_payload_equal(raw.view(torch.float32), expected)


@pytest.mark.skipif(not is_blackwell(), reason="TCGen5 descriptor loads")
@pytest.mark.parametrize("observe", [False, True])
def test_fpsan_descriptor_dot_reuse(device, fresh_knobs, observe):
    from triton.tools.tensor_descriptor import TensorDescriptor
    fresh_knobs.compilation.instrumentation_mode = "fpsan"

    @triton.jit
    def kernel(Q, K, Out, Copy, N, OBSERVE: tl.constexpr):
        rows = tl.arange(0, 128)
        cols = tl.arange(0, 64)
        q = Q.load([0, 0])
        for i in range(N):
            k = K.load([i * 64, 0])
            out = tl.dot(q, tl.trans(k))
            offs = (i * 128 + rows[:, None]) * 64 + cols[None, :]
            tl.store(Out + offs, out)
        if OBSERVE:
            tl.store(Copy + rows[:, None] * 64 + cols[None, :], q)

    rng = np.random.RandomState(17)
    a = _random_float_bits(rng, (128, 64), "f16")
    b = _random_float_bits(rng, (192, 64), "f16")
    q = torch.tensor(a, device=device).view(torch.float16)
    k = torch.tensor(b, device=device).view(torch.float16)
    out = torch.empty((3, 128, 64), dtype=torch.float32, device=device)
    copied = torch.empty_like(q)
    kernel[(1, )](TensorDescriptor.from_tensor(q, [128, 64]), TensorDescriptor.from_tensor(k, [64, 64]), out, copied, 3,
                  observe, num_stages=1)
    expected = _mm_payload_bits(a, b.reshape(3, 64, 64).transpose(0, 2, 1), None, "f16", "f16", "f32")
    _assert_payload_equal(out, expected)
    if observe:
        _assert_payload_equal(copied, a)

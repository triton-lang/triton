# fmt: off


import math
import numpy as np
import torch
import pytest
import triton
import triton.language as tl

from triton._internal_testing import is_cuda, is_hip, is_hip_cdna2, is_hip_cdna3, is_hip_cdna4, is_hip_rdna3, is_hip_rdna4m, is_hip_rdna4, is_hip_cdna5

FP8_DTYPES = ('float8e5', 'float8e4b15', 'float8e4nv', 'float8e4b8', 'float8e5b16')


def matching_int(dtype):
    if dtype.primitive_bitwidth == 8:
        return torch.int8
    elif dtype.primitive_bitwidth == 16:
        return torch.int16
    elif dtype.primitive_bitwidth == 32:
        return torch.int32
    elif dtype.primitive_bitwidth == 64:
        return torch.int64
    else:
        raise ValueError('unsupported number of bits')

@triton.jit
def type_convert_triton(src, dst, rounding : tl.constexpr, BLOCK_SIZE : tl.constexpr):

    idxs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    x = tl.load(src + idxs)
    y = x.to(dst.dtype.element_ty, fp_downcast_rounding=rounding)
    tl.static_assert(y.dtype == dst.dtype.element_ty)
    tl.store(dst + idxs, y)


def launch_type_convert_triton(src, src_dtype, dst_dtype, device, rounding=None, BLOCK_SIZE=4096):

    dst = torch.empty(src.shape, dtype=matching_int(dst_dtype), device=device)
    type_convert_triton[(src.shape[0] // BLOCK_SIZE,)](triton.reinterpret(src, src_dtype), triton.reinterpret(dst, dst_dtype), rounding, BLOCK_SIZE)
    return dst


@triton.jit
def exhaustive_populate(dst, offset, BLOCK_SIZE : tl.constexpr, force_odd : tl.constexpr, output_bits : tl.constexpr, max_repr : tl.constexpr):

    idxs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    vals = (idxs + offset).to(tl.uint32)

    # pseudorandom permutation:
    multiplier = vals << 1
    multiplier += 3511
    vals *= multiplier

    if force_odd:
        vals *= 2
        vals += 1

    if (output_bits == 8):
        vals &= 0xff
        avals = vals & 0x7f
    elif (output_bits == 16):
        vals &= 0xffff
        avals = vals & 0x7fff
    elif (output_bits == 32):
        avals = vals & 0x7fffffff

    vals = tl.where(avals <= max_repr, vals, 0)

    if (output_bits == 8):
        vals = vals.to(tl.uint8)
    elif (output_bits == 16):
        vals = vals.to(tl.uint16)

    vals = vals.to(dst.dtype.element_ty, bitcast=True)
    tl.store(dst + idxs, vals)


def launch_exhaustive_populate(dst_dtype, offset, numel, force_odd, output_bits, max_repr, device, BLOCK_SIZE=4096):

    assert(numel % BLOCK_SIZE == 0)
    dst = torch.empty((numel,), dtype=matching_int(dst_dtype), device=device)
    exhaustive_populate[(numel // BLOCK_SIZE,)](triton.reinterpret(dst, dst_dtype), offset, BLOCK_SIZE, force_odd, output_bits, max_repr)
    # 0x80 in float8e4b8 or float8e5b16 represents inf/nan. We don't need to have that
    # as input to the conversion kernels.
    if dst_dtype == tl.float8e4b8 or dst_dtype == tl.float8e5b16:
        dst = torch.where(dst == 0x80, 0, dst)
    return dst


@triton.jit
def arbitrary_fp32_downcast(x, rounding : tl.constexpr, exponent_bits : tl.constexpr, mantissa_bits : tl.constexpr, exponent_bias : tl.constexpr):

    tl.static_assert(x.dtype == tl.float32, "input must be float32")
    numbits_dst : tl.constexpr = 1 + exponent_bits + mantissa_bits
    tl.static_assert((numbits_dst == 8) or (numbits_dst == 16), "numbits_dst must be 8 or 16")

    x = x.to(tl.uint32, bitcast=True)

    mantissa = (x & 0x7fffff)
    exponent = ((x >> 23) & 0xff).to(tl.int32)
    mantissa = tl.where(exponent == 0, mantissa, mantissa + 0x800000).to(tl.int32)
    exponent = tl.where(exponent == 0, exponent, exponent - 1)

    sign = (x >> 31)

    exponent = exponent + exponent_bias - 127
    adjustment : tl.constexpr = 0.5 ** (23 - mantissa_bits)
    mantissa = mantissa.to(tl.float32) * adjustment

    # make exponent nonnegative:
    mantissa = tl.where(exponent > -16, mantissa, 0.0) # destination has fewer than 16 mantissa bits, so safe
    exponent = tl.where(exponent > -16, exponent, 0)
    mantissa = tl.where(exponent > -8, mantissa, mantissa * 0.00390625)
    exponent = tl.where(exponent > -8, exponent, exponent + 8)
    mantissa = tl.where(exponent > -4, mantissa, mantissa * 0.0625)
    exponent = tl.where(exponent > -4, exponent, exponent + 4)
    mantissa = tl.where(exponent > -2, mantissa, mantissa * 0.25)
    exponent = tl.where(exponent > -2, exponent, exponent + 2)
    mantissa = tl.where(exponent > -1, mantissa, mantissa * 0.5)
    exponent = tl.where(exponent > -1, exponent, exponent + 1)

    if rounding == 'rtne':
        # Bring the value to the range [2 ** 23, 2 ** 24]
        # where the representable floats map exactly to integers.
        # Addition has RTNE semantics.
        mantissa += 0x800000
        # Bring the value back to the original range.
        mantissa -= 0x800000
        mantissa = mantissa.to(tl.int32)
    elif rounding == 'rtz':
        mantissa = mantissa.to(tl.int32)
    else:
        raise ValueError('unrecognized rounding mode')

    # Reassemble output floating-point representation:
    exponent = exponent.to(tl.uint32)
    y = (sign << (exponent_bits + mantissa_bits)) + (exponent << mantissa_bits) + mantissa
    if numbits_dst == 8:
        y = y.to(tl.uint8)
    elif numbits_dst == 16:
        y = y.to(tl.uint16)
    return y


@triton.jit
def downcast_emulated(src, dst, rounding : tl.constexpr, BLOCK_SIZE : tl.constexpr, exponent_bits : tl.constexpr, mantissa_bits : tl.constexpr, exponent_bias : tl.constexpr):

    tl.static_assert(src.dtype.element_ty == tl.float32, "src dtype must be float32")

    idxs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(src + idxs)
    y = arbitrary_fp32_downcast(x, rounding, exponent_bits, mantissa_bits, exponent_bias)
    y = y.to(dst.dtype.element_ty, bitcast=True)
    tl.store(dst + idxs, y)


def launch_downcast_emulated(src, src_dtype, dst_dtype, rounding, exponent_bits, mantissa_bits, exponent_bias, device, BLOCK_SIZE=4096):

    dst = torch.empty(src.shape, dtype=matching_int(dst_dtype), device=device)
    downcast_emulated[(src.shape[0] // BLOCK_SIZE,)](
        triton.reinterpret(src, src_dtype), triton.reinterpret(dst, dst_dtype), rounding, BLOCK_SIZE, exponent_bits, mantissa_bits, exponent_bias)
    # 0x80 in float8e4b8 or float8e5b16 represents inf/nan. downcast_emulated kernel will
    # convert -0. in higher precision to 0x80 and thus need to fix the result to 0.
    if dst_dtype == tl.float8e4b8 or dst_dtype == tl.float8e5b16:
        dst = torch.where(dst == 0x80, 0, dst)
    return dst


@triton.jit
def upcast_emulated(src, dst, BLOCK_SIZE : tl.constexpr, exponent_bits : tl.constexpr, mantissa_bits : tl.constexpr, exponent_bias : tl.constexpr):

    exponent_compensator : tl.constexpr = 2.0 ** (127 - exponent_bias)

    numbits_src : tl.constexpr = 1 + exponent_bits + mantissa_bits
    tl.static_assert((numbits_src == 8) or (numbits_src == 16), "numbits_src must be 8 or 16")
    tl.static_assert(dst.dtype.element_ty == tl.float32, "dst dtype must be float32")

    idxs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    x = tl.load(src + idxs)

    if numbits_src == 8:
        x = x.to(tl.uint8, bitcast=True)
    elif numbits_src == 16:
        x = x.to(tl.uint16, bitcast=True)

    x = x.to(tl.uint32)

    mantissa_mask : tl.constexpr = (1 << mantissa_bits) - 1
    exponent_mask : tl.constexpr = (1 << exponent_bits) - 1

    mantissa = x & mantissa_mask
    exponent = (x >> mantissa_bits) & exponent_mask
    sign = (x >> (numbits_src - 1))

    y = (sign << 31) | (exponent << 23) | (mantissa << (23 - mantissa_bits))
    y = y.to(tl.float32, bitcast=True)
    y = y * exponent_compensator

    tl.store(dst + idxs, y)


def launch_upcast_emulated(src, exponent_bits, mantissa_bits, exponent_bias, device, BLOCK_SIZE=4096):

    dst = torch.empty(src.shape, dtype=torch.int32, device=device)
    upcast_emulated[(src.shape[0] // BLOCK_SIZE,)](src, triton.reinterpret(dst, tl.float32), BLOCK_SIZE, exponent_bits, mantissa_bits, exponent_bias)
    return dst


def downcast_test(src_dtype, dst_dtype, rounding, exponent_bits, mantissa_bits, exponent_bias, max_repr, offset, device):

    src = launch_exhaustive_populate(src_dtype, offset << 24, 2**24, False, src_dtype.primitive_bitwidth, max_repr, device)
    dst = launch_type_convert_triton(src, src_dtype, dst_dtype, device=device, rounding=rounding)
    src = launch_type_convert_triton(src, src_dtype, tl.float32, device=device)

    dst2 = launch_downcast_emulated(src, tl.float32, dst_dtype, rounding, exponent_bits, mantissa_bits, exponent_bias, device=device)

    dst = launch_upcast_emulated(dst, exponent_bits, mantissa_bits, exponent_bias, device=device)
    dst2 = launch_upcast_emulated(dst2, exponent_bits, mantissa_bits, exponent_bias, device=device)

    if not (torch.equal(dst, dst2)):
        print('Error!!!')

        dst = dst.cpu().detach().numpy()
        dst2 = dst2.cpu().detach().numpy()
        src = src.cpu().detach().numpy()

        print(src[dst != dst2][0])
        print(dst[dst != dst2][0])
        print(dst2[dst != dst2][0])
        print(hex(src.view(np.uint32)[dst != dst2][0]))
        print(hex(dst.view(np.uint32)[dst != dst2][0]))
        print(hex(dst2.view(np.uint32)[dst != dst2][0]))
        print('')
        raise ValueError('%d elements mismatch' % (dst != dst2).sum())


def upcast_test(src_dtype, dst_dtype, exponent_bits, mantissa_bits, exponent_bias, max_repr, device):

    numbits_src = exponent_bits + mantissa_bits + 1

    src = launch_exhaustive_populate(src_dtype, 0, 65536, False, numbits_src, max_repr, device=device)

    dst = launch_type_convert_triton(src, src_dtype, dst_dtype, device=device)
    dst_to_float32 = launch_type_convert_triton(dst, dst_dtype, tl.float32, device=device)

    src_emulated_to_float32 = launch_upcast_emulated(src, exponent_bits, mantissa_bits, exponent_bias, device=device)

    assert(torch.equal(src_emulated_to_float32, dst_to_float32))


@pytest.mark.parametrize("src_dtype, dst_dtype", [
    ('float16', 'float32'),
    ('bfloat16', 'float32'),

    ('float8e5', 'float16'),
    ('float8e5', 'bfloat16'),
    ('float8e5', 'float32'),

    ('float8e4b15', 'float16'),
    ('float8e4b15', 'bfloat16'),
    ('float8e4b15', 'float32'),
    ('float8e4b15', 'float64'),

    ('float8e4nv', 'float16'),
    ('float8e4nv', 'bfloat16'),
    ('float8e4nv', 'float32'),

    ('float8e4b8', 'float32'),
    ('float8e4b8', 'bfloat16'),
    ('float8e4b8', 'float16'),

    ('float8e5b16', 'float32'),
    ('float8e5b16', 'bfloat16'),
    ('float8e5b16', 'float16'),
])
def test_typeconvert_upcast(src_dtype, dst_dtype, device):

    # On HIP, fp8e4nv upcasting is only supported on CDNA3, CDNA4, RDNA3, RDNA4m, and RDNA4.
    if is_cuda():
        if ((src_dtype == 'float8e4nv' and torch.cuda.get_device_capability(0) < (8, 9))
            or src_dtype in ('float8e4b8', 'float8e5b16')):
            # If the dtype should error out in the given device, we assert that and return
            with pytest.raises(triton.CompilationError, match="not supported in this architecture"):
                launch_exhaustive_populate(getattr(tl, src_dtype), 0, 65536, False, 8, 0x7f, device=device)
            return
    elif is_hip():
        if src_dtype in FP8_DTYPES and src_dtype != 'float8e4nv' and is_hip_rdna3():
            pytest.skip(f"{src_dtype} is not supported on AMDGPU RDNA3")
        if src_dtype == 'float8e4nv' and not (is_hip_cdna3() or is_hip_cdna4() or is_hip_rdna3() or is_hip_rdna4m()
                                               or is_hip_rdna4()):
            pytest.skip(f"upcasting {src_dtype} to {dst_dtype} not supported in this architecture")
        if  src_dtype == 'float8e4b15':
            # If the dtype should error out in the given device, we assert that and return
            with pytest.raises(triton.CompilationError, match="not supported in this architecture"):
                launch_exhaustive_populate(getattr(tl, src_dtype), 0, 65536, False, 8, 0x7f, device=device)
            return
        if src_dtype in ('float8e4b8', 'float8e5b16') and is_hip_cdna2():
            pytest.skip(f"{src_dtype} is not supported on current AMD GPU")

    # dtype : (exponent_bits, mantissa_bits, exponent_bias, max_repr)
    stuff = {
        'float8e4b15': (4, 3, 15, 0x7e),
        'float8e4nv': (4, 3, 7, 0x7e),
        'float8e5': (5, 2, 15, 0x7b),
        'float8e4b8': (4, 3, 8, 0x7f),
        'float8e5b16': (5, 2, 16, 0x7f),
        'float16': (5, 10, 15, 0x7bff),
        'bfloat16': (8, 7, 127, 0x7f7f),
    }[src_dtype]

    upcast_test(getattr(tl, src_dtype), getattr(tl, dst_dtype), *stuff, device=device)


@pytest.mark.parametrize("dst_type, dst_dtype", [(tl.float8e5, torch.float8_e5m2), (tl.float8e4nv, torch.float8_e4m3fn)])
def test_typeconvert_e4b15_to_fp8(dst_type, dst_dtype, device):
    if not is_cuda():
        pytest.skip("float8e4b15 is only supported on CUDA")
    if dst_type == tl.float8e4nv and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("E4M3 conversion requires SM89")

    src = launch_exhaustive_populate(tl.float8e4b15, 0, 4096, False, 8, 0x7e, device)
    values = launch_upcast_emulated(src, 4, 3, 15, device).view(torch.float32)
    expected = values.to(dst_dtype).view(torch.int8)
    actual = launch_type_convert_triton(src, tl.float8e4b15, dst_type, device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("BLOCK_SIZE", [128, 1024])
def test_typeconvert_e5m2_bf16_all_encodings(BLOCK_SIZE, device):
    if not is_cuda():
        pytest.skip("tests NVIDIA E5M2 conversion")

    # Cover every encoding and mix signs and magnitudes in packed conversions.
    bits = (torch.arange(1024) * 73 + 19).to(torch.uint8)
    expected = bits.view(torch.float8_e5m2).to(torch.bfloat16)
    actual = launch_type_convert_triton(bits.to(device), tl.float8e5, tl.bfloat16, device,
                                       BLOCK_SIZE=BLOCK_SIZE).cpu().view(torch.bfloat16)

    torch.testing.assert_close(torch.isnan(actual), torch.isnan(expected))
    mask = ~torch.isnan(expected)
    torch.testing.assert_close(actual.view(torch.int16)[mask], expected.view(torch.int16)[mask], rtol=0, atol=0)


@pytest.mark.parametrize("BLOCK_SIZE", [128, 1024])
def test_typeconvert_fp16_e5m2_rtz_all_encodings(BLOCK_SIZE, device):
    if not is_cuda():
        pytest.skip("tests NVIDIA E5M2 RTZ conversion")

    bits = (torch.arange(65536, dtype=torch.int32) * 25173 + 13849).to(torch.int16)
    values = bits.view(torch.float16)
    actual = launch_type_convert_triton(bits.to(device), tl.float16, tl.float8e5, device,
                                       rounding="rtz", BLOCK_SIZE=BLOCK_SIZE).cpu()

    torch.testing.assert_close(torch.isnan(actual.view(torch.float8_e5m2)), torch.isnan(values))
    # FP16 and E5M2 share sign and exponent bits; RTZ discards eight mantissa bits.
    expected = (bits.to(torch.int32) >> 8).to(torch.int8)
    mask = ~torch.isnan(values)
    torch.testing.assert_close(actual[mask], expected[mask], rtol=0, atol=0)


@pytest.mark.parametrize("dst_dtype, dst_type", [
    (torch.float16, tl.float16),
    (torch.float32, tl.float32),
])
@pytest.mark.parametrize("BLOCK_SIZE", [128, 1024])
def test_typeconvert_e4m3_upcast_all_encodings(dst_dtype, dst_type, BLOCK_SIZE, device):
    if is_cuda() and torch.cuda.get_device_capability(0) < (8, 9):
        pytest.skip("E4M3 conversion requires CUDA capability 8.9 or newer")
    if is_hip() and not (is_hip_cdna3() or is_hip_cdna4() or is_hip_rdna3() or is_hip_rdna4m() or is_hip_rdna4()):
        pytest.skip("E4M3 upcasting is not supported in this architecture")

    # Cover every encoding, including NaN, and mix signs and magnitudes in
    # packed conversions.
    bits = (torch.arange(1024) * 73 + 19).to(torch.uint8)
    expected = bits.view(torch.float8_e4m3fn).to(dst_dtype)
    actual = launch_type_convert_triton(bits.to(device), tl.float8e4nv, dst_type, device,
                                       BLOCK_SIZE=BLOCK_SIZE).cpu().view(dst_dtype)

    torch.testing.assert_close(torch.isnan(actual), torch.isnan(expected))
    mask = ~torch.isnan(expected)
    int_dtype = matching_int(dst_type)
    torch.testing.assert_close(actual.view(int_dtype)[mask], expected.view(int_dtype)[mask], rtol=0, atol=0)


@pytest.mark.parametrize("src_dtype, src_type", [
    (torch.float16, tl.float16),
    (torch.bfloat16, tl.bfloat16),
    (torch.float32, tl.float32),
])
@pytest.mark.parametrize("dst_dtype, dst_type, max_code", [
    (torch.float8_e5m2, tl.float8e5, 0x7b),
    (torch.float8_e4m3fn, tl.float8e4nv, 0x7e),
])
@pytest.mark.parametrize("BLOCK_SIZE", [128, 1024])
def test_typeconvert_fp8_rounding_edges(src_dtype, src_type, dst_dtype, dst_type, max_code, BLOCK_SIZE, device):
    if not is_cuda():
        pytest.skip("tests NVIDIA saturating FP8 conversion")
    if dst_type == tl.float8e4nv and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("E4M3 conversion requires SM89")
    if src_type.primitive_bitwidth == 16:
        bits = torch.arange(65536, dtype=torch.int32, device=device)
        # Permute every encoding to mix signs, NaNs and finite magnitudes in
        # packed conversions. The odd multiplier makes this a bijection.
        values = (bits * 25173 + 13849).to(torch.int16).view(src_dtype)
    else:
        levels = torch.arange(max_code + 1, dtype=torch.uint8, device=device).view(dst_dtype).float()
        midpoints = (levels[:-1] + levels[1:]) / 2
        # Exercise adjacent FP32 values and the carry into bit 16 used by the
        # software E5M2 conversion, including its subnormal midpoints.
        offsets = torch.tensor([-0x10001, -0x10000, -0xffff, -1, 0, 1, 0xffff, 0x10000, 0x10001],
                               dtype=torch.int32, device=device)
        neighbors = (midpoints.view(torch.int32)[:, None] + offsets).flatten().view(torch.float32)
        values = torch.cat((neighbors, levels,
                            torch.tensor([float("inf"), float("nan"), torch.finfo(src_dtype).max], device=device)))
        values = torch.cat((values, -values))
        values = torch.cat((values, torch.zeros(-values.numel() % BLOCK_SIZE, device=device)))
    actual = launch_type_convert_triton(values, src_type, dst_type, device,
                                       rounding="rtne", BLOCK_SIZE=BLOCK_SIZE).view(dst_dtype)
    limit = torch.finfo(dst_dtype).max
    expected = values.clamp(-limit, limit).to(dst_dtype)
    torch.testing.assert_close(torch.isnan(actual), torch.isnan(expected))
    mask = ~torch.isnan(expected)
    torch.testing.assert_close(actual.view(torch.uint8)[mask], expected.view(torch.uint8)[mask], rtol=0, atol=0)


@pytest.mark.parametrize("src_dtype, dst_dtype, rounding, max_repr", [
    ('float32', 'float16', 'rtne', 0x477fe000),
    ('float32', 'float16', 'rtz', 0x477fe000),
    ('float32', 'bfloat16', 'rtne', 0x7f7f0000),
    ('float32', 'bfloat16', 'rtz', 0x7f7f0000),
    ('float32', 'float8e5', 'rtne', 0x47600000),
    ('float32', 'float8e5', 'rtz', 0x47600000),
    ('float32', 'float8e4nv', 'rtne', 0x43e00000),
    ('float32', 'float8e4b8', 'rtne', 0x43700000),
    ('float32', 'float8e5b16', 'rtne', 0x47600000),
    # ('float32', 'float8e4b15', 'rtne', 0x3fe00000), # Skip, no HW rtne conversion from f32 to f8e4b15

    ('bfloat16', 'float8e5', 'rtne', 0x4760),
    ('bfloat16', 'float8e4nv', 'rtne', 0x43e0),

    ('float16', 'float8e5', 'rtne', 0x7b00),
    ('float16', 'float8e4nv', 'rtne', 0x5f00),

    ('bfloat16', 'float8e5b16', 'rtne', 0x4760),
    ('bfloat16', 'float8e4b8', 'rtne', 0x4370),

    ('float16', 'float8e5b16', 'rtne', 0x7b00),
    ('float16', 'float8e4b8', 'rtne', 0x5b80),
])
def test_typeconvert_downcast(src_dtype, dst_dtype, rounding, max_repr, device):

    if is_cuda():
        if dst_dtype == 'float8e4nv' and torch.cuda.get_device_capability(0) < (8, 9):
            pytest.skip("E4M3 conversion requires CUDA capability 8.9 or newer")

        if dst_dtype in ('float8e5b16', 'float8e4b8') and rounding == 'rtne':
            pytest.skip(f"{dst_dtype} downcast with RTNE rounding tests only supported on AMDGPU CDNA3")

    if is_hip():
        if dst_dtype in FP8_DTYPES and is_hip_rdna3():
            pytest.skip(f"{dst_dtype} is not supported on AMDGPU RDNA3")
        if dst_dtype in ('float8e4b8', 'float8e5b16') and is_hip_cdna2():
            pytest.skip(f"{dst_dtype} is not supported on current AMD GPU")

    # dtype : (exponent_bits, mantissa_bits, exponent_bias)
    stuff = {
        'float16': (5, 10, 15),
        'bfloat16': (8, 7, 127),
        'float8e5': (5, 2, 15),
        'float8e4b15': (4, 3, 15),
        'float8e4nv': (4, 3, 7),
        'float8e4b8': (4, 3, 8),
        'float8e5b16': (5, 2, 16),
    }[dst_dtype]

    for i in range(256):
        downcast_test(getattr(tl, src_dtype), getattr(tl, dst_dtype), rounding, *stuff, max_repr, i, device=device)

@pytest.mark.parametrize("mode", [
    'max', 'min', 'inf', '-inf', 'nan',
])
@pytest.mark.parametrize("dst_dtype", ["float8e4nv", "float8e5"])
@pytest.mark.parametrize("src_dtype", ["float32", "float16", "bfloat16"])
def test_typeconvert_downcast_clamping(src_dtype, dst_dtype, mode, device):
    if is_cuda() and dst_dtype == 'float8e4nv' and torch.cuda.get_device_capability(0) < (8, 9):
        pytest.skip("E4M3 conversion requires CUDA capability 8.9 or newer")

    if dst_dtype in FP8_DTYPES and is_hip_rdna3():
        pytest.skip(f"{dst_dtype} is not supported on AMDGPU RDNA3")

    if mode in ('inf', '-inf') and is_hip_cdna5():
        pytest.skip(f"clamping from `{mode}` is not supported on AMDGPU CDNA5")

    converter = {
        tl.float8e4nv: torch.float8_e4m3fn,
        tl.float8e5: torch.float8_e5m2,
        tl.float16: torch.float16,
        tl.bfloat16: torch.bfloat16,
        tl.float32: torch.float32
    }

    tl_src_dtype = getattr(tl, src_dtype)
    tl_dst_dtype = getattr(tl, dst_dtype)

    torch_src_dtype = converter[tl_src_dtype]
    torch_dst_dtype = converter[tl_dst_dtype]

    if mode in ('max', 'min'):
        # Exceed the destination's finite range.
        exceed_value = 100.0
        test_value = torch.finfo(torch_dst_dtype).max + exceed_value
        expected_result = torch.finfo(torch_dst_dtype).max
    elif mode in ('inf', '-inf'):
        test_value = torch.inf
        expected_result = torch.finfo(torch_dst_dtype).max
    else:
        assert mode == 'nan'
        test_value = torch.nan
        expected_result = torch.nan

    if mode in ('min', '-inf'):
        test_value *= -1.0
        expected_result *= -1.0

    BLOCK_SIZE = 1024
    shape = (BLOCK_SIZE * 2,)
    src = torch.full(shape, test_value, dtype=torch_src_dtype, device=device)
    dst = torch.empty(shape, dtype=torch_dst_dtype, device=device)

    type_convert_triton[(src.shape[0] // BLOCK_SIZE,)](
        triton.reinterpret(src, torch_src_dtype),
        triton.reinterpret(dst, torch_dst_dtype),
        "rtne",
        BLOCK_SIZE
    )

    if mode == 'nan':
        assert(torch.all(torch.isnan(dst)))
    else:
        torch.testing.assert_close(dst, torch.full_like(dst, expected_result))


@pytest.mark.parametrize("src_dtype", ['float8e4b8', 'float8e5b16'])
@pytest.mark.parametrize("dst_dtype", ['float16', 'bfloat16', 'float32'])
def test_typeconvert_upcast_fnuz_nan(src_dtype, dst_dtype, device):
    # 0x80 is the single NaN encoding in the fnuz fp8 formats; upcasting it must yield NaN.
    if not is_hip():
        pytest.skip("fnuz fp8 is an AMD format")
    if is_hip_rdna3():
        pytest.skip(f"{src_dtype} is not supported on AMDGPU RDNA3")
    if is_hip_cdna2():
        pytest.skip(f"{src_dtype} is not supported on current AMD GPU")

    tl_src = getattr(tl, src_dtype)
    tl_dst = getattr(tl, dst_dtype)

    # -128 as a signed int8 is the 0x80 bit pattern.
    BLOCK_SIZE = 4096
    src = torch.full((BLOCK_SIZE,), -128, dtype=torch.int8, device=device)
    dst = launch_type_convert_triton(src, tl_src, tl_dst, device=device, BLOCK_SIZE=BLOCK_SIZE)

    torch_dst = {tl.float16: torch.float16, tl.bfloat16: torch.bfloat16,
                 tl.float32: torch.float32}[tl_dst]
    assert torch.all(torch.isnan(dst.view(torch_dst))), \
        f"fnuz {src_dtype} NaN byte 0x80 -> {dst_dtype} should be NaN, got {dst[0].item():#x}"


@pytest.mark.parametrize("src_dtype, dst_dtype", [
    ("float32", "float16"), ("float32", "bfloat16"),
    ("float64", "float16"), ("float64", "bfloat16"), ("float64", "float32"),
])
@pytest.mark.parametrize("rounding", ["rtne", "rtz"])
def test_typeconvert_rounding_edges(src_dtype, dst_dtype, rounding, device):
    if not is_cuda():
        pytest.skip("Tests NVIDIA explicit-rounding conversion lowering")
    if dst_dtype == "bfloat16":
        min_capability = 9 if src_dtype == "float64" else 8
        if torch.cuda.get_device_capability()[0] < min_capability:
            pytest.skip(f"Native {src_dtype} -> bf16 conversions require SM{min_capability}0")
    src_ty = getattr(torch, src_dtype)
    dst_ty = getattr(torch, dst_dtype)
    info = torch.finfo(dst_ty)
    # Values on and adjacent to rounding boundaries, including subnormals,
    # signed zero, overflow, infinities, and NaNs.
    positive = torch.tensor([
        0.0, info.tiny * info.eps / 2, info.tiny * info.eps,
        info.tiny * (1 - info.eps / 2), info.tiny,
        1.0, 1 + info.eps / 2, 1 + 3 * info.eps / 2,
        info.max, info.max * (1 + info.eps / 4), info.max * 2,
        float("inf"), float("nan"),
    ], dtype=src_ty)
    values = torch.cat((positive, -positive))
    values = torch.cat((values, torch.nextafter(values, torch.zeros_like(values)),
                        torch.nextafter(values, torch.full_like(values, float("inf")))))
    values = values.repeat((128 + values.numel() - 1) // values.numel())[:128]
    # Scale by powers of two and round the significand directly. In particular,
    # do not use a torch f64 -> bf16 cast, which may round through f32 first.
    mantissa_bits = {"float16": 10, "bfloat16": 7, "float32": 23}[dst_dtype]
    min_exponent = -14 if dst_dtype == "float16" else -126
    max_exponent = 15 if dst_dtype == "float16" else 127
    reference = []
    for value in values.tolist():
        magnitude = abs(value)
        if not math.isfinite(value) or value == 0:
            reference.append(value)
            continue
        exponent = max(math.frexp(magnitude)[1] - 1, min_exponent)
        if exponent > max_exponent:
            result = float("inf") if rounding == "rtne" else info.max
            reference.append(math.copysign(result, value))
            continue
        significand = math.ldexp(magnitude, mantissa_bits - exponent)
        significand = round(significand) if rounding == "rtne" else math.floor(significand)
        result = math.ldexp(significand, exponent - mantissa_bits)
        if result > info.max:
            result = float("inf") if rounding == "rtne" else info.max
        reference.append(math.copysign(result, value))
    expected = torch.tensor(reference, dtype=dst_ty)
    int_ty = torch.int32 if dst_dtype == "float32" else torch.int16
    src = values.to(device)
    dst = torch.empty(src.shape, dtype=dst_ty, device=device)
    kernel = type_convert_triton[(1,)](src, dst, rounding, 128)
    actual = dst.cpu()
    finite_or_inf = ~torch.isnan(expected)
    torch.testing.assert_close(actual.view(int_ty)[finite_or_inf],
                               expected.view(int_ty)[finite_or_inf], rtol=0, atol=0)
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    ptx_src = {"float32": "f32", "float64": "f64"}[src_dtype]
    ptx_dst = {"float16": "f16", "bfloat16": "bf16", "float32": "f32"}[dst_dtype]
    ptx_round = "rn" if rounding == "rtne" else "rz"
    assert f"cvt.{ptx_round}.{ptx_dst}.{ptx_src}" in kernel.asm["ptx"]
    if rounding == "rtz":
        assert "llvm.fptrunc.round" in kernel.asm["llir"]


@pytest.mark.parametrize("src_dtype, dst_dtype", [
    ("float16", "bfloat16"), ("bfloat16", "float16"),
])
def test_typeconvert_fp16_bf16_direct(src_dtype, dst_dtype, device):
    if not is_cuda() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("Direct f16/bf16 conversions require SM90")
    # Cover every 16-bit input, including signed zero, subnormals and NaNs.
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    values = values.view(getattr(torch, src_dtype))
    expected = values.to(getattr(torch, dst_dtype))
    src = values.to(device)
    dst = torch.empty_like(src, dtype=getattr(torch, dst_dtype))
    # One element per thread keeps this a scalar conversion.
    kernel = type_convert_triton[(512,)](src, dst, None, 128)
    actual = dst.cpu()
    non_nan = ~torch.isnan(expected)
    torch.testing.assert_close(actual.view(torch.int16)[non_nan],
                               expected.view(torch.int16)[non_nan], rtol=0, atol=0)
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    ptx_src = "f16" if src_dtype == "float16" else "bf16"
    ptx_dst = "f16" if dst_dtype == "float16" else "bf16"
    assert f"cvt.rn.{ptx_dst}.{ptx_src}" in kernel.asm["ptx"]

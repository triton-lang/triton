# ruff: noqa: F821,F841
import contextlib
import itertools
import re
from typing import Optional
import math
import textwrap
from fractions import Fraction

import numpy as np
import pytest
import torch
import inspect
from numpy.random import RandomState

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from triton._internal_testing import (
    assert_no_collectives_in_ptx_loop,
    count_ptx_loop_instructions,
    integral_dtypes,
    int_dtypes,
    str_to_triton_dtype,
    uint_dtypes,
    float_dtypes,
    float_dtypes_with_bfloat16,
    dtypes,
    dtypes_with_bfloat16,
    is_cuda,
    is_compile_warmup,
    is_interpreter,
    is_hopper,
    is_sm12x,
    skip_if_unsupported_cluster_size,
    is_hip,
    is_hip_cdna,
    is_hip_cdna2,
    is_hip_cdna3,
    is_hip_cdna4,
    is_hip_rdna3,
    is_hip_rdna4m,
    is_hip_rdna4,
    is_hip_cdna5,
    torch_float8_dtypes,
    torch_dtypes,
    numpy_random,
    to_triton,
    torch_dtype_name,
    to_numpy,
)
from triton.runtime.errors import InterpreterError


@contextlib.contextmanager
def promotion_numpy_2_0():
    state = np._get_promotion_state()
    np._set_promotion_state("weak")
    try:
        yield
    finally:
        np._set_promotion_state(state)


# No need to emulate NumPy 2.0 if the user has NumPy 2.0
if np.__version__[0] != "1":
    promotion_numpy_2_0 = contextlib.nullcontext

# TODO: enable multiple cta cluster testing.
# num_ctas_list = [1, 4] if torch.cuda.get_device_capability()[0] == 9 else [1]
num_ctas_list = [1]

mma_nonk_sizes = []

GPU_DIALECT = "ttg"
if is_interpreter():
    THREADS_PER_WARP = 1
elif is_hip():
    THREADS_PER_WARP = triton.runtime.driver.active.get_current_target().warp_size
    # for CDNA multiple variants of mma instructions are supported:
    # mfma 16x16/mfma 32x32
    # 0 is a special value for automatic heuristic
    if is_hip_cdna():
        mma_nonk_sizes = [0, 16, 32]
    elif is_hip_rdna3() or is_hip_rdna4m() or is_hip_rdna4() or is_hip_cdna5():
        mma_nonk_sizes = [16]
else:
    THREADS_PER_WARP = 32


def _bitwidth(dtype: str) -> int:
    # ex.: "int64" -> 64
    return int(re.search(r'(\d+)$', dtype).group(1))


def _assert_128bit_global_memory(ptx, op):
    assert re.search(rf"\b{op}\.global\.v(?:4\.b32|2\.b64)\b", ptx)


def _dtype(dtype: str) -> str:
    # ex.: "int64" -> "int"
    return re.match(r'([a-zA-Z]+)', dtype).group(0)


def patch_kernel(template, to_replace):
    if is_interpreter():
        local_namespace = {}
        src = textwrap.dedent(inspect.getsource(template.fn))
        for k, v in to_replace.items():
            src = src.replace(k, v)
        exec(src, globals(), local_namespace)
        return local_namespace[template.fn.__name__]
    else:
        kernel = triton.JITFunction(template.fn)
        src = kernel.src
        for key, value in to_replace.items():
            src = src.replace(key, value)
        kernel._unsafe_update_src(src)
        return kernel


def check_cuda_or_hip(device):
    # CUDA and HIP both use pytorch device 'cuda'.  Other backends like Intel
    # GPU do not.
    if device not in ['cuda']:
        pytest.skip("Only for cuda or HIP")


def check_type_supported(dtype, device):
    '''
    skip test if dtype is not supported on the current device
    '''
    if device in ['cuda']:
        cc = torch.cuda.get_device_capability()
        if cc[0] < 8 and (dtype is tl.bfloat16 or dtype == "bfloat16" or dtype is torch.bfloat16):
            pytest.skip("bfloat16 is only supported on NVGPU with cc >= 80")
        if cc[0] < 9 and dtype in {tl.float8e4nv, "float8e4nv", "float8_e4m3fn"}:
            pytest.skip("float8e4nv is only supported on NVGPU with cc >= 90")
    if is_interpreter():
        if dtype in [tl.bfloat16, "bfloat16", torch.bfloat16]:
            pytest.skip("bfloat16 is not supported in the interpreter")


def get_src_element_ty_size(dtype_str):
    if dtype_str in ["int8", "uint8", "float8e4b15"]:
        return 1
    if dtype_str == "float16":
        return 2
    if dtype_str == "float32" or dtype_str == "tensorfloat32":
        return 4
    if dtype_str == "float64":
        return 8
    raise ValueError(f"Unknown dtype {dtype_str}")


@pytest.mark.interpreter
def test_scalar_overflow(device):

    @triton.jit
    def kernel():
        huge_int: tl.constexpr = 0xFFFFFFFFFFFFFF
        x = tl.full((), 32, dtype=tl.int32)
        y = x + huge_int

    with pytest.raises(triton.TritonError, match="out of range"):
        kernel[(1, )]()


# generic test functions
def _test_unary(dtype_x, expr, numpy_expr=None, device='cuda', num_ctas=1):
    check_type_supported(dtype_x, device)  # early return if dtype_x is not supported
    SIZE = 128
    # define the kernel / launch-grid

    @triton.jit
    def kernel(Z, X, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        z = GENERATE_TEST_HERE
        tl.store(Z + off, z)

    kernel = patch_kernel(kernel, {'GENERATE_TEST_HERE': expr})
    # inputs
    x = numpy_random(SIZE, dtype_str=dtype_x)
    # avoid log/sqrt of negative numbers
    if 'log' in expr or 'sqrt' in expr:
        x = np.abs(x) + 0.01
    # reference result
    z_ref = eval(expr if numpy_expr is None else numpy_expr)
    # triton result
    x_tri = to_triton(x, device=device, dst_type=dtype_x)
    z_tri = to_triton(np.empty_like(x), device=device, dst_type=dtype_x)
    kernel[(1, )](Z=z_tri, X=x_tri, SIZE=SIZE, num_warps=4, num_ctas=num_ctas)
    # compare
    np.testing.assert_allclose(z_ref, to_numpy(z_tri), rtol=0.01)


def _binary_op_dtype_override(a: str, b: str) -> Optional[np.dtype]:
    """
    Given two dtype strings, returns the numpy dtype Triton thinks binary
    operations on the two types should return. Returns None if the return value
    matches numpy. This is generally needed because Triton and pytorch return
    narrower floating point types than numpy in mixed operations, and because
    Triton follows C/C++ semantics around mixed signed/unsigned operations, and
    numpy/pytorch do not.
    """
    overrides = {
        ('float16', 'int16'): np.float16,
        ('float16', 'int32'): np.float16,
        ('float16', 'int64'): np.float16,
        ('float16', 'uint16'): np.float16,
        ('float16', 'uint32'): np.float16,
        ('float16', 'uint64'): np.float16,
        ('int8', 'uint8'): np.uint8,
        ('int8', 'uint16'): np.uint16,
        ('int8', 'uint32'): np.uint32,
        ('int8', 'uint64'): np.uint64,
        ('int16', 'uint16'): np.uint16,
        ('int16', 'uint32'): np.uint32,
        ('int16', 'uint64'): np.uint64,
        ('int32', 'uint32'): np.uint32,
        ('int32', 'uint64'): np.uint64,
        ('int64', 'uint64'): np.uint64,
    }
    key = (a, b) if a < b else (b, a)
    return overrides.get(key)


def _test_binary(dtype_x, dtype_y, expr, numpy_expr=None, mode_x='real', mode_y='real', device='cuda', num_ctas=1,
                 x_low=None, x_high=None, y_low=None, y_high=None, filter_y=None, test_broadcast=True, test_scalar=True,
                 check_exact=False):
    check_type_supported(dtype_x, device)  # early return if dtype_x is not supported
    check_type_supported(dtype_y, device)
    SIZE = 128
    # define the kernel / launch-grid

    @triton.jit
    def kernel(Z, X, Y, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        y = tl.load(Y + off)
        z = GENERATE_TEST_HERE
        tl.store(Z + off, z)

    @triton.jit
    def kernel_broadcast_lhs(Z, X, Y, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X)
        y = tl.load(Y + off)
        z = GENERATE_TEST_HERE
        tl.store(Z + off, z)

    @triton.jit
    def kernel_broadcast_rhs(Z, X, Y, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        y = tl.load(Y)
        z = GENERATE_TEST_HERE
        tl.store(Z + off, z)

    @triton.jit
    def kernel_scalar_rhs(Z, X, y: tl.constexpr, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        z = GENERATE_TEST_HERE
        tl.store(Z + off, z)

    replacements = {'GENERATE_TEST_HERE': expr}
    kernel = patch_kernel(kernel, replacements)
    kernel_broadcast_lhs = patch_kernel(kernel_broadcast_lhs, replacements)
    kernel_broadcast_rhs = patch_kernel(kernel_broadcast_rhs, replacements)
    kernel_scalar_rhs = patch_kernel(kernel_scalar_rhs, replacements)

    # inputs
    rs = RandomState(17)
    x = numpy_random(SIZE, dtype_str=dtype_x, rs=rs, low=x_low, high=x_high)
    y = numpy_random(SIZE, dtype_str=dtype_y, rs=rs, low=y_low, high=y_high)
    if filter_y:
        y[filter_y(y)] = 1
    if mode_x == 'nan':
        x[:] = float('nan')
    if mode_y == 'nan':
        y[:] = float('nan')

    def do_test(x, y, kernel_fn):
        x_is_scalar = isinstance(x, (bool, int, float))
        y_is_scalar = isinstance(y, (bool, int, float))
        scalar_test = x_is_scalar or y_is_scalar

        # For scalars, we follow the NumPy 2.0 (and JAX/PyTorch pretty much) casting rules.
        if scalar_test:
            # We remove any explicit casting
            pattern = r'\.astype\(np\.\w+\)'
            scalar_expr = expr if numpy_expr is None else re.sub(pattern, '', numpy_expr)
            with promotion_numpy_2_0():
                z_ref = eval(scalar_expr)
        else:
            z_ref = eval(expr if numpy_expr is None else numpy_expr)

        dtype_z = _binary_op_dtype_override(dtype_x, dtype_y)
        if not scalar_test and dtype_z is not None:
            z_ref = z_ref.astype(dtype_z)

        # triton result
        x_tri = x if x_is_scalar else to_triton(x, device=device, dst_type=dtype_x)
        y_tri = y if y_is_scalar else to_triton(y, device=device, dst_type=dtype_y)
        z_tri = to_triton(np.empty(SIZE, dtype=z_ref.dtype), device=device)
        kernel_fn[(1, )](z_tri, x_tri, y_tri, SIZE=SIZE, num_warps=4, num_ctas=num_ctas)
        if not is_compile_warmup():
            err_msg = f"{expr}, {kernel_fn.__name__}"
            if check_exact:
                np.testing.assert_array_equal(z_ref, to_numpy(z_tri), err_msg=err_msg)
            else:
                np.testing.assert_allclose(z_ref, to_numpy(z_tri), err_msg=err_msg, atol=7e-3, rtol=0.01)

    def get_scalar(x, dtype, low, high, filter):
        # If dtype is int, don't choose a huge number for the scalar
        # as it'll overflow easily when converted to the other dtype
        if dtype in integral_dtypes:
            # Choose in range [-7, 7] ([0, 7] for uints)
            low_x = 0 if dtype in uint_dtypes else -7
            if low is not None:
                low_x = max(low_x, low)
            high_x = 7
            if high is not None:
                high_x = min(high_x, high)
            scalar = numpy_random((), dtype_str=dtype, rs=rs, low=low_x, high=high_x).item()
            if filter and filter(scalar):
                #  https://xkcd.com/221/
                scalar = 4
        else:
            scalar = x.flat[0].item()
        return scalar

    do_test(x, y, kernel)
    if mode_y != 'nan' and test_scalar:
        if dtype_x in uint_dtypes:
            low = 0 if y_low is None else max(y_low, 0)
        else:
            low = y_low
        y_scalar = get_scalar(y, dtype_y, low, y_high, filter_y)
        do_test(x, y_scalar, kernel_scalar_rhs)
    if test_broadcast:
        do_test(x[:1].reshape(()), y, kernel_broadcast_lhs)
        do_test(x, y[:1].reshape(()), kernel_broadcast_rhs)


def _min_max_integral_mod_value(dtype_x, dtype_y) -> tuple[int, int]:
    """
    Limit min/max values for integral types for mod values. Leads to
    overflow/underflow when casting large integral types to floats.
    """
    x_bitwidth = _bitwidth(dtype_x)
    y_bitwidth = _bitwidth(dtype_y)

    # hard cap max value bit-width to 32 if 64 bit-width types
    min_bitwidth = min(x_bitwidth, y_bitwidth, 32)

    # Limit max value bit-width to be one integral type less than the min bit-width
    # For example:
    #   int64, float32 -> int16
    #   uint16, float16 -> uint8
    x_dtype = _dtype(dtype_x)
    max_bitwidth = max(min_bitwidth >> 1, 8)
    dtype_max = x_dtype + str(max_bitwidth)

    max_info = np.iinfo(getattr(np, dtype_max))

    # Still need to limit values here for uints
    if max_bitwidth >= 16 and dtype_max in uint_dtypes:
        return max_info.min, max_info.max // 4
    else:
        return max_info.min, max_info.max


def test_dtype_codegen():
    for dtype in dtypes_with_bfloat16:
        full_name = f"triton.language.{dtype}"
        assert repr(eval(full_name)) == full_name


# ---------------
# test binary ops
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, dtype_y, op", [  #
    pytest.param(
        dtype_x,
        dtype_y,
        op,
        marks=pytest.mark.disable_warmup if op in ('%', '/') and
        ((dtype_x in int_dtypes and dtype_y in uint_dtypes) or (dtype_x in uint_dtypes and dtype_y in int_dtypes)) else
        (),
    ) for op in ['+', '-', '*', '/', '%'] for dtype_x in dtypes_with_bfloat16 for dtype_y in dtypes_with_bfloat16
])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.enable_warmup(min_capability=8, priority=1)
def test_bin_op(dtype_x, dtype_y, op, num_ctas, device):
    expr = f'x {op} y'
    np_expr_gen = (lambda x, y: f'{x} {op} {y}') if op != '%' else (lambda x, y: f'np.fmod({x}, {y})')

    # Triton promotes 16-bit floating-point / and % to 32-bit because there
    # are no native div or FRem operations on float16. Since we have to
    # convert anyway, we may as well take the accuracy bump.
    def promote_to_fp32(dtype_x, dtype_y):
        return dtype_x in ('float16', 'bfloat16') and dtype_y not in ('float32', 'float64')

    if op in ('/', '%') and (promote_to_fp32(dtype_x, dtype_y) or promote_to_fp32(dtype_y, dtype_x)):
        numpy_expr = np_expr_gen('x.astype(np.float32)', 'y.astype(np.float32)')
    elif (dtype_x in uint_dtypes and dtype_y in int_dtypes and _bitwidth(dtype_x) >= _bitwidth(dtype_y)):
        numpy_expr = np_expr_gen(f'x.astype(np.{dtype_x})', f'y.astype(np.{dtype_x})')
    elif (dtype_y in uint_dtypes and dtype_x in int_dtypes and _bitwidth(dtype_y) >= _bitwidth(dtype_x)):
        numpy_expr = np_expr_gen(f'x.astype(np.{dtype_y})', f'y.astype(np.{dtype_y})')
    elif op == '%':
        # LLVM has 'numpy.fmod', not 'numpy.remainder', semantics on integer remainders.
        numpy_expr = np_expr_gen('x', 'y')
    else:
        numpy_expr = None

    if (op in ('%', '/') and ((dtype_x in int_dtypes and dtype_y in uint_dtypes) or
                              (dtype_x in uint_dtypes and dtype_y in int_dtypes))):
        with pytest.raises(triton.TritonError, match='Cannot use .* because they have different signedness'):
            _test_binary(dtype_x, dtype_y, expr, numpy_expr, device=device, num_ctas=num_ctas)
    else:
        # skip when bfloat16, as NumPy's ref performs the computation in float32
        # while Triton performs it in bfloat16
        skip_scalar_test = ((dtype_x == "bfloat16" and "float" in dtype_y)
                            or (op in ('/', '%') and dtype_x in ("float16", "bfloat16")))
        # can't divide by zero
        not_zero = op in ('/', '%') and dtype_x in integral_dtypes and dtype_y in integral_dtypes
        # can't represent -int(max)
        not_minus_one = op in ('*', '/') and dtype_x in int_dtypes and dtype_y in int_dtypes
        if not_zero or not_minus_one:
            filter_y = lambda y: not_zero * (y == 0) | not_minus_one * (y == -1)
        else:
            filter_y = None

        if op == "%" and dtype_x in integral_dtypes and dtype_y in float_dtypes_with_bfloat16:
            x_low, x_high = _min_max_integral_mod_value(dtype_x, dtype_y)
        else:
            x_low, x_high = None, None

        _test_binary(
            dtype_x, dtype_y, expr, numpy_expr, device=device, num_ctas=num_ctas,
            # fails with values where fmod(x, y) is roughly zero, but happens to
            # pass with the random values chosen for non-broadcast tests
            test_broadcast=(op != "%"), x_low=x_low, x_high=x_high, filter_y=filter_y, test_scalar=not skip_scalar_test)


def test_bfloat16_mul_rounds_to_nearest_even(device):
    # A bf16 multiply has to round to nearest even. Hardware multiply-accumulate
    # instructions that write a bf16 result may truncate instead, which is off by
    # up to 1 ulp on every multiply.
    check_type_supported("bfloat16", device)

    @triton.jit
    def kernel(Z, X, Y, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        z = tl.load(X + off) * tl.load(Y + off)
        tl.store(Z + off, z)

    SIZE = 4096
    rs = RandomState(17)

    def rand_bf16():
        # Exponents are kept in a narrow band so that every product is normal and
        # the reference below rounds exactly once.
        sign = rs.randint(0, 2, SIZE).astype(np.uint16) << 15
        exponent = rs.randint(112, 142, SIZE).astype(np.uint16) << 7
        mantissa = rs.randint(0, 128, SIZE).astype(np.uint16)
        bits = (sign | exponent | mantissa).view(np.int16)
        return torch.from_numpy(bits).to(device).view(torch.bfloat16)

    x = rand_bf16()
    y = rand_bf16()
    z = torch.empty_like(x)
    kernel[(1, )](z, x, y, SIZE=SIZE)

    # The fp32 product of two bf16 values is exact, so this is a single
    # correctly rounded step.
    z_ref = (x.float() * y.float()).to(torch.bfloat16)
    torch.testing.assert_close(z, z_ref, atol=0, rtol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("op", ['+', '-'])
def test_int1_bin_op_wraparound(op, device):
    # int1 is a 1-bit integer, so `+`/`-` wrap around mod 2 just like any other
    # integer type. The GPU backend already does this; the interpreter must
    # agree (see issue #10919, where `True + True` gave 0 on GPU but 1 in the
    # interpreter).
    @triton.jit
    def kernel(X, Y, Z, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        y = tl.load(Y + off)
        z = GENERATE_TEST_HERE
        tl.store(Z + off, z)

    kernel = patch_kernel(kernel, {'GENERATE_TEST_HERE': f'x {op} y'})

    x = np.array([False, False, True, True])
    y = np.array([False, True, False, True])
    SIZE = x.size
    wide = x.astype(np.int8) + y.astype(np.int8) if op == '+' else x.astype(np.int8) - y.astype(np.int8)
    z_ref = np.mod(wide, 2).astype(bool)

    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)
    z_tri = to_triton(np.empty(SIZE, dtype=bool), device=device)
    kernel[(1, )](x_tri, y_tri, z_tri, SIZE=SIZE)
    np.testing.assert_array_equal(z_ref, to_numpy(z_tri))


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype, order", [(dtype, order) for dtype in dtypes_with_bfloat16 for order in [0, 1]])
def test_addptr(dtype, order, device):
    check_type_supported(dtype, device)

    @triton.jit
    def kernel(x, y, ORDER: tl.constexpr, SIZE: tl.constexpr):
        offs = tl.arange(0, SIZE)
        if ORDER == 0:
            tl.store(y + offs, tl.load(x + offs))
        else:
            tl.store(offs + y, tl.load(offs + x))

    SIZE = 1024
    rs = RandomState(17)
    x = numpy_random(SIZE, dtype_str=dtype, rs=rs)
    y = numpy_random(SIZE, dtype_str=dtype, rs=rs)
    x_tri = to_triton(x, dst_type=dtype, device=device)
    y_tri = to_triton(y, dst_type=dtype, device=device)
    y = x
    kernel[
        1,
    ](x_tri, y_tri, order, SIZE)
    np.testing.assert_allclose(y, to_numpy(y_tri))


@pytest.mark.interpreter
def test_ptr_sub_unsigned_offset(device):

    @triton.jit
    def kernel(X, Y):
        i = tl.arange(0, 64)
        tl.store(Y + i, tl.load(X + 300 - i.to(tl.uint8)))

    x = to_triton(np.arange(1024, dtype=np.float32), device=device)
    y = to_triton(np.empty(64, dtype=np.float32), device=device)
    kernel[(1, )](x, y)

    expected = np.array([300., 299., 298., 297., 296.], dtype=np.float32)
    np.testing.assert_array_equal(to_numpy(y)[:5], expected)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, dtype_y", [  #
    (dtype_x, dtype_y) for dtype_x in int_dtypes for dtype_y in int_dtypes
] + [(dtype_x, dtype_y) for dtype_x in uint_dtypes for dtype_y in uint_dtypes])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_floordiv(dtype_x, dtype_y, num_ctas, device):
    # Triton has IEEE, not numpy/torch, semantics for %, and those carry
    # through to //, so we have to use a nonstandard expression to get a
    # reference result for //.
    expr = 'x // y'
    numpy_expr = '((x - np.fmod(x, y)) / y)'
    # can't represent -int(max)
    not_minus_one = dtype_x in int_dtypes and dtype_y in int_dtypes
    if not_minus_one:
        filter_y = lambda y: y == -1
    else:
        filter_y = None
    _test_binary(dtype_x, dtype_y, expr, numpy_expr, filter_y=filter_y, device=device, num_ctas=num_ctas)


def test_unsigned_name_mangling(device):
    # Test that uint32 and int32 are mangled differently by the compiler
    SIZE = 128
    # define the kernel / launch-grid

    @triton.jit
    def kernel(O1, O2, X, Y, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        y = tl.load(Y + off)
        out1 = tl.abs(x)  # uint32 -> nop
        out2 = tl.abs(-y)  # int32 -> should have an effect
        tl.store(O1 + off, out1)
        tl.store(O2 + off, out2)

    dtype_x = 'uint32'
    dtype_y = 'int32'
    # inputs
    rs = RandomState(17)
    x = numpy_random(SIZE, dtype_str=dtype_x, rs=rs)
    y = numpy_random(SIZE, dtype_str=dtype_y, rs=rs)
    # reference result
    expect = (np.abs(x), np.abs(-y))
    # triton result
    x_tri = to_triton(x, device=device, dst_type=dtype_x)
    y_tri = to_triton(y, device=device, dst_type=dtype_y)
    actual = tuple(to_triton(np.empty_like(e), device=device) for e in expect)
    kernel[(1, )](actual[0], actual[1], x_tri, y_tri, SIZE=SIZE, num_warps=4)

    # Bitwise op, so expect exact equality
    assert (expect[0] == to_numpy(actual[0])).all()
    assert (expect[1] == to_numpy(actual[1])).all()


# test bitwise ops
# ---------------
@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, dtype_y, op", [  #
    pytest.param(dtype_x, dtype_y, op, marks=pytest.mark.disable_warmup if 'float' in dtype_x + dtype_y else ())
    for op in ['&', '|', '^']
    for dtype_x in dtypes_with_bfloat16
    for dtype_y in dtypes_with_bfloat16
])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.enable_warmup(min_capability=8, priority=1)
def test_bitwise_op(dtype_x, dtype_y, op, num_ctas, device):
    expr = f'x {op} y'
    if (dtype_x in uint_dtypes and dtype_y in int_dtypes and _bitwidth(dtype_x) >= _bitwidth(dtype_y)):
        numpy_expr = f'x.astype(np.{dtype_x}) {op} y.astype(np.{dtype_x})'
    elif (dtype_y in uint_dtypes and dtype_x in int_dtypes and _bitwidth(dtype_y) >= _bitwidth(dtype_x)):
        numpy_expr = f'x.astype(np.{dtype_y}) {op} y.astype(np.{dtype_y})'
    else:
        numpy_expr = None
    if 'float' in dtype_x + dtype_y:
        # The CompilationError must have been caused by a C++ exception with this text.
        with pytest.raises(triton.TritonError, match='invalid operands of type'):
            _test_binary(dtype_x, dtype_y, expr, numpy_expr='np.array([])', device=device, num_ctas=num_ctas)
    else:
        _test_binary(dtype_x, dtype_y, expr, numpy_expr, device=device, num_ctas=num_ctas)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, dtype_y, op", [  #
    (dtype_x, dtype_y, op) for op in ['<<', '>>'] for dtype_x in int_dtypes + uint_dtypes for dtype_y in uint_dtypes
])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.enable_warmup(min_capability=8, priority=1)
def test_shift_op(dtype_x, dtype_y, op, num_ctas, device):
    expr = f'x {op} y'
    bw = max(_bitwidth(dtype_x), _bitwidth(dtype_y))
    if dtype_x.startswith('int'):
        dtype_z = f'int{bw}'
    else:
        dtype_z = f'uint{bw}'
    numpy_expr = f'x.astype(np.{dtype_z}) {op} y.astype(np.{dtype_z})'
    _test_binary(dtype_x, dtype_y, expr, numpy_expr, device=device, num_ctas=num_ctas, y_low=0, y_high=bw)


@pytest.mark.interpreter
def test_interpreter_ashr_does_not_mutate_uint64_rhs(device):

    @triton.jit
    def kernel(Z, X, Y, BLOCK: tl.constexpr):
        off = tl.arange(0, BLOCK)
        x = tl.load(X + off)
        y = tl.load(Y + off)
        _ = x >> y
        z = y + (1 << 63)
        tl.store(Z + off, z)

    x = np.array([-1, -8, -(1 << 62), 2], dtype=np.int64)
    y = np.array([0, 1, 63, 1], dtype=np.uint64)
    z = np.empty_like(y)

    z_tri = to_triton(z, device=device, dst_type="uint64")
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device, dst_type="uint64")
    kernel[(1, )](z_tri, x_tri, y_tri, BLOCK=y.size)
    np.testing.assert_equal(to_numpy(z_tri), y + np.uint64(1 << 63))


# ---------------
# test compare ops
# ---------------
ops = ['==', '!=', '>', '<', '>=', '<=']


@pytest.mark.interpreter
@pytest.mark.parametrize(
    "dtype_x, dtype_y, op, mode_x, mode_y",
    # real
    [(dtype_x, dtype_y, op, 'real', 'real') for op in ops for dtype_x in dtypes for dtype_y in dtypes]
    # NaNs
    + [('float32', 'float32', op, mode_x, mode_y)
       for op in ops
       for mode_x, mode_y in [('nan', 'real'), ('real', 'nan'), ('nan', 'nan')]])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.enable_warmup(min_capability=8, priority=1)
def test_compare_op(dtype_x, dtype_y, op, mode_x, mode_y, num_ctas, device):
    expr = f'x {op} y'
    if (dtype_x in uint_dtypes and dtype_y in int_dtypes and _bitwidth(dtype_x) >= _bitwidth(dtype_y)):
        numpy_expr = f'x.astype(np.{dtype_x}) {op} y.astype(np.{dtype_x})'
    elif (dtype_y in uint_dtypes and dtype_x in int_dtypes and _bitwidth(dtype_y) >= _bitwidth(dtype_x)):
        numpy_expr = f'x.astype(np.{dtype_y}) {op} y.astype(np.{dtype_y})'
    else:
        numpy_expr = None
    _test_binary(dtype_x, dtype_y, expr, numpy_expr, mode_x=mode_x, mode_y=mode_y, device=device, num_ctas=num_ctas)


# ---------------
# test broadcast
# ---------------
@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", dtypes_with_bfloat16)
def test_broadcast(dtype, device):
    check_type_supported(dtype, device)

    @triton.jit
    def broadcast_kernel(x_ptr, y_ptr, y_broadcasted_ptr, M: tl.constexpr, N: tl.constexpr):
        offset1 = tl.arange(0, M)
        offset2 = tl.arange(0, N)
        x = tl.load(x_ptr + N * offset1[:, None] + offset2[None, :])
        y = tl.load(y_ptr + offset2)
        _, y_broadcasted = tl.broadcast(x, y)
        tl.store(y_broadcasted_ptr + N * offset1[:, None] + offset2[None, :], y_broadcasted)

    M = 32
    N = 64
    rs = RandomState(17)
    x = numpy_random((M, N), dtype_str=dtype, rs=rs)
    y = numpy_random(N, dtype_str=dtype, rs=rs)
    _, y_broadcasted_np = np.broadcast_arrays(x, y)

    x_tri = to_triton(x, device=device, dst_type=dtype)
    y_tri = to_triton(y, device=device, dst_type=dtype)
    y_broadcasted_tri = to_triton(np.empty((M, N), dtype=y_broadcasted_np.dtype), device=device, dst_type=dtype)

    broadcast_kernel[(1, )](x_tri, y_tri, y_broadcasted_tri, M=M, N=N)
    assert (y_broadcasted_np == to_numpy(y_broadcasted_tri)).all()


# ----------
# test slice
# ----------


@pytest.mark.interpreter
def test_slice(device):

    @triton.jit
    def slice_kernel(XBLOCK: tl.constexpr):
        data = tl.arange(0, XBLOCK)
        tl.static_assert(data.shape == [XBLOCK])

        t = data[None, :]
        tl.static_assert(t.shape == [1, XBLOCK])

        t = data[None, None:]
        tl.static_assert(t.shape == [1, XBLOCK])

        t = data[None, :None]
        tl.static_assert(t.shape == [1, XBLOCK])

        t = data[None, :, None]
        tl.static_assert(t.shape == [1, XBLOCK, 1])

        t = data[None, None:None, None]
        tl.static_assert(t.shape == [1, XBLOCK, 1])

        t = data[None, None:None:None, None]
        tl.static_assert(t.shape == [1, XBLOCK, 1])

        t = data[None, ::None, None]
        tl.static_assert(t.shape == [1, XBLOCK, 1])

        t = data[None, None::None, None]
        tl.static_assert(t.shape == [1, XBLOCK, 1])

        scalar = tl.full([], 1, tl.int32)
        tl.static_assert(scalar.shape == [])

        t = scalar[None]
        tl.static_assert(t.shape == [1])

        t = scalar[None, None]
        tl.static_assert(t.shape == [1, 1])

    slice_kernel[(1, )](XBLOCK=32)


# ------------------
# test invalid slice
# ------------------


@pytest.mark.interpreter
def test_invalid_slice(device):
    dst = torch.empty(128, device=device)

    @triton.jit
    def _kernel(dst):
        dst[10:]

    @triton.jit
    def _scalar_slice_newaxis():
        scalar = tl.program_id(axis=0)
        scalar[:, None]

    @triton.jit
    def _scalar_newaxis_slice():
        scalar = tl.program_id(axis=0)
        scalar[None, :]

    @triton.jit
    def _vector_too_many_slices():
        vector = tl.arange(0, 4)
        vector[:, :]

    with pytest.raises(triton.TritonError, match='unsupported tensor index'):
        _kernel[(1, )](dst=dst)

    with pytest.raises(triton.TritonError) as exc_info:
        _scalar_slice_newaxis[(1, )]()
    assert "too many indices for tensor of rank 0" in str(exc_info.value.__cause__)

    with pytest.raises(triton.TritonError) as exc_info:
        _scalar_newaxis_slice[(1, )]()
    assert "too many indices for tensor of rank 0" in str(exc_info.value.__cause__)

    with pytest.raises(triton.TritonError) as exc_info:
        _vector_too_many_slices[(1, )]()
    assert "too many indices for tensor of rank 1" in str(exc_info.value.__cause__)


# ----------------
# test expand_dims
# ----------------
@pytest.mark.interpreter
def test_expand_dims(device):

    @triton.jit
    def expand_dims_kernel(dummy, N: tl.constexpr):
        offset1 = tl.arange(0, N)

        t = tl.expand_dims(offset1, 0)
        tl.static_assert(t.shape == [1, N])

        t = tl.expand_dims(offset1, 1)
        tl.static_assert(t.shape == [N, 1])

        t = tl.expand_dims(offset1, -1)
        tl.static_assert(t.shape == [N, 1])

        t = tl.expand_dims(offset1, -2)
        tl.static_assert(t.shape == [1, N])

        t = tl.expand_dims(offset1, (0, -1))
        tl.static_assert(t.shape == [1, N, 1])

        t = tl.expand_dims(offset1, (0, 1, 3))
        tl.static_assert(t.shape == [1, 1, N, 1])

        t = tl.expand_dims(offset1, (-4, 2, -1))
        tl.static_assert(t.shape == [1, N, 1, 1])

        t = tl.expand_dims(offset1, (3, 1, 2))
        tl.static_assert(t.shape == [N, 1, 1, 1])

        scalar = tl.sum(offset1)
        tl.static_assert(scalar.shape == [])
        t = tl.expand_dims(scalar, 0)
        tl.static_assert(t.shape == [1])

        t = tl.expand_dims(scalar, -1)
        tl.static_assert(t.shape == [1])

        # N is a scalar that's not even a tl.tensor -- this should work too.
        t = tl.expand_dims(N, -1)
        tl.static_assert(t.shape == [1])

    N = 32
    dummy_tensor = torch.empty((), device=device)
    expand_dims_kernel[(1, )](dummy_tensor, N)


@pytest.mark.interpreter
def test_expand_dims_error_cases(device):

    @triton.jit
    def dim_out_of_range1(dummy, N: tl.constexpr):
        offset1 = tl.arange(0, N)

        t = tl.expand_dims(offset1, -2)
        t = tl.expand_dims(offset1, -3)

    @triton.jit
    def dim_out_of_range2(dummy, N: tl.constexpr):
        offset1 = tl.arange(0, N)

        t = tl.expand_dims(offset1, 1)
        t = tl.expand_dims(offset1, 2)

    @triton.jit
    def dim_out_of_range3(dummy, N: tl.constexpr):
        offset1 = tl.arange(0, 1)
        scalar = tl.sum(offset1)

        t = tl.expand_dims(scalar, 1)

    @triton.jit
    def duplicate_dim1(dummy, N: tl.constexpr):
        offset1 = tl.arange(0, N)

        t = tl.expand_dims(offset1, (0, 0))

    @triton.jit
    def duplicate_dim2(dummy, N: tl.constexpr):
        offset1 = tl.arange(0, N)

        t = tl.expand_dims(offset1, (0, -3))

    N = 32
    dummy_tensor = torch.empty((), device=device)

    with pytest.raises(triton.TritonError) as exc_info:
        dim_out_of_range1[(1, )](dummy_tensor, N)
    assert "invalid axis -3" in str(exc_info.value.__cause__)

    with pytest.raises(triton.TritonError) as exc_info:
        dim_out_of_range2[(1, )](dummy_tensor, N)
    assert "invalid axis 2" in str(exc_info.value.__cause__)

    with pytest.raises(triton.TritonError) as exc_info:
        dim_out_of_range3[(1, )](dummy_tensor, N)
    assert "invalid axis 1" in str(exc_info.value.__cause__)

    with pytest.raises(triton.TritonError) as exc_info:
        duplicate_dim1[(1, )](dummy_tensor, N)
    assert re.search(r"duplicate axes, normalized axes = \[0, 0\]", str(exc_info.value.__cause__))

    with pytest.raises(triton.TritonError) as exc_info:
        duplicate_dim2[(1, )](dummy_tensor, N)
    assert re.search(r"duplicate axes, normalized axes = \[0, 0\]", str(exc_info.value.__cause__))


@pytest.mark.interpreter
def test_squeeze_unsqueeze_negative_dim(device):

    @triton.jit
    def kernel(dummy, N: tl.constexpr):
        offset1 = tl.arange(0, N)

        t = tl.unsqueeze(offset1, -1)
        tl.static_assert(t.shape == [N, 1])

        t = tl.unsqueeze(offset1, -2)
        tl.static_assert(t.shape == [1, N])

        t = tl.unsqueeze(tl.expand_dims(offset1, 0), -1)
        tl.static_assert(t.shape == [1, N, 1])

        t = tl.squeeze(tl.expand_dims(offset1, 1), -1)
        tl.static_assert(t.shape == [N])

        t = tl.squeeze(tl.expand_dims(offset1, 0), -2)
        tl.static_assert(t.shape == [N])

        # Test unsqueeze on rank-0 scalar
        scalar = tl.load(dummy)
        t_scalar0 = tl.unsqueeze(scalar, 0)
        tl.static_assert(t_scalar0.shape == [1])
        t_scalar_neg1 = tl.unsqueeze(scalar, -1)
        tl.static_assert(t_scalar_neg1.shape == [1])

    N = 32
    dummy_tensor = torch.empty((), device=device)
    kernel[(1, )](dummy_tensor, N)

    @triton.jit
    def unsqueeze_out_of_range(dummy, N: tl.constexpr):
        tl.unsqueeze(tl.arange(0, N), -3)

    @triton.jit
    def squeeze_out_of_range(dummy, N: tl.constexpr):
        tl.squeeze(tl.expand_dims(tl.arange(0, N), 1), -3)

    for bad in (unsqueeze_out_of_range, squeeze_out_of_range):
        with pytest.raises(triton.TritonError):
            bad[(1, )](dummy_tensor, N)


# ----------------------------
# test invalid program id axis
# ----------------------------
@pytest.mark.interpreter
def test_invalid_pid_axis(device):
    dst = torch.empty(128, device=device)

    @triton.jit
    def _kernel(dst):
        pid = tl.program_id(20)

    with pytest.raises(triton.TritonError) as exc_info:
        _kernel[(1, )](dst)
    assert re.search(r"program_id axis must be 0, 1, or 2 but got 20", str(exc_info.value.__cause__))


# ---------------
# test where
# ---------------
@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", dtypes_with_bfloat16 + ["*int32"])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_where(dtype, num_ctas, device):
    select_ptrs = False
    if dtype == "*int32":
        dtype = "int64"
        select_ptrs = True
    check_type_supported(dtype, device)

    @triton.jit
    def where_kernel(cond_ptr, a_ptr, b_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr,
                     TEST_POINTERS: tl.constexpr, TEST_SCALAR_POINTERS: tl.constexpr):
        offsets = tl.program_id(axis=0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        decide = tl.load(cond_ptr + offsets, mask=mask)
        if TEST_SCALAR_POINTERS:
            ptr = tl.where(tl.load(cond_ptr), a_ptr, b_ptr)
            output = tl.load(ptr + offsets, mask=mask)
        else:
            if TEST_POINTERS:
                a = tl.load(a_ptr + offsets, mask=mask).to(tl.pi32_t)
                b = tl.load(b_ptr + offsets, mask=mask).to(tl.pi32_t)
            else:
                a = tl.load(a_ptr + offsets, mask=mask)
                b = tl.load(b_ptr + offsets, mask=mask)
            output = tl.where(decide, a, b)
        tl.store(output_ptr + offsets, output, mask=mask)

    SIZE = 1_000
    rs = RandomState(17)
    cond = numpy_random(SIZE, 'bool', rs)
    x = numpy_random(SIZE, dtype_str=dtype, rs=rs)
    y = numpy_random(SIZE, dtype_str=dtype, rs=rs)
    z = np.where(cond, x, y)

    cond_tri = to_triton(cond, device=device)
    x_tri = to_triton(x, device=device, dst_type=dtype)
    y_tri = to_triton(y, device=device, dst_type=dtype)
    z_tri = to_triton(np.empty(SIZE, dtype=z.dtype), device=device, dst_type=dtype)

    grid = lambda meta: (triton.cdiv(SIZE, meta['BLOCK_SIZE']), )
    where_kernel[grid](cond_tri, x_tri, y_tri, z_tri, SIZE, BLOCK_SIZE=1024, TEST_POINTERS=select_ptrs,
                       TEST_SCALAR_POINTERS=False, num_ctas=num_ctas)
    assert (z == to_numpy(z_tri)).all()
    if select_ptrs:
        where_kernel[grid](cond_tri, x_tri, y_tri, z_tri, SIZE, BLOCK_SIZE=1024, TEST_POINTERS=select_ptrs,
                           TEST_SCALAR_POINTERS=True)
        z = np.where(cond[0], x, y)
        assert (z == to_numpy(z_tri)).all()


@pytest.mark.interpreter
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_where_broadcast(num_ctas, device):

    @triton.jit
    def where_kernel(cond_ptr, a_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
        xoffsets = tl.arange(0, BLOCK_SIZE)[:, None]
        yoffsets = tl.arange(0, BLOCK_SIZE)[None, :]

        mask = tl.load(cond_ptr + yoffsets)
        vals = tl.load(a_ptr + yoffsets + BLOCK_SIZE * xoffsets)
        res = tl.where(mask, vals, 0.)
        tl.store(out_ptr + yoffsets + BLOCK_SIZE * xoffsets, res)

    @triton.jit
    def where_scalar_condition(a_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
        xoffsets = tl.arange(0, BLOCK_SIZE)[:, None]
        yoffsets = tl.arange(0, BLOCK_SIZE)[None, :]
        mask = False
        vals = tl.load(a_ptr + yoffsets + BLOCK_SIZE * xoffsets)
        res = tl.where(mask, vals, 0.)
        tl.store(out_ptr + yoffsets + BLOCK_SIZE * xoffsets, res)

    SIZE = 32
    dtype = 'float32'
    rs = RandomState(17)
    x = numpy_random((SIZE, SIZE), dtype_str=dtype, rs=rs)
    mask = numpy_random(SIZE, 'bool', rs=rs)
    z = np.where(mask, x, 0)
    cond_tri = to_triton(mask, device=device)
    x_tri = to_triton(x, device=device, dst_type=dtype)
    z_tri = to_triton(np.empty((SIZE, SIZE), dtype=z.dtype), device=device, dst_type=dtype)
    where_kernel[(1, )](cond_tri, x_tri, z_tri, SIZE)
    assert (z == to_numpy(z_tri)).all()
    where_scalar_condition[(1, )](x_tri, z_tri, SIZE, num_ctas=num_ctas)
    z = np.where(0, x, 0)
    assert (z == to_numpy(z_tri)).all()


# ---------------
# test unary ops
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, expr",
                         [(dtype_x, ' -x')
                          for dtype_x in dtypes_with_bfloat16] + [(dtype_x, ' ~x')
                                                                  for dtype_x in int_dtypes + uint_dtypes])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_unary_op(dtype_x, expr, num_ctas, device):
    _test_unary(dtype_x, expr, device=device, num_ctas=num_ctas)


@triton.jit
def _neg_signed_zero_kernel(x_ptr, y_ptr):
    offsets = tl.arange(0, 2)
    x = tl.load(x_ptr + offsets)
    tl.store(y_ptr + offsets, -x)


@pytest.mark.interpreter
def test_neg_preserves_signed_zero(device):
    x = np.array([0.0, -0.0], dtype=np.float32)
    y = np.empty_like(x)
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)

    _neg_signed_zero_kernel[(1, )](x_tri, y_tri)

    np.testing.assert_array_equal(np.signbit(to_numpy(y_tri)), np.array([True, False]))


# ----------------
# test math ops
# ----------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, expr, x",
                         [(dtype_x, expr, x)
                          for dtype_x in ["float32", "float64"]
                          for expr in ['exp', 'log', 'cos', 'sin', 'exp2', 'log2', 'sqrt', 'rsqrt', 'floor', 'ceil']
                          for x in ['x', '3.0']] + [(dtype_x, 'exp2', 'x') for dtype_x in ['float16', 'bfloat16']])
def test_math_op(dtype_x, expr, x, device):
    np_expr = f"1.0 / np.sqrt({x})" if expr == "rsqrt" else f"np.{expr}({x})"
    _test_unary(dtype_x, f'tl.{expr}({x})', np_expr, device=device)


# Interpreter only patches tensor members marked as builtins.
# Use float32 because `sqrt_rn` only accepts fp32 tensors.
@pytest.mark.interpreter
@pytest.mark.parametrize(
    "expr", ['abs', 'exp', 'exp2', 'log', 'log2', 'cos', 'sin', 'sqrt', 'sqrt_rn', 'rsqrt', 'floor', 'ceil'])
def test_math_member_fn(expr, device):
    np_expr = {'rsqrt': "1.0 / np.sqrt(x)", 'sqrt_rn': "np.sqrt(x)"}.get(expr, f"np.{expr}(x)")
    _test_unary('float32', f'x.{expr}()', np_expr, device=device)


@pytest.mark.interpreter
@pytest.mark.parametrize("expr", ['tl.exp(x)', 'x.exp()'])
def test_math_member_fn_rejects_fp16(expr, device):

    @triton.jit
    def kernel(X):
        x = tl.load(X + tl.arange(0, 4))
        y = GENERATE_TEST_HERE  # noqa: F841

    kernel = patch_kernel(kernel, {'GENERATE_TEST_HERE': expr})
    x = to_triton(numpy_random(4, dtype_str='float16'), device=device, dst_type='float16')
    with pytest.raises(triton.TritonError, match="Expected dtype"):
        kernel[(1, )](x)


@pytest.mark.interpreter
@pytest.mark.parametrize("member_fn", [False, True])
@pytest.mark.parametrize("dtype", [dtype for dtype in ["float32", "float64"]])
def test_math_erf_op(dtype, member_fn, device):
    check_type_supported(dtype, device)
    SIZE = 128

    @triton.jit
    def kernel(Z, X, SIZE: tl.constexpr, MEMBER_FN: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        z = x.erf() if MEMBER_FN else tl.math.erf(x)
        tl.store(Z + off, z)

    torch_dtype = torch.float32 if dtype == "float32" else torch.float64
    x = torch.randn(SIZE, dtype=torch_dtype, device=device)
    z_ref = torch.erf(x)
    z_tri = torch.zeros_like(x)
    kernel[(1, )](z_tri, x, SIZE=SIZE, MEMBER_FN=member_fn, num_warps=4)
    torch.testing.assert_close(z_tri, z_ref)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_math_fma_op(dtype, device):
    check_type_supported(dtype, device)
    SIZE = 128

    @triton.jit
    def kernel(Z, X, Y, W, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        y = tl.load(Y + off)
        w = tl.load(W + off)
        z = tl.math.fma(x, y, w)
        tl.store(Z + off, z)

    def fma_ref(x, y, w):
        # Rational arithmetic keeps the product exact, so the result is rounded
        # once as an fma requires.
        exact = [Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)) for a, b, c in zip(x, y, w)]
        return np.array([float(e) for e in exact], dtype=x.dtype)

    rs = RandomState(17)
    x = numpy_random((SIZE, ), dtype_str=dtype, rs=rs)
    y = numpy_random((SIZE, ), dtype_str=dtype, rs=rs)
    w = numpy_random((SIZE, ), dtype_str=dtype, rs=rs)
    # Let half of the addends cancel the rounded product, the sharpest case.
    w[SIZE // 2:] = -(x[SIZE // 2:] * y[SIZE // 2:])

    x_tri = to_triton(x, device=device, dst_type=dtype)
    y_tri = to_triton(y, device=device, dst_type=dtype)
    w_tri = to_triton(w, device=device, dst_type=dtype)
    z_tri = to_triton(np.zeros_like(x), device=device, dst_type=dtype)
    kernel[(1, )](z_tri, x_tri, y_tri, w_tri, SIZE=SIZE, num_warps=4)

    np.testing.assert_equal(fma_ref(x, y, w), to_numpy(z_tri))


def _fma_directed_ref(x, y, w, dtype, rounding_mode):
    # Rational arithmetic keeps the product exact, so each result is rounded
    # once, in the requested direction, as an fma requires.
    np_dtype = getattr(np, dtype)
    finfo = np.finfo(np_dtype)
    out = []
    for a, b, c in zip(x, y, w):
        exact = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
        if exact == 0 or not np.isfinite(float(exact)):
            out.append(np_dtype(float(exact)))
            continue
        cand = np_dtype(float(exact))
        if np.isinf(cand):
            cand = np_dtype(finfo.max if exact > 0 else -finfo.max)
        while Fraction(float(cand)) > exact:
            cand = np.nextafter(cand, np_dtype(-np.inf))
        while Fraction(float(np.nextafter(cand, np_dtype(np.inf)))) <= exact:
            cand = np.nextafter(cand, np_dtype(np.inf))
        floor_val = cand
        ceil_val = floor_val if Fraction(float(floor_val)) == exact else np.nextafter(floor_val, np_dtype(np.inf))
        if rounding_mode == "rd":
            out.append(floor_val)
        elif rounding_mode == "ru":
            out.append(ceil_val)
        elif rounding_mode == "rz":
            out.append(floor_val if exact >= 0 else ceil_val)
        else:
            assert rounding_mode == "rn"
            if Fraction(float(ceil_val)) - exact < exact - Fraction(float(floor_val)):
                out.append(ceil_val)
            elif Fraction(float(ceil_val)) - exact > exact - Fraction(float(floor_val)):
                out.append(floor_val)
            else:
                bits = np.array([floor_val], dtype=dtype).view(f"int{finfo.bits}")[0]
                out.append(floor_val if bits & 1 == 0 else ceil_val)
    return np.array(out, dtype=dtype)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("rounding_mode", ["rn", "rz", "rd", "ru"])
def test_math_fma_rounding_mode(dtype, rounding_mode, device):
    check_type_supported(dtype, device)
    SIZE = 128

    @triton.jit
    def kernel(Z, X, Y, W, SIZE: tl.constexpr, ROUNDING: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        y = tl.load(Y + off)
        w = tl.load(W + off)
        z = tl.math.fma(x, y, w, rounding_mode=ROUNDING)
        tl.store(Z + off, z)

    rs = RandomState(17)
    x = numpy_random((SIZE, ), dtype_str=dtype, rs=rs)
    y = numpy_random((SIZE, ), dtype_str=dtype, rs=rs)
    w = numpy_random((SIZE, ), dtype_str=dtype, rs=rs)
    # Exact halfway cases distinguish all four rounding directions.
    half_ulp = 2**-24 if dtype == "float32" else 2**-53
    x[-4:] = [1.0, 1.0, -1.0, -1.0]
    y[-4:] = [1.0, 1.0, 1.0, 1.0]
    w[-4:] = [half_ulp, -half_ulp, -half_ulp, half_ulp]

    x_tri = to_triton(x, device=device, dst_type=dtype)
    y_tri = to_triton(y, device=device, dst_type=dtype)
    w_tri = to_triton(w, device=device, dst_type=dtype)
    z_tri = to_triton(np.zeros_like(x), device=device, dst_type=dtype)
    compiled = kernel[(1, )](z_tri, x_tri, y_tri, w_tri, SIZE=SIZE, ROUNDING=rounding_mode, num_warps=4)

    np.testing.assert_equal(_fma_directed_ref(x, y, w, dtype, rounding_mode), to_numpy(z_tri))
    if not is_interpreter() and rounding_mode != "rn":
        ptx_mode = {"rz": "rz", "rd": "rm", "ru": "rp"}[rounding_mode]
        if is_cuda():
            suffix = "f32" if dtype == "float32" else "f64"
            assert f"fma.{ptx_mode}.{suffix}" in compiled.asm["ptx"]
        if is_hip():
            assert "constrained.fma" in compiled.asm["llir"]


@pytest.mark.interpreter
def test_math_fma_invalid_rounding_mode(device):

    @triton.jit
    def kernel(Z, X, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        z = tl.math.fma(x, x, x, rounding_mode="invalid")
        tl.store(Z + off, z)

    x = to_triton(np.zeros(128, dtype="float32"), device=device, dst_type="float32")
    z = to_triton(np.zeros(128, dtype="float32"), device=device, dst_type="float32")
    with pytest.raises((triton.CompilationError, InterpreterError), match="Invalid rounding mode"):
        kernel[(1, )](z, x, SIZE=128)


@pytest.mark.interpreter
def test_math_fma_directed_rounding_half(device):

    @triton.jit
    def kernel(Z, X, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        z = tl.math.fma(x, x, x, rounding_mode="rz")
        tl.store(Z + off, z)

    x = to_triton(np.zeros(128, dtype="float16"), device=device, dst_type="float16")
    z = to_triton(np.zeros(128, dtype="float16"), device=device, dst_type="float16")
    with pytest.raises((triton.CompilationError, InterpreterError), match="only supported for fp32 and fp64"):
        kernel[(1, )](z, x, SIZE=128)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_math_fma_op_edge_cases(dtype, device):
    check_type_supported(dtype, device)

    @triton.jit
    def kernel(Z, X, Y, W, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        y = tl.load(Y + off)
        w = tl.load(W + off)
        z = tl.math.fma(x, y, w)
        tl.store(Z + off, z)

    finfo = np.finfo(getattr(np, dtype))
    inf, nan = float('inf'), float('nan')
    if dtype == "float32":
        mid_x, mid_y = 4097, 4097
        lower, upper = 16785408, 16785410
        # Product: 2**128 - 2**103, the float32 overflow midpoint
        overflow_x, overflow_y = 31 * 2**59, 1082401 * 2**44
    else:
        mid_x, mid_y = 2**27 + 1, 2**27 + 2
        lower = 2**54 + 3 * 2**27
        upper = lower + 4
        # Product: 2**1024 - 2**970, the float64 overflow midpoint
        overflow_x, overflow_y = (2**27 - 1) * 2**485, (2**27 + 1) * 2**485
    cases = [
        # x, y, w, expected
        # Round to either side of a midpoint, check just below and at the overflow threshold
        (mid_x, mid_y, 2**-30, upper),
        (mid_x, mid_y, -2**-30, lower),
        (overflow_x, overflow_y, -1, finfo.max),
        (overflow_x, overflow_y, 0, inf),
        # Finite results adjacent to infinity, including exact equality
        (finfo.max, 1, 1, finfo.max),
        (-finfo.max, 1, 0, -finfo.max),
        # NaN propagation, invalid multiplication, and an infinite addend
        (nan, 1.0, 1.0, nan),
        (inf, 0.0, 1.0, nan),
        (-finfo.max, finfo.max, inf, inf),
        # Signed zero, exact cancellation, and overflow cancellation.
        (-0.0, 1.0, -0.0, -0.0),
        (1.0, 1.0, -1.0, 0.0),
        (finfo.max, 2.0, -finfo.max, finfo.max),
        # Preserve subnormals and round underflow ties to even
        (finfo.smallest_subnormal, 1.0, 0.0, finfo.smallest_subnormal),
        (-finfo.smallest_subnormal, 0.5, 0.0, -0.0),
        (finfo.smallest_subnormal, 0.5, finfo.smallest_subnormal, 2 * finfo.smallest_subnormal),
        (finfo.tiny, 0.5, 0.0, finfo.tiny / 2),
    ]
    x, y, w, expected = (np.array(column, dtype=dtype) for column in zip(*cases))

    x_tri = to_triton(x, device=device, dst_type=dtype)
    y_tri = to_triton(y, device=device, dst_type=dtype)
    w_tri = to_triton(w, device=device, dst_type=dtype)
    z_tri = to_triton(np.zeros_like(x), device=device, dst_type=dtype)
    kernel[(1, )](z_tri, x_tri, y_tri, w_tri, SIZE=len(cases))

    z = to_numpy(z_tri)
    np.testing.assert_equal(z, expected)
    # assert_equal treats -0.0 and 0.0 as equal; NaN signs are unspecified.
    finite = ~np.isnan(expected)
    np.testing.assert_equal(np.signbit(z[finite]), np.signbit(expected[finite]))


@pytest.mark.interpreter
@pytest.mark.parametrize("expr", ["tl.math.fdiv(x, y)", "tl.math.div_rn(x, y)"])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_math_divide_op(expr, num_ctas, device):
    numpy_expr = "x / y"
    dtype = "float32"
    _test_binary(dtype, dtype, expr, numpy_expr, device=device, num_ctas=num_ctas)


@pytest.mark.interpreter
@pytest.mark.parametrize("approx", [False, True])
@pytest.mark.parametrize("reciprocal", [False, True])
@pytest.mark.parametrize("enable_fp_fusion", [False, True])
def test_fdiv_approx(approx, reciprocal, enable_fp_fusion, device):

    @triton.jit
    def kernel(X, Y, Z, APPROX: tl.constexpr, RECIPROCAL: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        x = 1.0 if RECIPROCAL else tl.load(X + offsets)
        y = tl.load(Y + offsets)
        tl.store(Z + offsets, tl.fdiv(x, y, approx=APPROX))

    rng = RandomState(0)
    # Keep inputs and results normal for both approximate backends.
    x = rng.uniform(0.5, 2, 128).astype(np.float32)
    x[::2] *= -1
    y = rng.uniform(0.5, 2, 128).astype(np.float32)
    y = np.ldexp(y, np.linspace(-125, 124, y.size).astype(np.int32))
    y[0], y[-1] = 2.0**-126, 2.0**126
    x[-1] = 1.0
    y[::2] *= -1
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)
    z_tri = to_triton(np.empty_like(x), device=device)
    with triton.knobs.language.scope():
        triton.knobs.language.allow_fp_fusion = True
        compiled = kernel[(1, )](x_tri, y_tri, z_tri, approx, reciprocal, x.size, enable_fp_fusion=enable_fp_fusion)
    expected = (np.float32(1.0) if reciprocal else x) / y
    # AMD's 2.5 ULP bound allows 3 ULP against a rounded reference.
    maxulp = 3 if approx and is_hip() else 2
    np.testing.assert_array_max_ulp(to_numpy(z_tri), expected, maxulp=maxulp)
    if is_cuda() and not is_interpreter():
        instruction = "rcp.approx.f32" if reciprocal else "div.approx.f32"
        assert (instruction if approx else "div.full.f32") in compiled.asm["ptx"]
    if approx and is_hip() and not is_interpreter():
        assert "llvm.amdgcn.fdiv.fast" in compiled.asm["llir"]


@pytest.mark.interpreter
@pytest.mark.parametrize("denominator", [3.0, -3.0, 2.0**-126, -(2.0**-126), 2.0**126, -(2.0**126)])
@pytest.mark.parametrize("ieee_rounding", [False, True])
def test_fdiv_constant_in_range(denominator, ieee_rounding, device):

    @triton.jit
    def kernel(X, Y, DENOMINATOR: tl.constexpr, IEEE: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        x = tl.load(X + offsets)
        if IEEE:
            y = tl.fdiv(x, DENOMINATOR, ieee_rounding=True)
        else:
            y = x / DENOMINATOR
        tl.store(Y + offsets, y)

    x = RandomState(0).uniform(-2, 2, 1024).astype(np.float32)
    x[:8] = [
        0.0, -0.0, np.inf, -np.inf, np.nan,
        np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny,
        np.nextafter(np.float32(0), np.float32(1))
    ]
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(np.empty_like(x), device=device)
    compiled = kernel[(1, )](x_tri, y_tri, denominator, ieee_rounding, x.size)
    expected = x / np.float32(denominator)
    maxulp = 0 if ieee_rounding else 2
    np.testing.assert_array_max_ulp(to_numpy(y_tri), expected, maxulp=maxulp)
    if not is_interpreter() and not ieee_rounding:
        if is_cuda():
            assert len(re.findall(r"tt\.approx_divf [^\n]* : f32", compiled.asm["ttgir"])) == 1
        else:
            assert "arith.divf" in compiled.asm["ttgir"]


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA division lowering")
def test_fdiv_constant_matches_div_full(device):

    @triton.jit
    def kernel(X, Z, DENOMINATOR: tl.constexpr, REFERENCE: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offsets).to(tl.float32, bitcast=True)
        y = tl.full((), DENOMINATOR, tl.float32)
        if REFERENCE:
            result = tl.inline_asm_elementwise("div.full.f32 $0, $1, $2;", "=f,f,f", [x, y], dtype=tl.float32,
                                               is_pure=True, pack=1)
        else:
            result = x / y
        tl.store(Z + offsets, result.to(tl.uint32, bitcast=True))

    rng = RandomState(0)
    # Sample the full FP32 encoding range, including subnormals and NaN payloads.
    x_bits = rng.randint(0, 2**32, size=2**16, dtype=np.uint32)
    x_bits[:16] = [
        0x00000000,
        0x80000000,
        0x00000001,
        0x80000001,
        0x007FFFFF,
        0x807FFFFF,
        0x00800000,
        0x80800000,
        0x7F7FFFFF,
        0xFF7FFFFF,
        0x7F800000,
        0xFF800000,
        0x7FC00000,
        0xFFC00000,
        0x7F800001,
        0xFF800001,
    ]
    # Positive FP32 encodings are ordered by value. Sample the rewrite's
    # denominator range [2**-126, 2**126], including both endpoints and signs.
    magnitudes = np.concatenate((
        rng.randint(0x00800000, 0x7E800001, size=16, dtype=np.uint32),
        np.array([0x00800000, 0x7E800000], dtype=np.uint32),
    ))
    denominators = np.concatenate((magnitudes, magnitudes | np.uint32(0x80000000)))
    x_tri = to_triton(x_bits, device=device)
    constant_bits = to_triton(np.empty_like(x_bits), device=device)
    reference_bits = to_triton(np.empty_like(x_bits), device=device)
    grid = (triton.cdiv(x_bits.size, 1024), )
    for denominator_bits in denominators.tolist():
        y_bits = np.array([denominator_bits], dtype=np.uint32)
        denominator = y_bits.view(np.float32).item()
        # Compare separate specializations against the original constant
        # div.full: PTXAS can use different reciprocals for runtime denominators.
        constant = kernel[grid](x_tri, constant_bits, denominator, False, BLOCK=1024)
        reference = kernel[grid](x_tri, reference_bits, denominator, True, BLOCK=1024)
        assert re.search(r"tt\.approx_divf [^\n]* : f32", constant.asm["ttgir"])
        assert "div.full.f32" in reference.asm["ptx"]
        np.testing.assert_array_equal(to_numpy(constant_bits), to_numpy(reference_bits),
                                      err_msg=f"denominator bits: 0x{denominator_bits:08x}")


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype, ieee_rounding, error", [
    ("float32", True, "approx and ieee_rounding cannot both be True"),
    ("float64", False, "approx division requires float32 operands"),
])
def test_fdiv_approx_invalid_mode(dtype, ieee_rounding, error, device):

    @triton.jit
    def kernel(X, IEEE: tl.constexpr):
        x = tl.load(X)
        tl.store(X, tl.fdiv(x, x, ieee_rounding=IEEE, approx=True))

    x = to_triton(np.ones(1, dtype=dtype), device=device)
    with pytest.raises((triton.CompilationError, InterpreterError), match=error):
        kernel[(1, )](x, ieee_rounding)


# -------------
# test precise math
# -------------
@pytest.mark.interpreter
@pytest.mark.parametrize("expr_prec, expr_ref",
                         [('tl.math.sqrt_rn(x)', 'tl.math.sqrt(x.to(tl.float64)).to(tl.float32)'),
                          ('tl.math.div_rn(x,y)', '(x.to(tl.float64) / y.to(tl.float64)).to(tl.float32)')])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_precise_math(expr_prec, expr_ref, num_ctas, device):

    @triton.jit
    def kernel(X, Y, OUT, OUT_REF, BLOCK: tl.constexpr):
        x = tl.load(X + tl.arange(0, BLOCK))
        y = tl.load(Y + tl.arange(0, BLOCK))
        prec = PREC_CALC
        ref = REF_CALC
        tl.store(OUT + tl.arange(0, BLOCK), prec)
        tl.store(OUT_REF + tl.arange(0, BLOCK), ref)

    shape = (128, )
    out = torch.zeros(shape, dtype=torch.float32, device=device)
    out_ref = torch.zeros(shape, dtype=torch.float32, device=device)

    x = torch.randn(shape, dtype=torch.float32, device=device)
    y = torch.randn(shape, dtype=torch.float32, device=device)

    if (expr_prec.count('sqrt') > 0):
        x = torch.abs(x)

    if (expr_prec.count('div') > 0):
        y += 1e-6

    kernel = patch_kernel(kernel, {'PREC_CALC': expr_prec, 'REF_CALC': expr_ref})

    kernel[(1, )](x, y, out, out_ref, BLOCK=shape[0], num_ctas=num_ctas)
    assert torch.all(out == out_ref)  # bitwise exact


@pytest.mark.interpreter
@pytest.mark.parametrize("enable_fp_fusion", [False, True])
def test_sqrt_rn_special_values(enable_fp_fusion, device):

    @triton.jit
    def kernel(X, Y, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        x = tl.load(X + offsets)
        tl.store(Y + offsets, tl.sqrt_rn(x))

    finfo = np.finfo(np.float32)
    min_subnormal = np.nextafter(np.float32(0), np.float32(1))
    x = np.array([
        0.0, -0.0, min_subnormal,
        np.nextafter(finfo.tiny, np.float32(0)), finfo.tiny, 0.25, 1.0, 2.0, 4.0, finfo.max, np.inf, -np.inf, -1.0,
        np.nan, -min_subnormal, -finfo.tiny
    ], dtype=np.float32)
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(np.empty_like(x), device=device)
    with triton.knobs.language.scope():
        triton.knobs.language.allow_fp_fusion = True
        kernel[(1, )](x_tri, y_tri, x.size, enable_fp_fusion=enable_fp_fusion)
    with np.errstate(invalid="ignore"):
        expected = np.sqrt(x.astype(np.float64)).astype(np.float32)
    actual = to_numpy(y_tri)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[valid].view(np.uint32), expected[valid].view(np.uint32))


@pytest.mark.interpreter
def test_fdiv_ieee_rounding(device):

    @triton.jit
    def kernel(X, Y, OUT_IEEE, OUT_RN, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        x = tl.load(X + offs)
        y = tl.load(Y + offs)
        ieee = tl.math.fdiv(x, y, ieee_rounding=True)
        rn = tl.math.div_rn(x, y)
        tl.store(OUT_IEEE + offs, ieee)
        tl.store(OUT_RN + offs, rn)

    shape = (128, )
    x = torch.randn(shape, dtype=torch.float32, device=device)
    y = torch.randn(shape, dtype=torch.float32, device=device) + 1e-6
    out_ieee = torch.zeros(shape, dtype=torch.float32, device=device)
    out_rn = torch.zeros(shape, dtype=torch.float32, device=device)

    kernel[(1, )](x, y, out_ieee, out_rn, BLOCK=shape[0], num_ctas=1)
    assert torch.all(out_ieee == out_rn)  # bitwise exact


# ----------------
# test abs
# ----------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x", [(dtype_x) for dtype_x in dtypes_with_bfloat16])
def test_abs(dtype_x, device):
    _test_unary(dtype_x, 'tl.abs(x)', 'np.abs(x) ', device=device)


@pytest.mark.interpreter
@pytest.mark.parametrize("in_dtype",
                         [tl.float8e4b15, tl.float8e4nv, tl.float8e5, tl.float8e4b8, tl.float8e5b16, tl.float8e8m0fnu])
def test_abs_fp8(in_dtype, device):
    if is_interpreter() and in_dtype == tl.float8e8m0fnu:
        pytest.skip("float8e8m0fnu not supported in the interpreter")
    elif is_hip() and in_dtype == tl.float8e4b15:
        pytest.skip('float8e4b15 not supported on HIP.')
    elif is_cuda():
        cc = torch.cuda.get_device_capability()
        if in_dtype == tl.float8e4b15 and cc >= (9, 0):
            pytest.skip("float8e4b15 not supported on CUDA >= 9.0")
        if in_dtype == tl.float8e4nv and cc < (8, 9):
            pytest.skip("float8e4nv not supported on CUDA < 8.9")
        if in_dtype in (tl.float8e4b8, tl.float8e5b16):
            pytest.skip("float8e4b8/float8e5b16 not supported on CUDA")

    @triton.jit
    def abs_kernel(X, Z, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        x = tl.load(X + off)
        z = tl.abs(x)
        tl.store(Z + off, z)

    f8_tensor = torch.tensor(range(-128, 128), dtype=torch.int8, device=device)
    f8 = triton.reinterpret(f8_tensor, in_dtype)
    n_elements = f8_tensor.numel()
    out_f8 = torch.empty_like(f8_tensor)
    abs_kernel[(1, )](f8, triton.reinterpret(out_f8, in_dtype), n_elements)

    expected = f8_tensor if in_dtype == tl.float8e8m0fnu else f8_tensor & 0x7f
    if in_dtype in (tl.float8e4b8, tl.float8e5b16):
        # The FNUZ encoding for NaN is 0x80 (-128 as int8).
        expected[f8_tensor == -128] = -128
    torch.testing.assert_close(out_f8, expected)


# ----------------
# test passing shapes as individual params rather than tuples
# ----------------


@pytest.mark.interpreter
def test_shapes_as_params(device):

    @triton.jit
    def kernel():
        a = tl.arange(0, 32).expand_dims(-1).broadcast_to(32, 32)
        tl.static_assert(a.shape == [tl.constexpr(32), tl.constexpr(32)])

        a = tl.arange(0, 32).reshape(4, 8).permute(1, 0)
        tl.static_assert(a.shape == [tl.constexpr(8), tl.constexpr(4)])

        a = tl.arange(0, 32).reshape(4, 8).trans()
        tl.static_assert(a.shape == [tl.constexpr(8), tl.constexpr(4)])

        a = tl.arange(0, 32).reshape(4, 8).reshape(32)
        tl.static_assert(a.shape == [tl.constexpr(32)])

        a = tl.arange(0, 64).reshape(2, 4, 8).trans(2, 1, 0)
        tl.static_assert(a.shape == [tl.constexpr(8), tl.constexpr(4), tl.constexpr(2)])

        a = tl.arange(0, 64).reshape(2, 4, 8).trans((2, 1, 0))
        tl.static_assert(a.shape == [tl.constexpr(8), tl.constexpr(4), tl.constexpr(2)])

        a = tl.reshape(tl.arange(0, 64), 2, 4, 8, can_reorder=True)
        tl.static_assert(a.shape == [tl.constexpr(2), tl.constexpr(4), tl.constexpr(8)])

    kernel[(1, )]()


# ----------------
# test transpose
# ----------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x", [(dtype_x) for dtype_x in dtypes_with_bfloat16])
def test_transpose(dtype_x, device):
    check_type_supported(dtype_x, device)
    SIZE = 128

    @triton.jit
    def kernel(Z, X, SIZE: tl.constexpr):
        off = tl.arange(0, SIZE)
        off2d = off[None, :] + (tl.arange(0, 2) * SIZE)[:, None]
        x = tl.load(X + off2d)
        z = x.T
        tl.store(Z + off2d.T, z)

    x = numpy_random([SIZE, 2], dtype_str=dtype_x)
    z_ref = x.T
    x_tri = to_triton(x, device=device, dst_type=dtype_x)
    z_tri = to_triton(np.empty_like(z_ref), device=device, dst_type=dtype_x)
    kernel[(1, )](z_tri, x_tri, SIZE=SIZE)
    np.testing.assert_allclose(z_ref, to_numpy(z_tri))


# ----------------
# test indexing
# ----------------


def make_ptr_str(name, shape):
    rank = len(shape)
    offsets = []
    stride = 1
    for i in reversed(range(rank)):
        idx = ', '.join([':' if ii == i else 'None' for ii in range(rank)])
        offsets += [f'tl.arange(0, {shape[i]})[{idx}]*{stride}']
        stride *= shape[i]
    return f"{name} + {' + '.join(offsets)}"


# TODO: handle `%4 = ttg.convert_layout %3 : tensor<32xi32, #blocked0> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>``
@pytest.mark.parametrize("expr, dtype_str", [(f'x[{s}]', d)
                                             for s in ['None, :', ':, None', 'None, :, :', ':, :, None']
                                             for d in ['int32', 'uint32', 'uint16']])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_index1d(expr, dtype_str, num_ctas, device):
    rank_x = expr.count(':')
    rank_y = expr.count(',') + 1
    shape_x = [32 for _ in range(rank_x)]
    shape_z = [32 for _ in range(rank_y)]
    shape_z_rank_mismatch = [32 for _ in range(rank_y - 1)]
    shape_z_dim_mismatch = [64 for _ in range(rank_y)]

    # Triton kernel
    @triton.jit
    def kernel(Z, X, SIZE: tl.constexpr):
        m = tl.arange(0, SIZE)
        n = tl.arange(0, SIZE)
        x = tl.load(X_PTR_EXPR)
        z = GENERATE_TEST_HERE
        tl.store(Z_PTR_EXPR, z)

    def generate_kernel(shape_x, shape_z):
        to_replace = {
            'X_PTR_EXPR': make_ptr_str('X', shape_x),
            'Z_PTR_EXPR': make_ptr_str('Z', shape_z),
            'GENERATE_TEST_HERE': expr,
        }
        return patch_kernel(kernel, to_replace)

    kernel_match = generate_kernel(shape_x, shape_z)
    kernel_dim_mismatch = generate_kernel(shape_x, shape_z_dim_mismatch)
    kernel_rank_mismatch = generate_kernel(shape_x, shape_z_rank_mismatch)

    # torch result
    x = numpy_random(shape_x, dtype_str=dtype_str)
    y = np.zeros(shape_z, dtype=getattr(np, dtype_str))
    z_ref = eval(expr) + y
    # triton result
    z_tri = to_triton(np.empty_like(z_ref), device=device)
    x_tri = to_triton(x, device=device)
    kernel_match[(1, )](z_tri, x_tri, num_warps=1, SIZE=shape_x[0])
    # compare
    assert (z_ref == to_numpy(z_tri)).all()

    def catch_compilation_error(kernel):
        try:
            kernel[(1, )](z_tri, x_tri, num_warps=1, SIZE=shape_x[0], num_ctas=num_ctas)
        except triton.CompilationError as e:
            np.testing.assert_(True)
        except BaseException:
            np.testing.assert_(False)

    catch_compilation_error(kernel_dim_mismatch)
    catch_compilation_error(kernel_rank_mismatch)


@triton.jit(noinline=True)
def noinline_simple_fn(x, y, Z):
    z = x + y
    tl.store(Z, z)


@triton.jit(noinline=True)
def noinline_call_graph_fn1(x):
    return x + 1


@triton.jit(noinline=True)
def noinline_call_graph_fn2(y):
    return y + 2


@triton.jit(noinline=True)
def noinline_call_graph_fn(x, y, Z):
    t0 = noinline_call_graph_fn1(x)
    t1 = noinline_call_graph_fn2(y)
    z = t0 + t1
    tl.store(Z, z)


@triton.jit(noinline=True)
def noinline_shared_fn(x, y, Z):
    offs = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
    z = tl.load(Z + offs)
    z = tl.dot(z, z) + x + y
    tl.store(Z + offs, z)


@triton.jit(noinline=True)
def noinline_dynamic_fn(x, y, Z):
    if x >= 1:
        x = noinline_call_graph_fn1(x)
    else:
        x = noinline_call_graph_fn2(x)
    if y >= 2:
        y = noinline_call_graph_fn2(y)
    else:
        y = noinline_call_graph_fn1(y)
    z = x + y
    tl.store(Z, z)


@triton.jit(noinline=True)
def noinline_call_multi_values_fn(x, y):
    return x + 1, y + 2


@triton.jit(noinline=True)
def noinline_multi_values_fn(x, y, Z):
    x, y = noinline_call_multi_values_fn(x, y)
    z = x + y
    tl.store(Z, z)


@pytest.mark.interpreter
@pytest.mark.parametrize("mode", ["simple", "call_graph", "shared", "dynamic", "multi_values"])
def test_noinline(mode, device):

    @triton.jit
    def kernel(X, Y, Z):
        x = tl.load(X)
        y = tl.load(Y)
        GENERATE_TEST_HERE(x, y, Z)

    func_name = f'noinline_{mode}_fn'
    kernel = patch_kernel(kernel, {'GENERATE_TEST_HERE': func_name})
    x = torch.tensor([1.0], device=device, dtype=torch.float32)
    y = torch.tensor([2.0], device=device, dtype=torch.float32)
    if mode == "shared":
        z = torch.ones((16, 16), device=device, dtype=torch.float32)
    else:
        z = torch.tensor([0.0], device=device, dtype=torch.float32)
    kernel[(1, )](x, y, z, num_warps=1)
    if mode == "simple":
        assert torch.equal(z, x + y)
    elif mode == "call_graph" or mode == "dynamic" or mode == "multi_values":
        assert torch.equal(z, x + 1 + y + 2)
    elif mode == "shared":
        ref = torch.full((16, 16), 16, device=device, dtype=torch.float32)
        assert torch.equal(z, ref + x + y)


@triton.jit(noinline=True)
def noinline_load_block_fn(ptr, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    return tl.load(ptr + offsets)


def test_noinline_returns_tensor(device):

    @triton.jit
    def kernel(X, Y, Z, BLOCK_SIZE: tl.constexpr):
        x = noinline_load_block_fn(X, BLOCK_SIZE)
        y = noinline_load_block_fn(Y, BLOCK_SIZE)
        offsets = tl.arange(0, BLOCK_SIZE)
        tl.store(Z + offsets, x + y)

    BLOCK_SIZE = 128
    torch.manual_seed(0)
    x = torch.randn(BLOCK_SIZE, device=device, dtype=torch.float32)
    y = torch.randn(BLOCK_SIZE, device=device, dtype=torch.float32)
    z = torch.empty_like(x)
    kernel[(1, )](x, y, z, BLOCK_SIZE=BLOCK_SIZE, num_warps=1)
    assert torch.equal(z, x + y)


# ---------------
# test atomics
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", [
    torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.float16, torch.float32,
    torch.float64
])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_atomic_load_store(dtype, scalar, ordered, device):

    @triton.jit
    def kernel(src, dst, N: tl.constexpr, SCALAR: tl.constexpr, ORDERED: tl.constexpr):
        if SCALAR:
            offsets = 1
            mask = True
        else:
            offsets = tl.arange(0, 512)
            mask = (offsets < N) & (offsets % 2 == 1)
        value = tl.atomic_load(src + offsets, mask=mask, sem="acquire" if ORDERED else "relaxed")
        tl.static_assert(value.dtype == src.dtype.element_ty)
        tl.atomic_store(dst + offsets, value, mask=mask, sem="release" if ORDERED else "relaxed")

    src = torch.arange(257, dtype=torch.int32, device=device)
    if dtype == torch.bool:
        src = (src // 2) % 2
    src = src.to(dtype)
    dst = torch.full_like(src, True if dtype == torch.bool else 42)
    expected = dst.clone()
    if scalar:
        expected[1] = src[1]
    else:
        expected[1::2] = src[1::2]

    compiled = kernel[(1, )](src, dst, src.numel(), scalar, ordered)

    torch.testing.assert_close(dst, expected)
    if dtype == torch.bool:
        assert torch.all(dst.view(torch.uint8) <= 1)
    if is_cuda():
        ptx = compiled.asm["ptx"]
        bit_width = dtype.itemsize * 8
        assert f"ld.relaxed.gpu.global.b{bit_width}" in ptx
        assert f"st.relaxed.gpu.global.b{bit_width}" in ptx
        if torch.cuda.get_device_capability()[0] >= 9:
            assert ptx.count("fence.acquire.gpu;") == ordered
            assert ptx.count("fence.release.gpu;") == ordered
        else:
            assert ptx.count("fence.acq_rel.gpu;") == 2 * ordered


@pytest.mark.skipif(not is_cuda(), reason="Requires CUDA PTX")
@pytest.mark.parametrize("dtype", [torch.int8, torch.float16, torch.int32, torch.int64])
@pytest.mark.parametrize("mask_group", [0, 2, 16])
def test_atomic_load_store_coalesced(dtype, mask_group, device):

    @triton.jit
    def kernel(src, dst, MASK_GROUP: tl.constexpr):
        offsets = tl.arange(0, 2048)
        if MASK_GROUP:
            mask = offsets // MASK_GROUP % 2 == 0
        else:
            mask = None
        value = tl.atomic_load(src + offsets, mask=mask, sem="acquire")
        tl.atomic_store(dst + offsets, value, mask=mask, sem="release")

    src = (torch.arange(2048, device=device) % 127 - 63).to(dtype)
    dst = torch.full_like(src, -1)
    offsets = torch.arange(2048, device=device)
    mask = offsets // mask_group % 2 == 0 if mask_group else torch.ones_like(offsets, dtype=torch.bool)
    expected = torch.where(mask, src, dst)

    compiled = kernel[(1, )](src, dst, mask_group)

    assert torch.equal(dst, expected)
    bit_width = dtype.itemsize * 8
    vec = 128 // bit_width
    if mask_group:
        vec = min(vec, mask_group)
    word_bits = max(bit_width, min(32, vec * bit_width))
    words = vec * bit_width // word_bits
    suffix = f".v{words}" if words > 1 else ""
    assert f"ld.relaxed.gpu.global{suffix}.b{word_bits}" in compiled.asm["ptx"]
    assert f"st.relaxed.gpu.global{suffix}.b{word_bits}" in compiled.asm["ptx"]


@pytest.mark.interpreter
@pytest.mark.parametrize("sem", ["relaxed", "acquire"])
@pytest.mark.parametrize("scope", ["cta", "gpu", "sys"])
@pytest.mark.parametrize("dtype, bit_width", [(torch.int16, 16), (torch.int32, 32), (torch.int64, 64)])
def test_atomic_poll(dtype, bit_width, sem, scope, device):

    @triton.jit
    def kernel(flag, out, expected_value, SEM: tl.constexpr, SCOPE: tl.constexpr):
        tl.atomic_poll(flag, expected_value, sem=SEM, scope=SCOPE)
        tl.store(out, 1)

    flag = torch.ones(1, dtype=dtype, device=device)
    out = torch.zeros_like(flag)
    compiled = kernel[(1, )](flag, out, 1, SEM=sem, SCOPE=scope, num_warps=4)

    assert out.item() == 1
    if is_cuda():
        ptx = compiled.asm["ptx"]
        # Loop unswitching can duplicate the load with a false predicate.
        assert f"ld.relaxed.{scope}.global.b{bit_width}" in ptx
        fence_sem = "acq_rel" if torch.cuda.get_device_capability()[0] < 9 else "acquire"
        assert ptx.count(f"fence.{fence_sem}.{scope};") == (sem == "acquire")
        assert "%globaltimer" not in ptx


@pytest.mark.interpreter
@pytest.mark.parametrize("block_size", [1, 16, 128, 512])
@pytest.mark.parametrize("timeout", [None, 0])
def test_atomic_poll_tensor_results(block_size, timeout, device):

    @triton.jit
    def kernel(flags, out, BLOCK: tl.constexpr, TIMEOUT: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        matched = tl.atomic_poll(flags + offsets, offsets + 1, timeout_ns=TIMEOUT)
        tl.store(out + offsets, matched)

    expected = torch.arange(1, block_size + 1, dtype=torch.int32, device=device)
    flags = expected.clone()
    if timeout is not None:
        flags[::2] = 0
    out = torch.empty(block_size, dtype=torch.bool, device=device)
    kernel[(1, )](flags, out, block_size, timeout, num_warps=4)
    assert torch.equal(out, flags == expected)


def test_atomic_poll_no_timeout_uses_no_shared_memory(device):

    @triton.jit
    def kernel(flag, out):
        matched = tl.atomic_poll(flag, 1)
        tl.store(out, matched)

    flag = torch.ones(1, dtype=torch.int32, device=device)
    out = torch.empty(1, dtype=torch.bool, device=device)
    compiled = kernel[(1, )](flag, out, num_warps=4)

    assert out.item()
    assert compiled.metadata.shared == 0


@pytest.mark.interpreter
@pytest.mark.parametrize("initial_value, expected", [(1, True), (0, False)])
@pytest.mark.parametrize("num_warps", [1, 4])
def test_atomic_poll_timeout(initial_value, expected, num_warps, device):

    @triton.jit
    def kernel(flag, out, timeout_ns):
        matched = tl.atomic_poll(flag, 1, timeout_ns=timeout_ns)
        tl.store(out, matched)

    flag = torch.full((1, ), initial_value, dtype=torch.int32, device=device)
    out = torch.empty(1, dtype=torch.bool, device=device)
    compiled = kernel[(1, )](flag, out, 0, num_warps=num_warps)

    assert out.item() == expected
    if is_cuda():
        ptx = compiled.asm["ptx"]
        assert "ld.relaxed.gpu.global.b32" in ptx
        fence_sem = "acq_rel" if torch.cuda.get_device_capability()[0] < 9 else "acquire"
        assert ptx.count(f"fence.{fence_sem}.gpu;") == 1
        assert ptx.count("%globaltimer") == 2
        assert count_ptx_loop_instructions(ptx, "shfl.sync.idx") == 2
        assert_no_collectives_in_ptx_loop(ptx, allow_shuffle=True)


@pytest.mark.skipif(not is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("num_warps, num_ctas", [(4, 1), (1, 2)])
def test_atomic_poll_waits_for_remote_cta(num_warps, num_ctas, device):
    skip_if_unsupported_cluster_size(num_ctas)

    @triton.jit
    def kernel(flag, payload, out):
        if tl.program_id(0) == 0:
            tl.atomic_poll(flag, 1, sem="acquire", scope="gpu")
            tl.store(out, tl.load(payload))
        else:
            tl.store(payload, 42)
            tl.atomic_xchg(flag, 1, sem="release", scope="gpu")

    flag = torch.zeros(1, dtype=torch.int32, device=device)
    payload = torch.zeros_like(flag)
    out = torch.zeros_like(flag)
    kernel[(2, )](flag, payload, out, num_warps=num_warps, num_ctas=num_ctas)

    assert flag.item() == 1
    assert out.item() == 42


@pytest.mark.interpreter
@pytest.mark.parametrize(
    "op, dtype_x_str, mode, sem",
    list(
        itertools.chain.from_iterable([[
            ('add', 'bfloat16', mode, sem),
            ('add', 'float16', mode, sem),
            ('add', 'uint32', mode, sem),
            ('add', 'int32', mode, sem),
            ('add', 'float32', mode, sem),
            ('add', 'uint64', mode, sem),
            ('add', 'int64', mode, sem),
            ('add', 'float64', mode, sem),
            ('max', 'uint32', mode, sem),
            ('max', 'int32', mode, sem),
            ('max', 'float32', mode, sem),
            ('max', 'uint64', mode, sem),
            ('max', 'int64', mode, sem),
            ('max', 'float64', mode, sem),
            ('min', 'uint32', mode, sem),
            ('min', 'int32', mode, sem),
            ('min', 'float32', mode, sem),
            ('min', 'uint64', mode, sem),
            ('min', 'int64', mode, sem),
            ('min', 'float64', mode, sem),
        ]
                                       for mode in ['all_neg', 'all_pos', 'min_neg', 'max_pos']
                                       for sem in [None, 'acquire', 'release', 'acq_rel', 'relaxed']])))
def test_atomic_rmw(op, dtype_x_str, mode, sem, device):
    check_type_supported(dtype_x_str, device)
    if is_interpreter():
        if dtype_x_str == 'float16' or dtype_x_str == 'bfloat16':
            pytest.skip("Only test atomic bfloat16/float16 ops on GPU")
    if "uint" in dtype_x_str and mode in ["min_neg", "all_neg"]:
        pytest.skip("uint cannot be negative")

    n_programs = 5

    # triton kernel
    @triton.jit
    def kernel(X, Z, Old):
        pid = tl.program_id(0)
        x = tl.load(X + pid)
        old = GENERATE_TEST_HERE
        tl.static_assert(old.dtype == x.dtype)
        tl.store(Old + pid, old)

    sem_arg = sem if sem is None else f'"{sem}"'
    kernel = patch_kernel(kernel, {'GENERATE_TEST_HERE': f'tl.atomic_{op}(Z, x, sem={sem_arg})'})
    numpy_op = {'add': np.sum, 'max': np.max, 'min': np.min}[op]
    max_neutral = float('-inf') if dtype_x_str in float_dtypes_with_bfloat16 else np.iinfo(getattr(np, dtype_x_str)).min
    min_neutral = float('inf') if dtype_x_str in float_dtypes_with_bfloat16 else np.iinfo(getattr(np, dtype_x_str)).max
    neutral = {'add': 0, 'max': max_neutral, 'min': min_neutral}[op]

    # triton result
    rs = RandomState(17)
    dst_type = 'bfloat16' if (dtype_x_str == 'bfloat16') else None
    dtype_x_str = 'float32' if (dtype_x_str == 'bfloat16') else dtype_x_str
    x = np.array([2**i for i in range(n_programs)], dtype=getattr(np, dtype_x_str))
    if mode == 'all_neg':
        x = -np.abs(x)
    if mode == 'all_pos':
        x = np.abs(x)
    if mode == 'min_neg':
        idx = rs.randint(n_programs, size=(1, )).item()
        x[idx] = -np.max(np.abs(x)) - 1
    if mode == 'max_pos':
        idx = rs.randint(n_programs, size=(1, )).item()
        x[idx] = np.max(np.abs(x)) + 1
    x_tri = to_triton(x, device=device, dst_type=dst_type)

    z_tri = to_triton(np.array([neutral], dtype=getattr(np, dtype_x_str)), device=device, dst_type=dst_type)
    old_tri = to_triton(np.empty_like(x), device=device, dst_type=dst_type)
    h = kernel[(n_programs, )](x_tri, z_tri, old_tri)
    # torch result
    if dst_type == 'bfloat16':
        z_ref = numpy_op(x).astype(getattr(np, dtype_x_str))
        # trunc mantissa for a fair comparison of accuracy
        z_ref = (z_ref.view('uint32') & np.uint32(0xffff0000)).view('float32')
    else:
        z_ref = numpy_op(x).astype(getattr(np, dtype_x_str))
    # compare
    exact = op not in ['add']
    if exact:
        assert z_ref.item() == to_numpy(z_tri).item()
    else:
        np.testing.assert_allclose(z_ref, to_numpy(z_tri), rtol=0.01)
    sem_str = "acq_rel" if sem is None else sem
    if not is_cuda():
        return

    # atom.add.bf16 is unsupported prior to Hopper so instead we generate an
    # atom.cas add loop on Ampere and prior
    if dst_type == 'bfloat16' and torch.cuda.get_device_capability()[0] < 9:
        assert "atom.relaxed.gpu.global.cas" in h.asm["ptx"]
        if sem_str != "relaxed":
            assert "fence.acq_rel.gpu" in h.asm["ptx"]
        return

    ptx = h.asm["ptx"]
    assert f"atom.global.gpu.{sem_str}." in ptx or f"atom.{sem_str}.gpu.global." in ptx


@pytest.mark.interpreter
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_atomic_rmw_predicate(num_ctas, device):

    @triton.jit
    def kernel(X):
        val = tl.program_id(0)
        if val < 64:
            tl.atomic_max(X, val)

    x = torch.zeros((1, ), device=device, dtype=torch.int32)
    kernel[(4096, )](x, num_ctas=num_ctas)
    assert x.item() == 63


@pytest.mark.interpreter
@pytest.mark.parametrize("shape, axis, num_ctas, dtype_x_str, check_return_val",
                         [(shape, axis, num_ctas, dtype_x_str, check_return_val)
                          for shape in [(2, 2), (2, 8), (8, 2), (8, 8), (32, 32), (64, 64), (128, 128)]
                          for axis in [0, 1]
                          for num_ctas in num_ctas_list
                          for dtype_x_str in ['bfloat16', 'float16', 'float32', 'uint64', 'int64', 'float64']
                          for check_return_val in ([True, False] if is_hip() else [True])])
def test_tensor_atomic_rmw(shape, axis, num_ctas, dtype_x_str, check_return_val, device):
    check_type_supported(dtype_x_str, device)
    shape0, shape1 = shape
    # triton kernel

    @triton.jit
    def kernel(Z, X, OLD, AXIS: tl.constexpr, SHAPE0: tl.constexpr, SHAPE1: tl.constexpr, DTYPE: tl.constexpr,
               RETURN_VAL: tl.constexpr):
        off0 = tl.arange(0, SHAPE0)
        off1 = tl.arange(0, SHAPE1)
        x = tl.load(X + off0[:, None] * SHAPE1 + off1[None, :])

        if DTYPE == tl.float16 or DTYPE == tl.bfloat16:
            # sum can have bad numerics when accumulating in float16.
            # if we're dealing with float16, do the sum in float32.
            x = x.to(tl.float32)

        z = tl.sum(x, axis=AXIS)

        if DTYPE == tl.float16 or DTYPE == tl.bfloat16:
            z = z.to(DTYPE)

        if AXIS == 1:
            old = tl.atomic_add(Z + off0, z)
            if RETURN_VAL:
                tl.store(OLD + off0, old)
        else:
            old = tl.atomic_add(Z + off1, z)
            if RETURN_VAL:
                tl.store(OLD + off1, old)

    rs = RandomState(17)
    x = numpy_random((shape0, shape1), dtype_str=dtype_x_str, rs=rs)
    z_shape = (shape0, ) if axis == 1 else (shape1, )
    z = numpy_random(z_shape, dtype_str=dtype_x_str, rs=rs)
    old = np.zeros(z_shape, dtype=z.dtype)
    # reference results
    if x.dtype == np.float16:
        # do the sum in float32 to reduce numerical variation
        z_ref = z + np.sum(x.astype(np.float32), axis=axis, keepdims=False).astype(x.dtype)
    else:
        z_ref = z + np.sum(x, axis=axis, keepdims=False)
    old_ref = np.copy(z)
    # triton result
    x_tri = to_triton(x, device=device, dst_type=dtype_x_str)
    z_tri = to_triton(z, device=device, dst_type=dtype_x_str)
    old_tri = to_triton(old, device=device, dst_type=dtype_x_str)

    def torch_to_triton_dtype(t):
        if t == torch.bfloat16:
            return tl.bfloat16
        if t == torch.float16:
            return tl.float16
        return None

    kernel[(1, )](z_tri, x_tri, old_tri, axis, shape0, shape1, torch_to_triton_dtype(x_tri.dtype), check_return_val,
                  num_ctas=num_ctas)

    if dtype_x_str == 'bfloat16':
        # trunc mantissa for a fair comparison of accuracy
        z_ref = (z_ref.view('uint32') & np.uint32(0xffff0000)).view('float32')
        old_ref = (old_ref.view('uint32') & np.uint32(0xffff0000)).view('float32')
        # mantissa trunc is not enough, bump up the relative tolerance as well
        np.testing.assert_allclose(z_ref, to_numpy(z_tri), rtol=0.5)
        # check return vals, but use assert_allclose for bf16
        if check_return_val:
            np.testing.assert_allclose(old_ref, to_numpy(old_tri), rtol=0.5)
        return

    np.testing.assert_allclose(z_ref, to_numpy(z_tri), rtol=1e-4)
    if check_return_val:
        np.testing.assert_equal(old_ref, to_numpy(old_tri))


@pytest.mark.interpreter
@pytest.mark.parametrize("size, num_ctas, dtype_x_str", [(size, num_ctas, dtype_x_str)
                                                         for size in [2, 4, 8, 32, 64, 128]
                                                         for num_ctas in num_ctas_list
                                                         for dtype_x_str in ['bfloat16', 'float16', 'float32']])
def test_tensor_atomic_add_non_exclusive_offset(size, num_ctas, dtype_x_str, device):
    check_type_supported(dtype_x_str, device)

    @triton.jit
    def kernel(X, val, NUM: tl.constexpr):
        off = tl.arange(0, NUM)
        offset = off[:, None] * NUM + off[None, :]
        val = tl.load(val + offset)
        tl.atomic_add(X + offset // 2, val)

    shape = (size // 2, size)
    dtype = getattr(torch, dtype_x_str)
    x = torch.zeros(shape, dtype=dtype, device=device)
    val = torch.randn((size**2), dtype=dtype, device=device)
    kernel[(1, )](x, val, size, num_warps=1, num_ctas=num_ctas)
    ref = val[0::2] + val[1::2]
    torch.testing.assert_close(ref, x.reshape(math.prod(shape)))


@pytest.mark.interpreter
@pytest.mark.parametrize("size, num_ctas, dtype_x_str", [(size, num_ctas, dtype_x_str)
                                                         for size in [2, 4, 8, 32, 64, 128]
                                                         for num_ctas in num_ctas_list
                                                         for dtype_x_str in ['bfloat16', 'float16', 'float32']])
def test_tensor_atomic_add_shift_1(size, num_ctas, dtype_x_str, device):
    check_type_supported(dtype_x_str, device)

    @triton.jit
    def kernel(X, val, NUM: tl.constexpr):
        off_x = tl.arange(0, 2)
        off_y = tl.arange(0, NUM)
        off_in = off_x[:, None] * NUM + off_y[None, :]
        off_out = off_x[:, None] + off_y[None, :]

        val = tl.load(val + off_in)
        tl.atomic_add(X + off_out, val)

    s = (2, size)
    dtype = getattr(torch, dtype_x_str)
    x = torch.zeros(s, dtype=dtype, device=device)
    ref = torch.flatten(x)
    val = torch.randn(s, dtype=dtype, device=device)
    kernel[(1, )](x, val, size, num_warps=1, num_ctas=num_ctas)
    val = torch.flatten(val)
    ref[0:size] = val[0:size]
    ref[1:size + 1] += val[size:2 * size]
    torch.testing.assert_close(ref, torch.flatten(x))


@pytest.mark.interpreter
@pytest.mark.parametrize("shape, idx_order, mask_step, num_ctas, dtype_x_str",
                         [(shape, idx_order, mask_step, num_ctas, dtype_x_str)
                          for shape in [(2, 2), (4, 4), (5, 5), (6, 6), (8, 8)]
                          for idx_order in ['increase', 'decrease', 'random_no_duplication', 'random']
                          for mask_step in range(1, 5)
                          for num_ctas in num_ctas_list
                          for dtype_x_str in ['bfloat16', 'float16', 'float32']])
def test_tensor_atomic_add_access_patterns(shape, idx_order, mask_step, num_ctas, dtype_x_str, device):
    check_type_supported(dtype_x_str, device)
    if is_interpreter():
        pytest.skip("not supported in the interpreter")

    @triton.jit
    def kernel(in_ptr, idx_ptr, out_ptr, shape0, shape1, mask_step, XBLOCK: tl.constexpr):
        xoffset = tl.program_id(0) * XBLOCK
        x_idx = xoffset + tl.arange(0, XBLOCK)[:]
        mask = x_idx < shape0 * shape1
        mask = mask & (x_idx % mask_step != 0)
        idx_base = shape1 * (x_idx // shape1)
        idx_offset = tl.load(idx_ptr + x_idx, mask)
        in_elem = tl.load(in_ptr + x_idx, mask)
        tl.atomic_add(out_ptr + (idx_offset + idx_base), in_elem, mask, sem='relaxed')

    shape0, shape1 = shape
    idx_row = torch.arange(0, shape1, device=device)
    if idx_order == 'increase':
        idx = torch.stack([idx_row.repeat_interleave(i + 1)[:shape1] for i in range(shape0)])
    if idx_order == 'decrease':
        idx = torch.stack([idx_row.flip(0).repeat_interleave(i + 1)[:shape1] for i in range(shape0)])
    if idx_order == 'random_no_duplication':
        idx = torch.stack([torch.randperm(shape1, device=device) for _ in idx_row])
    if idx_order == 'random':
        idx = torch.randint(0, shape1, size=(shape0, shape1), device=device)

    dtype = getattr(torch, dtype_x_str)
    val = torch.randn((shape0, shape1), dtype=dtype, device=device)
    dst = torch.randn((shape0, shape1), dtype=dtype, device=device)

    dst_ref = dst.clone()

    cnt = 0
    for i, row in enumerate(idx):
        for j, elem in enumerate(row):
            if cnt % mask_step != 0:
                dst_ref[i][elem] += val[i][j]
            cnt += 1

    kernel[(1, )](val, idx, dst, shape0, shape1, mask_step, 64, num_ctas=num_ctas)

    if dtype_x_str == 'bfloat16':
        torch.testing.assert_close(dst_ref, dst, rtol=0.1, atol=0.1)
        return

    np.testing.assert_allclose(to_numpy(dst_ref), to_numpy(dst), atol=1e-2)


@pytest.mark.interpreter
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_tensor_atomic_rmw_block(num_ctas, device):
    shape = (8, 8)

    @triton.jit
    def kernel(X, SHAPE0: tl.constexpr, SHAPE1: tl.constexpr):
        off0 = tl.arange(0, SHAPE0)
        off1 = tl.arange(0, SHAPE1)
        offs = off0[:, None] * SHAPE1 + off1[None, :]
        val = offs.to(tl.float32)
        x = X + offs
        tl.atomic_min(x, val)

    x = torch.ones((8, 8), device=device, dtype=torch.float32)
    kernel[(2, )](x, shape[0], shape[1], num_ctas=num_ctas)
    assert torch.min(x).item() == 0.0


@pytest.mark.interpreter
@pytest.mark.parametrize("sem", [None, 'acquire', 'release', 'acq_rel', 'relaxed'])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.parametrize("dtype_str", ["int32", "int64"])
def test_atomic_cas(sem, num_ctas, dtype_str, device):
    if is_hip_cdna2():
        pytest.skip("Disabled due to being flaky on CDNA2")
    # 1. make sure that atomic_cas changes the original value (Lock)
    @triton.jit
    def change_value(Lock, triton_dtype: tl.constexpr):
        num0 = tl.full((1, ), 0, dtype=triton_dtype).item()
        num1 = tl.full((1, ), 1, dtype=triton_dtype).item()
        tl.atomic_cas(Lock, num0, num1)

    torch_dtype = getattr(torch, dtype_str)
    triton_dtype = getattr(tl, dtype_str)
    Lock = torch.zeros((1, ), device=device, dtype=torch_dtype)
    change_value[(1, )](Lock, triton_dtype)

    assert (Lock[0] == 1)

    # 2. only one block enters the critical section
    @triton.jit
    def serialized_add(data, Lock, triton_dtype: tl.constexpr, SEM: tl.constexpr):
        num0 = tl.full((1, ), 0, dtype=triton_dtype).item()
        num1 = tl.full((1, ), 1, dtype=triton_dtype).item()

        ptrs = data + tl.arange(0, 128)
        while tl.atomic_cas(Lock, num0, num1, SEM) == 1:
            pass

        tl.store(ptrs, tl.load(ptrs) + 1.0)

        # insert barrier to set a fence between tl.store and
        # tl.atomic_xchg in a block.
        tl.debug_barrier()

        # release lock
        tl.atomic_xchg(Lock, num0)

    Lock = torch.zeros((1, ), device=device, dtype=torch_dtype)
    data = torch.zeros((128, ), device=device, dtype=torch.float32)
    ref = torch.full((128, ), 2000.0)
    h = serialized_add[(2000, )](data, Lock, triton_dtype=triton_dtype, SEM=sem, num_ctas=num_ctas)
    sem_str = "acq_rel" if sem is None else sem
    np.testing.assert_allclose(to_numpy(data), to_numpy(ref))
    if not is_cuda():
        return
    ptx = h.asm["ptx"]
    assert f"atom.global.{sem_str}.gpu.cas." in ptx or f"atom.{sem_str}.gpu.global.cas." in ptx


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ["int32", "uint32", "int64", "uint64"])
@pytest.mark.parametrize("mode", ["scalar", "tensor"])
@pytest.mark.parametrize("compare", [0, -1])
def test_atomic_cas_pointee_type(dtype_str, mode, compare, device):

    @triton.jit
    def kernel(X, Out, MODE: tl.constexpr, COMPARE: tl.constexpr):
        if MODE == "scalar":
            offsets = 0
            cmp = COMPARE
            val = 1
        else:
            offsets = tl.arange(0, 128)
            cmp = tl.full((128, ), COMPARE, tl.int32)
            val = tl.full((128, ), 1, tl.int32)
        old = tl.atomic_cas(X + offsets, cmp, val)
        tl.store(Out + 2 * offsets, old.to(tl.uint64))
        tl.store(Out + 2 * offsets + 1, (old > 0).to(tl.uint64))

    size = 1 if mode == "scalar" else 128
    signed_dtype = torch.int32 if dtype_str.endswith("32") else torch.int64
    x = torch.full((size, ), -1, dtype=signed_dtype, device=device).view(getattr(torch, dtype_str))
    out = torch.empty((size, 2), dtype=torch.uint64, device=device)
    kernel[(1, )](x, out, mode, compare)

    expected_old = 2**32 - 1 if dtype_str == "uint32" else 2**64 - 1
    expected = torch.tensor([expected_old, int(dtype_str.startswith("uint"))], dtype=torch.uint64, device=device)
    torch.testing.assert_close(out, expected.expand(size, 2))


@pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_capability()[0] < 9,
                    reason="num_ctas > 1 requires NVIDIA SM90+ (Hopper)")
@pytest.mark.skipif(is_sm12x(), reason="scalar multi-CTA atomic_cas is not supported on sm12x (consumer Blackwell)")
def test_scalar_atomic_cas_multicta_result(device):

    @triton.jit
    def kernel(lock, output, BLOCK_SIZE: tl.constexpr):
        old = tl.atomic_cas(lock, 0, 1)
        offsets = tl.arange(0, BLOCK_SIZE)
        tl.store(output + offsets, old)

    block_size = 512
    lock = torch.full((1, ), 7, device=device, dtype=torch.int32)
    output = torch.empty((block_size, ), device=device, dtype=torch.int32)
    kernel[(1, )](lock, output, BLOCK_SIZE=block_size, num_ctas=4)
    torch.testing.assert_close(output, torch.full_like(output, 7))


@pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_capability()[0] < 9,
                    reason="num_ctas > 1 requires NVIDIA SM90+ (Hopper)")
@pytest.mark.parametrize("size", [1, 4, 16, 128, 512])
def test_tensor_atomic_cas_multicta_result(size, device):

    @triton.jit
    def kernel(lock, output, SIZE: tl.constexpr):
        offsets = tl.arange(0, SIZE)
        old = tl.atomic_cas(
            lock + offsets,
            tl.zeros((SIZE, ), tl.int32),
            tl.full((SIZE, ), 1, tl.int32),
        )
        tl.store(output + offsets, old)

    lock = torch.arange(7, size + 7, device=device, dtype=torch.int32)
    output = torch.empty_like(lock)
    kernel[(1, )](lock, output, SIZE=size, num_ctas=4)
    torch.testing.assert_close(output, lock)


@pytest.mark.interpreter
@pytest.mark.parametrize("sem", [None, "acquire", "release", "acq_rel", "relaxed"])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.parametrize("size", [4, 128, 512, 1024])
@pytest.mark.parametrize("dtype_str", ['bfloat16', 'float16', 'float32', 'uint64', 'int64', 'float64'])
def test_tensor_atomic_cas(sem, size, dtype_str, num_ctas, device):
    check_type_supported(dtype_str, device)
    if is_hip_cdna2():
        pytest.skip("Disabled due to being flaky on CDNA2")

    @triton.jit
    def change_value(X, BLOCK_SIZE: tl.constexpr, sem: tl.constexpr, dtype: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        t1 = tl.full((BLOCK_SIZE, ), 0, dtype=dtype)
        t2 = tl.full((BLOCK_SIZE, ), 2, dtype=dtype)
        tl.atomic_cas(X + offsets, t1, t2, sem=sem)

    torch_dtype = getattr(torch, dtype_str)
    X = torch.zeros((size, ), device=device, dtype=torch_dtype)
    X[1::2] = 1
    Y = X.clone()
    Y[0::2] = 2

    tl_dtype = getattr(tl, dtype_str)
    change_value[(2, )](X, BLOCK_SIZE=size // 2, sem=sem, dtype=tl_dtype)
    assert torch.equal(X, Y)


@pytest.mark.interpreter
@pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_capability()[0] < 9,
                    reason="Requires compute capability >= 9 for NV")
def test_load_scope_sem_coop_grid_cta_not_one(device):

    @triton.jit
    def kernel_r(ptrs, BLOCK_SIZE: tl.constexpr):
        numel = 512
        offset = tl.program_id(0) * BLOCK_SIZE
        index = offset
        mask = index < numel
        a = tl.load(ptrs, mask=mask)
        tl.store(ptrs, a)

    block_size = 128
    data = torch.zeros((128, ), device=device, dtype=torch.float32)

    kernel_r[(2, )](data, BLOCK_SIZE=block_size, num_ctas=4, launch_cooperative_grid=True)
    kernel_r[(2, )](data, BLOCK_SIZE=block_size, num_ctas=4, launch_cooperative_grid=False)


@pytest.mark.interpreter
def test_load_scope_sem_coop_grid_cta_one(device):

    @triton.jit
    def kernel_r(ptrs, BLOCK_SIZE: tl.constexpr):
        numel = 512
        offset = tl.program_id(0) * BLOCK_SIZE
        index = offset
        mask = index < numel
        a = tl.load(ptrs, mask=mask)
        tl.store(ptrs, a)

    block_size = 128
    data = torch.zeros((128, ), device=device, dtype=torch.float32)

    # Should do nothing different for num_ctas=1 (with coop launch grid)
    kernel_r[(2, )](data, BLOCK_SIZE=block_size, num_ctas=1, launch_cooperative_grid=True)
    kernel_r[(2, )](data, BLOCK_SIZE=block_size, num_ctas=1, launch_cooperative_grid=False)


@pytest.mark.interpreter
def test_atomic_min_max_neg_zero(device):

    @triton.jit
    def kernel(inp, out_max, out_min):
        idx = tl.program_id(0)
        x = tl.load(inp + idx)
        tl.atomic_max(out_max + idx, x)
        tl.atomic_min(out_min + idx, x)

    N_PROG = 1
    dtype = torch.float32
    out_min = torch.full([N_PROG], torch.finfo(torch.float32).max, device=device, dtype=dtype)
    out_max = torch.full([N_PROG], torch.finfo(torch.float32).min, device=device, dtype=dtype)
    inp = torch.full([N_PROG], -0.0, device=device, dtype=dtype)
    kernel[(N_PROG, )](inp, out_max, out_min)
    torch.testing.assert_close(out_min, inp, atol=0, rtol=0)
    torch.testing.assert_close(out_max, inp, atol=0, rtol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ["float8_e4m3fn", "int8", "int16", "uint8", "uint16"])
def test_atomic_unsupported_type(dtype_str, device):

    @triton.jit
    def kernel(I, O):
        x = tl.load(I)
        tl.atomic_add(O, x)

    I = torch.zeros((1, ), device=device, dtype=getattr(torch, dtype_str))
    O = torch.zeros((1, ), device=device, dtype=getattr(torch, dtype_str))
    with pytest.raises(triton.TritonError):
        kernel[(1, )](I, O)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ["int32", "float16"])
@pytest.mark.parametrize("size", [1, 4, 16])
@pytest.mark.parametrize("op", ["add", "cas"])
def test_tensor_atomic_use_result(dtype_str, size, op, device):

    @triton.jit
    def kernel(index_ptr, out_ptr, size: tl.constexpr, op: tl.constexpr):
        if op == "add":
            write_index = tl.atomic_add(index_ptr + tl.arange(0, size)[:, None], val=tl.arange(0, size)[:, None],
                                        sem="relaxed")
        elif op == "cas":
            write_index = tl.atomic_cas(
                index_ptr + tl.arange(0, size)[:, None],
                cmp=tl.zeros((size, ), dtype=index_ptr.dtype.element_ty)[:, None],
                val=tl.arange(0, size).to(index_ptr.dtype.element_ty)[:, None],
                sem="relaxed",
            )
        tl.store(out_ptr + write_index.to(tl.uint32) * size + tl.arange(0, size)[None, :], 5)

    index = torch.arange(0, size, device=device).to(dtype=getattr(torch, dtype_str))
    out = torch.zeros((size, size), device=device, dtype=getattr(torch, dtype_str))
    kernel[(1, )](index, out, size, op)
    assert (out == 5).all()


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ["int32", "int64", "float32", "float64"])
@pytest.mark.parametrize("use_result", [True, False])
def test_tensor_atomic_xchg(dtype_str, use_result, device):
    check_type_supported(dtype_str, device)

    @triton.jit
    def kernel(X, Z, Old, SIZE: tl.constexpr, USE_RESULT: tl.constexpr):
        offs = tl.arange(0, SIZE)
        old = tl.atomic_xchg(Z + offs, tl.load(X + offs), sem="acq_rel")
        if USE_RESULT:
            tl.store(Old + offs, old)

    size = 256
    dtype = getattr(torch, dtype_str)
    nbits = dtype.itemsize * 8
    bits_torch = getattr(torch, f"int{nbits}")
    # Exchange random bit patterns and compare bits: a swap must not convert
    # values, so -0.0, infinities, NaN payloads and denormals have to survive.
    rs = RandomState(17)
    x_bits, z_bits = rs.randint(0, np.iinfo(f"uint{nbits}").max, size=(2, size), dtype=f"uint{nbits}")
    # -0.0, +inf, -inf, a quiet NaN with a payload, a signaling NaN and the smallest denormal.
    specials = {
        "float32": [0x80000000, 0x7F800000, 0xFF800000, 0x7FC01234, 0x7F800001, 0x1],
        "float64":
        [0x8000000000000000, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000001234, 0x7FF0000000000001, 0x1],
    }.get(dtype_str, [])
    x_bits[:len(specials)] = specials
    z_bits[len(specials):2 * len(specials)] = specials
    x = torch.from_numpy(x_bits.view(f"int{nbits}")).to(device).view(dtype)
    z = torch.from_numpy(z_bits.view(f"int{nbits}")).to(device).view(dtype)
    z_ref = z.clone()
    old = torch.zeros_like(z)
    h = kernel[(1, )](x, z, old, size, use_result)
    assert torch.equal(z.view(bits_torch), x.view(bits_torch))
    if use_result:
        assert torch.equal(old.view(bits_torch), z_ref.view(bits_torch))

    # Make sure AMD takes the buffer atomic path, where the backend cannot select f64 swaps.
    if ((is_hip_cdna3() or is_hip_cdna4() or is_hip_rdna3() or is_hip_rdna4m() or is_hip_rdna4() or is_hip_cdna5())
            and triton.knobs.amd.use_buffer_ops and triton.knobs.amd.use_buffer_atomics):
        assert "buffer_atomic_swap" in h.asm["amdgcn"]


# ---------------
# test cast
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, dtype_z, bitcast, size",
                         [(dtype_x, dtype_z, False, 1024) for dtype_x in dtypes for dtype_z in dtypes] + [
                             ('float32', 'bfloat16', False, 1024),
                             ('bfloat16', 'float32', False, 1024),
                             ('float32', 'int32', True, 1024),
                             ('float32', 'bool', False, 1024),
                             ('int8', 'bfloat16', False, 1024),
                         ] + [(f'uint{x}', f'int{x}', True, 1024)
                              for x in [8, 16, 32, 64]] + [(f'int{x}', f'uint{x}', True, 1024)
                                                           for x in [8, 16, 32, 64]] +
                         (([(dtype_x, dtype_z, False, size)
                            for dtype_x in torch_float8_dtypes
                            for dtype_z in ["float16", "float32", "bfloat16"]
                            for size in [1024, 32]]  #
                           + [(dtype_x, dtype_z, False, size)
                              for dtype_z in torch_float8_dtypes
                              for dtype_x in ["float16", "float32", "bfloat16"]
                              for size in [1024, 32]]) if torch.__version__ >= "2.1" else []))
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_cast(dtype_x, dtype_z, bitcast, size, num_ctas, device):
    # CUDA: bfloat16 on cc < 80 will not be tested
    # Interpreter: Only bfloat16 <-> float32 is supported
    if not is_interpreter() or \
        (is_interpreter() and not ((dtype_z == 'bfloat16' and dtype_x == 'float32')
                                   or (dtype_z == 'float32' and dtype_x == 'bfloat16'))):
        check_type_supported(dtype_x, device)
        check_type_supported(dtype_z, device)

    if is_hip():
        if not is_hip_cdna3() and not is_hip_cdna4() and not is_hip_rdna4() and not is_hip_cdna5() and (
                dtype_x == 'float8_e4m3fn' or dtype_z == 'float8_e4m3fn'):
            pytest.skip(f'test_cast{(dtype_x, dtype_z)} only supported on HIP CDNA3/CDNA4/RDNA4 and above.')
        if (not (is_hip_cdna4() or is_hip_rdna4() or is_hip_cdna5())) and (
            (dtype_x == 'bfloat16' and dtype_z == "float8_e4m3fn") or
            (dtype_x == "float8_e4m3fn" and dtype_z == 'bfloat16')):
            pytest.skip(f'test_cast{(dtype_x, dtype_z)} only supported on HIP CDNA4/RDNA4 and above.')

    torch.manual_seed(0)
    # This is tricky because numpy doesn't have bfloat, and torch doesn't have uints.
    if dtype_x.startswith('bfloat'):
        x_tri = torch.randn(size, dtype=getattr(torch, dtype_x), device=device)
    elif dtype_x.startswith('float8'):
        x_tri = torch.randn(size, dtype=torch.half, device=device).to(dtype=getattr(torch, dtype_x))
    else:
        x = numpy_random(size, dtype_str=dtype_x, low=-10, high=10) * 10
        # Triton clamps negative values to zero, while numpy wraps around
        # intmax, so avoid negatives for now.
        # TODO: figure out which one should actually be happening, and test it
        if dtype_z in uint_dtypes:
            x = np.absolute(x)
        x_tri = to_triton(x, device=device)
    if 'float' in dtype_z and 'float' in dtype_x:
        # make sure we use values that can be represented in both types
        x_tri = x_tri.to(getattr(torch, dtype_z)).to(getattr(torch, dtype_x))
    # triton kernel

    @triton.jit
    def kernel(X, Z, TO_TYPE: tl.constexpr, BITCAST: tl.constexpr, SIZE: tl.constexpr, ARG_HASH: tl.constexpr):
        x_ptr = X + tl.arange(0, SIZE)
        z_ptr = Z + tl.arange(0, SIZE)
        x = tl.load(x_ptr)

        # Depending on the value of ARG_HASH (a "random" number determined by
        # the test parameters), spell the cast one of three different ways.
        if ARG_HASH % 4 == 0:
            z = x.to(Z.dtype.element_ty, bitcast=BITCAST)
        elif ARG_HASH % 4 == 1:
            z = x.cast(Z.dtype.element_ty, bitcast=BITCAST)
        elif ARG_HASH % 4 == 2:
            z = tl.cast(x, Z.dtype.element_ty, bitcast=BITCAST)
        else:
            z = tl.cast(x, TO_TYPE, bitcast=BITCAST)

        tl.store(z_ptr, z)

    # "Random" number used inside the kernel to determine how we spell the cast.
    # This way we don't have to increase the number of tests.
    arg_hash = hash((dtype_x, dtype_z, bitcast, size, num_ctas))

    dtype_z_np = dtype_z if dtype_z != 'bool' else 'bool_'
    # triton result
    if dtype_z.startswith('bfloat'):
        z_tri = torch.empty((size, ), dtype=getattr(torch, dtype_z), device=device)
    elif dtype_z.startswith('float8'):
        z_tri = torch.empty((size, ), dtype=torch.half, device=device).to(dtype=getattr(torch, dtype_z))
    else:
        z_tri = to_triton(np.empty((size, ), dtype=getattr(np, dtype_z_np)), device=device)

    dtype_z_tri = str_to_triton_dtype(dtype_z)
    kernel[(1, )](x_tri, z_tri, TO_TYPE=dtype_z_tri, BITCAST=bitcast, SIZE=size, ARG_HASH=arg_hash, num_warps=1,
                  num_ctas=num_ctas)
    # torch result
    if dtype_z.startswith('bfloat') or dtype_x.startswith('bfloat') or dtype_z.startswith(
            'float8') or dtype_x.startswith('float8'):
        assert bitcast is False
        z_ref = x_tri.to(z_tri.dtype)
        if dtype_z.startswith('float8') and device not in ['cuda']:
            t = z_ref.byte() ^ z_tri.byte()
            torch.testing.assert_close(torch.zeros_like(t, dtype=torch.uint8), t)
        else:
            torch.testing.assert_close(z_ref, z_tri, rtol=0, atol=0)
    else:
        if bitcast:
            z_ref = x.view(getattr(np, dtype_z_np))
        else:
            z_ref = x.astype(getattr(np, dtype_z_np))
        np.testing.assert_allclose(z_ref, to_numpy(z_tri), rtol=0, atol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, rounding", [("float32", None), ("float32", "rtne"), ("float32", "rtz"),
                                               ("float16", None), ("float64", None), ("int64", None), ("uint64", None)])
def test_cast_bf16_rounding(dtype_x, rounding, device):
    if not is_interpreter():
        if dtype_x in ["int64", "uint64"] and (is_hip() or (is_cuda() and torch.cuda.get_device_capability()[0] < 9)):
            pytest.skip("64-bit integer to bf16 conversions round through fp32 on this target")
        check_type_supported("bfloat16", device)

    @triton.jit
    def kernel(X, Z, SIZE: tl.constexpr, ROUNDING: tl.constexpr):
        offs = tl.arange(0, SIZE)
        tl.store(Z + offs, tl.load(X + offs).to(Z.dtype.element_ty, fp_downcast_rounding=ROUNDING))

    torch.manual_seed(0)
    dtype = getattr(torch, dtype_x)
    if dtype_x in ["int64", "uint64"]:
        midpoint = 2**62 + 2**54
        values = [midpoint - 1, midpoint, midpoint + 1, midpoint + 2**55]
        expected = [2**62, 2**62, 2**62 + 2**55, 2**62 + 2**56]
        bits = 64 if dtype_x == "uint64" else 63
        values += [0, 2**bits - 1, 2**62, 2**53 + 1]
        expected += [0, 2**bits, 2**62, 2**53]
        if dtype_x == "int64":
            values += [-value for value in values]
            expected += [-value for value in expected]
        x = torch.tensor(values, dtype=dtype, device=device)
        expected = torch.tensor(expected, dtype=torch.bfloat16, device=device)
    else:
        x = torch.randn(1024, dtype=dtype, device=device)
        # Ties, a carry out of the mantissa and an overflow tell round-to-nearest-even
        # apart from truncation and from rounding ties away from zero.
        x[:8] = torch.tensor([
            1 + 2**-8, 1 + 2**-7 + 2**-8, 1 + 2**-8 + 2**-10, 2 - 2**-9,
            torch.finfo(dtype).max,
            float("nan"), -0.0,
            torch.finfo(dtype).tiny / 4
        ], dtype=dtype, device=device)
        if dtype_x == "float32" and rounding != "rtz":
            # NaN payloads can disappear on truncation or overflow on rounding.
            x[8:10] = torch.tensor([0x7F800001, 0x7FFFFFFF], dtype=torch.int32, device=device).view(torch.float32)
        expected = x.to(torch.bfloat16)
        if dtype_x == "float64":
            midpoint = 1 + 2**-8
            values = [midpoint - 2**-40, midpoint, midpoint + 2**-40, 1 + 3 * 2**-8]
            expected_values = [1.0, 1.0, 1 + 2**-7, 1 + 2**-6]
            values += [-value for value in values]
            expected_values += [-value for value in expected_values]
            x[10:18] = torch.tensor(values, dtype=dtype, device=device)
            expected[10:18] = torch.tensor(expected_values, dtype=torch.bfloat16, device=device)
        if rounding == "rtz":
            expected = (x.view(torch.int32) >> 16).to(torch.int16).view(torch.bfloat16)
    z = torch.empty_like(x, dtype=torch.bfloat16)
    kernel[(1, )](x, z, SIZE=x.numel(), ROUNDING=rounding)
    torch.testing.assert_close(z, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(z[~torch.isnan(z)]), torch.signbit(expected[~torch.isnan(expected)]))
    if dtype_x == "float64":
        y = torch.empty_like(x)
        kernel[(1, )](z, y, SIZE=z.numel(), ROUNDING=None)
        torch.testing.assert_close(y, expected.to(dtype), rtol=0, atol=0, equal_nan=True)
        assert torch.equal(torch.signbit(y[~torch.isnan(y)]), torch.signbit(expected[~torch.isnan(expected)]))


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x", ["float32", "float16", "float64"])
@pytest.mark.parametrize("dtype_z", ["float8_e5m2", "float8_e4m3fn"])
def test_cast_fp8_rounding(dtype_x, dtype_z, device):
    if not is_interpreter():
        if dtype_x == "float64":
            pytest.skip("Direct fp64 <-> fp8 GPU lowering is not implemented")
        check_type_supported(dtype_z, device)
        if is_cuda() and torch.cuda.get_device_capability()[0] < 9:
            pytest.skip("FP8 RTNE boundary tests require compute capability >= 90")
        if is_hip() and dtype_z == "float8_e4m3fn" and not (is_hip_cdna3() or is_hip_cdna4() or is_hip_rdna4()
                                                            or is_hip_cdna5()):
            pytest.skip("float8e4nv requires CDNA3, RDNA4 or newer")

    @triton.jit
    def kernel(X, Z, SIZE: tl.constexpr):
        offs = tl.arange(0, SIZE)
        tl.store(Z + offs, tl.load(X + offs).to(Z.dtype.element_ty))

    # Cover both tie parities, exponent carry, and subnormal rounding into a normal value.
    if dtype_z == "float8_e5m2":
        values = [9.0, 11.0, 10.0, 1.9990234375, 2**-17, 3 * 2**-17, 7 * 2**-17, -2**-17]
        expected = [8.0, 12.0, 10.0, 2.0, 0.0, 2**-15, 2**-14, -0.0]
    else:
        values = [1.0625, 1.1875, 1.125, 1.97, 2**-10, 3 * 2**-10, 15 * 2**-10, -2**-10]
        expected = [1.0, 1.25, 1.125, 2.0, 0.0, 2**-8, 2**-6, -0.0]
    x = torch.tensor(values, dtype=getattr(torch, dtype_x), device=device)
    z = torch.empty(x.shape, dtype=getattr(torch, dtype_z), device=device)
    kernel[(1, )](x, z, SIZE=x.numel())
    expected = torch.tensor(expected, dtype=torch.float32, device=device)
    torch.testing.assert_close(z.float(), expected, rtol=0, atol=0)
    assert torch.equal(torch.signbit(z.float()), torch.signbit(expected))
    if dtype_x == "float64":
        y = torch.empty_like(x)
        kernel[(1, )](z, y, SIZE=z.numel())
        torch.testing.assert_close(y, expected.to(dtype=y.dtype), rtol=0, atol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str, num_warps",
                         [(dtype_str, num_warps) for dtype_str in int_dtypes + float_dtypes for num_warps in [4, 8]])
@pytest.mark.parametrize("can_reorder", [True, False])
def test_cat(dtype_str, num_warps, can_reorder, device):
    check_type_supported(dtype_str, device)

    @triton.jit
    def kernel(X, Y, Z, N: tl.constexpr, CAN_REORDER: tl.constexpr):
        offs = tl.arange(0, N)
        x = tl.load(X + offs)
        y = tl.load(Y + offs)
        z = tl.cat(x, y, can_reorder=CAN_REORDER)
        tl.store(Z + tl.arange(0, 2 * N), z)

    x = torch.arange(0, 128, device=device).to(getattr(torch, dtype_str))
    y = torch.arange(-128, 0, device=device).to(getattr(torch, dtype_str))
    z_ref = torch.cat([x, y], dim=0)
    z = torch.zeros((256, ), dtype=getattr(torch, dtype_str), device=device)
    kernel[(1, )](x, y, z, N=128, num_warps=num_warps, CAN_REORDER=can_reorder)
    assert z.sum() == z_ref.sum()
    torch.testing.assert_close(z, z_ref, atol=0, rtol=0)
    # check if there's no duplicate value in z
    assert z.unique().size(0) == z.size(0)


CAT_ND_SHAPES = ((128, ), (16, 32), (8, 16, 4), (2, 4, 8, 16))
CAT_ND_CASES = []
for shape in CAT_ND_SHAPES:
    for dim in range(len(shape)):
        CAT_ND_CASES.append(pytest.param(shape, dim, id=f"rank={len(shape)},dim={dim}"))


@pytest.mark.parametrize("shape, dim", CAT_ND_CASES)
def test_cat_nd(shape, dim, device):

    @triton.jit
    def kernel(x_desc, y_desc, z_desc, dim: tl.constexpr, shape: tl.constexpr):
        rank: tl.constexpr = len(shape)
        x = x_desc.load([0] * rank)
        y = y_desc.load([0] * rank)
        z = tl.cat(x, y, dim=dim)
        z_desc.store([0] * rank, z)

    x = torch.rand(shape, device=device)
    y = torch.rand(shape, device=device)
    z_ref = torch.cat([x, y], dim=dim)
    z = torch.empty_like(z_ref)
    x_desc = TensorDescriptor.from_tensor(x, block_shape=shape)
    y_desc = TensorDescriptor.from_tensor(y, block_shape=shape)
    z_desc = TensorDescriptor.from_tensor(z, block_shape=z_ref.shape)
    kernel[(1, )](x_desc, y_desc, z_desc, dim=dim, shape=shape)
    torch.testing.assert_close(z, z_ref, atol=0, rtol=0)


@pytest.mark.parametrize("m1, m2", [
    pytest.param(16, 8, id="non_broadcastable"),
    pytest.param(1, 8, id="broadcastable"),
])
def test_cat_shape_mismatch(m1, m2, device):

    @triton.jit
    def kernel(X, Y, M1: tl.constexpr, M2: tl.constexpr):
        x = tl.load(X + tl.arange(0, M1))
        y = tl.load(Y + tl.arange(0, M2))
        z = tl.cat(x, y, dim=0)
        tl.store(X + tl.arange(0, 1), tl.sum(z))

    x = torch.zeros(m1, device=device, dtype=torch.float32)
    y = torch.zeros(m2, device=device, dtype=torch.float32)
    with pytest.raises(triton.CompilationError) as exc_info:
        kernel[(1, )](x, y, M1=m1, M2=m2)
    assert "tl.cat requires tensors of the same shape" in str(exc_info.value)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", list(torch_dtypes))
@pytest.mark.parametrize("constant_field", ["value", "mask"])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_store_constant(num_ctas, dtype_str, constant_field, device):
    check_type_supported(dtype_str, device)

    @triton.jit
    def kernel(output_ptr, n_elements, BLOCK_SIZE: tl.constexpr, CONSTANT_FIELD: tl.constexpr):
        offsets = tl.program_id(axis=0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        if CONSTANT_FIELD == "value":
            value = 1
            output = tl.full([BLOCK_SIZE], value=value, dtype=value.dtype)
            mask = offsets < n_elements
        elif CONSTANT_FIELD == "mask":
            output = offsets < n_elements
            mask = False
        tl.store(output_ptr + offsets, output, mask=mask)

    block_size = 128
    ref = torch.ones([block_size], dtype=getattr(torch, dtype_str), device=device)
    output = torch.zeros([block_size], dtype=getattr(torch, dtype_str), device=device)

    kernel[(1, )](output, block_size, BLOCK_SIZE=block_size, num_ctas=num_ctas, CONSTANT_FIELD=constant_field)

    if constant_field == "value":
        assert torch.all(output == ref)
    else:
        assert torch.all(output == 0)


def test_load_store_same_ptr(device):

    @triton.jit()
    def kernel(in_out_ptr):
        pid = tl.program_id(axis=0)
        x = tl.load(in_out_ptr + pid)
        out = x * 2
        tl.store(in_out_ptr + pid, out)

    for _ in range(1000):
        x = torch.ones((65536, ), device=device, dtype=torch.float32)
        if is_hip():
            kernel[(65536, )](x, num_warps=16)  # threads per Warp for ROCM is 64
        else:
            kernel[(65536, )](x, num_warps=32)
        assert torch.all(x == 2)


def _clmul_reference(x, y):
    # Carry-less multiplication follows the same promotion rules as XOR.
    dtype = np.bitwise_xor(x, y).dtype
    bits = 1 if dtype == np.bool_ else np.iinfo(dtype).bits
    x, y = np.broadcast_arrays(np.asarray(x, dtype=object), np.asarray(y, dtype=object))
    result = np.zeros(x.shape, dtype=object)
    for bit in range(bits):
        result ^= ((y >> bit) & 1) * (x << bit)
    unsigned = np.dtype("bool" if bits == 1 else f"uint{bits}")
    return np.asarray(result & ((1 << bits) - 1), dtype=unsigned).view(dtype)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_x, dtype_y", [
    pytest.param(dtype_x, dtype_y, marks=pytest.mark.disable_warmup if 'float' in dtype_x + dtype_y else ())
    for dtype_x in dtypes_with_bfloat16
    for dtype_y in dtypes_with_bfloat16
] + [('bool', 'bool')])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.enable_warmup(min_capability=8, priority=1)
def test_clmul(dtype_x, dtype_y, num_ctas, device):
    expr = 'tl.clmul(x, y)'
    if 'float' in dtype_x + dtype_y:
        with pytest.raises(triton.TritonError, match='clmul requires integer operands'):
            _test_binary(dtype_x, dtype_y, expr, numpy_expr='np.array([])', device=device, num_ctas=num_ctas)
        return
    numpy_expr = '_clmul_reference(x, y)'
    dtype = _binary_op_dtype_override(dtype_x, dtype_y)
    if dtype is not None:
        dtype = np.dtype(dtype).name
        numpy_expr = f'_clmul_reference(x.astype(np.{dtype}), y.astype(np.{dtype}))'
    _test_binary(dtype_x, dtype_y, expr, numpy_expr, device=device, num_ctas=num_ctas, check_exact=True)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ["bool", *integral_dtypes])
def test_clmul_edge_cases(dtype_str, device):

    @triton.jit
    def kernel(X, Y, Z, N: tl.constexpr):
        rows = tl.arange(0, N)
        cols = tl.arange(0, N)
        x = tl.load(X + rows)[:, None]
        y = tl.load(Y + cols)[None, :]
        tl.store(Z + rows[:, None] * N + cols[None, :], tl.clmul(x, y))

    dtype = np.dtype(dtype_str)
    bits = 1 if dtype_str == "bool" else dtype.itemsize * 8
    mask = (1 << bits) - 1
    unsigned = np.dtype("bool" if bits == 1 else f"uint{bits}")
    edges = [0, 1, 2 & mask, 3 & mask, mask, mask >> 1, 1 << (bits - 1), mask ^ (mask >> 1)]
    rng = RandomState(17)
    random = np.frombuffer(rng.bytes(8 * dtype.itemsize), dtype=unsigned)
    values = np.concatenate((np.array(edges, dtype=unsigned), random))
    x = values.view(dtype)
    y = np.roll(values, 3).view(dtype)
    n = len(x)
    expected = _clmul_reference(values[:, None], np.roll(values, 3)[None, :]).view(dtype)

    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)
    z_tri = to_triton(np.empty((n, n), dtype=dtype), device=device)
    compiled = kernel[(1, )](x_tri, y_tri, z_tri, n)
    np.testing.assert_array_equal(to_numpy(z_tri), expected)
    if not is_interpreter() and bits > 1:
        # LLVM may vectorize elementwise intrinsics, particularly on AMD.
        assert re.search(rf"@llvm\.clmul\.(?:v\d+)?i{bits}\(", compiled.asm["llir"])


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ['int32', 'uint32', 'int64', 'uint64'])
def test_umulhi(dtype_str, device):

    @triton.jit
    def kernel(X, Y, Z, N: tl.constexpr):
        offs = tl.arange(0, N)
        x = tl.load(X + offs)
        y = tl.load(Y + offs)
        z = tl.umulhi(x, y)
        tl.store(Z + tl.arange(0, N), z)

    def umulhi_ref(a, b):
        # umulhi multiplies the unsigned bit patterns; Python ints keep the
        # 2N-bit product exact where numpy would overflow.
        bits = a.dtype.itemsize * 8
        unsigned = np.dtype(f'uint{bits}')
        product = a.view(unsigned).astype(object) * b.view(unsigned).astype(object)
        return np.array((product >> bits).tolist(), dtype=unsigned).view(a.dtype)

    np_dtype = np.dtype(dtype_str)
    unsigned = np.dtype(f'uint{np_dtype.itemsize * 8}')
    iinfo = np.iinfo(np_dtype)
    # Boundary values matter most here: operands whose top bit is set.
    edges = np.array([0, 1, 2, 3, 7, 255, iinfo.max, iinfo.min], dtype=np_dtype)
    rs = RandomState(17)
    N = 32
    random = np.frombuffer(rs.bytes((N - len(edges)) * np_dtype.itemsize), dtype=unsigned).view(np_dtype)
    x = np.concatenate((edges, random))
    y = np.roll(x, 1)

    x_tri = to_triton(x, device=device, dst_type=dtype_str)
    y_tri = to_triton(y, device=device, dst_type=dtype_str)
    z_tri = to_triton(np.zeros_like(x), device=device, dst_type=dtype_str)
    compiled = kernel[(1, )](x_tri, y_tri, z_tri, N=N)

    np.testing.assert_equal(umulhi_ref(x, y), to_numpy(z_tri))
    if not is_interpreter() and is_cuda():
        assert f"mul.hi.u{np_dtype.itemsize * 8}" in compiled.asm["ptx"]
    elif not is_interpreter() and is_hip():
        # CDNA5 multiplies 64-bit operands natively instead of decomposing
        # the wide product into 32-bit multiply-high instructions.
        if np_dtype.itemsize == 8 and is_hip_cdna5():
            assert "v_mad_nc_u64_u32" in compiled.asm["amdgcn"]
        else:
            assert "v_mul_hi_u32" in compiled.asm["amdgcn"]


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("dtype_str", ["int32", "int64"])
def test_umulhi_known_bits(masked, dtype_str, device):

    @triton.jit
    def kernel(X, Z, MASKED: tl.constexpr, DTYPE: tl.constexpr):
        offsets = tl.arange(0, 32)
        x = tl.load(X + offsets).to(DTYPE)
        if MASKED:
            half_bits: tl.constexpr = DTYPE.primitive_bitwidth // 2
            y = x >> half_bits
            x = x & ((1 << half_bits) - 1)
        else:
            y = tl.full((), 256, DTYPE)
        tl.store(Z + offsets, tl.umulhi(x, y))

    bits = torch.iinfo(getattr(torch, dtype_str)).bits
    half = 1 << (bits // 2)
    x = torch.tensor([0, 1, -1, -2**(bits - 1), 2**(bits - 1) - 1, half - 1, half, -half] * 4,
                     dtype=getattr(torch, dtype_str), device=device)
    output = torch.empty_like(x)
    compiled = kernel[(1, )](x, output, masked, getattr(tl, f"uint{bits}"))
    expected = torch.zeros_like(x) if masked else (x >> (bits - 8)) & 255
    torch.testing.assert_close(output, expected)
    # NVIDIA uses explicit multiply-high intrinsics; the generic AMD lowering
    # still exposes the wide product to LLVM's known-bits optimizations.
    if is_hip():
        assert "mul_hi" not in compiled.asm["amdgcn"]


@pytest.mark.interpreter
def test_join(device):

    @triton.jit
    def kernel(X, Y, Z, N: tl.constexpr):
        offs = tl.arange(0, N)
        x = tl.load(X + offs)
        y = tl.load(Y + offs)
        z = tl.join(x, y)
        tl.store(Z + tl.arange(0, N)[:, None] * 2 + tl.arange(0, 2)[None, :], z)

    x = torch.arange(0, 128, device=device).to(torch.int32)
    y = torch.arange(-128, 0, device=device).to(torch.int32)
    z_ref = torch.stack([x, y], dim=-1)
    z = torch.zeros_like(z_ref)
    kernel[(1, )](x, y, z, N=128)

    np.testing.assert_equal(to_numpy(z_ref), to_numpy(z))


@pytest.mark.interpreter
def test_join_scalars(device):

    @triton.jit
    def kernel(X, Y, Z):
        x = tl.load(X)
        y = tl.load(Y)
        z = tl.join(x, y)
        tl.static_assert(z.shape == [2])
        tl.store(Z + tl.arange(0, 2), z)

    x = torch.full([1], 42, device=device).to(torch.int32)
    y = torch.full([1], 100, device=device).to(torch.int32)
    z = torch.zeros([2], device=device)
    kernel[(1, )](x, y, z)

    np.testing.assert_equal([42, 100], to_numpy(z))


@pytest.mark.interpreter
def test_join_with_mma(device):

    @triton.jit
    def kernel(X, Z):
        x = tl.load(X + 16 * tl.arange(0, 32)[:, None] + tl.arange(0, 16)[None, :])  # (32,16)
        x2 = tl.join(x, 2 * x)  # (32,16,2)
        x3 = tl.reshape(x2, (32, 32))
        z = tl.dot(x3, x3)  # (32,32)
        tl.store(Z + 32 * tl.arange(0, 32)[:, None] + tl.arange(0, 32)[None, :], z)

    x = torch.arange(0, 32 * 16, device=device, dtype=torch.float32).reshape((32, 16))
    r = torch.stack([x, 2 * x], dim=-1).reshape((32, 32))
    z_ref = torch.matmul(r, r)
    z = torch.zeros_like(z_ref)
    kernel[(1, )](x, z)

    torch.testing.assert_close(z, z_ref)


@pytest.mark.interpreter
@pytest.mark.parametrize("debug", [False, True])
def test_interleave(device, debug):

    @triton.jit(debug=debug)
    def kernel(Z, N: tl.constexpr):
        z = tl.interleave(tl.arange(0, N), tl.arange(N, 2 * N))
        tl.store(Z + tl.arange(0, 2 * N), z)

    x = torch.arange(0, 128, device=device).to(torch.int32)
    y = torch.arange(128, 256, device=device).to(torch.int32)
    z_ref = torch.stack([x, y], dim=-1).reshape(256)
    z = torch.zeros_like(z_ref)
    kernel[(1, )](z, N=128)

    np.testing.assert_equal(to_numpy(z_ref), to_numpy(z))


@pytest.mark.interpreter
def test_interleave_scalars(device):

    @triton.jit
    def kernel(X, Y, Z):
        z = tl.interleave(X, Y)
        tl.static_assert(z.shape == [tl.constexpr(2)])
        tl.store(Z + tl.arange(0, 2), z)

    z = torch.zeros(2, device=device)
    kernel[(1, )](10, 20, z)

    np.testing.assert_equal([10, 20], to_numpy(z))


@pytest.mark.interpreter
def test_split(device):

    @triton.jit
    def kernel(X, Z1, Z2, N: tl.constexpr):
        offs = tl.arange(0, N)
        x = tl.load(X + offs)
        x1 = tl.reshape(x, (N // 2, 2))
        z1, z2 = tl.split(x1)
        tl.store(Z1 + tl.arange(0, N // 2), z1)
        tl.store(Z2 + tl.arange(0, N // 2), z2)

    x = torch.arange(0, 256, device=device).to(torch.int32).reshape((128, 2))
    z1_ref, z2_ref = (x[:, 0], x[:, 1])
    z1 = torch.zeros_like(z1_ref)
    z2 = torch.zeros_like(z2_ref)
    kernel[(1, )](x, z1, z2, N=256)

    np.testing.assert_equal(to_numpy(z1_ref), to_numpy(z1))
    np.testing.assert_equal(to_numpy(z2_ref), to_numpy(z2))


@pytest.mark.interpreter
def test_split_to_scalar(device):

    @triton.jit
    def kernel(X, Z1, Z2):
        offs = tl.arange(0, 2)
        x = tl.load(X + offs)
        z1, z2 = tl.split(x)
        tl.static_assert(isinstance(z1, tl.tensor))
        tl.static_assert(isinstance(z2, tl.tensor))
        tl.static_assert(z1.shape == [])
        tl.static_assert(z2.shape == [])
        tl.store(Z1, z1)
        tl.store(Z2, z2)

    N = 2
    x = torch.arange(0, N, device=device).reshape(N // 2, 2)
    z1_ref, z2_ref = (x[:, 0], x[:, 1])
    z1 = torch.zeros_like(z1_ref)
    z2 = torch.zeros_like(z2_ref)
    kernel[(1, )](x, z1, z2)

    np.testing.assert_equal(to_numpy(z1_ref), to_numpy(z1))
    np.testing.assert_equal(to_numpy(z2_ref), to_numpy(z2))


def convert_float_to_float32(fp: torch.tensor, dtype=None):
    if not dtype:
        dtype = getattr(tl, torch_dtype_name(fp.dtype))

    fp = fp.view(getattr(torch, f"int{dtype.primitive_bitwidth}"))
    exp_width = dtype.primitive_bitwidth - dtype.fp_mantissa_width - 1
    exp_bias = dtype.exponent_bias
    sign = ((fp >> (dtype.primitive_bitwidth - 1)) & 0x01).int()
    exp = ((fp >> dtype.fp_mantissa_width) & ((1 << exp_width) - 1)).int()
    frac = (fp & ((1 << dtype.fp_mantissa_width) - 1)).int()

    output = torch.where(
        exp == 0,
        # subnormal
        ((-1.0)**sign) * (2.0**(1 - exp_bias)) * (frac / (2.0**dtype.fp_mantissa_width)),
        # normal
        ((-1.0)**sign) * (2.0**(exp - exp_bias)) * (1.0 + frac / (2.0**dtype.fp_mantissa_width))).float()

    extended_exp = (
        (1 << (tl.float32.primitive_bitwidth - tl.float32.fp_mantissa_width - 1)) - 1) << tl.float32.fp_mantissa_width
    # special cases, exp is 0b11..1
    if dtype in [tl.float8e4nv, tl.float8e4b15]:
        # float8e4m3nv does not have infinities
        output[fp == 0b01111111] = torch.nan
        output[fp == 0b11111111] = torch.nan
    else:
        output = torch.where(exp == (1 << exp_width) - 1,
                             ((sign << (tl.float32.primitive_bitwidth - 1)) | extended_exp
                              | (frac << (tl.float32.fp_mantissa_width - dtype.fp_mantissa_width)))  #
                             .view(torch.float32), output)
    return output


@pytest.mark.interpreter
@pytest.mark.parametrize("in_dtype", [torch.float16, torch.bfloat16])
def test_convert_float16_to_float32(in_dtype, device):
    """Tests that check convert_float_to_float32 function"""
    check_type_supported(in_dtype, device)

    f16_input = torch.tensor(range(-int(2**(16 - 1)), int(2**(16 - 1))), dtype=torch.int16).view(in_dtype)
    f32_output = convert_float_to_float32(f16_input)

    nan = f16_input.isnan()
    assert torch.all(f32_output[nan].isnan())
    inf = f16_input.isinf()
    assert torch.all(f32_output[inf].isinf())
    other = torch.logical_not(torch.logical_or(nan, inf))
    assert torch.all(f16_input[other] == f32_output[other])


# ---------------
# test reduce
# ---------------


@pytest.mark.interpreter
def test_max_returns_zero(device):
    # Simple test with a tl.max call that returns 0.  The interpreter had a bug
    # where it didn't handle this correctly.
    @triton.jit
    def kernel(X, Z, BLOCK: tl.constexpr):
        x = tl.load(X + tl.arange(0, BLOCK))
        z = tl.max(x)
        tl.store(Z, z)

    BLOCK = 128
    x = torch.zeros((BLOCK, ), device=device)
    z = torch.ones((1, ), device=device)

    kernel[(1, )](x, z, BLOCK=BLOCK)
    assert z[0] == 0


@pytest.mark.interpreter
def test_max_min_with_nan(device):
    # In triton, we implement a "nan ignore" style, which means if there is NaN
    # in the reduce dimesion, we should ignore it and return the max/min number,
    # it's different with torch.max/min.
    @triton.jit
    def max_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets)

        max_val = tl.max(x, axis=0)

        if tl.program_id(0) == 0:
            tl.store(y_ptr, max_val)

    @triton.jit
    def min_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + offsets)

        min_val = tl.min(x, axis=0)

        if tl.program_id(0) == 0:
            tl.store(y_ptr, min_val)

    BLOCK_SIZE = 64
    x = torch.rand((1, BLOCK_SIZE), dtype=torch.float32, device=device)
    # Not the expected output for tl.max
    x[0, 0] = float('nan')
    # Expected output for tl.min
    x[0, 1] = float('-inf')
    # Expected output for tl.max
    x[0, 2] = float('inf')

    y = torch.ones(1, device=device)

    max_kernel[(1, )](x, y, BLOCK_SIZE=BLOCK_SIZE)
    assert y[0] == float('inf')

    min_kernel[(1, )](x, y, BLOCK_SIZE=BLOCK_SIZE)
    assert y[0] == float('-inf')


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_argmax_argmin_with_nan(dtype, device):
    check_type_supported(dtype, device)
    # In triton, argmax/argmin should also follow the "nan ignore" style,
    # consistent with tl.max/tl.min. NaN should be skipped, returning the
    # index of the largest/smallest finite value.
    @triton.jit
    def argmax_kernel(x_ptr, val_ptr, idx_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        mask = offsets < N
        x = tl.load(x_ptr + offsets, mask=mask, other=-float("inf"))
        val = tl.max(x, axis=0)
        idx = tl.argmax(x, axis=0)
        tl.store(val_ptr, val)
        tl.store(idx_ptr, idx)

    @triton.jit
    def argmin_kernel(x_ptr, val_ptr, idx_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        mask = offsets < N
        x = tl.load(x_ptr + offsets, mask=mask, other=float("inf"))
        val = tl.min(x, axis=0)
        idx = tl.argmin(x, axis=0)
        tl.store(val_ptr, val)
        tl.store(idx_ptr, idx)

    # argmax: [nan, 6, 8] -> max=8.0, argmax=2
    x = torch.tensor([float("nan"), 6.0, 8.0], dtype=dtype, device=device)
    val = torch.empty((), dtype=dtype, device=device)
    idx = torch.empty((), dtype=torch.int32, device=device)
    argmax_kernel[(1, )](x, val, idx, N=3, BLOCK=4)
    assert val.item() == 8.0, f"expected 8.0, got {val.item()}"
    assert idx.item() == 2, f"expected 2, got {idx.item()}"

    # argmin: [nan, 6, 8] -> min=6.0, argmin=1
    val.zero_()
    idx.zero_()
    argmin_kernel[(1, )](x, val, idx, N=3, BLOCK=4)
    assert val.item() == 6.0, f"expected 6.0, got {val.item()}"
    assert idx.item() == 1, f"expected 1, got {idx.item()}"

    # argmax: NaN at end [3, 5, nan] -> max=5.0, argmax=1
    x_nan_end = torch.tensor([3.0, 5.0, float("nan")], dtype=dtype, device=device)
    val.zero_()
    idx.zero_()
    argmax_kernel[(1, )](x_nan_end, val, idx, N=3, BLOCK=4)
    assert val.item() == 5.0, f"expected 5.0, got {val.item()}"
    assert idx.item() == 1, f"expected 1, got {idx.item()}"


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_argmax_argmin_tie_break_fast_with_nan(dtype, device):
    check_type_supported(dtype, device)
    # tl.argmax/argmin with tie_break_left=False should also ignore NaN,
    # consistent with the tie_break_left=True behaviour and JIT hardware
    # semantics (fmaxf/fminf treat NaN as missing values).
    # Regression test for: https://github.com/triton-lang/triton/issues/10697
    @triton.jit
    def argmax_fast_kernel(x_ptr, val_ptr, idx_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        mask = offsets < N
        x = tl.load(x_ptr + offsets, mask=mask, other=-float("inf"))
        val = tl.max(x, axis=0)
        idx = tl.argmax(x, axis=0, tie_break_left=False)
        tl.store(val_ptr, val)
        tl.store(idx_ptr, idx)

    @triton.jit
    def argmin_fast_kernel(x_ptr, val_ptr, idx_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        mask = offsets < N
        x = tl.load(x_ptr + offsets, mask=mask, other=float("inf"))
        val = tl.min(x, axis=0)
        idx = tl.argmin(x, axis=0, tie_break_left=False)
        tl.store(val_ptr, val)
        tl.store(idx_ptr, idx)

    val = torch.empty((), dtype=dtype, device=device)
    idx = torch.empty((), dtype=torch.int32, device=device)

    # argmax: [nan, 6, 8] -> max=8.0, argmax=2
    x = torch.tensor([float("nan"), 6.0, 8.0], dtype=dtype, device=device)
    argmax_fast_kernel[(1, )](x, val, idx, N=3, BLOCK=4)
    assert val.item() == 8.0, f"expected 8.0, got {val.item()}"
    assert idx.item() == 2, f"expected 2, got {idx.item()}"

    # argmin: [nan, 6, 8] -> min=6.0, argmin=1
    val.zero_()
    idx.zero_()
    argmin_fast_kernel[(1, )](x, val, idx, N=3, BLOCK=4)
    assert val.item() == 6.0, f"expected 6.0, got {val.item()}"
    assert idx.item() == 1, f"expected 1, got {idx.item()}"

    # argmax: NaN at end [3, 5, nan] -> max=5.0, argmax=1
    x_nan_end = torch.tensor([3.0, 5.0, float("nan")], dtype=dtype, device=device)
    val.zero_()
    idx.zero_()
    argmax_fast_kernel[(1, )](x_nan_end, val, idx, N=3, BLOCK=4)
    assert val.item() == 5.0, f"expected 5.0, got {val.item()}"
    assert idx.item() == 1, f"expected 1, got {idx.item()}"

    # argmin: NaN in middle [3, nan, 1] -> min=1.0, argmin=2
    x_nan_mid = torch.tensor([3.0, float("nan"), 1.0], dtype=dtype, device=device)
    val.zero_()
    idx.zero_()
    argmin_fast_kernel[(1, )](x_nan_mid, val, idx, N=3, BLOCK=4)
    assert val.item() == 1.0, f"expected 1.0, got {val.item()}"
    assert idx.item() == 2, f"expected 2, got {idx.item()}"


def get_reduced_dtype(dtype_str, op):
    if op in ('argmin', 'argmax'):
        return 'int32'
    if dtype_str == 'bfloat16':
        return 'float32'
    return dtype_str


def get_reduce_input(dtype_str, shape):
    return numpy_random(shape, dtype_str=dtype_str)


@pytest.mark.parametrize("scan", [False, True])
def test_fp8_selection_reduction(scan, device):
    check_cuda_or_hip(device)

    @triton.jit
    def combine(a, ai, b, bi):
        # Force scans to exercise conditional combine execution.
        tl.device_assert(ai >= 0)
        return tl.where(a.to(tl.float16) < b.to(tl.float16), a, b), ai + bi

    @triton.jit(debug=True)
    def kernel(X, Out, SCAN: tl.constexpr):
        offsets = tl.arange(0, 128)
        x = tl.load(X + offsets)
        result, total = tl.associative_scan((x, offsets), 0, combine) if SCAN else tl.reduce((x, offsets), 0, combine)
        tl.static_assert(result.dtype == x.dtype and total.dtype == tl.int32)
        tl.store(Out + offsets, result)
        tl.store(Out + 128 + offsets, total)

    x = torch.tensor([2, 4, 1, 3] * 32, dtype=torch.float8_e5m2, device=device)
    expected = x.float().cummin(0).values if scan else x.float().min().expand(128)
    indices = torch.arange(128, device=device, dtype=torch.float32)
    expected = torch.stack((expected, indices.cumsum(0) if scan else indices.sum().expand(128)))
    actual = torch.empty_like(expected)
    kernel[(1, )](x, actual, scan)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("op, dtype_str, shape", [(op, dtype, shape) for op in [
    'min',
    'max',
    'min-with-indices',
    'max-with-indices',
    'argmin-tie-break-left',
    'argmax-tie-break-left',
    'sum',
] for dtype in dtypes_with_bfloat16 for shape in [32, 64, 128, 512]])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_reduce1d(op, dtype_str, shape, num_ctas, device):
    check_type_supported(dtype_str, device)  # bfloat16 on cc < 80 will not be tested

    # triton kernel
    @triton.jit
    def kernel(X, Z, BLOCK: tl.constexpr):
        x = tl.load(X + tl.arange(0, BLOCK))
        GENERATE_TEST_HERE
        tl.store(Z, z)

    if 'with-indices' in op:
        patch = f'z, _ = tl.{op.split("-")[0]}(x, axis=0, return_indices=True)'
    elif 'arg' in op:
        tie_break_left = 'tie-break-left' in op
        patch = f'z = tl.{op.split("-")[0]}(x, axis=0, tie_break_left={tie_break_left})'
    else:
        patch = f'z = tl.{op}(x, axis=0)'
    kernel = patch_kernel(kernel, {'GENERATE_TEST_HERE': patch})
    # input
    x = get_reduce_input(dtype_str, (shape, ))
    if dtype_str in ("int64", "uint64") and op in ("min", "max", "sum"):
        # Exercise carries in sums and unsigned low-word comparisons in min/max.
        x[:10] = np.array([
            0,
            0xFFFF,
            0xFFFF0000,
            0xFFFFFFFF,
            0x7FFFFFFF00000000,
            0x7FFFFFFFFFFFFFFF,
            0x8000000000000000,
            0x80000000FFFFFFFF,
            0xFFFFFFFF00000000,
            0xFFFFFFFFFFFFFFFF,
        ], dtype=np.uint64).view(dtype_str)
    numpy_op = {
        'sum': np.sum,
        'max': np.max,
        'min': np.min,
        'max-with-indices': np.max,
        'min-with-indices': np.min,
        'argmin-tie-break-left': np.argmin,
        'argmax-tie-break-left': np.argmax,
    }[op]
    if 'tie-break-left' in op:
        x[3:10] = x[numpy_op(x)]
    x_tri = to_triton(x, device=device)
    # numpy result
    z_dtype_str = 'int32' if 'tie-break-left' in op else dtype_str
    z_tri_dtype_str = z_dtype_str
    if 'tie-break-left' not in op and dtype_str == 'bfloat16':
        z_dtype_str = 'float32'
        z_ref = numpy_op(x).astype(getattr(np, z_dtype_str))
        # trunc mantissa for a fair comparison of accuracy
        z_ref = (z_ref.view('uint32') & np.uint32(0xffff0000)).view('float32')
        z_tri_dtype_str = 'bfloat16'
    else:
        z_ref = numpy_op(x).astype(getattr(np, z_dtype_str))
    # triton result
    z_tri = to_triton(numpy_random((1, ), dtype_str=z_dtype_str), device=device, dst_type=z_tri_dtype_str)
    kernel[(1, )](x_tri, z_tri, BLOCK=shape, num_ctas=num_ctas)
    z_tri = to_numpy(z_tri)
    # compare
    if op == 'sum' and dtype_str in integral_dtypes:
        # Integer sums wrap around, so a relative tolerance is meaningless.
        np.testing.assert_equal(z_ref, z_tri)
    elif op == 'sum':
        np.testing.assert_allclose(z_ref, z_tri, rtol=0.01)
    else:
        if 'tie-break-left' in op:
            # argmin and argmax can have multiple valid indices.
            # so instead we compare the values pointed by indices
            np.testing.assert_equal(x[z_ref], x[z_tri])
        else:
            np.testing.assert_equal(z_ref, z_tri)


@pytest.mark.parametrize("op", ["add", "and", "or", "xor"])
@pytest.mark.parametrize("dtype_str", ["int64", "uint64"])
@pytest.mark.parametrize("num_warps", [4, 32])
@pytest.mark.skipif(not is_cuda(), reason="Requires CUDA")
def test_reduce64_integer(op, dtype_str, num_warps, device):

    @triton.jit
    def combine(a, b):
        return a & b

    operator = {"add": "+", "and": "&", "or": "|", "xor": "^"}[op]
    combine = patch_kernel(combine, {"a & b": f"a {operator} b"})

    @triton.jit
    def kernel(X, Z):
        x = tl.load(X + tl.arange(0, 1024))
        tl.store(Z, tl.reduce(x, 0, combine))

    x = numpy_random((1024, ), "uint64")
    # Keep both words nontrivial, including their sign bits, after AND/OR.
    if op == "add":
        x[:32] = np.uint64(0xFFFFFFFFFFFFFFFF)
    elif op == "and":
        x |= np.uint64(0x87654321FEDCBA98)
    elif op == "or":
        x &= np.uint64(0x87654321FEDCBA98)
    x = x.view(dtype_str)
    output = to_triton(np.zeros(1, dtype=dtype_str), device=device)
    compiled = kernel[(1, )](to_triton(x, device=device), output, num_warps=num_warps)
    expected = np.sum(x, dtype=x.dtype) if op == "add" else getattr(np, f"bitwise_{op}").reduce(x)
    np.testing.assert_equal(to_numpy(output)[0], expected)
    if torch.cuda.get_device_capability()[0] >= 8:
        if op == "add":
            assert "redux.sync.add.s32" in compiled.asm["ptx"]
        else:
            assert compiled.asm["ptx"].count(f"redux.sync.{op}.b32") == 4


# TODO: [Qingyi] Fix argmin / argmax
reduce_configs1 = [(op, dtype, (1, 1024), axis, False)
                   for dtype in dtypes_with_bfloat16
                   for op in ['min', 'max', 'sum', 'argmin', 'argmax']
                   for axis in [1]]

# shape (128, 256) and (32, 1024) are not enabled on sm86 because the required shared memory
# exceeds the limit of 99KB
reduce2d_shapes = [(2, 32), (4, 32), (4, 128)]
# TODO: fix and uncomment
# , (32, 64), (64, 128)]
if is_cuda() and 'V100' in torch.cuda.get_device_name(0):
    reduce2d_shapes += [(128, 256) and (32, 1024)]

reduce_configs2 = [(op, 'float32', shape, axis, False)
                   for op in ['min', 'max', 'sum', 'argmin', 'argmax']
                   for shape in reduce2d_shapes
                   for axis in [0, 1]] + [(op, 'float32', [16, 32], None, False) for op in ['min', 'max', 'sum']]

reduce3d_shapes = [(2, 32, 16), (32, 2, 16), (32, 16, 2)]
reduce_configs3 = [(op, 'float32', shape, axis, False)
                   for op in ['min', 'max', 'sum', 'argmin', 'argmax']
                   for shape in reduce3d_shapes
                   for axis in [0, 1, 2]]
invalid_config = [('sum', 'float32', (32, 32), axis, False) for axis in [2, 3, -3]]
negative_config = [('xor_sum', 'int32', (4, 8), axis, keep_dims) for axis in [-1, -2] for keep_dims in [False, True]]
keep_dims_2d_configs = [(op, 'float32', (32, 32), axis, True)
                        for op in ['min', 'max', 'sum', 'argmin', 'argmax']
                        for axis in [0, 1]] + [(op, 'float32', (32, 32), None, True) for op in ['min', 'max', 'sum']]
keep_dims_3d_configs = [(op, 'float32', (32, 2, 16), axis, True)
                        for op in ['min', 'max', 'sum', 'argmin', 'argmax']
                        for axis in [0, 1, 2]] + [(op, 'float32', (32, 2, 16), None, True)
                                                  for op in ['min', 'max', 'sum']]
reduce_bool = [(op, 'bool', shape, axis, False) for op in ['xor_sum'] for shape in reduce2d_shapes for axis in [0, 1]]


@pytest.mark.interpreter
@pytest.mark.parametrize(
    "op, dtype_str, shape, axis, keep_dims", reduce_configs1 + reduce_configs2 + reduce_configs3 + invalid_config +
    negative_config + keep_dims_2d_configs + keep_dims_3d_configs + reduce_bool)
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_reduce(op, dtype_str, shape, axis, keep_dims, num_ctas, device):
    check_type_supported(dtype_str, device)  # bfloat16 on cc < 80 will not be tested

    @triton.jit
    def kernel(X, Z, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, IS_3D: tl.constexpr,
               AXIS: tl.constexpr, KEEP_DIMS: tl.constexpr, USE_I1: tl.constexpr):
        range_m = tl.arange(0, BLOCK_M)
        range_n = tl.arange(0, BLOCK_N)
        range_k = tl.arange(0, BLOCK_K)
        if IS_3D:
            x = tl.load(X + range_m[:, None, None] * BLOCK_N * BLOCK_K + range_n[None, :, None] * BLOCK_K +
                        range_k[None, None, :])
        else:
            x = tl.load(X + range_m[:, None] * BLOCK_N + range_n[None, :])
        if USE_I1:
            x = tl.cast(x, tl.int1)
        z = GENERATE_TEST_HERE
        z_ptr = Z
        if KEEP_DIMS and AXIS is None:
            if IS_3D:
                z_ptr = z_ptr[None, None, None]
            else:
                z_ptr = z_ptr[None, None]
        if IS_3D:
            if AXIS == 0:
                z_ptr = Z + range_n[:, None] * BLOCK_K + range_k[None, :]
            elif AXIS == 1 or AXIS == -2:
                z_ptr = Z + range_m[:, None] * BLOCK_K + range_k[None, :]
            elif AXIS == 2 or AXIS == -1:
                z_ptr = Z + range_m[:, None] * BLOCK_N + range_n[None, :]
        else:
            if AXIS == 0 or AXIS == -2:
                z_ptr = Z + range_n
            elif AXIS == 1 or AXIS == -1:
                z_ptr = Z + range_m
        if KEEP_DIMS and AXIS is not None:
            z_ptr = tl.expand_dims(z_ptr, axis=AXIS)
        tl.store(z_ptr, z)

    kernel = patch_kernel(kernel, {'GENERATE_TEST_HERE': f'tl.{op}(x, axis=AXIS, keep_dims=KEEP_DIMS)'})
    # input
    x = get_reduce_input(dtype_str, shape)
    x_tri = to_triton(x, device=device)
    numpy_op = {
        'sum': np.sum, 'max': np.max, 'min': np.min, 'argmin': np.argmin, 'argmax': np.argmax, 'xor_sum':
        np.bitwise_xor.reduce
    }[op]
    z_dtype_str = get_reduced_dtype(dtype_str, op)
    z_tri_dtype_str = z_dtype_str
    if z_dtype_str == 'bool':
        z_dtype_str = 'int8'

    # numpy result
    # Silence numpy error on axis out of bounds, to give triton a chance to fail
    np_axis = axis if axis is not None and -len(shape) <= axis < len(shape) else None
    if op not in ['argmin', 'argmax'] and dtype_str == 'bfloat16':
        z_dtype_str = 'float32'
        z_tri_dtype_str = 'bfloat16'
        z_ref = numpy_op(x, axis=np_axis, keepdims=keep_dims).astype(getattr(np, z_dtype_str))
        # trunc mantissa for a fair comparison of accuracy
        z_ref = (z_ref.view('uint32') & np.uint32(0xffff0000)).view('float32')
    else:
        z_ref = numpy_op(x, axis=np_axis, keepdims=keep_dims).astype(getattr(np, z_dtype_str))

    # triton result
    z_shape = z_ref.shape
    z_tri = to_triton(numpy_random(z_shape, dtype_str=z_dtype_str), device=device, dst_type=z_tri_dtype_str)
    BLOCK_K = 1 if len(shape) == 2 else shape[2]
    IS_3D = bool(len(shape) == 3)
    USE_I1 = dtype_str == 'bool'
    if axis is not None and not -len(shape) <= axis < len(shape):
        with pytest.raises(triton.TritonError):
            kernel[(1, )](x_tri, z_tri, BLOCK_M=shape[0], BLOCK_N=shape[1], BLOCK_K=BLOCK_K, IS_3D=IS_3D, AXIS=axis,
                          KEEP_DIMS=keep_dims, USE_I1=USE_I1, num_ctas=num_ctas)
        return
    else:
        kernel[(1, )](x_tri, z_tri, BLOCK_M=shape[0], BLOCK_N=shape[1], BLOCK_K=BLOCK_K, IS_3D=IS_3D, AXIS=axis,
                      KEEP_DIMS=keep_dims, USE_I1=USE_I1, num_ctas=num_ctas)

    z_tri = to_numpy(z_tri)

    # compare
    if op == 'sum' and dtype_str in integral_dtypes:
        # Integer sums wrap around, so a relative tolerance is meaningless.
        np.testing.assert_equal(z_ref, z_tri)
    elif op == 'sum':
        np.testing.assert_allclose(z_ref, z_tri, rtol=0.01)
    else:
        if op in ('argmin', 'argmax'):
            # argmin and argmax can have multiple valid indices.
            # so instead we compare the values pointed by indices
            z_ref_index = z_ref
            z_tri_index = z_tri
            if not keep_dims:
                z_ref_index = np.expand_dims(z_ref, axis=axis)
                z_tri_index = np.expand_dims(z_tri, axis=axis)
            z_ref_value = np.take_along_axis(x, z_ref_index, axis=axis)
            z_tri_value = np.take_along_axis(x, z_tri_index, axis=axis)
            np.testing.assert_equal(z_ref_value, z_tri_value)
        else:
            np.testing.assert_equal(z_ref, z_tri)


scan2d_shapes = [(8, 32), (16, 32), (32, 16), (2, 1024), (1024, 2), (32, 32), (1, 1024)]

scan_configs = [(op, type, shape, axis, reverse, num_warps)
                for num_warps in [4, 16]
                for type in ['int32', 'float32', 'bfloat16']
                for axis in [1, 0]
                for reverse in [True, False]
                for shape in scan2d_shapes
                for op in ['cumsum', 'cumprod', 'get_first_element', 'linear_recurrence', 'cummax', 'roll']]
negative_config = [('cumsum', 'float32', (32, 32), -1, False, 4)]


def test_sum_dtype(device):

    @triton.jit
    def kernel_dtype(out_ptr, init, in_dtype: tl.constexpr, out_dtype: tl.constexpr):
        x = tl.full((32, 32), init, dtype=in_dtype)
        x = tl.sum(x, dtype=out_dtype)
        tl.store(out_ptr, x.to(tl.int32))

    @triton.jit
    def kernel_default_int(out_ptr):
        x = tl.full((32, 32), 1, dtype=tl.int1)
        x = tl.sum(x)
        tl.store(out_ptr, x)

    @triton.jit
    def kernel_default_float(out_ptr):
        x = tl.full((32, 32), 1.0, dtype=tl.bfloat16)
        x = tl.sum(x)
        tl.store(out_ptr, x)

    out = torch.empty(1, dtype=torch.int32, device=device)
    kernel_dtype[(1, )](out, init=1, in_dtype=tl.int1, out_dtype=None)
    assert out[0] == 32 * 32

    kernel_dtype[(1, )](out, init=1, in_dtype=tl.int1, out_dtype=tl.int1)
    assert out[0] == 0

    kernel_dtype[(1, )](out, init=7, in_dtype=tl.int8, out_dtype=tl.int8)
    assert out[0] == (7 * 32 * 32) % 256

    kernel_dtype[(1, )](out, init=1, in_dtype=tl.int32, out_dtype=None)
    assert out[0] == 32 * 32

    kernel_default_int[(1, )](out)
    assert out[0] == 32 * 32

    out = torch.empty(1, dtype=torch.bfloat16, device=device)
    kernel_default_float[(1, )](out)
    torch.testing.assert_close(out[0], torch.tensor(32 * 32, dtype=torch.bfloat16, device=device))


# trivial associative but not commutative function
@triton.jit
def get_first_element(a, b):
    return a


# Compute x_i = a_i * x_{i-1} + b_i
@triton.jit
def linear_recurrence(a1, b1, a2, b2):
    return a1 * a2, b1 * a2 + b2


@triton.jit
def cummax(v0, i0, v1, i1):
    gt = v0 > v1
    return tl.where(gt, v0, v1), tl.where(gt, i0, i1)


@triton.jit
def roll(a1, b1_last, b1_cur, a2, b2_last, b2_cur):
    return a1 + a2, tl.where(a2 == 1, b1_cur, 0) + b2_last, b2_cur


@pytest.mark.interpreter
@pytest.mark.parametrize("op, dtype_str, shape, axis, reverse, num_warps", scan_configs + negative_config)
@pytest.mark.enable_warmup(min_capability=9)
def test_scan2d(op, dtype_str, shape, axis, reverse, num_warps, device):
    check_type_supported(dtype_str, device)
    if dtype_str == 'bfloat16':
        if op == 'cummax':
            pytest.skip("bfloat16 compare not supported before sm90")
        if op == 'linear_recurrence':
            pytest.skip("Skipping linear_recurrence scan on bfloat16 due to accuracy issues")
    numpy_dtype_str = 'float32' if dtype_str == 'bfloat16' else dtype_str

    # triton kernel
    @triton.jit
    def kernel(X, Y, Z, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, AXIS: tl.constexpr):
        range_m = tl.arange(0, BLOCK_M)
        range_n = tl.arange(0, BLOCK_N)
        x = tl.load(X + range_m[:, None] * BLOCK_N + range_n[None, :])
        y = tl.load(Y + range_m[:, None] * BLOCK_N + range_n[None, :])
        GENERATE_TEST_HERE
        tl.store(Z + range_m[:, None] * BLOCK_N + range_n[None, :], z)

    if op == 'cumsum' or op == 'cumprod':
        # This test compares against FP32 accumulation for BF16 inputs. Native
        # BF16 accumulation is covered separately by test_scan_bfloat16.
        scan_dtype = 'tl.float32' if dtype_str == 'bfloat16' else 'None'
        kernel = patch_kernel(
            kernel, {'GENERATE_TEST_HERE': f'z = tl.{op}(x, axis={axis}, reverse={reverse}, dtype={scan_dtype})'})
    elif op == 'get_first_element':
        kernel = patch_kernel(
            kernel,
            {'GENERATE_TEST_HERE': f'z = tl.associative_scan(x, axis={axis}, combine_fn={op}, reverse={reverse})'})
    elif op == 'cummax':
        rg = "range_m[:, None]" if axis == 0 else "range_n[None, :]"
        rg = f"tl.broadcast_to({rg}.to(tl.int64), [BLOCK_M, BLOCK_N])"
        kernel = patch_kernel(kernel, {
            'GENERATE_TEST_HERE':
            f'_, z = tl.associative_scan((x, {rg}), axis={axis}, combine_fn={op}, reverse={reverse})'
        })
    elif op == 'roll':
        assert op == 'roll'
        kernel = patch_kernel(
            kernel, {
                'GENERATE_TEST_HERE':
                f'_, z, _ = tl.associative_scan((1 + 0* x, 0 * x, x), axis={axis}, combine_fn={op}, reverse={reverse})'
            })
    else:
        assert op == 'linear_recurrence'
        kernel = patch_kernel(kernel, {
            'GENERATE_TEST_HERE':
            f'_, z = tl.associative_scan((x, y), axis={axis}, combine_fn={op}, reverse={reverse})'
        })
    # input
    rs = RandomState(17)
    if op == 'linear_recurrence' and dtype_str in int_dtypes:
        # If the numbers are too large the op will overflow
        # We sample numbers in -1, 0, 1
        x = rs.randint(-1, 2, shape, dtype=dtype_str)
        y = rs.randint(-1, 2, shape, dtype=dtype_str)
    else:
        x = numpy_random(shape, dtype_str=dtype_str, rs=rs)
        # y is just used in linear_recurrence
        y = numpy_random(shape, dtype_str=dtype_str, rs=rs)
    x_in = x
    if reverse:
        x_in = np.flip(x, axis)
    z = np.empty_like(x)
    x_tri = to_triton(x, device=device, dst_type=dtype_str)
    y_tri = to_triton(y, device=device, dst_type=dtype_str)
    if op == 'cumsum' or op == 'cumprod':
        numpy_op = {'cumsum': np.cumsum, 'cumprod': np.cumprod}[op]
        z_ref = numpy_op(x_in, axis=axis).astype(getattr(np, numpy_dtype_str))
        if reverse:
            z_ref = np.flip(z_ref, axis)

    elif op == 'cummax':
        # NumPy does not have cummax
        z = np.empty_like(x, dtype=np.int64)
        z_ref = np.empty_like(z) if is_compile_warmup() else torch.cummax(torch.from_numpy(x_in.copy()),
                                                                          axis=axis).indices.numpy()
        if reverse:
            z_ref = x_in.shape[axis] - np.flip(z_ref, axis) - 1
    elif op == 'roll':
        ROLL = 1
        z_ref = np.roll(x_in.copy(), ROLL, axis=axis)
        if axis == 0:
            z_ref[:ROLL] = 0
        else:
            z_ref[:, :ROLL] = 0

        if reverse:
            z_ref = np.flip(z_ref, axis)
    elif op == 'linear_recurrence':
        # Simplify to the axis=1 case
        x_ref = x.T if axis == 0 else x
        y_ref = y.T if axis == 0 else y
        if reverse:
            x_ref = np.flip(x_ref, 1)
            y_ref = np.flip(y_ref, 1)

        result = []
        for x_refi, y_refi in zip(x_ref, y_ref):
            li = []
            acc = 0
            for xi, yi in zip(x_refi, y_refi):
                acc = xi * acc + yi
                li.append(acc)
            result.append(li)
        z_ref = np.array(result)
        if reverse:
            z_ref = np.flip(z_ref, 1)

        if axis == 0:
            z_ref = z_ref.T
    else:
        assert op == 'get_first_element'
        z_ref = x
        if axis == 0:
            if reverse:
                z_ref[:-1] = x[-1]
            else:
                z_ref[1:] = x[0]
        else:
            if reverse:
                z_ref[:, :-1] = x[:, -1:]
            else:
                z_ref[:, 1:] = x[:, 0:1]

    # triton result
    # Keep the FP32 accumulation result for BF16 inputs.
    z_tri = to_triton(z, device=device)
    kernel[(1, )](x_tri, y_tri, z_tri, BLOCK_M=shape[0], BLOCK_N=shape[1], AXIS=axis, num_warps=num_warps)

    if is_compile_warmup():
        return
    z_tri = to_numpy(z_tri)
    # compare
    if dtype_str not in int_dtypes:
        if op == 'cumprod':
            np.testing.assert_allclose(z_ref, z_tri, rtol=0.01, atol=1e-3)
        else:
            np.testing.assert_allclose(z_ref, z_tri, rtol=0.01)
    else:
        np.testing.assert_equal(z_ref, z_tri)


@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("num_warps", [4, 8])
def test_scan_bfloat16(op, axis, reverse, num_warps, device):
    check_type_supported("bfloat16", device)

    @triton.jit
    def kernel(X, Y, OP: tl.constexpr, AXIS: tl.constexpr, REVERSE: tl.constexpr):
        offsets = tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
        x = tl.load(X + offsets)
        y = getattr(tl, OP)(x, axis=AXIS, reverse=REVERSE)
        tl.static_assert(y.dtype == tl.bfloat16)
        tl.store(Y + offsets, y)

    # Integer sums and products of powers of two are exact in BF16 here, so
    # the reference does not depend on the scan's association order.
    rs = RandomState(17)
    values = [-1.0, 1.0] if op == "cumsum" else [0.5, 1.0, 2.0]
    x = torch.tensor(rs.choice(values, (32, 32)), dtype=torch.bfloat16, device=device)
    x_ref = x.float().flip((axis, )) if reverse else x.float()
    expected = getattr(torch, op)(x_ref, dim=axis)
    if reverse:
        expected = expected.flip((axis, ))
    out = torch.empty_like(x)
    kernel[(1, )](x, out, op, axis, reverse, num_warps=num_warps)
    torch.testing.assert_close(out, expected.to(torch.bfloat16), rtol=0, atol=0)


# ---------------
# test histogram
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("M, N", [[2048, 2], [1024, 8], [1024, 128], [256, 512], [32, 512], [8, 512], [8, 2]])
def test_histogram(M, N, device):

    @triton.jit
    def histogram_kernel(x_ptr, z_ptr, M: tl.constexpr, N: tl.constexpr):
        offset1 = tl.arange(0, M)
        offset2 = tl.arange(0, N)
        x = tl.load(x_ptr + offset1)
        z = tl.histogram(x, N)
        bias = tl.full([M, N], 1, dtype=tl.int32)
        # check that histogram produces object compatible with broadcasting
        biased = z + bias
        tl.store(z_ptr + offset2, z)

    torch.manual_seed(17)
    x = torch.randint(0, N, (M, ), device=device, dtype=torch.int32)
    z = torch.empty(N, dtype=torch.int32, device=device)
    # torch.histc does not work when the input type is not float and the device is CPU
    # https://github.com/pytorch/pytorch/issues/74236
    # This is a workload by converting the input to float
    z_torch = torch.histc(x.float(), bins=N, min=0, max=N - 1)
    h = histogram_kernel[(1, )](x, z, M=M, N=N)
    assert (z_torch == z).all()
    if is_cuda() and not is_interpreter():
        assert "ATOMS.POPC.INC" in h.asm["sass"]


@pytest.mark.interpreter
def test_histogram_silent_data_corruption(device):

    @triton.jit
    def histogram_kernel(x_ptr, z_ptr):
        offset = tl.arange(0, 1)
        x = tl.load(x_ptr + offset)
        z = tl.histogram(x, 1)
        tl.store(z_ptr + offset, z)

    x = torch.ones(1, device=device, dtype=torch.int32)
    z = torch.ones(2, device=device, dtype=torch.int32)

    histogram_kernel[(1, )](x, z)
    assert z[1] == 1, f"Second element shouldn't be affected, expected_buffer=[1, 1], actual_buffer={z}"


@pytest.mark.interpreter
def test_histogram_out_of_range(device):

    @triton.jit
    def histogram_kernel(x_ptr, z_ptr, M: tl.constexpr, N: tl.constexpr):
        offsets = tl.arange(0, M)
        x = tl.load(x_ptr + offsets)
        z = tl.histogram(x, N)
        tl.store(z_ptr + tl.arange(0, N), z)

    N = 4
    x = torch.tensor([0, 1, 2, 3, N, N, N + 1, -1], device=device, dtype=torch.int32)
    z = torch.empty(N, device=device, dtype=torch.int32)

    histogram_kernel[(1, )](x, z, M=x.numel(), N=N)
    expected = torch.tensor([1, 1, 1, 1], device=device, dtype=torch.int32)
    torch.testing.assert_close(z, expected)


# ------------------------
# test histogram with mask
# ------------------------


@pytest.mark.interpreter
@pytest.mark.parametrize("M, N", [[2048, 2], [1024, 8], [1024, 128], [256, 512], [32, 512], [8, 512], [8, 2]])
def test_histogram_mask(M, N, device):

    @triton.jit
    def histogram_kernel(x_ptr, z_ptr, M: tl.constexpr, N: tl.constexpr):
        offset1 = tl.arange(0, 2 * M)
        offset2 = tl.arange(0, N)
        mask = offset1 < M
        x = tl.load(x_ptr + offset1)
        z = tl.histogram(x, N, mask)
        tl.store(z_ptr + offset2, z)

    torch.manual_seed(17)
    x1 = torch.randint(0, N, (M, ), device=device, dtype=torch.int32)
    x = torch.cat((x1, x1), 0)
    z = torch.empty(N, dtype=torch.int32, device=device)
    # torch.histc does not work when the input type is not float and the device is CPU
    # https://github.com/pytorch/pytorch/issues/74236
    # This is a workload by converting the input to float
    z_torch = torch.histc(x1.float(), bins=N, min=0, max=N - 1)
    histogram_kernel[(1, )](x, z, M=M, N=N)
    assert (z_torch == z).all()


@pytest.mark.interpreter
@pytest.mark.parametrize("M, N", [[1024, 64], [4096, 128]])
def test_histogram_compare_mask(M, N, device):

    @triton.jit
    def histogram_kernel(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
        offsets = tl.arange(0, M)
        x = tl.load(x_ptr + offsets)
        hist = tl.histogram(x, N)
        bins = tl.arange(0, N)
        mask = hist > 0
        tl.store(out_ptr + bins, hist, mask=mask)

    torch.manual_seed(17)
    x = torch.randint(0, N, (M, ), device=device, dtype=torch.int32)
    out = torch.zeros(N, dtype=torch.int32, device=device)
    ref = torch.histc(x.float(), bins=N, min=0, max=N - 1).to(torch.int32)
    histogram_kernel[(1, )](x, out, M=M, N=N)
    assert (out == ref).all(), f"expected {ref}, got {out}"


@pytest.mark.parametrize("M, N", [(1, 64), (2, 32), (4, 16), (8, 8), (16, 4), (32, 2), (64, 1)])
def test_scan_1d(M, N, device):

    @triton.jit
    def scan_kernel(out_ptr, in_ptr, M: tl.constexpr, N: tl.constexpr):
        input = tl.load(in_ptr + tl.arange(0, M))
        output = tl.cumsum(input).reshape([1, M]).broadcast_to([N, M])
        tl.store(out_ptr + tl.arange(0, M * N), output.reshape([M * N]))

    x = torch.randint(-100, 100, (M, ), dtype=torch.int32, device=device)
    output = torch.empty(M * N, dtype=torch.int32, device=device)

    scan_kernel[(1, )](output, x, M, N)

    ref = torch.cumsum(x, dim=0).reshape([1, M]).broadcast_to([N, M]).reshape([M * N])
    torch.testing.assert_close(ref.to(torch.int32), output, atol=0, rtol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("op", ['sum', 'max', 'min'])
@pytest.mark.parametrize("BLOCK_N", [32, 64, 128])
@pytest.mark.parametrize("N", [512, 1024, 2048])
@pytest.mark.parametrize("num_pid_n", [2, 4])
def test_optimize_thread_locality(op, BLOCK_N, N, num_pid_n, device):

    @triton.jit
    def kernel(X, Y, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        start_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        num_pid_n = tl.num_programs(1)
        local = INITIALIZE_PATCH
        off_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        for start_n in range(pid_n, tl.cdiv(N, BLOCK_N), num_pid_n):
            off_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
            Xs = X + off_m[:, None] * N + off_n[None, :]
            x = tl.load(Xs)
            local = ACCUMULATE_PATCH
        tl.store(Y + off_m * num_pid_n + pid_n, local)

    initialize_patch = {
        'sum': 'tl.zeros([BLOCK_M], dtype=tl.float32)',
        'max': 'tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)',
        'min': 'tl.full([BLOCK_M], float("inf"), dtype=tl.float32)',
    }[op]
    reduce_patch = {
        'sum': 'local + tl.sum(x, axis=1)',
        'max': 'tl.maximum(local, tl.max(x, axis=1))',
        'min': 'tl.minimum(local, tl.min(x, axis=1))',
    }[op]
    numpy_op = {
        'sum': np.sum,
        'max': np.max,
        'min': np.min,
    }[op]
    kernel = patch_kernel(kernel, {'ACCUMULATE_PATCH': reduce_patch, 'INITIALIZE_PATCH': initialize_patch})
    torch.manual_seed(0)
    BLOCK_M = 32
    x = torch.randn((BLOCK_M, N), dtype=torch.float32, device=device)
    y = torch.randn((BLOCK_M, num_pid_n), dtype=torch.float32, device=device)
    h = kernel[(1, num_pid_n, 1)](x, y, N, BLOCK_M, BLOCK_N)
    if not is_interpreter():
        assert h.asm['ttgir'].count(
            '"tt.reduce"') == 2, "tt.reduce should be called twice, otherwise the optimization didn't work"
    y_ref = numpy_op(x.cpu().numpy(), axis=1, keepdims=True)
    y_tri = numpy_op(y.cpu().numpy(), axis=1, keepdims=True)
    np.testing.assert_allclose(y_tri, y_ref, rtol=0.01, atol=1e-3)


@pytest.mark.interpreter
def test_optimize_thread_locality_preserves_rows(device):

    @triton.jit
    def kernel(x, y):
        rows = tl.arange(0, 256)
        result = tl.zeros((256, ), dtype=tl.float32)
        for _ in range(2):
            values = tl.load(x + rows[:, None] + 256 * tl.arange(0, 2)[None, :])
            result += tl.sum(values, axis=1)
        tl.store(y + rows, result)

    x = torch.arange(256, device=device, dtype=torch.float32).repeat(2)
    y = torch.empty(256, device=device)
    kernel[(1, )](x, y, num_warps=1)
    torch.testing.assert_close(y, 4 * x[:256])


def test_no_rematerialization_op():

    if torch.version.hip:
        pytest.skip("test not supported on AMD")

    @triton.jit
    def kernel(
        input_data,
        sum_output,
        out_1,
        BLOCK_SIZE: tl.constexpr,
        DATA_DIM: tl.constexpr,
        DATA_LEN: tl.constexpr,
        loop_stages: tl.constexpr,
    ):
        tl.static_assert(DATA_LEN % BLOCK_SIZE == 0)
        for curr_block_idx in tl.range(0, DATA_LEN // BLOCK_SIZE, num_stages=loop_stages):
            my_idxs = BLOCK_SIZE * curr_block_idx + tl.arange(0, BLOCK_SIZE)
            values = tl.load(input_data + DATA_DIM * my_idxs[:, None] + tl.arange(0, DATA_DIM)[None, :])
            accum = tl.sum(values, axis=-1).to(tl.float32)
            tl.store(sum_output + my_idxs, accum)
            sum_plus_0 = tl.full((1, 2), 0, tl.float32) + accum[:, None]
            tl.store(out_1 + my_idxs[:, None] * 2 + tl.arange(0, 2)[None, :], sum_plus_0)

    device = "cuda"
    data_len = 32
    data_dim = 64
    torch.manual_seed(0)
    input_data = torch.randn((data_len, data_dim), dtype=torch.float32, device=device)
    sum_output = torch.full((data_len, ), -1, dtype=torch.float32, device=device)
    out_1 = torch.full((data_len, 2), -1, dtype=torch.float32, device=device)
    compiled_kernel = kernel.warmup(
        input_data=input_data,
        sum_output=sum_output,
        out_1=out_1,
        DATA_DIM=data_dim,
        DATA_LEN=data_len,
        BLOCK_SIZE=16,
        num_warps=1,
        loop_stages=2,
        grid=(1, ),
    )
    assert compiled_kernel.asm["ttgir"].count('"tt.reduce"') == 1, "we shouldn't rematerialize tt.reduce"


@triton.jit
def _welford_combine(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
    delta = mean_2 - mean_1
    new_weight = weight_1 + weight_2
    w2_over_w = weight_2 / new_weight
    return (
        mean_1 + delta * w2_over_w,
        m2_1 + m2_2 + delta * delta * weight_1 * w2_over_w,
        new_weight,
    )


@triton.jit
def _sum_combine(a, b):
    return a + b


@pytest.mark.interpreter
@pytest.mark.parametrize("shape, axis, keep_dims", [((512, ), 0, False), ((4, 8), None, False),
                                                    ((2, 4, 8), None, True)])
def test_generic_reduction(device, shape, axis, keep_dims):

    @triton.jit
    def var_mean_kernel(X, out_mean, out_var, out_sum0, out_sum1, BLOCK: tl.constexpr, SHAPE: tl.constexpr,
                        AXIS: tl.constexpr, KEEP_DIMS: tl.constexpr):
        xindex = tl.arange(0, BLOCK)
        x = tl.reshape(tl.load(X + xindex), SHAPE)
        mean = x
        m2 = tl.zeros_like(x)
        weight = tl.full(x.shape, 1, x.dtype)
        # Test return a tuple and a single value
        sum0, = tl.reduce((x, ), AXIS, _sum_combine, keep_dims=KEEP_DIMS)
        sum1 = tl.reduce(x, AXIS, _sum_combine, keep_dims=KEEP_DIMS)
        # Test multiple values in a tuple
        (mean, m2, weight) = tl.reduce((mean, m2, weight), AXIS, _welford_combine, keep_dims=KEEP_DIMS)
        tl.store(out_mean, tl.reshape(mean, ()))
        tl.store(out_var, tl.reshape(m2 / weight, ()))
        tl.store(out_sum0, tl.reshape(sum0, ()))
        tl.store(out_sum1, tl.reshape(sum1, ()))

    x = torch.rand(shape, device=device)
    expect_var, expect_mean = torch.var_mean(x, dim=axis, correction=0, keepdim=keep_dims)
    sum_ref = torch.sum(x, dim=axis, keepdim=keep_dims)
    out_mean = torch.empty_like(expect_mean)
    out_var = torch.empty_like(expect_var)
    sum0 = torch.empty_like(sum_ref)
    sum1 = torch.empty_like(sum_ref)

    var_mean_kernel[(1, )](x, out_mean, out_var, sum0, sum1, BLOCK=x.numel(), SHAPE=shape, AXIS=axis,
                           KEEP_DIMS=keep_dims)
    torch.testing.assert_close(out_mean, expect_mean)
    torch.testing.assert_close(out_var, expect_var)
    torch.testing.assert_close(sum0, sum_ref)
    torch.testing.assert_close(sum1, sum_ref)


# ---------------
# test permute
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str, shape, perm", [(dtype, shape, perm)
                                                    # TODO: bfloat16
                                                    for dtype in ['float8e4b15', 'float16', 'float32']
                                                    for shape in [(64, 64), (128, 128)]
                                                    for perm in [(1, 0)]])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_permute(dtype_str, shape, perm, num_ctas, device):
    check_type_supported(dtype_str, device)  # bfloat16 on cc < 80 will not be tested
    if dtype_str == "float8e4b15" and (is_hip() or (is_cuda() and torch.cuda.get_device_capability() >= (9, 0))):
        pytest.skip("float8e4b15 not supported on ROCm or CUDA >= 9.0")

    # triton kernel
    @triton.jit
    def kernel(X, stride_xm, stride_xn, Z, stride_zm, stride_zn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        off_m = tl.arange(0, BLOCK_M)
        off_n = tl.arange(0, BLOCK_N)
        Xs = X + off_m[:, None] * stride_xm + off_n[None, :] * stride_xn
        Zs = Z + off_m[:, None] * stride_zm + off_n[None, :] * stride_zn
        tl.store(Zs, tl.load(Xs))

    # input
    x = numpy_random(shape, dtype_str=dtype_str)
    # triton result
    z_tri = to_triton(np.empty_like(x), device=device, dst_type=dtype_str)
    z_tri_contiguous = to_triton(np.empty_like(x), device=device, dst_type=dtype_str)
    x_tri = to_triton(x, device=device, dst_type=dtype_str)
    pgm = kernel[(1, 1)](x_tri, x_tri.stride(0), x_tri.stride(1), z_tri, z_tri.stride(1), z_tri.stride(0),
                         BLOCK_M=shape[0], BLOCK_N=shape[1], num_ctas=num_ctas)
    pgm_contiguous = kernel[(1, 1)](x_tri, x_tri.stride(1),
                                    x_tri.stride(0), z_tri_contiguous, z_tri_contiguous.stride(0),
                                    z_tri_contiguous.stride(1), BLOCK_M=shape[0], BLOCK_N=shape[1], num_ctas=num_ctas)
    if dtype_str == 'float8e4b15':
        z_tri = z_tri.base
        z_tri_contiguous = z_tri_contiguous.base
    # numpy result
    z_ref = x.transpose(*perm)
    # compare
    np.testing.assert_allclose(to_numpy(z_tri), z_ref)
    np.testing.assert_allclose(to_numpy(z_tri_contiguous), z_ref)

    if not is_cuda():
        return

    # parse ptx to make sure ld/st are vectorized
    ptx = pgm.asm['ptx']
    _assert_128bit_global_memory(ptx, 'ld')
    _assert_128bit_global_memory(ptx, 'st')
    ptx = pgm_contiguous.asm['ptx']
    _assert_128bit_global_memory(ptx, 'ld')
    _assert_128bit_global_memory(ptx, 'st')


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ["int32", "int8"])
@pytest.mark.parametrize("shape", [(2, 4), (16, 16)])
@pytest.mark.parametrize("perm", list(itertools.permutations([0, 1])))
def test_trans_2d(dtype_str, shape, perm, device):

    @triton.jit
    def kernel(In, Out, in_shape1: tl.constexpr, in_shape2: tl.constexpr, ou_shape1: tl.constexpr,
               ou_shape2: tl.constexpr, trans1: tl.constexpr, trans2: tl.constexpr):
        in_offs = tl.arange(0, in_shape1)[:, None] * in_shape2 + tl.arange(0, in_shape2)[None, :]
        ou_offs = tl.arange(0, ou_shape1)[:, None] * ou_shape2 + tl.arange(0, ou_shape2)[None, :]
        tl.store(Out + ou_offs, tl.permute(tl.load(In + in_offs), (trans1, trans2)))

    input = torch.arange(math.prod(shape), dtype=getattr(torch, dtype_str), device=device).reshape(shape)
    expected = torch.permute(input, perm)
    # Don't do zeros_like -- that copies the layout, which we don't want.
    actual = torch.zeros(expected.shape, dtype=getattr(torch, dtype_str), device=device)

    kernel[(1, )](input, actual, *shape, *[shape[i] for i in perm], *perm)

    np.testing.assert_equal(to_numpy(expected), to_numpy(actual))


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ["int32", "int8"])
@pytest.mark.parametrize("shape", [(2, 2, 8, 64), (4, 4, 4, 16)])
@pytest.mark.parametrize("perm", list(itertools.permutations([0, 1, 2, 3])))
def test_trans_4d(dtype_str, shape, perm, device, with_allocator):

    @triton.jit
    def kernel(In, Out,  #
               in_shape1: tl.constexpr, in_shape2: tl.constexpr, in_shape3: tl.constexpr, in_shape4: tl.constexpr,
               ou_shape1: tl.constexpr, ou_shape2: tl.constexpr, ou_shape3: tl.constexpr, ou_shape4: tl.constexpr,
               trans1: tl.constexpr, trans2: tl.constexpr, trans3: tl.constexpr, trans4: tl.constexpr):
        in_desc = tl.make_tensor_descriptor(
            base=In,
            shape=[in_shape1, in_shape2, in_shape3, in_shape4],
            strides=[in_shape4 * in_shape3 * in_shape2, in_shape4 * in_shape3, in_shape4, 1],
            block_shape=[in_shape1, in_shape2, in_shape3, in_shape4],
        )
        out_desc = tl.make_tensor_descriptor(
            base=Out,
            shape=[ou_shape1 * ou_shape2 * ou_shape3 * ou_shape4],
            strides=[1],
            block_shape=[ou_shape1 * ou_shape2 * ou_shape3 * ou_shape4],
        )
        val = in_desc.load([0, 0, 0, 0]).permute((trans1, trans2, trans3, trans4))
        out_desc.store([0], val.reshape(out_desc.block_shape))

    input = torch.arange(math.prod(shape), dtype=getattr(torch, dtype_str), device=device).reshape(shape)
    expected = torch.permute(input, perm)
    # Don't do zeros_like -- that copies the layout, which we don't want.
    actual = torch.zeros(expected.shape, dtype=getattr(torch, dtype_str), device=device)

    kernel[(1, )](input, actual, *shape, *[shape[i] for i in perm], *perm, num_warps=8)

    np.testing.assert_equal(to_numpy(expected), to_numpy(actual))


# ---------------
# test dot
# ---------------


def convert_fp8_to_fp32(x, device, dtype_str):
    if dtype_str == 'float8e4nv':
        return torch.tensor(x, device=device).view(torch.float8_e4m3fn).to(torch.float32)
    elif dtype_str == 'float8e5':
        return torch.tensor(x, device=device).view(torch.float8_e5m2).to(torch.float32)
    elif dtype_str == 'float8e4b8':
        return torch.tensor(x, device=device).view(torch.float8_e4m3fnuz).to(torch.float32)
    elif dtype_str == 'float8e5b16':
        return torch.tensor(x, device=device).view(torch.float8_e5m2fnuz).to(torch.float32)
    raise AssertionError("Unsupported float8 dtype")


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
def get_test_dot_base_cases():
    return [(*shape, 4, False, False, epilogue, input_precision, in_dtype, out_dtype, 1, None)
            for shape in [(64, 64, 64), (32, 32, 32), (16, 16, 16)]
            for epilogue in ['none', 'trans', 'add-matrix', 'add-rows', 'add-cols', 'softmax', 'chain-dot']
            for input_precision in ['tf32', 'tf32x3', 'ieee', 'bf16x3', 'bf16x6']
            for in_dtype, out_dtype in [('float16', 'float16'), ('float16',
                                                                 'float32'), ('float32',
                                                                              'float32'), ('float64', 'float64')]
            if not (input_precision != 'ieee' and (in_dtype in ['float16']))]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
def get_test_dot_small_fp64_cases():
    return [(*shape, 1, False, False, 'none', 'ieee', 'float64', 'float64', 1, None)
            for shape in [(8, 8, 4), (8, 8, 8), (16, 8, 4), (8, 8, 16)]]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
def get_test_dot_softmax():
    return [(128, 128, 64, 8, False, False, 'softmax', 'ieee', 'float16', 'float32', 1, None)]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
def get_test_dot_mixed_sizes_cases():
    available_kpack = [1, 2 if (is_hip() and not is_hip_cdna4()) else 1]
    available_precision = ["tf32" if is_cuda() else "ieee"]
    return [
        (*shape_nw, col_a, col_b, 'none', input_precision, in_dtype, out_dtype, kpack, None)
        for shape_nw in [[128, 256, 32, 8], [128, 16, 32, 4], [32, 128, 64, 4], [128, 128, 64, 4], [64, 128, 128, 4],
                         [32, 128, 64, 2], [64, 64, 32, 4], [32, 32, 128, 16], [128, 128, 64, 2], [64, 128, 128, 2]]
        for input_precision in available_precision
        for col_a in [True, False]
        for col_b in [True, False]
        for in_dtype, out_dtype in [('int8', 'int8'), ('float16', 'float16'), ('float16',
                                                                               'float32'), ('float32', 'float32')]
        for kpack in available_kpack
    ]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
# introduced in #2370
def get_test_dot_transposed_op_base_cases():
    return [(64, 64, 64, 4, col_a, col_b, 'none', 'ieee', 'float32', 'float32', 1, None)
            for col_a in [True, False]
            for col_b in [True, False]]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
# Introduced in #2750
def get_test_dot_h100_shortcut_cases():
    return [(64, 64, 64, 4, False, False, 'chain-dot', 'ieee', 'bfloat16', 'float32', 1, None)]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
# introduced in #3908
def get_test_dot_mfma_edge_cases():
    if not (is_hip_cdna() or is_hip_cdna5()):
        return []
    return [(16, 16, 8, 4, False, False, 'None', 'ieee', 'float32', 'float32', 1, None),
            (32, 16, 8, 4, False, False, 'None', 'ieee', 'float16', 'float16', 1, None)]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
# introduced in #3370
def get_test_dot_fp8_output_cases():
    return [(128, 128, 64, 4, False, False, 'chain-dot', 'ieee', float8_type, 'float32', 1, None)
            for float8_type in ["float8e5", "float8e4nv"]]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
# introduced in #5406
def get_test_dot_small_k_mfma_cases():
    if not (is_hip_cdna() or is_hip_cdna5()):
        return []
    return [(32, 32, k_size, 4, False, False, 'None', 'ieee', in_dtype, out_dtype, 1, mma_nonk_size)
            for k_size in [1, 2, 4, 8]
            for in_dtype, out_dtype in [('float16', 'float32'), ('int8', 'int32')]
            for mma_nonk_size in mma_nonk_sizes]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size
# introduced in #4516
def get_test_dot_small_mn_mfma_cases():
    if not (is_hip_cdna() or is_hip_cdna5()):
        return []
    return [(*shape_nw, False, False, epilogue, 'ieee', in_dtype, out_dtype, 1, None)
            for shape_nw in [(4, 64, 64, 1), (64, 4, 64, 1)]
            for epilogue in ['none', 'trans', 'add-matrix', 'add-rows', 'add-cols']
            for in_dtype, out_dtype in [('float16', 'float16'), ('float32', 'float32')]]


# M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype,
# out_dtype, kpack, mma_nonk_size
def get_test_dot_kpack_kwidth_mfma_cases():
    if not is_hip_cdna():
        return []
    return [
        # Small K with kpack=2 forces the kPack guard for symmetric MFMA shapes.
        (64, 64, 16, 4, False, False, 'None', 'ieee', 'float16', 'float32', 2, 16),
        (64, 64, 16, 4, False, False, 'None', 'ieee', 'bfloat16', 'float32', 2, 16),
        # Asymmetric 64x4 / 4x64 MFMA shapes with kpack=2.
        (64, 4, 32, 1, False, False, 'None', 'ieee', 'float32', 'float32', 2, None),
        (4, 64, 32, 1, False, False, 'None', 'ieee', 'float32', 'float32', 2, None),
    ]


def get_test_dot_double_rate_cases():
    if not (is_hip_cdna() or is_hip_cdna5()):
        return []
    return [(32, 32, 16, 4, False, False, 'None', 'ieee', 'float16', 'float32', 1, None),
            (32, 32, 16, 4, False, False, 'None', 'ieee', 'bfloat16', 'float32', 1, None),
            (16, 16, 32, 4, False, False, 'None', 'ieee', 'float16', 'float32', 1, None),
            (16, 16, 32, 4, False, False, 'None', 'ieee', 'bfloat16', 'float32', 1, None)]


def get_test_dot_vdot2_cases():
    if not (is_hip_cdna() or is_hip_cdna5()):
        return []
    return [(4, 32, 32, 4, False, False, 'None', 'ieee', 'float16', 'float32', 1, None),
            (4, 32, 32, 4, False, False, 'None', 'ieee', 'bfloat16', 'float32', 1, None)]


def get_test_dot_small_mn_wmma_cases():
    if not is_hip_cdna5():
        return []
    return [(*shape_nw, False, False, 'none', 'ieee', 'float16', 'float32', 1, None)
            for shape_nw in [(8, 8, 32, 1), (8, 32, 32, 1), (32, 8, 32, 1)]]


def get_test_dot_small_k_wmma_cases():
    if not is_hip_cdna5():
        return []
    return [(16, 64, k_size, 4, False, False, 'none', 'ieee', 'float32', 'float32', 1, None) for k_size in [2]] + \
           [(16, 64, k_size, 4, False, False, 'none', 'ieee', 'float16', 'float32', 1, None) for k_size in [2, 4, 8, 16, 32]] + \
           [(16, 64, k_size, 4, False, False, 'none', 'ieee', 'float8e5', 'float32', 1, None) for k_size in [2, 4, 8, 16, 32, 64]]


def get_test_small_dots_cases():
    if not is_cuda():
        return []
    return [(2, 4, 32, 1, False, False, 'None', 'ieee', 'float16', 'float32', 1, None),
            (1, 2, 32, 1, False, False, 'None', 'ieee', 'float8e5', 'float32', 1, None),
            (16, 8, 8, 1, False, False, 'none', 'bf16x3', 'float32', 'float32', 1, None),
            (16, 8, 8, 1, False, False, 'none', 'bf16x6', 'float32', 'float32', 1, None),
            # N=8: TF32 K=8 (wgmma.m64n8k8, sm90+) and FP16 K=16 (wgmma.m64n8k16)
            (64, 8, 8, 4, False, False, 'None', 'tf32', 'float32', 'float32', 1, None),
            (64, 8, 16, 4, False, False, 'None', 'ieee', 'float16', 'float32', 1, None)]


@pytest.mark.interpreter
@pytest.mark.parametrize(
    "M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size",
    get_test_dot_vdot2_cases() + \
    get_test_dot_double_rate_cases() + \
    get_test_dot_base_cases() + \
    get_test_dot_mixed_sizes_cases() + \
    get_test_dot_transposed_op_base_cases() + \
    get_test_dot_h100_shortcut_cases() + \
    get_test_dot_mfma_edge_cases() + \
    get_test_dot_fp8_output_cases() + \
    get_test_dot_small_k_mfma_cases() + \
    get_test_dot_small_mn_mfma_cases() + \
    get_test_dot_kpack_kwidth_mfma_cases() + \
    get_test_dot_small_mn_wmma_cases() + \
    get_test_dot_small_k_wmma_cases() + \
    get_test_dot_softmax() + \
    get_test_small_dots_cases() + \
    get_test_dot_small_fp64_cases())
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.enable_warmup(min_capability=9)
def test_dot(M, N, K, num_warps, col_a, col_b, epilogue, input_precision, in_dtype, out_dtype, kpack, mma_nonk_size,
             num_ctas, device):
    bf16_k8 = K == 8 and in_dtype == 'float32' and input_precision in ('bf16x3', 'bf16x6')
    if is_interpreter():
        if in_dtype == 'bfloat16':
            pytest.skip("bfloat16 is not supported in the interpreter")
        if input_precision == "bf16x3" or input_precision == "bf16x6":
            pytest.skip(f"input_precision {input_precision} is not supported in the interpreter")
    else:
        if not is_hip() and K < 16:
            tf32_n8 = (in_dtype == 'float32' and N == 8 and K == 8 and input_precision == 'tf32')
            if in_dtype != 'float64' and not (tf32_n8 or bf16_k8):
                pytest.skip("small dots are supported only on HIP at the moment")
        if is_cuda():
            capability = torch.cuda.get_device_capability()

            if capability[0] < 7:
                pytest.skip("Only test tl.dot() on devices with sm >= 70")
            if capability[0] < 8:
                if capability[1] == 0 and in_dtype == 'int8':
                    pytest.skip("Only test int8 on devices with sm >= 75")
                if input_precision != "ieee":
                    pytest.skip("Only test tf32 on devices with sm >= 80")
            if capability[0] == 7:
                if (M, N, K, num_warps) in [(128, 256, 32, 8), (64, 128, 128, 4), (64, 128, 128, 2)]:
                    pytest.skip("shared memory out of resource")
                if out_dtype == 'float16':
                    # TODO: support out_dtype=float16 for tl.dot on V100
                    pytest.skip("Only test out_dtype=float16 on devices with sm >=80")
            if capability[0] < 9 and in_dtype == 'float8e4nv':
                pytest.skip("float8e4nv not supported on sm <= 80")
            if in_dtype == 'float64' and input_precision != 'ieee':
                pytest.skip("Only IEEE precision is supported for float64 dot")

        if is_hip():
            if in_dtype in ("float8e5", "float8e4nv") and not (is_hip_cdna5() or is_hip_cdna4() or is_hip_rdna4m()
                                                               or is_hip_rdna4()):
                pytest.skip(f"{in_dtype} only supported on CDNA4, RDNA4 and above")
            if in_dtype in ("float8e5b16", "float8e4b8") and not is_hip_cdna3():
                pytest.skip(f"{in_dtype} only supported on CDNA3")
            if input_precision in ("bf16x3", "bf16x6") and is_hip_cdna5():
                pytest.skip(f"{input_precision} not fully supported on CDNA5")
            if not ((input_precision in ("bf16x3", "bf16x6")) or (input_precision == "ieee") or
                    (input_precision == "tf32" and is_hip_cdna3())):
                pytest.skip(f"{input_precision} not supported on HIP")
            if kpack == 2 and in_dtype == 'int8' and K < 64:
                pytest.skip("kpack too large for K")
            if in_dtype == 'float64':
                pytest.skip("float64 not supported on HIP yet")

        if not is_hip() and kpack == 2:
            pytest.skip("Skip duplicated tests on nv path")

    torch.backends.cuda.matmul.allow_tf32 = input_precision == "tf32"

    if num_ctas > 1 and in_dtype == 'int8':
        # FIXME: mma v2 with num_ctas > 1 does not work
        pytest.skip()
    # triton kernel
    @triton.jit
    def kernel(X, stride_xm, stride_xk, Y, stride_yk, stride_yn, W, stride_wn, stride_wl, Z, stride_zm, stride_zn, Bias,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ADD_MATRIX: tl.constexpr,
               ADD_ROWS: tl.constexpr, ADD_COLS: tl.constexpr, INPUT_PRECISION: tl.constexpr, DO_SOFTMAX: tl.constexpr,
               CHAIN_DOT: tl.constexpr, COL_A: tl.constexpr, COL_B: tl.constexpr, out_dtype: tl.constexpr = tl.float32):
        off_m = tl.arange(0, BLOCK_M)
        off_n = tl.arange(0, BLOCK_N)
        off_l = tl.arange(0, BLOCK_N)
        off_k = tl.arange(0, BLOCK_K)
        Xs = X + off_m[:, None] * stride_xm + off_k[None, :] * stride_xk
        Ys = Y + off_k[:, None] * stride_yk + off_n[None, :] * stride_yn
        Ws = W + off_n[:, None] * stride_wn + off_l[None, :] * stride_wl
        Zs = Z + off_m[:, None] * stride_zm + off_n[None, :] * stride_zn
        x = tl.load(Xs)
        y = tl.load(Ys)
        z = tl.dot(x, y, input_precision=INPUT_PRECISION, out_dtype=out_dtype)
        if ADD_MATRIX:
            Bs = Bias + off_m[:, None] * stride_zm + off_n[None, :] * stride_zn
            z += tl.load(Bs)
        if ADD_ROWS:
            ZRs = Bias + off_m * stride_zm
            z += tl.load(ZRs)[:, None]
        if ADD_COLS:
            ZCs = Bias + off_n * stride_zn
            z += tl.load(ZCs)[None, :]
        if DO_SOFTMAX:
            z_max = tl.max(z, 1)
            z = z - z_max[:, None]
            num = tl.exp(z.to(tl.float32)).to(z_max.dtype)
            den = tl.sum(num, 1)
            z = num / den[:, None]
        if CHAIN_DOT:
            w = tl.load(Ws)
            z = tl.dot(z.to(w.dtype), w, input_precision=INPUT_PRECISION, out_dtype=out_dtype)
        tl.store(Zs, z)

    # input
    rs = RandomState(17)
    if col_a:
        x = numpy_random((K, M), dtype_str=in_dtype, rs=rs).T
    else:
        x = numpy_random((M, K), dtype_str=in_dtype, rs=rs)
    if col_b:
        y = numpy_random((N, K), dtype_str=in_dtype, rs=rs).T
    else:
        y = numpy_random((K, N), dtype_str=in_dtype, rs=rs)
    w = numpy_random((N, N), dtype_str=in_dtype, rs=rs)
    if 'int' not in in_dtype and 'float8' not in in_dtype:
        x *= .1
        y *= .1
    if in_dtype == 'float32' and input_precision in ["tf32", "bf16x3", "bf16x6"]:
        x = (x.view('uint32') & np.uint32(0xffffe000)).view('float32')
        y = (y.view('uint32') & np.uint32(0xffffe000)).view('float32')
        w = (w.view('uint32') & np.uint32(0xffffe000)).view('float32')
    x_tri = to_triton(x, device=device, dst_type=in_dtype)
    y_tri = to_triton(y, device=device, dst_type=in_dtype)
    w_tri = to_triton(w, device=device, dst_type=in_dtype)
    # triton result
    if out_dtype == 'int8':
        z = 1 + numpy_random((M, N), dtype_str='int32', rs=rs)
    else:
        z = 1 + numpy_random((M, N), dtype_str=in_dtype, rs=rs) * .1

    z_tri = to_triton(z, device=device)
    if epilogue == 'trans':
        z_tri = torch.as_strided(z_tri, (M, N), [1, M])
    bias_tri = torch.clone(z_tri)

    if out_dtype == 'int8':
        out_dtype = tl.int8
    elif out_dtype == 'float16' and epilogue != 'softmax':
        # TODO: for out_dtype == 'float16' and epilogue == 'softmax', it will
        # fail with the following error: 'llvm.fmul' op requires the same type
        # for all operands and results
        out_dtype = tl.float16
    else:
        out_dtype = tl.float32

    kern_kwargs = {
        'COL_A': col_a, 'COL_B': col_b, 'BLOCK_M': M, 'BLOCK_K': K, 'BLOCK_N': N, 'ADD_MATRIX':
        epilogue == 'add-matrix', 'ADD_ROWS': epilogue == 'add-rows', 'ADD_COLS': epilogue == 'add-cols', 'DO_SOFTMAX':
        epilogue == 'softmax', 'CHAIN_DOT': epilogue == 'chain-dot', 'INPUT_PRECISION': input_precision, 'num_warps':
        num_warps, 'num_ctas': num_ctas, 'out_dtype': out_dtype
    }

    if is_hip():
        kern_kwargs['kpack'] = kpack
        if mma_nonk_size is not None:
            kern_kwargs['matrix_instr_nonkdim'] = mma_nonk_size

    pgm = kernel[(1, 1)](x_tri, x_tri.stride(0), x_tri.stride(1), y_tri, y_tri.stride(0), y_tri.stride(1), w_tri,
                         w_tri.stride(0), w_tri.stride(1), z_tri, z_tri.stride(0), z_tri.stride(1), bias_tri,
                         **kern_kwargs)
    if is_compile_warmup():
        return

    # torch result
    if in_dtype == 'int8':
        z_ref = np.matmul(x.astype(np.float32), y.astype(np.float32)).astype(np.int32)
    elif 'float8' in in_dtype:
        x = convert_fp8_to_fp32(x, device, in_dtype)
        y = convert_fp8_to_fp32(y, device, in_dtype)
        z_ref = to_numpy(torch.matmul(x, y))
    else:
        z_ref = np.matmul(x, y)

    if epilogue == 'add-matrix':
        z_ref += z
    if epilogue == 'add-rows':
        z_ref += z[:, 0][:, None]
    if epilogue == 'add-cols':
        z_ref += z[0, :][None, :]
    if epilogue == 'softmax':
        num = np.exp(z_ref - np.max(z_ref, axis=-1, keepdims=True))
        denom = np.sum(num, axis=-1, keepdims=True)
        z_ref = num / denom
    if epilogue == 'chain-dot':
        if 'float8' in in_dtype:
            # Reduce z_ref's precision to fp8 to match the kernel behavior
            if in_dtype == 'float8e4nv':
                z_fp8 = torch.tensor(z_ref, dtype=torch.float8_e4m3fn)
            elif in_dtype == 'float8e5':
                z_fp8 = torch.tensor(z_ref, dtype=torch.float8_e5m2)
            elif in_dtype == 'float8e4b8':
                z_fp8 = torch.tensor(z_ref, dtype=torch.float8_e4m3fnuz)
            elif in_dtype == 'float8e5b16':
                z_fp8 = torch.tensor(z_ref, dtype=torch.float8_e5m2fnuz)
            else:
                raise AssertionError("Unsupported float8 dtype")
            z_ref = to_numpy(z_fp8.to(torch.float32))
            w = to_numpy(convert_fp8_to_fp32(w, device, in_dtype))
        z_ref = np.matmul(z_ref, w)
    # compare
    if in_dtype == 'float32':
        # XXX: Somehow there's a larger difference when we use float32
        np.testing.assert_allclose(z_ref, to_numpy(z_tri), rtol=0.01, atol=1e-3)
    elif out_dtype == tl.float16 or in_dtype == 'bfloat16':
        np.testing.assert_allclose(z_ref, to_numpy(z_tri), rtol=0.01, atol=1e-2)
    else:
        # added atol, to loose precision for float16xfloat16->float32 case
        np.testing.assert_allclose(z_ref, to_numpy(z_tri), rtol=0.01, atol=1e-3)

    if not (is_cuda() or is_hip_cdna() or is_hip_cdna5()):
        return

    if is_hip_cdna() or is_hip_cdna5():
        amdgcn = pgm.asm['amdgcn']

        if is_hip_cdna() and ((M, N) == (4, 64) or (M, N) == (64, 4)):
            assert 'v_mfma_f32_4x4' in amdgcn
        elif is_hip_cdna() and (M, N) == (4, 32):
            if in_dtype == 'float16':
                assert 'v_dot2c_f32_f16' in amdgcn
            elif (in_dtype == 'bfloat16') and (is_hip_cdna4() or is_hip_cdna5()):
                assert 'v_dot2c_f32_bf16' in amdgcn
        return

    # make sure ld/st are vectorized
    ptx = pgm.asm['ptx']

    # XXX: skip small sizes because they are not vectorized; with runtime
    # strides, 128-bit vectors need the contiguous dim >= 16 (K for loads, N for stores).
    enough_work = (M * N // (num_warps * 32) >= 4) and (K > 16 or N > 16 or M > 16)
    if enough_work and K >= 16:
        _assert_128bit_global_memory(ptx, 'ld')
    if enough_work and N >= 16:
        if 'float8' in in_dtype:
            assert 'st.global.v2' in ptx
        else:
            _assert_128bit_global_memory(ptx, 'st')

    is_tcgen5 = (capability[0] == 10) and (num_warps % 4) == 0 and (M % 64) == 0 and (N % 8) == 0

    if in_dtype == 'float32' and input_precision != "ieee":
        if is_tcgen5:
            if input_precision in ("bf16x3", "bf16x6"):
                assert re.search(r'tcgen05.mma.cta_group::1.kind::f16', ptx)
            else:
                assert re.search(r'tcgen05.mma.cta_group::1.kind::tf32', ptx)
        elif bf16_k8:
            assert 'mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32' in ptx
        elif input_precision in ("bf16x3", "bf16x6"):
            assert re.search(r'[mma|wgmma.mma_async].sync.aligned.m\d+n\d+k16(?:.row.col)?.f32.bf16.bf16', ptx)
        else:
            assert re.search(r'[mma|wgmma.mma_async].sync.aligned.m\d+n\d+k8(?:.row.col)?.f32.tf32.tf32', ptx)
    elif in_dtype == 'float16' and out_dtype == tl.float32:
        if is_tcgen5:
            assert re.search(r'tcgen05.mma.cta_group::1.kind::f16', ptx)
        elif capability[0] == 7 and capability[1] == 5:  # Turing
            assert re.search(r'mma.sync.aligned.m\d+n\d+k8(?:.row.col)?.f32.f16.f16', ptx)
        else:
            assert re.search(r'[mma|wgmma.mma_async].sync.aligned.m\d+n\d+k16(?:.row.col)?.f32.f16.f16', ptx)
    elif in_dtype == 'float16' and out_dtype == tl.float16:
        if is_tcgen5:
            assert re.search(r'tcgen05.mma.cta_group::1.kind::f16', ptx)
        elif capability[0] == 7 and capability[1] == 5:  # Turing
            assert re.search(r'mma.sync.aligned.m\d+n\d+k8(?:.row.col)?.f16.f16.f16', ptx)
        else:
            assert re.search(r'[mma|wgmma.mma_async].sync.aligned.m\d+n\d+k16(?:.row.col)?.f16.f16.f16', ptx)
    elif in_dtype == 'int8':
        if is_tcgen5 and capability[1] not in (3, 7):
            assert re.search(r'tcgen05.mma.cta_group::1.kind::i8', ptx)
        elif capability[0] == 7 and capability[1] == 5:  # Turing
            assert 'mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32' in ptx
        else:
            assert 'wgmma.mma_async.sync.aligned' in ptx or\
                'mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32' in ptx
    elif in_dtype == "float8e5" and out_dtype == tl.float32:
        if capability[0] == 9 and M >= 64 and N >= 8:
            assert 'wgmma.mma_async.sync.aligned.m64n128k32.f32.e5m2.e5m2' in ptx
        elif capability[0] >= 8 and M < 64:
            if capability == (8, 9) or capability[0] == 12:
                assert 'mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32' in ptx
            else:
                assert 'mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32' in ptx
    elif in_dtype == "float8e4nv" and out_dtype == tl.float32:
        if capability[0] == 9 and M >= 64 and N >= 8:
            assert 'wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3' in ptx
    if is_tcgen5 and epilogue == 'softmax' and M >= 128:
        # check that there is no shared memory exchange in the softmax
        pattern = (r'tcgen05\.ld\.sync\.aligned\.16x32bx2\.x64\.b32'
                   r'(?:(?!st\.shared).)*'
                   r'cvt\.rn\.f16x2\.f32')
        assert re.search(pattern, ptx, flags=re.DOTALL)


@pytest.mark.interpreter
@pytest.mark.parametrize("M, N, K, col_a, col_b, rhs_scale, mxfp_type, normal_type, num_warps, mma, kpack",
                         [(M, N, K, col_a, col_b, rhs_scale, mxfp_type, normal_type, 4, mma, kpack)
                          for M, N, K in itertools.product([32, 64, 128], [32, 64, 128], [64, 128])
                          for col_a, col_b in itertools.product([True, False], repeat=2)
                          for rhs_scale in [False, True]
                          for mxfp_type in ["e2m1", "e4m3", "e5m2"]
                          for normal_type in ["e4m3", "e5m2", "bf16", "fp16"]
                          for mma in (mma_nonk_sizes if is_hip() else [16])
                          for kpack in ([1, 2] if (is_hip() and not (is_hip_cdna4() or is_hip_cdna5())) else [1])])
@pytest.mark.enable_warmup(min_capability=9)
def test_scaled_dot(M, N, K, col_a, col_b, rhs_scale, mxfp_type, normal_type, num_warps, mma, kpack, device):
    if is_interpreter() and normal_type != "fp16":
        pytest.skip("bfloat16 is not supported in the interpreter")

    is_SM120 = False
    if is_cuda():
        cc = torch.cuda.get_device_capability()
        if cc < (8, 9):
            pytest.skip("float8e4nv not supported on CUDA < 8.9")
        is_SM120 = cc >= (12, 0)
    if is_hip():
        if not (is_hip_cdna() or is_hip_rdna3() or is_hip_rdna4m() or is_hip_rdna4() or is_hip_cdna5()):
            pytest.skip("scaled_dot only implemented for HIP CDNA, RDNA3, RDNA4 and above")
        if "e4m3" in (mxfp_type, normal_type):
            if not (is_hip_cdna3() or is_hip_cdna4() or is_hip_rdna3() or is_hip_rdna4m() or is_hip_rdna4()
                    or is_hip_cdna5()):
                pytest.skip(
                    f"scaled_dot({mxfp_type}, {normal_type}) only implemented for CDNA3, CDNA4, RDNA3, RDNA4, and above"
                )
        if mma == 16 and K == 64 and not (is_hip_rdna4() or is_hip_rdna4m() or is_hip_rdna3() or is_hip_cdna5()):
            pytest.skip(f"K == {K} too small for mfma {mma} in scaled_dot")

    @triton.jit
    def dot_scale_kernel(a_base, stride_a0, stride_a1, a_scale, b_base, stride_b0, stride_b1, b_scale, out,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, type_a: tl.constexpr,
                         type_b: tl.constexpr):
        DIV_FACTOR_A: tl.constexpr = 2 if type_a == "e2m1" else 1
        DIV_FACTOR_B: tl.constexpr = 2 if type_b == "e2m1" else 1
        PACKED_BLOCK_K_A: tl.constexpr = BLOCK_K // DIV_FACTOR_A
        PACKED_BLOCK_K_B: tl.constexpr = BLOCK_K // DIV_FACTOR_B
        a_ptr = a_base + tl.arange(0, BLOCK_M)[:, None] * stride_a0 + tl.arange(0,
                                                                                PACKED_BLOCK_K_A)[None, :] * stride_a1
        b_ptr = b_base + tl.arange(0, PACKED_BLOCK_K_B)[:, None] * stride_b0 + tl.arange(0,
                                                                                         BLOCK_N)[None, :] * stride_b1

        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        SCALE_BLOCK_K: tl.constexpr = BLOCK_K // 32
        if a_scale is not None:
            scale_a_ptr = a_scale + tl.arange(0, BLOCK_M)[:, None] * SCALE_BLOCK_K + tl.arange(0,
                                                                                               SCALE_BLOCK_K)[None, :]
            a_scale = tl.load(scale_a_ptr)
        if b_scale is not None:
            scale_b_ptr = b_scale + tl.arange(0, BLOCK_N)[:, None] * SCALE_BLOCK_K + tl.arange(0,
                                                                                               SCALE_BLOCK_K)[None, :]
            b_scale = tl.load(scale_b_ptr)
        c = tl.dot_scaled(a, a_scale, type_a, b, b_scale, type_b)
        out_ptr = out + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        tl.store(out_ptr, c.to(tl.bfloat16))

    @triton.jit
    def mxfp_upcast_kernel(
        x_ptr,
        scale_ptr,
        mxfp_ptr,
        N,
        e_bits: tl.constexpr,
        m_bits: tl.constexpr,
        to_type: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        # x.shape ==     (N, 32) for fp8 or (N, 16) for fp4
        # scale.shape == (N,)
        # out.shape   == (N, 32)
        is_fp8: tl.constexpr = e_bits + m_bits == 7
        # fp8: BLOCK_SIZE -> BLOCK_SIZE // 32, 32
        # fp4: BLOCK_SIZE // 2 -> BLOCK_SIZE // 32 , 16
        PARALLEL_DIM: tl.constexpr = BLOCK_SIZE // 32
        LAST_DIM: tl.constexpr = 32 if is_fp8 else 16
        LOAD_SIZE: tl.constexpr = LAST_DIM * PARALLEL_DIM

        offsets = (tl.program_id(0) * LOAD_SIZE + tl.arange(0, PARALLEL_DIM)[:, None] * LAST_DIM +
                   tl.arange(0, LAST_DIM)[None, :])
        x = tl.load(x_ptr + offsets, mask=offsets < N * LAST_DIM)

        offsets = tl.program_id(0) * PARALLEL_DIM + tl.arange(0, PARALLEL_DIM)[:, None]
        scale = tl.load(scale_ptr + offsets, mask=offsets < N)
        tl.static_assert(scale.dtype == tl.uint8)
        tl.static_assert(x.dtype == tl.uint8)

        if to_type == tl.bfloat16:
            upcasted_scale = tl.maximum(scale.to(tl.uint16) << 7, 0x0040).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            tl.static_assert(to_type == tl.float16)
            scale_fp32 = (scale.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
            upcasted_scale = scale_fp32.to(tl.float16)

        to_e_bits: tl.constexpr = 8 if to_type == tl.bfloat16 else 5
        to_m_bits: tl.constexpr = 7 if to_type == tl.bfloat16 else 10
        if is_fp8:
            if e_bits == 5 and m_bits == 2:
                x_f8 = x.to(tl.float8e5, bitcast=True)
                upcasted_x = x_f8.to(to_type)
                # Preserve infs and nans. FIXME Fp8E5M2_to_Bf16 doesn't preserve them!
                non_finite_mask: tl.constexpr = ((1 << e_bits) - 1) << m_bits
                non_finite_mask_16bit: tl.constexpr = ((1 << to_e_bits) - 1) << to_m_bits
                upcasted_x = tl.where(
                    x & non_finite_mask == non_finite_mask,
                    (upcasted_x.to(tl.uint16, bitcast=True) | non_finite_mask_16bit).to(to_type, bitcast=True),
                    upcasted_x,
                )
            else:
                tl.static_assert(e_bits == 4 and m_bits == 3)
                x_f8 = x.to(tl.float8e4nv, bitcast=True)
                upcasted_x = x_f8.to(to_type)
        else:
            to_bias: tl.constexpr = 127 if to_type == tl.bfloat16 else 15
            to_point5: tl.constexpr = 16128 if to_type == tl.bfloat16 else 0x3800
            # e2m1
            em0 = x & 0x7
            em1 = x & 0x70
            x0 = (em0.to(tl.uint16) << (to_m_bits - 1)) | ((x & 0x8).to(tl.uint16) << 12)
            x1 = (em1.to(tl.uint16) << (to_m_bits - 1 - 4)) | ((x & 0x80).to(tl.uint16) << 8)
            # Three cases:
            # 1) x is normal and non-zero: Correct bias
            x0 = tl.where((em0 & 0x6) != 0, x0 + ((to_bias - 1) << to_m_bits), x0)
            x1 = tl.where((em1 & 0x60) != 0, x1 + ((to_bias - 1) << to_m_bits), x1)
            # 2) x is subnormal (x == 0bs001 where s is the sign): Map to +-0.5 in bf16
            x0 = tl.where(em0 == 0x1, to_point5 | (x0 & 0x8000), x0)
            x1 = tl.where(em1 == 0x10, to_point5 | (x1 & 0x8000), x1)
            # 3) x is zero, do nothing
            upcasted_x = tl.interleave(x0, x1).to(to_type, bitcast=True)
        # Multiplication preserves infs and NaNs in upcasted_x
        mxfp = upcasted_x * upcasted_scale
        # If scale is NaN, we encode it as an inf, so we need to correct for that
        mxfp = tl.where(scale == 0xFF, float("nan"), mxfp)

        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        tl.store(mxfp_ptr + offsets, tl.ravel(mxfp), mask=offsets < N * 32)

    def dot_scale_ref(x, scale_x, y, scale_y, type_x, type_y):

        def upcast(v, scale, type, comp_dtype, transposed):
            if scale is None:
                type = {
                    "e4m3": torch.float8_e4m3fn,
                    "e5m2": torch.float8_e5m2,
                    "bf16": torch.bfloat16,
                    "fp16": torch.float16,
                }[type]
                return v.view(type).to(comp_dtype)
            e_bits, m_bits = {"e2m1": (2, 1), "e4m3": (4, 3), "e5m2": (5, 2)}[type]
            # Packing is always on the K dimension so we transpose before upcasting then transpose back.
            if transposed:
                v = v.mT.contiguous()
            v = v.contiguous()
            v_upcast = v.new_empty(scale.shape[:-1] + (32 * scale.shape[-1], ), dtype=comp_dtype)
            N = v_upcast.numel()
            BLOCK_SIZE = 512
            grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE, )
            comp_dtype = tl.float16 if comp_dtype == torch.float16 else tl.bfloat16
            mxfp_upcast_kernel[grid](v, scale, v_upcast, scale.numel(), e_bits, m_bits, comp_dtype, BLOCK_SIZE,
                                     num_warps=num_warps)
            # Only a NaN scale (0xFF) makes its 32-element block non-finite.
            assert (v_upcast.isfinite() == (scale != 0xFF).repeat_interleave(32, dim=-1)).all()
            if transposed:
                v_upcast = v_upcast.mT
            return v_upcast

        # Upcast to fp16 if one of the input is fp16
        comp_dtype = torch.float16 if "fp16" in (type_x, type_y) else torch.bfloat16

        x_upcast = upcast(x, scale_x, type_x, comp_dtype, False)
        y_upcast = upcast(y, scale_y, type_y, comp_dtype, True)

        class AccumulateInFp32:

            def __enter__(self):
                self.prev_value = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

            def __exit__(self, exc_type, exc_val, exc_tb):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = self.prev_value

        with AccumulateInFp32():
            return torch.matmul(x_upcast, y_upcast)

    comp_dtype = torch.float16 if normal_type == "fp16" else torch.bfloat16
    # The max exponent we use to initialize data in the x/y and associated scale tensor to avoid
    # overflow when scaling.
    comp_dtype_max_exp = 6 if normal_type == "fp16" else 15

    torch.manual_seed(0)

    def make_arg(shape, ty, col_major=False):
        if col_major:
            shape = shape[:-2] + (shape[-1], shape[-2])
        if ty == "bf16" or ty == "fp16":
            ret = torch.randn(shape, dtype=comp_dtype, device=device)
            # Clamp to avoid relative error issues
            ret.clamp_(-2**comp_dtype_max_exp, 2**comp_dtype_max_exp - 1)
        else:
            if is_hip_cdna4() or is_hip_cdna5():
                # On other chips, the A/B operands are upcasted to fp16/bf16
                # before matmul, which has larger range to avoid overflow.
                # On CDNA4, we use the V_MFMA_*_F8F6F4 instructions to
                # directly calculate matmul on F8F6F4 data. So we need
                # to narrow down the range of input to avoid overflow.
                ret = torch.randint(20, 40, shape, dtype=torch.uint8, device=device)
            else:
                ret = torch.randint(256, shape, dtype=torch.uint8, device=device)
        if col_major:
            ret = ret.mT
        return ret

    type_a = normal_type if rhs_scale else mxfp_type
    type_b = mxfp_type if rhs_scale else normal_type

    DIV_FACTOR_A = 2 if type_a == "e2m1" else 1
    DIV_FACTOR_B = 2 if type_b == "e2m1" else 1
    x = make_arg((M, K // DIV_FACTOR_A), type_a, col_major=col_a)
    y = make_arg((K // DIV_FACTOR_B, N), type_b, col_major=col_b)

    min_scale, max_scale = (0, 142) if comp_dtype == torch.bfloat16 else (124, 131)
    scale_x = torch.randint(min_scale, max_scale + 1, (M, K // 32), dtype=torch.uint8, device=device)
    scale_y = torch.randint(min_scale, max_scale + 1, (N, K // 32), dtype=torch.uint8, device=device)
    if rhs_scale:
        scale_x = None
    else:
        scale_y = None
    # On AMD, the bf16/fp16 decomposition relies on the scaled upcast itself to
    # turn the E8M0 NaN scale (0xFF) into NaN, so poison two scale blocks.
    nan_scale = is_hip() and normal_type in ("bf16", "fp16")
    if nan_scale:
        mx_scale = scale_y if rhs_scale else scale_x
        mx_scale[1, 0] = 0xFF
        mx_scale[-1, -1] = 0xFF

    def make_finite(x, dtype):
        # e5m2 has too many non-finite values when sampled uniformly (1 / 32) and
        # Fp8E5M2_to_Bf16 doesn't preserve NaNs (fixme)
        if dtype not in ("e5m2", "e4m3"):
            return x
        if dtype == "e5m2" and comp_dtype == torch.float16:
            x = x & 0xB
        mask = 0x7C if dtype == "e5m2" else 0x7F
        finite = torch.arange(x.numel(), device=device, dtype=torch.uint8).reshape_as(x) % mask
        x_finite = torch.where(x & mask == mask, finite | (0x80 & x), x)
        x.copy_(x_finite)
        return x

    x = make_finite(x, type_a)
    y = make_finite(y, type_b)
    kernel_kwargs = {"num_warps": num_warps}
    if is_hip():
        kernel_kwargs["kpack"] = kpack
        kernel_kwargs["matrix_instr_nonkdim"] = mma
    z = x.new_empty((M, N), dtype=comp_dtype)
    pgm = dot_scale_kernel[(1, )](x, *x.stride(), scale_x, y, *y.stride(), scale_y, z, M, N, K, type_a, type_b,
                                  **kernel_kwargs)
    z_ref = dot_scale_ref(x, scale_x, y, scale_y, type_a, type_b)
    if is_compile_warmup():
        return
    # Bigger tolerance for AMD CDNA2 devices.
    # CDNA2 devices use reduced precision fp16 and bf16 and flush input and output denormal values
    # to zero. Detailed info is at:
    # https://pytorch.org/docs/stable/notes/numerical_accuracy.html#reduced-precision-fp16-and-bf16-gemms-and-convolutions-on-amd-instinct-mi200-devices
    large_tolerance = is_hip_cdna2()
    # For e4m3, RDNA3 can slightly exceed the default tolerances in isolated cases
    if is_hip_rdna3() and mxfp_type == "e4m3" and normal_type == "fp16":
        large_tolerance = True
    if is_SM120:
        large_tolerance = True
    if mxfp_type == 'e4m3' and is_interpreter():
        large_tolerance = True
    atol = 2e-4 if large_tolerance else 1e-5
    rtol = 2e-2 if large_tolerance else 1e-2
    torch.testing.assert_close(z, z_ref, atol=atol, rtol=rtol, equal_nan=nan_scale)

    # make sure ld/st are vectorized
    if is_cuda():
        ptx = pgm.asm['ptx']
        if (max(M, N) * K) // (num_warps * 32) >= 4:
            _assert_128bit_global_memory(ptx, 'ld')
        if M * N // (num_warps * 32) >= 4:
            _assert_128bit_global_memory(ptx, 'st')
        assert (re.search(r'(mma|wgmma.mma_async).sync.aligned.m\d+n\d+k16(?:.row.col)?.f32.(f|bf)16.(f|bf)16', ptx)
                or "tcgen05.mma.cta_group::1.kind::f16" in ptx)
    if is_hip_cdna4() and normal_type in ["bf16", "fp16"]:
        amdgcn = pgm.asm['amdgcn']
        assert (re.search(r"v_cvt_scalef32_pk_.*?(fp4|fp8|bf8).*?op_sel", amdgcn))


@triton.jit
def _scaled_dot_scale_kernel(X, W, S, Y, RHS_SCALE: tl.constexpr, NORMAL_TYPE: tl.constexpr, SCALE_FACTOR: tl.constexpr,
                             FAST_MATH: tl.constexpr):
    indices = tl.arange(0, 128)
    offsets = indices[:, None] * 128 + indices[None, :]
    x = tl.load(X + offsets)
    w = tl.load(W + offsets)
    scales = tl.load(S + indices[:, None] * (128 // SCALE_FACTOR) + tl.arange(0, 128 // SCALE_FACTOR)[None, :])
    if RHS_SCALE:
        y = tl.dot_scaled(x, None, NORMAL_TYPE, w, scales, "e4m3", fast_math=FAST_MATH)
    else:
        y = tl.dot_scaled(w, scales, "e4m3", x, None, NORMAL_TYPE, fast_math=FAST_MATH)
    tl.store(Y + offsets, y)


@pytest.mark.parametrize("rhs_scale", [False, True])
@pytest.mark.parametrize("normal_type", ["bf16", "fp16"])
@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.enable_warmup(min_capability=9)
def test_scaled_dot_minimum_scale(rhs_scale, normal_type, fast_math, device):
    if not is_cuda() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires CUDA FP8 support")

    dtype = torch.bfloat16 if normal_type == "bf16" else torch.float16
    x = torch.full((128, 128), 2.0**112 if normal_type == "bf16" else 1.0, dtype=dtype, device=device)
    w = torch.full((128, 128), 256.0, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((128, 4), dtype=torch.uint8, device=device)
    out = torch.empty((128, 128), dtype=torch.float32, device=device)
    # The decoded BF16 weight is normal despite its subnormal scale. FP16
    # legitimately underflows for this scale; unit scales cover its live path.
    expected_values = ((1.0, 2.0, 2.0**127, float("inf"), float("nan")) if normal_type == "bf16" else
                       (0.0, 0.0, 32768.0, float("inf"), float("nan")))
    for scale, expected in zip((0, 1, 127, 254, 255), expected_values):
        if fast_math and scale == 255:
            continue
        scales.fill_(scale)
        _scaled_dot_scale_kernel[(1, )](x, w, scales, out, rhs_scale, normal_type, 32, fast_math, num_warps=4)
        if is_compile_warmup():
            return
        torch.testing.assert_close(out, torch.full_like(out, expected), rtol=0, atol=0, equal_nan=True)


@triton.jit
def _scaled_dot_mx_identity_kernel(MX, S, EYE, Y, NROWS, MX_FORMAT: tl.constexpr, NORMAL_TYPE: tl.constexpr,
                                   RHS_SCALE: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    PACKED_K: tl.constexpr = K // 2 if MX_FORMAT == "e2m1" else K
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ks = tl.arange(0, K)
    scales = tl.load(S + rows[:, None] * (K // 32) + tl.arange(0, K // 32)[None, :])
    eye = tl.load(EYE + ks[:, None] * K + ks[None, :])
    if RHS_SCALE:
        mx = tl.load(MX + tl.arange(0, PACKED_K)[:, None] * NROWS + rows[None, :])
        y = tl.dot_scaled(eye, None, NORMAL_TYPE, mx, scales, MX_FORMAT)
        tl.store(Y + ks[:, None] * NROWS + rows[None, :], y)
    else:
        mx = tl.load(MX + rows[:, None] * PACKED_K + tl.arange(0, PACKED_K)[None, :])
        y = tl.dot_scaled(mx, scales, MX_FORMAT, eye, None, NORMAL_TYPE)
        tl.store(Y + rows[:, None] * K + ks[None, :], y)


@pytest.mark.parametrize("rhs_scale", [False, True])
@pytest.mark.parametrize("normal_type", ["bf16", "fp16"])
@pytest.mark.parametrize("mxfp_type", ["e2m1", "e4m3", "e5m2"])
def test_scaled_dot_mx_nan_inf_codes(mxfp_type, normal_type, rhs_scale, device):
    if not (is_hip_cdna3() or is_hip_cdna4() or is_hip_cdna5()):
        pytest.skip("checks the AMD bf16/fp16 x MX upcast")
    # Every MX element code against every E8M0 scale byte. The other operand is the identity, so each output is one
    # upcast element plus exact zeros: a 0xFF scale gives NaN for every code, the NaN codes (e4m3 S.1111.111, e5m2
    # S.11111.{01,10,11}) give NaN, the e5m2 Inf codes (S.11111.00) give Inf, and everything else is exactly
    # RNE(value * 2^(scale - 127)) in normal_type. A non-finite element poisons the rest of its output row (column
    # for rhs_scale) through 0 * NaN or 0 * Inf.
    K, BLOCK = 128, 128
    if mxfp_type == "e2m1":
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        lut = torch.cat([lut, -lut])
    else:
        fp8 = torch.float8_e4m3fn if mxfp_type == "e4m3" else torch.float8_e5m2
        lut = torch.arange(256, dtype=torch.uint8).view(fp8).float()
    torch_type = torch.bfloat16 if normal_type == "bf16" else torch.float16

    # One row per (code, scale byte). The code sits at a position that moves across the scale blocks; the other
    # elements are +0 and the other blocks have scale 1.0.
    codes = torch.arange(lut.numel()).repeat_interleave(256)
    scale_bytes = torch.arange(256).repeat(lut.numel())
    nrows = codes.numel()
    rows = torch.arange(nrows)
    pos = (codes * 5 + scale_bytes) % K
    elems = torch.zeros((nrows, K), dtype=torch.uint8)
    elems[rows, pos] = codes.to(torch.uint8)
    scales = torch.full((nrows, K // 32), 127, dtype=torch.uint8)
    scales[rows, pos // 32] = scale_bytes.to(torch.uint8)

    # The reference and the comparison run on the CPU: GPU kernels may flush the f32 subnormals that bf16 results
    # below 2^-126 need.
    up = lut[elems.long()].double() * torch.exp2(scales.double() - 127).repeat_interleave(32, dim=1)
    up[scales.repeat_interleave(32, dim=1) == 0xFF] = float("nan")
    up = up.float().to(torch_type).float()
    nonfinite = ~up.isfinite()
    expected = torch.where(nonfinite.sum(1, keepdim=True) - nonfinite.int() > 0, float("nan"), up)

    elems, scales = elems.to(device), scales.to(device)
    mx = (elems[:, 0::2] | (elems[:, 1::2] << 4)) if mxfp_type == "e2m1" else elems
    eye = torch.eye(K, dtype=torch_type, device=device)
    grid = (nrows // BLOCK, )
    if rhs_scale:
        out = torch.empty((K, nrows), dtype=torch.float32, device=device)
        _scaled_dot_mx_identity_kernel[grid](mx.T.contiguous(), scales, eye, out, nrows, mxfp_type, normal_type, True,
                                             K, BLOCK)
        out = out.T
    else:
        out = torch.empty((nrows, K), dtype=torch.float32, device=device)
        _scaled_dot_mx_identity_kernel[grid](mx, scales, eye, out, nrows, mxfp_type, normal_type, False, K, BLOCK)
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.interpreter
@pytest.mark.parametrize("rhs_scale", [False, True])
@pytest.mark.parametrize("normal_type", ["bf16", "fp16"])
@pytest.mark.parametrize("scale_dtype, scale_factor", [(torch.uint8, 32), (torch.float8_e4m3fn, 16)])
@pytest.mark.enable_warmup(min_capability=9)
def test_scaled_dot_zero_scale(rhs_scale, normal_type, scale_dtype, scale_factor, device):
    if not is_interpreter() and (not is_cuda() or torch.cuda.get_device_capability() < (8, 9)):
        pytest.skip("requires CUDA FP8 support")

    dtype = torch.bfloat16 if normal_type == "bf16" else torch.float16
    x = torch.ones((128, 128), dtype=dtype, device=device)
    w = torch.full((128, 128), 256.0, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.zeros((128, 128 // scale_factor), dtype=scale_dtype, device=device)
    out = torch.empty((128, 128), dtype=torch.float32, device=device)
    # Eight warps avoid a ptxas crash in the FP8-scale BF16 configuration.
    _scaled_dot_scale_kernel[(1, )](x, w, scales, out, rhs_scale, normal_type, scale_factor, False, num_warps=8)
    if is_compile_warmup():
        return
    expected = 2.0**-112 if normal_type == "bf16" and scale_dtype == torch.uint8 else 0.0
    torch.testing.assert_close(out, torch.full_like(out, expected), rtol=0, atol=0)


@pytest.mark.parametrize("rhs", [False, True])
@pytest.mark.parametrize("mma_nonk_size", [16, 32])
def test_dot_tf32_special_values(rhs, mma_nonk_size, device):
    if not is_hip_cdna3():
        pytest.skip("XF32 instructions require CDNA3")

    @triton.jit
    def kernel(A, B, C):
        offsets = tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
        a = tl.load(A + offsets)
        b = tl.load(B + offsets)
        tl.store(C + offsets, tl.dot(a, b, input_precision="tf32"))

    # Include signaling NaNs whose payload would disappear at TF32 precision,
    # and subnormals that must survive with the default denormal mode.
    bits = torch.tensor([
        0x7f800001, 0x7f801fff, 0x7fa00000, 0x7fc00000, 0xff800001, 0xff801fff, 0xffa00000, 0xffc00000, 0x7f800000,
        0xff800000, 0x00000000, 0x80000000, 0x00002000, 0x80002000, 0x007fe000, 0x807fe000, 0x00800000, 0x80800000,
        0x3f800000, 0xbf800000, 0x40600000, 0xc0600000
    ], dtype=torch.uint32, device=device)
    values = bits.view(torch.float32)
    a = torch.zeros((32, 32), device=device)
    a[:len(values), 0] = values
    b = torch.ones((32, 32), device=device)
    expected = values[:, None].expand(-1, 32)
    if rhs:
        a, b = b.mT.contiguous(), a.mT.contiguous()
        expected = expected.mT
    actual = torch.empty((32, 32), device=device)
    kernel[(1, )](a, b, actual, matrix_instr_nonkdim=mma_nonk_size)
    if not is_compile_warmup():
        actual = actual[:, :len(values)] if rhs else actual[:len(values), :]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.interpreter
@pytest.mark.parametrize(
    "B, num_warps, M, N, K, BLOCK_M, BLOCK_N, in_dtype_str, out_dtype_str",
    [(B, num_warps, M, N, K, BLOCK_M, BLOCK_N, in_dtype_str, out_dtype_str)
     for B in [1, 2, 4, 8]
     for num_warps in [1, 2, 4, 8, 16]
     for BLOCK_M, BLOCK_N in [(32, 32)]
     for M, N, K in [(64, 64, 64), (32, 32, 32)]
     for in_dtype_str, out_dtype_str in [('int8', 'int8'), ('float16', 'float16'), ('float16', 'float32'),
                                         ('float32', 'float32'), ('float64', 'float64')]] +
    # Large block sizes
    [(4, 4, 128, 128, 64, 64, 64, 'float16', 'float16')] +
    # Small block sizes
    [(B, num_warps, M, N, K, BLOCK_M, BLOCK_N, in_dtype_str, out_dtype_str)
     for B in [1, 2, 8]
     for num_warps in [1, 2, 4]
     for BLOCK_M, BLOCK_N in [(1, 32), (32, 2), (8, 8)]
     for M, N, K in [(32, 32, 32)]
     for in_dtype_str, out_dtype_str in [('float16', 'float16'), ('float32', 'float32')]])
@pytest.mark.enable_warmup(min_capability=9)
def test_dot3d(B, num_warps, M, N, K, BLOCK_M, BLOCK_N, in_dtype_str, out_dtype_str, device):
    if is_hip():
        # hip does not support tf32 precision, so use ieee for all tests
        input_precision = "ieee"
        arch = triton.runtime.driver.active.get_current_target().arch
        if "gfx11" in arch or "gfx12" in arch:
            if in_dtype_str == "float32":
                pytest.skip(f"{in_dtype_str} is not supported in WMMA dot, FMA does not support dot3d")
            if out_dtype_str == "float16":
                pytest.skip(f"{out_dtype_str} has low precision in WMMA dot")
        if in_dtype_str == "float64":
            pytest.skip("float64 not supported on HIP yet")
    else:
        input_precision = "tf32" if is_cuda() and in_dtype_str == 'float32' else "ieee"

    shared_mem_accum = B * (BLOCK_M * K + K * BLOCK_N) * get_src_element_ty_size(in_dtype_str)
    if not is_interpreter() and triton.runtime.driver.active.utils.get_device_properties(
            triton.runtime.driver.active.get_current_device())["max_shared_mem"] < shared_mem_accum:
        pytest.skip("Skipped due to insufficient shared memory on this GPU.")

    @triton.jit
    def kernel(
        q_ptr,
        k_ptr,
        o_ptr,
        stride_qb,
        stride_qm,
        stride_qk,
        stride_kb,
        stride_kk,
        stride_kn,
        stride_ob,
        stride_om,
        stride_on,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        out_dtype: tl.constexpr = tl.float32,
    ):
        startm = tl.program_id(0) * BLOCK_M
        startn = tl.program_id(1) * BLOCK_N
        offs_b = tl.arange(0, BLOCK_B)
        offs_m = startm + tl.arange(0, BLOCK_M)
        offs_n = startn + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        q_ptrs = q_ptr + offs_b[:, None, None] * stride_qb + offs_m[None, :, None] * stride_qm + offs_k[
            None, None, :] * stride_qk
        k_ptrs = k_ptr + offs_b[:, None, None] * stride_kb + offs_k[None, :, None] * stride_kk + offs_n[
            None, None, :] * stride_kn
        q = tl.load(q_ptrs)
        k = tl.load(k_ptrs)
        qk = tl.dot(q, k, input_precision=INPUT_PRECISION, out_dtype=out_dtype)
        o_ptrs = o_ptr + offs_b[:, None, None] * stride_ob + offs_m[None, :, None] * stride_om + offs_n[
            None, None, :] * stride_on
        tl.store(o_ptrs, qk)

    if out_dtype_str == 'int8':
        out_dtype = tl.int8
    elif out_dtype_str == 'float16':
        out_dtype = tl.float16
    else:
        out_dtype = tl.float32

    rs = RandomState(17)
    x = numpy_random((B, M, K), dtype_str=in_dtype_str, rs=rs)
    y = numpy_random((B, K, N), dtype_str=in_dtype_str, rs=rs)
    if in_dtype_str == 'int8':
        out = numpy_random((B, M, N), dtype_str='int32', rs=rs)
    else:
        if is_hip() and (BLOCK_M < 16 or BLOCK_N < 16) and out_dtype_str == 'float16':
            # float16 accumulator in FMA dot loose precision too fast
            x *= 0.1
            y *= 0.1
        out = numpy_random((B, M, N), dtype_str=out_dtype_str, rs=rs)

    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)
    out_tri = to_triton(out, device=device)

    BLOCK_B = B
    BLOCK_K = K

    grid = (
        triton.cdiv(M, BLOCK_M),
        triton.cdiv(N, BLOCK_N),
    )
    kernel[grid](
        x_tri,
        y_tri,
        out_tri,
        x_tri.stride(0),
        x_tri.stride(1),
        x_tri.stride(2),
        y_tri.stride(0),
        y_tri.stride(1),
        y_tri.stride(2),
        out_tri.stride(0),
        out_tri.stride(1),
        out_tri.stride(2),
        BLOCK_B=BLOCK_B,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        INPUT_PRECISION=input_precision,
        out_dtype=out_dtype,
        num_warps=num_warps,
    )
    if is_compile_warmup():
        return

    if in_dtype_str == 'int8':
        out_ref = np.matmul(x.astype(np.float32), y.astype(np.float32)).astype(np.int32)
    else:
        out_ref = np.matmul(x, y)
    np.testing.assert_allclose(out_ref, to_numpy(out_tri), rtol=0.01, atol=1e-2)


@pytest.mark.parametrize('in_dtype', ['float32'])
def test_dot_mulbroadcasted(in_dtype, device):
    if is_cuda():
        capability = torch.cuda.get_device_capability()
        if capability[0] < 8:
            pytest.skip("Requires sm >= 80 to run")

    @triton.jit
    def kernel(Z, X, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BK: tl.constexpr):
        pidn = tl.program_id(1)
        pidm = tl.program_id(0)
        offm = tl.arange(0, BM)[:, None]
        offn = tl.arange(0, BN)[None, :]
        offak = tl.arange(0, BK)[None, :]
        offbk = tl.arange(0, BK)[:, None]
        acc = tl.full((BM, BN), 0.0, tl.float32)
        for ridx5 in range(0, K // BK):
            x = tl.load(X + ((pidm * K * BM) + (offm * K) + (ridx5 * BK) + offak))
            y = tl.load(Y + ((pidn * BN) + (offbk * N) + (ridx5 * N * BK) + offn))
            x = tl.expand_dims(x, axis=2)
            y = tl.expand_dims(y, axis=0)
            t = tl.sum(x * y, axis=1)
            acc = t + acc
        tl.store(Z + ((pidm * BM * N) + (pidn * BN) + (offm * N) + offn), acc)

    M, N, K = 256, 192, 160
    BM, BN, BK = 128, 32, 32
    rs = RandomState(17)
    x = numpy_random((M, K), dtype_str=in_dtype, rs=rs)
    y = numpy_random((K, N), dtype_str=in_dtype, rs=rs)
    x = x * 0.1
    y = y * 0.1
    z = numpy_random((M, N), dtype_str=in_dtype, rs=rs)
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)
    z_tri = to_triton(z, device=device)
    grid = M // BM, N // BN
    h = kernel[grid](z_tri, x_tri, y_tri, M, N, K, BM, BN, BK)
    z_ref = np.matmul(x, y)
    np.testing.assert_allclose(z_ref, to_numpy(z_tri), atol=0.01)

    if not is_cuda():
        return
    assert "tt.dot" in h.asm['ttir']
    assert re.search(r"ttg.async_wait %.* {num = 2 : i32}", h.asm["ttgir"]) is not None


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", int_dtypes + uint_dtypes + float_dtypes + ['bfloat16'])
@pytest.mark.parametrize("shape", [(), (1, ), (128, )])
def test_full(dtype_str, shape, device):
    if dtype_str in uint_dtypes and not hasattr(torch, dtype_str):
        # PyTorch only has unsigned 8, but not 16, 32, or 64
        dtype = getattr(torch, dtype_str[1:])  # uintx -> intx
    else:
        dtype = getattr(torch, dtype_str)
    check_type_supported(dtype, device)  # bfloat16 on cc < 80 will not be tested

    @triton.jit
    def kernel_static(out):
        a = GENERATE_TEST_HERE
        tl.static_assert(a.shape == SHAPE)
        out_ptr = out + tl.arange(0, 128)[:]
        tl.store(out_ptr, a)

    @triton.jit
    def kernel_dynamic(out, val, dtype: tl.constexpr):
        a = tl.full(SHAPE, val, dtype)
        tl.static_assert(a.shape == SHAPE)
        out_ptr = out + tl.arange(0, 128)[:]
        tl.store(out_ptr, a)

    kernel_static_patched = patch_kernel(kernel_static, {
        'GENERATE_TEST_HERE': f"tl.full({shape}, 2, tl.{dtype_str})",
        'SHAPE': str(list(shape)),
    })
    out_static = torch.zeros((128), dtype=dtype, device=device)
    kernel_static_patched[(1, )](out_static)
    assert torch.all(out_static == 2)

    kernel_dynamic_patched = patch_kernel(kernel_dynamic, {'SHAPE': str(list(shape))})
    out_dynamic = torch.zeros((128), dtype=dtype, device=device)
    kernel_dynamic_patched[(1, )](out_dynamic, 2, getattr(triton.language, dtype_str))
    assert torch.all(out_dynamic == 2)


@pytest.mark.interpreter
@pytest.mark.parametrize("value, dtype_str, expected", [
    (0xFF, "int8", -1),
    (0x8000, "int16", -32768),
    (0xFFFFFFFF, "int32", -1),
    (0x1FF, "uint8", 0xFF),
])
def test_full_int_constant_out_of_range(value, dtype_str, expected, device):
    # An integer constant keeps its low bits, as arith.constant does.

    @triton.jit
    def kernel(out, VALUE: tl.constexpr, DTYPE: tl.constexpr):
        tl.store(out + tl.arange(0, 4), tl.full([4], VALUE, DTYPE))

    out = torch.zeros(4, dtype=getattr(torch, dtype_str), device=device)
    kernel[(1, )](out, value, getattr(tl, dtype_str))
    assert torch.all(out == expected)


@pytest.mark.parametrize("value", [1e-8, 3e-7, -2.5e-7, 1.5e-6, 1e-40, 0.1, 3.14159265])
def test_full_bf16_small_constant(value, device):
    check_type_supported(torch.bfloat16, device)

    @triton.jit
    def kernel(X, Z, VALUE: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(Z + offs, tl.full([BLOCK], VALUE, tl.bfloat16))
        tl.store(Z + BLOCK + offs, tl.load(X + offs) * VALUE)

    x = torch.ones(16, dtype=torch.bfloat16, device=device)
    z = torch.empty(32, dtype=torch.bfloat16, device=device)
    kernel[(1, )](x, z, VALUE=value, BLOCK=16)
    torch.testing.assert_close(z, torch.full((32, ), value, dtype=torch.bfloat16, device=device), rtol=0, atol=0)


@pytest.mark.parametrize("literal, dtype_str", [(1e+50, "f64"), (1e+10, "f32"), (1.0, "f32"), ('float("inf")', "f32"),
                                                ('float("-inf")', "f32"), ('float("nan")', "f32"),
                                                ('float("-nan")', "f32"), (0., "f32"), (5, "i32"), (2**40, "i64")])
def test_constexpr(literal, dtype_str, device):

    @triton.jit
    def kernel(out_ptr):
        val = GENERATE_TEST_HERE
        tl.store(out_ptr.to(tl.pointer_type(val.dtype)), val)

    kernel_patched = patch_kernel(kernel, {'GENERATE_TEST_HERE': f"{literal}"})
    out = torch.zeros((1, ), dtype=torch.float32, device=device)
    h = kernel_patched.warmup(out, grid=(1, ))
    assert re.search(r"arith.constant .* : " + dtype_str, h.asm["ttir"]) is not None


@triton.jit
def pass_const(a, b, choose_b):
    if choose_b:
        return b
    else:
        return a


@pytest.mark.parametrize("choose_const", [True, False])
@pytest.mark.parametrize("constexpr", [True, False])
@pytest.mark.parametrize("mode", ["direct", "call", "ternary", "if"])
def test_const(device, choose_const, constexpr, mode):

    @triton.jit(do_not_specialize=["choose_const"])
    def kernel(in_ptr: tl.const, out, c_out: tl.const, choose_const, n_elems: tl.int32, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elems
        val = tl.load(in_ptr + offsets, mask=mask)
        LOSE_TAIL
        tl.store(final_out + offsets, val, mask=mask)

    @triton.jit
    def kernel_constexpr(in_ptr: tl.const, out, c_out: tl.const, choose_const: tl.constexpr, n_elems: tl.int32,
                         BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elems
        val = tl.load(in_ptr + offsets, mask=mask)
        LOSE_TAIL
        tl.store(final_out + offsets, val, mask=mask)

    if mode == "direct":
        if choose_const:
            LOSE_TAIL = "final_out = c_out"
        else:
            LOSE_TAIL = "final_out = out"
    elif mode == "call":
        LOSE_TAIL = "final_out = pass_const(out, c_out, choose_const)"
    elif mode == "ternary":
        LOSE_TAIL = "final_out = c_out if choose_const else out"
    elif mode == "if":
        LOSE_TAIL = """
    if choose_const:
        final_out = c_out
    else:
        final_out = out
"""

    SIZE = 128
    input = torch.randn((SIZE, ), dtype=torch.float32, device=device)
    output = torch.zeros((SIZE, ), dtype=torch.float32, device=device)
    patched_kernel = patch_kernel(kernel_constexpr if constexpr else kernel, {'LOSE_TAIL': LOSE_TAIL, 'CONSTEXPR': ''})

    expect_fail = (not constexpr and mode != "direct") or choose_const
    if expect_fail:
        with pytest.raises(triton.CompilationError) as exc_info:
            patched_kernel.warmup(input, output, output, choose_const, SIZE, SIZE, grid=(1, ))
        if constexpr:
            error = "Cannot store to a constant pointer"
        else:
            if mode == "call":
                error = "Return type mismatch: "
            elif mode == "if":
                error = "Mismatched type for final_out"
            elif mode == "ternary":
                error = "Ternary expression with dynamic condition has inconsistent type"
            else:
                assert mode == "direct" and choose_const
                error = "Cannot store to a constant pointer"
        error_msg = exc_info.value.error_message or str(exc_info.value.__cause__)
        assert error in error_msg, "Wrong error message!"
    else:
        patched_kernel[(1, )](input, output, output, choose_const, SIZE, SIZE)
        assert torch.all(input == output)


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str", ['float32', 'float16'])
def test_dot_without_load(dtype_str, device):

    @triton.jit
    def _kernel(out):
        a = GENERATE_TEST_HERE
        b = GENERATE_TEST_HERE
        c = tl.dot(a, b)
        out_ptr = out + tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :]
        tl.store(out_ptr, c)

    kernel = patch_kernel(_kernel, {'GENERATE_TEST_HERE': f"tl.full((32, 32), 1.0, tl.{dtype_str})"})
    a = torch.ones((32, 32), dtype=getattr(torch, dtype_str), device=device)
    b = torch.ones((32, 32), dtype=getattr(torch, dtype_str), device=device)
    out_ref = torch.matmul(a, b)
    out = torch.zeros((32, 32), dtype=getattr(torch, dtype_str), device=device)
    kernel[(1, )](out)
    assert torch.all(out == out_ref)


# ---------------
# test arange
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("start", [-128, -64, -16, 0, 1, 7, 16])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_arange(start, num_ctas, device):
    BLOCK = 128
    z_tri = torch.empty(BLOCK, dtype=torch.int32, device=device)

    @triton.jit
    def _kernel(z, BLOCK: tl.constexpr, START: tl.constexpr, END: tl.constexpr):
        off = tl.arange(0, BLOCK)
        val = tl.arange(START, END)
        tl.store(z + off, val)

    _kernel[(1, )](z_tri, START=start, END=start + BLOCK, BLOCK=BLOCK, num_ctas=num_ctas)
    z_ref = torch.arange(start, BLOCK + start, dtype=torch.int32, device=device)
    np.testing.assert_allclose(to_numpy(z_tri), to_numpy(z_ref))


# ---------------
# test load
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype_str, size, size_diff, other", [(dtype_str, size, size_diff, other)
                                                               for dtype_str in torch_dtypes
                                                               for size in [128, 512]
                                                               for size_diff in [0, 1, 2, 3, 4]
                                                               for other in [0, 1]])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_masked_load(dtype_str, size, size_diff, other, num_ctas, device):
    dtype = getattr(torch, dtype_str)
    check_type_supported(dtype, device)  # bfloat16 on cc < 80 will not be tested

    input_size = size - size_diff
    output_size = size
    if dtype_str == 'bool':
        input = torch.randint(0, 2, (input_size, ), dtype=dtype, device=device)
    elif dtype_str in int_dtypes or dtype_str in uint_dtypes:
        input = torch.randint(0, 127, (input_size, ), dtype=dtype, device=device)
    else:
        input = torch.rand(input_size, dtype=dtype, device=device)
    output = torch.zeros((output_size, ), dtype=dtype, device=device)

    @triton.jit
    def _kernel(in_ptr, out_ptr, in_size: tl.constexpr, out_size: tl.constexpr):
        in_offsets = tl.arange(0, out_size)
        # Load inputs.
        x = GENERATE_TEST_HERE
        # Store output
        output_offsets = tl.arange(0, out_size)
        tl.store(out_ptr + output_offsets, x)

    mask_str = f"mask=in_offsets < in_size, other={other}" if size_diff > 0 else "None"
    kernel = patch_kernel(_kernel, {'GENERATE_TEST_HERE': f"tl.load(in_ptr + in_offsets, {mask_str})"})
    kernel[(1, )](input, output, input_size, output_size, num_ctas=num_ctas)

    reference_out = torch.cat((input, torch.full((size_diff, ), other, dtype=dtype, device=device)))
    torch.testing.assert_close(output, reference_out)


@pytest.mark.interpreter
@pytest.mark.parametrize("num_ctas", num_ctas_list)
@pytest.mark.parametrize("mask_val", [True, False])
@pytest.mark.parametrize("other_val", [0, 1])
def test_masked_load_scalar(num_ctas, mask_val, other_val, device):
    input_val = 4.0
    size = 128
    dtype = torch.float32
    input = torch.full((size, ), input_val, dtype=dtype, device=device)
    output = torch.zeros((size, ), dtype=dtype, device=device)

    @triton.jit
    def kernel(in_ptr, out_ptr, size: tl.constexpr, mask: tl.constexpr, other: tl.constexpr):
        offsets = tl.arange(0, size)
        x = tl.load(in_ptr + offsets, mask=mask, other=other)
        tl.store(out_ptr + offsets, x)

    kernel[(1, )](input, output, size, mask_val, other_val, num_ctas=num_ctas)

    if mask_val:
        reference_out = torch.full((size, ), input_val, dtype=dtype, device=device)
    else:
        reference_out = torch.full((size, ), other_val, dtype=dtype, device=device)

    torch.testing.assert_close(output, reference_out)


# Testing masked loads with a copy to shared memory.
# FIXME: Shape too small for ldmatrix when num_ctas=4
@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_masked_load_shared_memory(dtype, device):

    check_type_supported(dtype, device)  # bfloat16 on cc < 80 will not be tested

    M = 32
    N = 32
    K = 16

    in1 = torch.rand((M, K), dtype=dtype, device=device)
    in2 = torch.rand((K, N), dtype=dtype, device=device)
    out = torch.zeros((M, N), dtype=dtype, device=device)

    @triton.jit
    def _kernel(in1_ptr, in2_ptr, output_ptr, in_stride, in2_stride, out_stride, in_numel, in2_numel, out_numel,
                M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):

        M_offsets = tl.arange(0, M)
        N_offsets = tl.arange(0, N)
        K_offsets = tl.arange(0, K)

        in_offsets = M_offsets[:, None] * in_stride + K_offsets[None, :]
        in2_offsets = K_offsets[:, None] * in2_stride + N_offsets[None, :]

        # Load inputs.
        x = tl.load(in1_ptr + in_offsets, mask=in_offsets < M * K)
        w = tl.load(in2_ptr + in2_offsets, mask=in2_offsets < K * N)

        # Without a dot product the memory doesn't get promoted to shared.
        o = tl.dot(x, w, out_dtype=tl.float32)

        # Store output
        output_offsets = M_offsets[:, None] * out_stride + N_offsets[None, :]
        tl.store(output_ptr + output_offsets, o, mask=output_offsets < M * N)

    pgm = _kernel[(1, )](in1, in2, out, in1.stride()[0], in2.stride()[0], out.stride()[0], in1.numel(), in2.numel(),
                         out.numel(), M=M, N=N, K=K)

    reference_out = torch.matmul(in1, in2)
    torch.testing.assert_close(out, reference_out, atol=1e-2, rtol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("cache", ["", ".ca", ".cg", ".cs", ".cv"])
def test_load_cache_modifier(cache, device):
    src = torch.empty(128, device=device)
    dst = torch.empty(128, device=device)

    @triton.jit
    def _kernel(dst, src, CACHE: tl.constexpr):
        offsets = tl.arange(0, 128)
        x = tl.load(src + offsets, cache_modifier=CACHE)
        tl.store(dst + offsets, x)

    pgm = _kernel[(1, )](dst, src, CACHE=cache)

    if is_hip():
        amdgcn = pgm.asm['amdgcn']
        buffer_load_line = [line for line in amdgcn.splitlines() if "buffer_load" in line]
        global_load_line = [line for line in amdgcn.splitlines() if "global_load" in line]
        compiled_cache_modifiers = "invalid"
        expected_cache_modifiers = {}
        if is_hip_cdna() or is_hip_cdna2():
            # cache modifiers are not properly supported on CDNA1 and CDNA2, just check that kernel runs
            return
        if buffer_load_line:
            # ", [0-9a-z]" matches last operand, which is expected to be constant
            # (offen)? matches an optional flag, the rest is expected to be cache related flags
            m = re.match(".*, [0-9a-z]* (offen)? *(.*)$", buffer_load_line[0])
            compiled_cache_modifiers = m.group(2)
            if is_hip_cdna():
                expected_cache_modifiers = {"": "", \
                                            ".ca": "", \
                                            ".cg": "sc0 nt", \
                                            ".cs": "sc0 nt", \
                                            ".cv": "sc0 sc1"}
            elif is_hip_rdna3() or is_hip_rdna4m():
                expected_cache_modifiers = {"": "", \
                                            ".ca": "", \
                                            ".cg": "glc", \
                                            ".cs": "glc slc dlc", \
                                            ".cv": "glc slc dlc"}
            elif is_hip_rdna4() or is_hip_cdna5():
                expected_cache_modifiers = {"": "", \
                                            ".ca": "", \
                                            ".cg": "scope:SCOPE_DEV", \
                                            ".cs": "th:TH_LOAD_NT", \
                                            ".cv": "th:TH_LOAD_BYPASS scope:SCOPE_SYS"}
        else:
            assert global_load_line
            # .*, [0-9a-z\[\]:]* matches last operand
            # (scale_offset)? optional flag, the reset is expected to be cache flags
            m = re.match(".*, [0-9a-z\\[\\]:]*( scale_offset)? *(.*)$", global_load_line[0])
            compiled_cache_modifiers = m.group(2)

            if is_hip_cdna():
                expected_cache_modifiers = {"": "", \
                                            ".ca": "", \
                                            ".cg": "nt", \
                                            ".cs": "nt", \
                                            ".cv": "sc0 sc1"}
            elif is_hip_rdna3() or is_hip_rdna4m():
                expected_cache_modifiers = {"": "", \
                                            ".ca": "", \
                                            ".cg": "slc dlc", \
                                            ".cs": "slc dlc", \
                                            ".cv": "glc dlc"}
            elif is_hip_rdna4() or is_hip_cdna5():
                expected_cache_modifiers = {"": "", \
                                            ".ca": "", \
                                            ".cg": "th:TH_LOAD_NT", \
                                            ".cs": "th:TH_LOAD_NT", \
                                            ".cv": "th:TH_LOAD_NT scope:SCOPE_SYS"}
        for cache_mod in expected_cache_modifiers:
            if cache_mod == cache:
                assert compiled_cache_modifiers == expected_cache_modifiers[cache_mod]
            else:
                assert compiled_cache_modifiers != expected_cache_modifiers[cache_mod] or expected_cache_modifiers[
                    cache_mod] == expected_cache_modifiers[cache]

    if is_cuda():
        ptx = pgm.asm['ptx']
        modifiers = re.findall(r'\bld\.global(?:\.(ca|cg|cs|cv))?\.(?:v[248]\.)?[busf]\d+\b', ptx)
        assert modifiers
        # An omitted load cache modifier means .ca.
        expected = cache.removeprefix('.') or 'ca'
        assert all((modifier or 'ca') == expected for modifier in modifiers)


@pytest.mark.interpreter
@pytest.mark.parametrize("N", [16, 10, 11, 1024])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_vectorization(N, num_ctas, device):
    block_size = 1024 * num_ctas
    src = torch.randn(block_size, device=device)
    dst = torch.empty(block_size, device=device)

    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    pgm = _kernel[(1, )](dst, src, N=N, BLOCK_SIZE=block_size)

    if not is_cuda():
        return

    ptx = pgm.asm["ptx"]
    if N % 16 == 0:
        assert "ld.global.v4.b32" in ptx
    else:
        assert "ld.global.b32" in ptx
    torch.testing.assert_close(dst[:N], src[:N], atol=1e-6, rtol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("has_hints", [False, True])
def test_vectorization_hints(has_hints, device):
    src = torch.empty(1024, device=device)
    dst = torch.empty(1024, device=device)
    off = torch.zeros(1, device=device, dtype=torch.int32)

    @triton.jit
    def _kernel(dst, src, off, N, BLOCK_SIZE: tl.constexpr, HINT: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offsets = offsets + tl.load(off)
        if HINT:
            tl.max_contiguous(tl.multiple_of(offsets, 1024), 1024)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    pgm = _kernel[(1, )](dst, src, off, N=1024, BLOCK_SIZE=src.shape[0], HINT=has_hints)
    if not is_cuda():
        return

    ptx = pgm.asm["ptx"]
    if has_hints:
        assert "ld.global.v4.b32" in ptx
    else:
        assert "ld.global.v4.b32" not in ptx


@pytest.mark.interpreter
def test_assume(device):

    @triton.jit
    def _kernel(out_ptr, N: tl.constexpr, BLOCK_N: tl.constexpr):
        current_size = N - tl.program_id(0) * BLOCK_N
        tl.assume(current_size >= BLOCK_N)
        if current_size >= 128:
            tl.store(out_ptr + tl.program_id(0), current_size)
        else:
            tl.store(out_ptr + tl.program_id(0), current_size + 101024)

    output = torch.zeros(1024 // 128, device=device)
    pgm = _kernel[(1024 // 128, )](output, N=1024, BLOCK_N=128)

    if is_interpreter():
        return

    assert 'llvm.intr.assume' in pgm.asm['ttgir']
    # tritonamdgpu-fold-true-cmpi on AMD folds true cmpi ops to %true (which llvm itself then DCEs).
    if not is_hip():
        assert 'llvm.assume' in pgm.asm['llir']


# ---------------
# test store
# ---------------


@pytest.mark.interpreter
@pytest.mark.parametrize("cache", ["", ".wb", ".cg", ".cs", ".wt"])
def test_store_cache_modifier(cache, device):
    src = torch.empty(128, device=device)
    dst = torch.empty(128, device=device)

    @triton.jit
    def _kernel(dst, src, CACHE: tl.constexpr):
        offsets = tl.arange(0, 128)
        x = tl.load(src + offsets)
        tl.store(dst + offsets, x, cache_modifier=CACHE)

    pgm = _kernel[(1, )](dst, src, CACHE=cache)

    if is_hip():
        amdgcn = pgm.asm['amdgcn']

        buffer_store_line = [line for line in amdgcn.splitlines() if "buffer_store" in line]
        global_store_line = [line for line in amdgcn.splitlines() if "global_store" in line]
        compiled_cache_modifiers = "invalid"
        expected_cache_modifiers = {}
        if is_hip_cdna() or is_hip_cdna2():
            # cache modifiers are not properly supported on CDNA1 and CDNA2, just check that kernel runs
            return
        if buffer_store_line:
            # ", [0-9a-z]" matches last operand, which is expected to be constant
            # (offen)? matches an optional flag, the rest is expected to be cache related flags
            m = re.match(".*, [0-9a-z]* (offen)? *(.*)$", buffer_store_line[0])
            compiled_cache_modifiers = m.group(2)
            if is_hip_cdna():
                expected_cache_modifiers = {"": "", \
                                            ".wb": "", \
                                            ".cg": "", \
                                            ".cs": "sc0 nt", \
                                            ".wt": "sc0 sc1"}
            elif is_hip_rdna3() or is_hip_rdna4m():
                expected_cache_modifiers = {"": "", \
                                            ".wb": "", \
                                            ".cg": "", \
                                            ".cs": "glc slc dlc", \
                                            ".wt": "glc slc dlc"}
            elif is_hip_rdna4() or is_hip_cdna5():
                expected_cache_modifiers = {"": "", \
                                            ".wb": "", \
                                            ".cg": "scope:SCOPE_DEV", \
                                            ".cs": "th:TH_STORE_NT"}
                if is_hip_rdna4():
                    expected_cache_modifiers[".wt"] = "scope:SCOPE_SYS"
                elif is_hip_cdna5():
                    expected_cache_modifiers[".wt"] = "th:TH_STORE_BYPASS scope:SCOPE_SYS"
        else:
            assert global_store_line
            # .*, [0-9a-z\[\]:]* matches last operand
            # (scale_offset)? optional flag, the reset is expected to be cache flags
            m = re.match(".*, [0-9a-z\\[\\]:]*( scale_offset)? *(.*)$", global_store_line[0])
            compiled_cache_modifiers = m.group(2)

            if is_hip_cdna():
                expected_cache_modifiers = {"": "", \
                                            ".wb": "", \
                                            ".cg": "", \
                                            ".cs": "nt", \
                                            ".wt": "sc0 sc1"}
            elif is_hip_rdna3() or is_hip_rdna4m():
                expected_cache_modifiers = {"": "", \
                                            ".wb": "", \
                                            ".cg": "", \
                                            ".cs": "glc slc dlc", \
                                            ".wt": "dlc"}
            elif is_hip_rdna4() or is_hip_cdna5():
                expected_cache_modifiers = {"": "", \
                                            ".wb": "", \
                                            ".cg": "", \
                                            ".cs": "th:TH_STORE_NT", \
                                            ".wt": "th:TH_STORE_NT scope:SCOPE_SYS"}
        for cache_mod in expected_cache_modifiers:
            if cache_mod == cache:
                assert compiled_cache_modifiers == expected_cache_modifiers[cache_mod]
            else:
                assert compiled_cache_modifiers != expected_cache_modifiers[cache_mod] or expected_cache_modifiers[
                    cache_mod] == expected_cache_modifiers[cache]

    if is_cuda():
        ptx = pgm.asm['ptx']
        modifiers = re.findall(r'\bst\.global(?:\.(wb|cg|cs|wt))?\.(?:v[248]\.)?[busf]\d+\b', ptx)
        assert modifiers
        # An omitted store cache modifier means .wb.
        expected = cache.removeprefix('.') or 'wb'
        assert all((modifier or 'wb') == expected for modifier in modifiers)


@pytest.mark.interpreter
@pytest.mark.parametrize("eviction_policy", ["", "evict_last", "evict_first"])
def test_store_eviction_policy(eviction_policy, device):
    src = torch.empty(128, device=device)
    dst = torch.empty(128, device=device)

    @triton.jit
    def _kernel(dst, src, POLICY: tl.constexpr):
        offsets = tl.arange(0, 128)
        x = tl.load(src + offsets)
        tl.store(dst + offsets, x, eviction_policy=POLICY)

    pgm = _kernel[(1, )](dst, src, POLICY=eviction_policy)

    if not is_cuda():
        return
    ptx = pgm.asm['ptx']
    if eviction_policy == '':
        assert 'evict_last' not in ptx
        assert 'evict_first' not in ptx
    if eviction_policy == 'evict_last':
        assert 'evict_last' in ptx
        assert 'evict_first' not in ptx
    if eviction_policy == 'evict_first':
        assert 'evict_last' not in ptx
        assert 'evict_first' in ptx


# ---------------
# test default
# ---------------
# TODO: can't be local to test_default


@triton.jit
def _impl(value=10):
    return value


@triton.jit
def _keyword_only_impl(value=3, *, required, optional=5, REQUIRED: tl.constexpr, OPTIONAL: tl.constexpr = 2):
    return value + required + optional + REQUIRED * OPTIONAL


@triton.jit
def _keyword_only_varargs(value, *values, scale: tl.constexpr = 2):
    return value + values[0] + values[1] * scale


@pytest.mark.interpreter
def test_default(device):
    value = 5
    ret0 = torch.zeros(1, dtype=torch.int32, device=device)
    ret1 = torch.zeros(1, dtype=torch.int32, device=device)

    @triton.jit
    def _kernel(ret0, ret1, value=3):
        tl.store(ret0, _impl())
        tl.store(ret1, _impl(value))

    _kernel[(1, )](ret0, ret1, value)
    assert ret0.item() == 10
    assert ret1.item() == value

    _kernel[(1, )](ret0, ret1)
    assert ret0.item() == 10
    assert ret1.item() == 3


@pytest.mark.interpreter
@pytest.mark.parametrize("args, kwargs, expected", [((), {}, [37, 37, 20]),
                                                    ((13, ), {"optional": 17, "OPTIONAL": 19}, [37, 246, 343])])
def test_keyword_only_arguments(device, args, kwargs, expected):

    @triton.jit
    def kernel(value=3, *, output, required, optional=5, REQUIRED: tl.constexpr, OPTIONAL: tl.constexpr = 2):
        tl.store(output, _keyword_only_impl(required=required, REQUIRED=REQUIRED))
        tl.store(output + 1,
                 _keyword_only_impl(value, required=required, optional=optional, REQUIRED=REQUIRED, OPTIONAL=OPTIONAL))
        tl.store(output + 2, _keyword_only_varargs(value, required, optional, scale=OPTIONAL))

    output = torch.empty(3, dtype=torch.int32, device=device)
    kernel[(1, )](*args, output=output, required=7, REQUIRED=11, **kwargs)
    assert output.tolist() == expected


@pytest.mark.interpreter
def test_keyword_only_launch_errors():

    @triton.jit
    def kernel(*, MODE: tl.constexpr):
        pass

    with pytest.raises(TypeError, match="positional argument"):
        kernel[(1, )](0)
    with pytest.raises(TypeError, match="MODE"):
        kernel[(1, )]()


# ---------------
# test noop
# ----------------


@pytest.mark.parametrize("device", ['cuda', 'cpu', 'cpu_pinned'])
def test_pointer_arguments(device):

    @triton.jit
    def kernel(x):
        pass

    pin_memory = 'pinned' in device
    x = torch.empty(1024, device=device.split('_')[0], pin_memory=pin_memory)
    if device == "cpu":
        with pytest.raises(ValueError):
            kernel[(1, )](x)
    else:
        kernel[(1, )](x)


# --------------------
# value specialization
# --------------------


@pytest.mark.parametrize("value, value_type", [(-1, 'i32'), (0, 'i32'), (-2**31, 'i32'), (2**31 - 1, 'i32'),
                                               (2**31, 'i64'), (2**32 - 1, 'i64'), (2**32, 'i64'), (2**63 - 1, 'i64'),
                                               (-2**63, 'i64'), (2**63, 'u64'), (2**64 - 1, 'u64')])
def test_value_specialization(value: int, value_type: str, device) -> None:

    def repr(specialization):
        ty = specialization.signature["value1"]
        cst = '_'.join([k for k, v in specialization.constants.items() if isinstance(k, str) and v == 1])
        return f"kernel_{ty}_{cst}"

    @triton.jit(repr=repr)
    def kernel(value1, is_one, X):
        pass

    x = torch.tensor([3.14159], device=device)
    h = kernel.warmup(value, 1, x, grid=(1, ))
    assert "is_one" in h.name
    assert value_type in h.name


@pytest.mark.parametrize("value, overflow", [(2**64 - 1, False), (2**64, True), (-2**63, False), (-2**63 - 1, True)])
def test_value_specialization_overflow(value: int, overflow: bool, device) -> None:

    @triton.jit
    def kernel(VALUE, X):
        pass

    x = torch.tensor([3.14159], device=device)

    if overflow:
        with pytest.raises(OverflowError):
            kernel[(1, )](value, x)
    else:
        kernel[(1, )](value, x)


# ----------------
# test constexpr
# ----------------


@pytest.mark.interpreter
@pytest.mark.parametrize("op", ['+', '-', '*', '/', '%', '<', '>', '<<', '>>', '&', '^', '|'])
@pytest.mark.parametrize("is_lhs_constexpr", [False, True])
@pytest.mark.parametrize("is_rhs_constexpr", [True, False])
def test_bin_op_constexpr(op, is_lhs_constexpr, is_rhs_constexpr, device):

    @triton.jit
    def kernel(Z, X, Y):
        x = tl.load(X)
        y = tl.load(Y)
        z = GENERATE_TEST_HERE
        tl.store(Z, z)

    if op in ['<<', '>>', '&', '^', '|']:  # int op
        x_str = "3" if is_lhs_constexpr else "x"
        y_str = "4" if is_rhs_constexpr else "y"
        x = numpy_random((1, ), dtype_str="int32")

        # NOTE: bitshifting beyond bitwidth can lead to undefined behavior
        if op in ['<<', '>>']:
            y = numpy_random((1, ), dtype_str="int32", low=0, high=_bitwidth("int32"))
        else:
            y = numpy_random((1, ), dtype_str="int32")
    else:
        x_str = "3.14" if is_lhs_constexpr else "x"
        y_str = "4.13" if is_rhs_constexpr else "y"
        x = numpy_random((1, ), dtype_str="float32")
        y = numpy_random((1, ), dtype_str="float32")
    kernel = patch_kernel(kernel, {'GENERATE_TEST_HERE': f"{x_str} {op} {y_str}"})
    z = np.array(eval(f"{x_str} {op} {y_str}"))
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)
    z_tri = to_triton(np.empty((1, ), dtype=z.dtype), device=device)
    kernel[(1, )](z_tri, x_tri, y_tri)
    np.testing.assert_allclose(z, to_numpy(z_tri), rtol=1e-3)


@pytest.mark.interpreter
def test_constexpr_shape(device):

    @triton.jit
    def kernel(X):
        off = tl.arange(0, 128 + 128)
        tl.store(X + off, off)

    x_tri = to_triton(np.empty((256, ), dtype=np.int32), device=device)
    kernel[(1, )](x_tri)
    np.testing.assert_equal(to_numpy(x_tri), np.arange(0, 256))


@pytest.mark.interpreter
def test_constexpr_scalar_shape(device):

    @triton.jit
    def kernel(X, s):
        off = tl.arange(0, 256)
        val = off % (256 // s)
        tl.store(X + off, val)

    x_tri = to_triton(np.empty((256, ), dtype=np.int32), device=device)
    kernel[(1, )](x_tri, 32)
    np.testing.assert_equal(to_numpy(x_tri), np.arange(0, 256) % 8)


reshape_list = [((64, ), (8, 8)), ((2, 32), (16, 4)), ((512, ), (2, 2, 2, 2, 2, 2, 2, 2, 2)), ((64, 32), (16, 8, 16))]


@pytest.mark.interpreter
@pytest.mark.parametrize("formats", reshape_list)
def test_reshape(formats, device):
    in_format, out_format = formats

    @triton.jit
    def kernel(Z, X, out_tuple: tl.constexpr):
        x = tl.load(X_PTR_EXPR)
        z = tl.reshape(x, out_tuple)
        tl.store(Z_PTR_EXPR, z)

    def generate_kernel(shape_x, shape_z):
        to_replace = {
            'X_PTR_EXPR': make_ptr_str('X', shape_x),
            'Z_PTR_EXPR': make_ptr_str('Z', shape_z),
        }
        return patch_kernel(kernel, to_replace)

    x = numpy_random(in_format, dtype_str="int32")
    z = x.reshape(out_format)
    x_tri = to_triton(x, device=device)
    patched_kernel = generate_kernel(in_format, out_format)
    z_tri = to_triton(np.empty(out_format, dtype=np.int32), device=device)
    patched_kernel[(1, )](z_tri, x_tri, out_format)
    np.testing.assert_equal(z, to_numpy(z_tri))


def test_reshape_err(device):

    @triton.jit
    def kernel():
        x = tl.arange(0, 8 * 8)
        y = tl.reshape(x, (8 * 4, ))

    with pytest.raises(triton.CompilationError) as exc_info:
        kernel.warmup(grid=(1, ))

    assert "reshape" in str(exc_info.value)


@pytest.mark.interpreter
def test_tma_load_block_shape_err(device):

    @triton.jit
    def kernel(ptr):
        desc = tl.make_tensor_descriptor(ptr, [128, 128], [128, 1], [1, 2])
        desc.load([0, 0])

    input = torch.empty((128, 128), dtype=torch.int32, device=device)
    errc = triton.CompilationError if not is_interpreter() else InterpreterError
    with pytest.raises(errc) as e:
        kernel[(1, )](input)

    assert "Descriptor block shape must have at least 16 bytes" in str(e.value.__cause__)


@pytest.mark.interpreter
def test_tma_store_block_shape_err(device):

    @triton.jit
    def kernel(ptr):
        desc = tl.make_tensor_descriptor(ptr, [128, 128], [128, 1], [8, 4])
        desc.store([0, 0], tl.zeros([8, 4], dtype=tl.int16))

    input = torch.empty((128, 128), dtype=torch.int16, device=device)
    errc = triton.CompilationError if not is_interpreter() else InterpreterError
    with pytest.raises(errc) as e:
        kernel[(1, )](input)

    assert "Descriptor block shape must have at least 16 bytes" in str(e.value.__cause__)


# -------------
# test call
# -------------


@triton.jit
def val_multiplier(val, i):
    return val * i


@triton.jit(noinline=True)
def val_multiplier_noinline(val, i):
    return val * i


@triton.jit
def vecmul_kernel(ptr, n_elements, rep, type: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * 128 + tl.arange(0, 128)
    mask = offsets < n_elements
    vec = tl.load(ptr + offsets, mask=mask)
    for i in range(1, rep):
        if type == "inline":
            vec = val_multiplier(vec, i)
        else:
            vec = val_multiplier_noinline(vec, i)
    tl.store(ptr + offsets, vec, mask=mask)


@pytest.mark.interpreter
@pytest.mark.parametrize("type", ["inline", "noinline"])
@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_call(type, num_ctas, device):

    @triton.jit
    def kernel(ptr, n_elements, num1, num2, type: tl.constexpr):
        vecmul_kernel(ptr, n_elements, num1, type)
        vecmul_kernel(ptr, n_elements, num2, type)

    size = 1024
    rand_val = numpy_random((size, ), dtype_str="float32")
    rand_val_tri = to_triton(rand_val, device=device)
    err_msg = ""
    try:
        kernel[(size // 128, )](rand_val_tri, size, 3, 5, type, num_ctas=num_ctas)
    except Exception as e:
        err_msg = str(e)

    if type == "noinline" and not is_interpreter():
        assert err_msg != ""
    else:
        ans = rand_val * 1 * 2 * 1 * 2 * 3 * 4
        np.testing.assert_equal(to_numpy(rand_val_tri), ans)


# -------------
# test if
# -------------


@pytest.mark.interpreter
@pytest.mark.parametrize("if_type", [
    "if", "if_and_dynamic", "if_exp_static", "if_exp_dynamic", "if_exp_dynamic_constexpr", "if_exp_dynamic_void",
    "if_and_static"
])
def test_if(if_type, device):

    @triton.jit
    def kernel(Cond, XTrue, XFalse, Ret, IfType: tl.constexpr, BoolVar: tl.constexpr, StaticValue: tl.constexpr):
        pid = tl.program_id(0)
        cond = tl.load(Cond)
        if IfType == "if":
            if pid % 2 == 0:  # eq
                tl.store(Ret, tl.load(XTrue))
            elif 1 == pid % 2:  # req
                tl.store(Ret, tl.load(XFalse))
        elif IfType == "if_exp_dynamic":
            val = tl.load(XTrue) if pid % 2 == 0 else tl.load(XFalse)
            tl.store(Ret, val)
        elif IfType == "if_exp_dynamic_constexpr":
            val = 3.14 if pid % 2 == 0 else tl.load(XFalse)
            tl.store(Ret, val)
        elif IfType == "if_exp_dynamic_void":
            tl.store(Ret, tl.load(XTrue)) if pid % 2 == 0 else tl.store(Ret, tl.load(XFalse))
        elif IfType == "if_exp_static":
            tl.store(Ret, tl.load(XTrue)) if BoolVar else tl.store(Ret, tl.load(XFalse))
        elif IfType == "if_and_dynamic":
            if BoolVar and (1 != pid % 2 and pid % 2 != 1):  # rne and ne
                tl.store(Ret, tl.load(XTrue))
            else:
                tl.store(Ret, tl.load(XFalse))
        elif IfType == "if_and_static":
            if StaticValue != 0 and StaticValue != 0:
                tl.store(Ret, tl.load(XTrue))
            else:
                tl.store(Ret, tl.load(XFalse))

    cond = torch.ones(1, dtype=torch.int32, device=device)
    x_true = torch.tensor([3.14], dtype=torch.float32, device=device)
    x_false = torch.tensor([1.51], dtype=torch.float32, device=device)
    ret = torch.zeros(1, dtype=torch.float32, device=device)

    kernel[(1, )](cond, x_true, x_false, ret, if_type, True, 1)
    assert torch.equal(ret, x_true)


def test_num_warps_pow2(device):
    dst = torch.empty(128, device=device)

    @triton.jit
    def _kernel(dst):
        pass

    with pytest.raises(AssertionError, match='must be a power of 2'):
        _kernel.warmup(dst=dst, grid=(1, ), num_warps=3)
    _kernel.warmup(dst=dst, grid=(1, ), num_warps=1)
    _kernel.warmup(dst=dst, grid=(1, ), num_warps=2)
    _kernel.warmup(dst=dst, grid=(1, ), num_warps=4)


# -----------------------
# test inline asm
# -----------------------


@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_inline_asm(num_ctas, device):
    if not is_cuda():
        pytest.skip("test_inline_asm is only supported in CUDA")

    @triton.jit
    def kernel(X, Y, Z, n: tl.constexpr, BLOCK: tl.constexpr):
        x = tl.load(X + tl.arange(0, BLOCK))
        y = tl.load(Y + tl.arange(0, BLOCK))
        s = tl.full([BLOCK], n, tl.int32)
        z = tl.inline_asm_elementwise("shf.l.wrap.b32 $0, $1, $2, $3;", "=r,r, r, r", [x, y, s], dtype=tl.int32,
                                      is_pure=True, pack=1)
        tl.store(Z + tl.arange(0, BLOCK), z)

    shape = (128, )
    rs = RandomState(17)
    x = numpy_random(shape, dtype_str='uint32', rs=rs)
    y = numpy_random(shape, dtype_str='uint32', rs=rs)
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)
    n = 17
    z_tri = to_triton(numpy_random(shape, dtype_str='uint32', rs=rs), device=device)
    kernel[(1, )](x_tri, y_tri, z_tri, n, BLOCK=shape[0], num_ctas=num_ctas)
    y_ref = (y << n) | (x >> (32 - n))
    # compare
    np.testing.assert_equal(y_ref, to_numpy(z_tri))


@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_inline_asm_packed(num_ctas, device):
    if not is_cuda():
        pytest.skip("test_inline_asm is only supported in CUDA")

    @triton.jit
    def kernel(X, Y, BLOCK: tl.constexpr):
        x = tl.load(X + tl.arange(0, BLOCK))
        # shift 4x8bits values together.
        y = tl.inline_asm_elementwise(
            "and.b32 $0, $1, 0x1F1F1F1F; \
                                       shl.b32 $0, $0, 3;", "=r,r", [
                x,
            ], dtype=tl.int8, is_pure=True, pack=4)
        tl.store(Y + tl.arange(0, BLOCK), y)

    shape = (512, )
    rs = RandomState(17)
    x = numpy_random(shape, dtype_str='uint8', rs=rs)
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(numpy_random(shape, dtype_str='uint8', rs=rs), device=device)
    kernel[(1, )](x_tri, y_tri, BLOCK=shape[0], num_ctas=num_ctas)
    y_ref = x << 3
    # compare
    np.testing.assert_equal(y_ref, to_numpy(y_tri))


@pytest.mark.parametrize('num_ctas', num_ctas_list)
def test_inline_asm_with_pointers(num_ctas, device):
    if not is_cuda():
        pytest.skip('test_inline_asm is only supported in CUDA')

    @triton.jit
    def kernel(X, Y, BLOCK: tl.constexpr):
        x_ptrs = X + tl.arange(0, BLOCK)
        y_ptrs = Y + tl.arange(0, BLOCK)
        tl.inline_asm_elementwise(
            "ld.global.b8 $0, [$1]; \
                                   shl.b32 $0, $0, 3; \
                                   st.global.b8 [$2], $0;", "=r,l,l", [x_ptrs, y_ptrs], dtype=tl.int8, is_pure=False,
            pack=1)

    shape = (512, )
    rs = RandomState(17)
    x = numpy_random(shape, dtype_str='uint8', rs=rs)
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(numpy_random(shape, dtype_str='uint8', rs=rs), device=device)
    kernel[(1, )](x_tri, y_tri, BLOCK=shape[0], num_ctas=num_ctas)
    y_ref = x << 3
    # compare
    np.testing.assert_equal(y_ref, to_numpy(y_tri))


def test_inline_asm_multiple_outputs(device):
    if not is_cuda():
        pytest.skip('test_inline_asm is only supported in CUDA')

    @triton.jit
    def kernel(A, B, C, D, BLOCK: tl.constexpr):
        a = tl.load(A + tl.arange(0, BLOCK))
        b = tl.load(B + tl.arange(0, BLOCK))

        # C = A - B
        # D = B - A
        (c, d) = tl.inline_asm_elementwise(
            asm="""
            sub.u32 $0, $2, $3;  // C = A - B
            sub.u32 $1, $3, $2;  // D = B - A
            """,
            constraints=(
                # 2 output registers: $0=C and $1=D.
                "=r,=r,"
                # 2 input registers: $2=A and $3=B.
                "r,r"),
            args=[a, b],
            dtype=(tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )
        tl.store(C + tl.arange(0, BLOCK), c)
        tl.store(D + tl.arange(0, BLOCK), d)

    shape = (512, )
    rs = RandomState(17)
    A = numpy_random(shape, dtype_str='uint32', rs=rs)
    B = numpy_random(shape, dtype_str='uint32', rs=rs)
    A_tri = to_triton(A, device=device)
    B_tri = to_triton(B, device=device)
    C_tri = to_triton(numpy_random(shape, dtype_str='uint32', rs=rs), device=device)
    D_tri = to_triton(numpy_random(shape, dtype_str='uint32', rs=rs), device=device)
    kernel[(1, )](A_tri, B_tri, C_tri, D_tri, BLOCK=shape[0])

    C_ref = A - B
    D_ref = B - A

    np.testing.assert_equal(C_ref, to_numpy(C_tri))
    np.testing.assert_equal(D_ref, to_numpy(D_tri))


def test_inline_asm_packed_multiple_outputs(device):
    if not is_cuda():
        pytest.skip('test_inline_asm is only supported in CUDA')

    @triton.jit
    def kernel(A, B, C, D, BLOCK: tl.constexpr):
        a = tl.load(A + tl.arange(0, BLOCK))
        b = tl.load(B + tl.arange(0, BLOCK))

        # For each (a,b) in zip(a,b), perform the following:
        # - Let ai be `a` converted to int32.
        # - Let af be `a` converted to float.
        # - Let m be the max of ai and b.
        # - Return ai and mi.
        # Do the above 4 elements at a time.
        (c, d) = tl.inline_asm_elementwise(
            asm="""
            {
                // Unpack `a` into `ai`.
                .reg .b8 tmp<4>;
                mov.b32 {tmp0, tmp1, tmp2, tmp3}, $8;
                cvt.u32.u8 $0, tmp0;
                cvt.u32.u8 $1, tmp1;
                cvt.u32.u8 $2, tmp2;
                cvt.u32.u8 $3, tmp3;
            }
            // Convert `ai` to float.
            cvt.rn.f32.s32 $4, $0;
            cvt.rn.f32.s32 $5, $1;
            cvt.rn.f32.s32 $6, $2;
            cvt.rn.f32.s32 $7, $3;
            // Take max of `ai` and `b`.
            max.f32 $4, $4, $9;
            max.f32 $5, $5, $10;
            max.f32 $6, $6, $11;
            max.f32 $7, $7, $12;
            """,
            constraints=(
                # 8 output registers, namely
                #   $0=ai0, $1=ai1, $2=ai2, $3=ai3,
                #   $4=m0,  $5=m1,  $6=m2,  $7=m3.
                "=r,=r,=r,=r,=r,=r,=r,=r,"
                # 5 input registers, namely
                #   $8=ai,
                #   $9=b0, $10=b1, $11=b2, $12=b3.
                # The four elements from `a` are all packed into one register.
                "r,r,r,r,r"),
            args=[a, b],
            dtype=(tl.int32, tl.float32),
            is_pure=True,
            pack=4,
        )
        tl.store(C + tl.arange(0, BLOCK), c)
        tl.store(D + tl.arange(0, BLOCK), d)

    shape = (512, )
    rs = RandomState(17)
    A = numpy_random(shape, dtype_str='uint8', rs=rs)
    B = numpy_random(shape, dtype_str='float32', rs=rs)
    A_tri = to_triton(A, device=device)
    B_tri = to_triton(B, device=device)
    C_tri = to_triton(numpy_random(shape, dtype_str='int32', rs=rs), device=device)
    D_tri = to_triton(numpy_random(shape, dtype_str='float32', rs=rs), device=device)
    kernel[(1, )](A_tri, B_tri, C_tri, D_tri, BLOCK=shape[0])

    C_ref = A.astype(np.int32)
    D_ref = np.maximum(A.astype(np.float32), B)

    np.testing.assert_equal(C_ref, to_numpy(C_tri))
    np.testing.assert_equal(D_ref, to_numpy(D_tri))


# -----------------------
# test map elementwise
# -----------------------


@pytest.mark.parametrize("num_ctas", num_ctas_list)
def test_map_elementwise(num_ctas, device):

    @triton.jit
    def compare(x, y):
        if x < y:
            return -1
        elif x == y:
            return 0
        else:
            return 1

    @triton.jit
    def kernel(X, Y, Z, BLOCK: tl.constexpr):
        x = tl.load(X + tl.arange(0, BLOCK))
        y = tl.load(Y + tl.arange(0, BLOCK))
        z = tl.map_elementwise(compare, x, y)
        tl.store(Z + tl.arange(0, BLOCK), z)

    shape = (128, )
    rs = RandomState(17)
    x = numpy_random(shape, dtype_str='int32', rs=rs)
    y = numpy_random(shape, dtype_str='int32', rs=rs)
    x_tri = to_triton(x, device=device)
    y_tri = to_triton(y, device=device)
    z_tri = to_triton(numpy_random(shape, dtype_str='int32', rs=rs), device=device)
    kernel[(1, )](x_tri, y_tri, z_tri, BLOCK=shape[0], num_ctas=num_ctas)
    z_ref = (x > y).astype(int) - (y > x).astype(int)
    np.testing.assert_equal(z_ref, to_numpy(z_tri))


def test_map_elementwise_multiple_outputs(device):

    @triton.jit
    def divmod(a, b):
        return a // b, a % b

    @triton.jit
    def kernel(A, B, C, D, BLOCK: tl.constexpr):
        a = tl.load(A + tl.arange(0, BLOCK))
        b = tl.load(B + tl.arange(0, BLOCK))

        c, d = tl.map_elementwise(divmod, a, b)

        tl.store(C + tl.arange(0, BLOCK), c)
        tl.store(D + tl.arange(0, BLOCK), d)

    shape = (512, )
    rs = RandomState(17)
    A = numpy_random(shape, dtype_str='uint32', rs=rs)
    B = numpy_random(shape, dtype_str='uint32', rs=rs)
    A_tri = to_triton(A, device=device)
    B_tri = to_triton(B, device=device)
    C_tri = to_triton(numpy_random(shape, dtype_str='uint32', rs=rs), device=device)
    D_tri = to_triton(numpy_random(shape, dtype_str='uint32', rs=rs), device=device)
    kernel[(1, )](A_tri, B_tri, C_tri, D_tri, BLOCK=shape[0])

    C_ref = A // B
    D_ref = A % B

    np.testing.assert_equal(C_ref, to_numpy(C_tri))
    np.testing.assert_equal(D_ref, to_numpy(D_tri))


def test_map_elementwise_pack(device):

    @triton.jit
    def divmod(a0, a1, b0, b1):
        return a0 // b0, a1 // b1, a0 % b0, a1 % b1

    @triton.jit
    def kernel(A, B, C, D, BLOCK: tl.constexpr):
        a = tl.load(A + tl.arange(0, BLOCK))
        b = tl.load(B + tl.arange(0, BLOCK))

        c, d = tl.map_elementwise(divmod, a, b, pack=2)

        tl.store(C + tl.arange(0, BLOCK), c)
        tl.store(D + tl.arange(0, BLOCK), d)

    shape = (512, )
    rs = RandomState(17)
    A = numpy_random(shape, dtype_str='uint32', rs=rs)
    B = numpy_random(shape, dtype_str='uint32', rs=rs)
    A_tri = to_triton(A, device=device)
    B_tri = to_triton(B, device=device)
    C_tri = to_triton(numpy_random(shape, dtype_str='uint32', rs=rs), device=device)
    D_tri = to_triton(numpy_random(shape, dtype_str='uint32', rs=rs), device=device)
    h = kernel[(1, )](A_tri, B_tri, C_tri, D_tri, BLOCK=shape[0])

    C_ref = A // B
    D_ref = A % B

    np.testing.assert_equal(C_ref, to_numpy(C_tri))
    np.testing.assert_equal(D_ref, to_numpy(D_tri))


# -----------------------
# test control flow
# -----------------------


@pytest.mark.parametrize("lo, hi, iv", [(2**35, 2**35 + 20, 1), (2**35, 2**35 + 20, 2), (2**35, 2**35 + 20, 3),
                                        (15, -16, -1), (15, -16, -2), (15, -16, -3), (-18, -22, -1), (22, 18, -1)])
def test_for_iv(lo, hi, iv, device):

    @triton.jit
    def kernel(Out, lo, hi, iv: tl.constexpr):
        acc = 0
        acc = acc.to(tl.int64)
        for i in range(lo, hi, iv):
            acc += i
        tl.store(Out, acc)

    out = to_triton(np.zeros((1, ), dtype=np.int64), device=device)
    kernel[(1, )](out, lo, hi, iv)
    assert out[0] == sum(range(lo, hi, iv))


@pytest.mark.parametrize("use_tl_range", [False, True], ids=["range", "tl_range"])
@pytest.mark.parametrize("lower, upper, step", [
    pytest.param(("int32", 0), ("uint8", 127), ("int32", 1), id="uint8_upper_control"),
    pytest.param(("int32", 0), ("uint8", 128), ("int32", 1), id="uint8_upper_boundary"),
    pytest.param(("int32", 0), ("uint8", 255), ("int32", 1), id="uint8_upper"),
    pytest.param(("int32", 0), ("uint16", 40000), ("int32", 1), id="uint16_upper"),
    pytest.param(("int32", 0), ("bool", True), ("int32", 1), id="bool_upper"),
    pytest.param(("uint8", 200), ("int32", 205), ("int32", 1), id="uint8_lower"),
    pytest.param(("uint16", 40000), ("int32", 40005), ("int32", 1), id="uint16_lower"),
    pytest.param(("bool", True), ("int32", 4), ("int32", 1), id="bool_lower"),
    pytest.param(("uint8", 133), ("uint8", 138), ("int32", 1), id="uint8_both"),
    pytest.param(("int32", 0), ("int32", 256), ("uint8", 128), id="uint8_step"),
    pytest.param(("int32", 0), ("int32", 65536), ("uint16", 32768), id="uint16_step"),
    pytest.param(("int32", 0), ("int32", 5), ("bool", True), id="bool_step"),
    pytest.param(("int8", -5), ("int32", 5), ("int32", 1), id="signed_control"),
    pytest.param(("uint32", 0), ("uint8", 200), ("int32", 1), id="unsigned_control"),
])
def test_for_loop_operand_signedness(lower, upper, step, use_tl_range, device):

    @triton.jit
    def kernel(Lower, Upper, Step, Out, USE_TL_RANGE: tl.constexpr):
        lower = tl.load(Lower)
        upper = tl.load(Upper)
        step = tl.load(Step)
        count = tl.full((), 0, tl.int64)
        total = tl.full((), 0, tl.int64)
        if USE_TL_RANGE:
            for i in tl.range(lower, upper, step, num_stages=3):
                count += 1
                total += i.to(tl.int64)
        else:
            for i in range(lower, upper, step):
                count += 1
                total += i.to(tl.int64)
        tl.store(Out, count)
        tl.store(Out + 1, total)

    operands = [to_triton(np.array([value], dtype=dtype), device=device) for dtype, value in (lower, upper, step)]
    out = torch.empty(2, dtype=torch.int64, device=device)
    kernel[(1, )](*operands, out, use_tl_range)
    expected = range(lower[1], upper[1], step[1])
    assert out.tolist() == [len(expected), sum(expected)]


@pytest.mark.parametrize("dtype", ["int32", "uint32", "int64", "uint64"])
@pytest.mark.parametrize("iterator", ["range", "tl.range"])
@pytest.mark.parametrize("lo_offset, hi_offset, step", [
    (-7, -3, 1),
    (-2, 2, 1),
    (-2, 3, 2),
    (3, 7, 1),
    (2, -2, 1),
    (2, 2, 1),
    (2, -2, -1),
])
def test_for_loop_comparison_signedness(dtype, iterator, lo_offset, hi_offset, step, device):

    @triton.jit
    def kernel(Bounds, Value, Out, STEP: tl.constexpr):
        lo = tl.load(Bounds)
        hi = tl.load(Bounds + 1)
        trips = 0
        acc = 0
        for i in range(lo, hi, STEP):
            trips += 1
            acc += tl.load(Value) + (i - lo).to(tl.int32)
        tl.store(Out, trips)
        tl.store(Out + 1, acc)

    kernel = patch_kernel(kernel, {"range(lo, hi, STEP)": f"{iterator}(lo, hi, STEP)"})
    unsigned = dtype.startswith("uint")
    boundary = 2**(np.dtype(dtype).itemsize * 8 - 1) if unsigned else 0
    lo, hi = boundary + lo_offset, boundary + hi_offset
    bounds = to_triton(np.array([lo, hi], dtype=dtype), device=device)
    value = torch.tensor([7], dtype=torch.int32, device=device)
    out = torch.empty((2, ), dtype=torch.int32, device=device)
    compiled = kernel.warmup(bounds, value, out, step, grid=(1, ))
    assert ("scf.for unsigned" in compiled.asm["ttir"]) == unsigned
    kernel[(1, )](bounds, value, out, step)
    expected = [len(range(lo, hi, step)), sum(7 + i - lo for i in range(lo, hi, step))]
    assert out.tolist() == expected


@pytest.mark.parametrize("dtype", ["uint32", "uint64"])
@pytest.mark.parametrize("num_stages", [1, 3, 5])
@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("block", [32, 64])
@pytest.mark.parametrize("bounds_case", ["sign_boundary", "zero", "max", "large_step", "max_distance"])
def test_for_loop_unsigned_matmul(dtype, num_stages, flatten, empty, block, bounds_case, device):

    @triton.jit
    def kernel(Bounds, In, Out, NUM_STAGES: tl.constexpr, FLATTEN: tl.constexpr, BLOCK: tl.constexpr):
        lo = tl.load(Bounds)
        hi = tl.load(Bounds + 1)
        step = tl.load(Bounds + 2)
        offsets = tl.arange(0, BLOCK)[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
        acc = tl.full((BLOCK, BLOCK), 0, tl.float32)
        b = tl.full((BLOCK, BLOCK), 1, tl.float16)
        for _ in tl.range(2, flatten=FLATTEN):
            index = 0
            for i in tl.range(lo, hi, step, num_stages=NUM_STAGES):
                a = tl.load(In + index * BLOCK * BLOCK + offsets)
                acc = tl.dot(a, b, acc)
                index += 1
        tl.store(Out + offsets, acc)

    bits = np.dtype(dtype).itemsize * 8
    boundary = 2**(bits - 1)
    large_step = 2**(bits - 2) + 1
    lo, hi, step = {
        "sign_boundary": (boundary - 2, boundary + 2, 1),
        "zero": (0, 1, 1),
        "max": (2**bits - 2, 2**bits - 1, 1),
        "large_step": (0, 2 * large_step + 1, large_step),
        "max_distance": (0, 2**bits - 1, (2**bits - 1) // 3),
    }[bounds_case]
    if empty:
        hi = lo
    bounds = to_triton(np.array([lo, hi, step], dtype=dtype), device=device)
    x = torch.ones((4, block, block), dtype=torch.float16, device=device)
    out = torch.empty((block, block), dtype=torch.float32, device=device)
    compiled = kernel.warmup(bounds, x, out, num_stages, flatten, block, grid=(1, ))
    assert "scf.for unsigned" in compiled.asm["ttgir"]
    if flatten:
        assert compiled.asm["ttgir"].count("scf.for") == 1
    if is_cuda() and torch.cuda.get_device_capability()[0] >= 8 and num_stages > 1:
        assert "ttg.async_copy_global_to_local" in compiled.asm["ttgir"]
    kernel[(1, )](bounds, x, out, num_stages, flatten, block)
    torch.testing.assert_close(out, torch.full_like(out, 2 * block * len(range(lo, hi, step))))


@pytest.mark.interpreter
def test_if_else(device):

    @triton.jit
    def kernel(Cond, TrueVal, FalseVal, Out):
        if tl.load(Cond):
            val = tl.load(TrueVal)
        else:
            val = tl.load(FalseVal)
        tl.store(Out, val)

    out = to_triton(np.zeros((1, ), dtype=np.int32), device=device)
    true_val = to_triton(np.full((1, ), 1, dtype=np.int32), device=device)
    false_val = to_triton(np.full((1, ), 2, dtype=np.int32), device=device)
    cond = to_triton(np.zeros((1, ), dtype=np.int32), device=device)
    # True
    cond[0] = True
    kernel[(1, )](cond, true_val, false_val, out)
    assert to_numpy(out)[0] == true_val[0]
    # False
    cond[0] = False
    kernel[(1, )](cond, true_val, false_val, out)
    assert to_numpy(out)[0] == false_val[0]


@pytest.mark.skipif(not is_hip(), reason="AMD pointer canonicalization regression")
@pytest.mark.parametrize("num_tensors", [32, 100])
def test_if_elif_shared_pointer_body(num_tensors, device, fresh_knobs):
    fresh_knobs.amd.use_buffer_ops = True

    @triton.jit
    def kernel(Inputs, Outputs, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        blocks = tl.cdiv(n_elements, BLOCK)
        # DISPATCH
        offsets = local * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(in_ptr + offsets, offsets < n_elements, other=0)
        tl.store(out_ptr + offsets, value + 1, offsets < n_elements)

    # Selecting both pointers before the shared body produces nested scf.if
    # operations with two pointer results. The forward-slice walk must not
    # revisit their users once for every path through those results.
    dispatch = []
    for i in range(num_tensors):
        dispatch += [
            f"{'if' if i == 0 else 'elif'} pid < {i + 1} * blocks:",
            f"    local = pid - {i} * blocks",
            f"    in_ptr = Inputs[{i}]",
            f"    out_ptr = Outputs[{i}]",
        ]
    dispatch += ["else:", "    local = pid", "    in_ptr = Inputs[0]", "    out_ptr = Outputs[0]"]
    kernel = patch_kernel(kernel, {"# DISPATCH": "\n    ".join(dispatch)})

    # Distinct data across tensors and elements catches incorrect pointer or
    # offset propagation. The final block also exercises the load/store masks.
    n_elements = 1000
    inputs = tuple(
        torch.arange(n_elements, device=device, dtype=torch.float32) + i * n_elements for i in range(num_tensors))
    outputs = tuple(torch.full_like(x, float("nan")) for x in inputs)
    kernel[(num_tensors * triton.cdiv(n_elements, 128), )](inputs, outputs, n_elements, BLOCK=128)
    for x, y in zip(inputs, outputs):
        torch.testing.assert_close(y, x + 1, rtol=0, atol=0)


@pytest.mark.interpreter
@pytest.mark.parametrize("mode", ["dynamic", "static"])
def test_if_return(mode, device):

    @triton.jit
    def kernel(ExitEarly, Out, cond: tl.constexpr, mode: tl.constexpr):
        if mode == "dynamic":
            if tl.load(ExitEarly):
                tl.store(Out, 0)
                return
        else:
            if cond:
                tl.store(Out, 0)
                return
        tl.store(Out, 1)

    out = to_triton(np.zeros((1, ), dtype=np.int32), device=device)
    exit_early = to_triton(np.zeros((1, ), dtype=np.int32), device=device)
    # exit early path taken
    exit_early[0] = 1
    kernel[(1, )](exit_early, out, True, mode)
    assert to_numpy(out)[0] == 0
    # exit early path not taken
    exit_early[0] = 0
    kernel[(1, )](exit_early, out, False, mode)
    assert to_numpy(out)[0] == 1


@triton.jit
def add_fn(x):
    return x + 1


@triton.jit(noinline=True)
def add_fn_noinline(x):
    return x + 1


@triton.jit
def add_fn_return(x, pid):
    if pid == 0:
        return x + 1
    else:
        return x + 2


@triton.jit
def add_fn_expr(Out, x):
    tl.store(Out, x)


@triton.jit
def add_fn_static_cond(x, cond: tl.constexpr):
    if cond == "":
        return x
    else:
        return x + 1


@pytest.mark.interpreter
@pytest.mark.parametrize(
    "call_type",
    ["attribute", "attribute_jit", "jit", "jit_if", "jit_expr", "jit_static_cond", "jit_noinline", "jit_extern"])
def test_if_call(call_type, device):

    @triton.jit
    def kernel(Out, call_type: tl.constexpr):
        pid = tl.program_id(0)
        o = tl.load(Out)
        if call_type == "attribute":
            # call attribute
            if pid == 0:
                a = o
                a = a.to(tl.int32).to(tl.int32) + 1
                o = a
        elif call_type == "attribute_jit":
            # call attribute and jit function
            if pid == 0:
                a = o
                a = tl.load(Out + add_fn(a) - 1).to(tl.int32) + 1
                o = a
        elif call_type == "jit":
            if pid == 0:
                # regular function call
                a = o
                a = add_fn(a)
                o = a
        elif call_type == "jit_if":
            # function without end_if block
            if pid == 0:
                a = o
                a = add_fn_return(a, pid)
                o = a
        elif call_type == "jit_if_exp":
            # ifexp expression
            if pid == 0:
                a = o
                a = add_fn(a) if pid == 0 else add_fn_return(a, pid)
                o = a
        elif call_type == "jit_expr":
            # call without return
            if pid == 0:
                a = o + 1
                add_fn_expr(Out, a)
                o = a
        elif call_type == "jit_static_cond":
            if pid == 0:
                a = o + 1
                add_fn_static_cond(o, call_type)
                o = a
        elif call_type == "jit_noinline":
            if pid == 0:
                a = o + 1
                add_fn_noinline(a)
                o = a
        elif call_type == "jit_extern":
            if pid == 0:
                a = o + 1
                tl.cdiv(a, a)
                o = a

        tl.store(Out, o)

    out = to_triton(np.zeros((1, ), dtype=np.int32), device=device)
    kernel[(1, )](out, call_type)
    assert to_numpy(out)[0] == 1


@pytest.mark.interpreter
@pytest.mark.parametrize("_cond1", [True, False])
@pytest.mark.parametrize("_cond2", [True, False])
@pytest.mark.parametrize("_cond3", [True, False])
def test_nested_if_else_return(_cond1, _cond2, _cond3, device):

    @triton.jit
    def kernel(Cond1, Cond2, Cond3, Val1, Val2, Val3, Out):
        val = 0
        if tl.load(Cond1):
            if tl.load(Cond2):
                val = tl.load(Val1)
            else:
                return
        else:
            if tl.load(Cond3):
                val = tl.load(Val2)
            else:
                val = tl.load(Val3)
        tl.store(Out, val)

    out = to_triton(np.full((1, ), -1, dtype=np.int32), device=device)
    cond1 = to_triton(np.full((1, ), _cond1, dtype=np.int32), device=device)
    cond2 = to_triton(np.full((1, ), _cond2, dtype=np.int32), device=device)
    cond3 = to_triton(np.full((1, ), _cond3, dtype=np.int32), device=device)
    val1 = to_triton(np.full((1, ), 1, dtype=np.int32), device=device)
    val2 = to_triton(np.full((1, ), 2, dtype=np.int32), device=device)
    val3 = to_triton(np.full((1, ), 3, dtype=np.int32), device=device)
    kernel[(1, )](cond1, cond2, cond3, val1, val2, val3, out)
    targets = {
        (True, True, True): val1[0],
        (True, True, False): val1[0],
        (True, False, True): out[0],
        (True, False, False): out[0],
        (False, True, True): val2[0],
        (False, True, False): val3[0],
        (False, False, True): val2[0],
        (False, False, False): val3[0],
    }
    assert out[0] == targets[(_cond1, _cond2, _cond3)]


@pytest.mark.interpreter
def test_while(device):

    @triton.jit
    def kernel(InitI, Bound, CutOff, OutI, OutInitI, OutJ):
        init_i = tl.load(InitI)
        curr_i = init_i
        j = 0
        # Check that init_i is not updated by the loop
        while j < tl.load(Bound):
            curr_i = curr_i + (j == tl.load(CutOff))
            j += 1
            tl.store(OutInitI, init_i)
        tl.store(OutI, curr_i)
        tl.store(OutJ, j)

    out_i = to_triton(np.zeros((1, ), dtype=np.int32), device=device)
    out_j = to_triton(np.zeros((1, ), dtype=np.int32), device=device)
    init_i = to_triton(np.full((1, ), 1, dtype=np.int32), device=device)
    out_init_i = to_triton(np.full((1, ), 0, dtype=np.int32), device=device)
    bound = to_triton(np.full((1, ), 10, dtype=np.int32), device=device)
    cut_off = to_triton(np.full((1, ), 5, dtype=np.int32), device=device)
    kernel[(1, )](init_i, bound, cut_off, out_i, out_init_i, out_j)
    assert out_init_i[0] == init_i[0]
    assert out_i[0] == init_i[0] + 1
    assert out_j[0] == bound[0]


@pytest.mark.interpreter
@pytest.mark.parametrize("n", [0, 3])
def test_while_condition(n, device):

    @triton.jit
    def kernel(Out, n):
        i = 0
        while tl.condition(i < n):
            i += 1
        tl.store(Out, i)

    out = torch.full((1, ), -1, dtype=torch.int32, device=device)
    kernel[(1, )](out, n)
    assert out.item() == n
    assert "__bool__" not in tl.condition.__dict__


@pytest.mark.interpreter
def test_nested_while(device):

    @triton.jit
    def nested_while(data, countPtr):
        for i in range(10):
            count = tl.load(countPtr)
            while count > 0:
                tl.store(data, tl.load(data) + 1.0)
                count = count - 2

    counter = torch.tensor([8], dtype=torch.int32, device=device)
    data = torch.zeros((1, ), device=device, dtype=torch.float32)
    nested_while[(1, )](data, counter)
    assert data[0] == 40


def test_constexpr_if_return(device):
    # Reproducer for #4883, return statement in an if with a constexpr causes
    # errors when combined with non-trivial control flow graphs

    @triton.jit
    def kernel(Semaphore, Out, total: tl.constexpr):
        if total == 1:
            tl.store(Out, tl.program_id(0))
            return

        prev = tl.atomic_add(Semaphore, 1)
        if prev + 1 != total:
            return

        tl.store(Out, tl.program_id(0) + prev)

    sem = torch.zeros((), device=device, dtype=torch.int32)
    out = torch.empty((), device=device, dtype=torch.int32)
    kernel[(1, )](sem, out, 1)
    assert out.item() == 0

    sem = torch.zeros((), device=device, dtype=torch.int32)
    out = torch.full((), fill_value=-1, device=device, dtype=torch.int32)
    kernel[(4, )](sem, out, 4)
    assert out.item() >= 0


def test_constexpr_flattens():
    assert tl.constexpr(tl.constexpr(5)) == tl.constexpr(5)
    assert tl.constexpr(tl.constexpr(tl.constexpr(5))) == tl.constexpr(5)


@pytest.mark.parametrize("literal, tensor_ty", [(10, tl.int32), (32.1, tl.float32),
                                                ((5, 6, 7), None),  # tuples can't be lifted to tensors
                                                ])
def test_constexpr_assignment(literal, tensor_ty):
    from triton.language.core import constexpr_type

    @triton.jit
    def kernel(input_literal: tl.constexpr, tensor_type: tl.constexpr):
        patched_literal: tl.constexpr = PATCHED
        # Sanity checks
        tl.static_assert(patched_literal.type == (PATCHED).type)
        tl.static_assert(input_literal.type == (PATCHED).type)

        assigned_literal: tl.constexpr = input_literal
        tl.static_assert(assigned_literal.type == (PATCHED).type)
        tl.static_assert(assigned_literal == patched_literal)

        if tensor_type is not None:
            assigned_variable = input_literal
            tl.static_assert(input_literal.type == constexpr_type(PATCHED))
            tl.static_assert(assigned_variable.type == tensor_type)

    kernel_patched = patch_kernel(kernel, {'PATCHED': f"{literal}"})
    kernel_patched[(1, )](literal, tensor_ty)


def test_constexpr_arg_str_attr():

    @triton.jit
    def cst_str_attr(c_s_arg: tl.constexpr):
        pass

    cst_str_attr.warmup('SD', grid=(1, ))


@triton.jit
def return_poison(x):
    a = False
    if a:
        return x


def test_poison_return(device):

    @triton.jit
    def kernel(Out):
        zero = 0
        tl.store(Out, return_poison(zero))

    a = torch.empty((), device=device, dtype=torch.int32)
    h = kernel.warmup(a, grid=(1, ))
    assert "ub.poison" in h.asm["ttir"], h.asm["ttir"]


# -----------------------
# test extra
# -----------------------


def test_num_threads(device):
    check_cuda_or_hip(device)

    @triton.jit
    def kernel(Out, get_num_threads: tl.constexpr):
        num_threads: tl.constexpr = get_num_threads()
        offs = tl.arange(0, num_threads)
        tl.store(Out + offs, 1)

    if is_hip():
        get_num_threads = tl.extra.hip.num_threads
        warp_size = triton.runtime.driver.active.get_current_target().warp_size
    else:
        get_num_threads = tl.extra.cuda.num_threads
        warp_size = 32
    num_threads = 256
    out = to_triton(np.zeros((num_threads, ), dtype=np.int32), device=device)
    kernel[(1, )](out, get_num_threads=get_num_threads, num_warps=num_threads // warp_size)
    assert torch.sum(out) == num_threads


def test_globaltimer(device):
    check_cuda_or_hip(device)
    if is_hip():
        pytest.skip("test_globaltimer is flaky on AMD GPUs")

    @triton.jit
    def kernel(Out1, Out2, func: tl.constexpr):
        start = func()
        off = tl.arange(0, 128)
        for i in range(10000):
            # Keep the timed loop from folding into a single addition.
            tl.store(Out1 + off, tl.load(Out1 + off, volatile=True) + 1)
        end = func()
        tl.store(Out2, start)
        tl.store(Out2 + 1, end)

    out1 = to_triton(np.zeros((128, ), dtype=np.int64), device=device)
    out2 = to_triton(np.zeros((2, ), dtype=np.int64), device=device)
    if is_cuda():
        func = tl.extra.cuda.globaltimer
    else:
        func = tl.extra.hip.memrealtime
    h = kernel[(1, )](out1, out2, func)
    assert out2[1] - out2[0] > 0
    if is_cuda():
        assert h.asm["ptx"].count("%globaltimer") == 2
    else:
        target_arch = triton.runtime.driver.active.get_current_target().arch
        if "gfx11" in target_arch or "gfx12" in target_arch:
            assert h.asm["amdgcn"].count("s_sendmsg_rtn_b64") == 2
        else:
            assert h.asm["amdgcn"].count("s_memrealtime") == 2


def test_smid(device):
    check_cuda_or_hip(device)

    @triton.jit
    def kernel(Out, get_smid: tl.constexpr):
        tl.store(Out + tl.program_id(0), get_smid())

    if is_hip():
        get_smid = tl.extra.hip.smid
    else:
        get_smid = tl.extra.cuda.smid
    out = to_triton(np.zeros((1024, ), dtype=np.int32), device=device)
    h = kernel[(out.shape[0], )](out, get_smid=get_smid)
    assert out.sort()[0].unique().shape[0] > 0
    if is_cuda():
        assert h.asm["ptx"].count("%smid") == 1
    else:
        assert h.asm["amdgcn"].count("s_getreg_b32") >= 1


@pytest.mark.interpreter
def test_load_scalar_with_mask(device):

    @triton.jit
    def kernel(Input, Index, Out, N: int):
        index = tl.load(Index)
        scalar = tl.load(Input + index, mask=index < N, other=0)
        tl.store(Out, scalar, mask=index < N)

    Index = torch.tensor([0], dtype=torch.int32, device=device)
    Input = torch.tensor([0], dtype=torch.int32, device=device)
    Out = torch.empty_like(Index, device=device)
    kernel[(1, )](Input, Index, Out, Index.numel())
    assert Out.data[0] == 0


# This test is used to test our own PTX codegen for float16 and int16 conversions
# maybe delete it later after ptxas has been fixed
@pytest.mark.parametrize("dtype_str", ['float16', 'int16'])
def test_ptx_cast(dtype_str, device):

    @triton.jit
    def kernel(in_ptr0, out_ptr2, xnumel, rnumel, dtype: tl.constexpr, XBLOCK: tl.constexpr, RBLOCK: tl.constexpr):
        xoffset = tl.program_id(0) * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel
        rbase = tl.arange(0, RBLOCK)[None, :]
        x0 = xindex
        _tmp4 = (tl.zeros([XBLOCK, RBLOCK], dtype) - 10000).to(dtype)
        for roffset in range(0, rnumel, RBLOCK):
            rindex = roffset + rbase
            rmask = rindex < rnumel
            r1 = rindex
            tmp0 = tl.load(in_ptr0 + (r1 + (197 * x0)), rmask & xmask).to(dtype)
            tmp1 = 2
            tmp2 = tmp0 * tmp1
            tmp3 = tmp2.to(dtype)
            tmp5 = _tmp4 < tmp3
            _tmp4 = tl.where(rmask & xmask & tmp5, tmp3, _tmp4)
            tl.store(out_ptr2 + (r1 + (197 * x0) + tl.zeros([XBLOCK, RBLOCK], tl.int32)), _tmp4, rmask & xmask)

    torch.manual_seed(123)
    if dtype_str == 'int16':
        torch_dtype = torch.int16
        triton_dtype = tl.int32
    else:
        torch_dtype = torch.float16
        triton_dtype = tl.float32

    s0 = 4
    buf11 = -torch.ones((6 * s0, 197, 197), device=device, dtype=torch_dtype)
    buf14 = -torch.ones((s0, 6, 197, 197), device=device, dtype=torch_dtype)
    kernel[(4728, )](buf11, buf14, 1182 * s0, 197, triton_dtype, 1, 256, num_warps=2)
    assert buf14.to(torch.float32).mean() == -2.0


# -----------------------
# test fp8 -> fp32 dot
# -----------------------


def f8_to_f16(x, dtype):

    @triton.jit
    def kernel(Y, X, N, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        tl.store(Y + offs, x, mask=mask)

    ret = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    grid = lambda META: (triton.cdiv(x.numel(), META['BLOCK_SIZE']), )
    dtype = getattr(tl, dtype)
    kernel[grid](ret, triton.reinterpret(x, dtype), ret.numel(), BLOCK_SIZE=1024)
    return ret


@triton.jit
def matmul_kernel(  #
        a_ptr, b_ptr, c_ptr,  #
        M, N, K,  #
        stride_am, stride_ak,  #
        stride_bk, stride_bn,  #
        stride_cm, stride_cn,  #
        BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,  #
        low_precision_acc: tl.constexpr,  #
        num_stages: tl.constexpr = 3  #
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), num_stages=num_stages):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        accumulator = tl.dot(a, b, acc=accumulator, max_num_imprecise_acc=low_precision_acc)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, accumulator)


@pytest.mark.interpreter
@pytest.mark.parametrize("M, N, K", [(128, 256, 256)])
@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(128, 256, 128), (64, 64, 64)])
@pytest.mark.parametrize(
    "in_type_str",
    ['float8e5', 'float8e5b16', 'float8e4b8', 'float8e4nv'] if is_hip() else ['float8e5', 'float8e4nv', 'float8e4b15'])
@pytest.mark.parametrize("low_precision_acc", [0, 32, 64, 128])
def test_dot_max_num_imprecise_acc(M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, in_type_str, low_precision_acc, device):
    num_stages = 3
    if is_cuda():
        cc = torch.cuda.get_device_capability()
        if cc[0] >= 9 and in_type_str == "float8e4b15":
            pytest.skip("Dot op does not support fp8e4b15 on CUDA arch >= 90")
    elif is_hip():
        num_stages = 2
        if in_type_str in ("float8e5b16", "float8e4b8") and not is_hip_cdna3():
            pytest.skip(f"{in_type_str} only supported on CDNA3")
        if in_type_str in ("float8e5", "float8e4nv") and not (is_hip_cdna4() or is_hip_rdna4m() or is_hip_rdna4()
                                                              or is_hip_cdna5()):
            pytest.skip(f"{in_type_str} only supported on CDNA4, RDNA4 and above")

    check_type_supported(in_type_str, device)
    A = numpy_random((M, K), dtype_str=in_type_str)
    B = numpy_random((K, N), dtype_str=in_type_str)
    C = torch.empty((M, N), dtype=torch.float32, device=device)
    num_warps = 8
    a = to_triton(A, device=device, dst_type=in_type_str)
    b = to_triton(B, device=device, dst_type=in_type_str)
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)
    max_num_impressive_acc = low_precision_acc if low_precision_acc <= BLOCK_K else None
    h = matmul_kernel[grid](a, b, C, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), C.stride(0),
                            C.stride(1), BLOCK_M, BLOCK_N, BLOCK_K, max_num_impressive_acc, num_warps=num_warps,
                            num_stages=num_stages)
    torch_a = torch.from_numpy(A).to(device=device)
    th_a = f8_to_f16(torch_a, in_type_str)
    torch_b = torch.from_numpy(B).to(device=device)
    th_b = f8_to_f16(torch_b, in_type_str)
    ref_out = torch.matmul(th_a, th_b).to(torch.float32)
    if in_type_str == 'float8e4nv':
        torch.testing.assert_close(ref_out, C, rtol=0.01, atol=0.01)
    else:
        torch.testing.assert_close(ref_out, C, rtol=1e-3, atol=1e-3)
    if is_hopper() and low_precision_acc > 0:
        # Hopper-specific workaround lower precision accumulator.
        assert len(re.findall(r"add(?:\.rn)?\.f32",
                              h.asm["ptx"])) == (BLOCK_M * BLOCK_N) // (32 * num_warps) * (BLOCK_K // low_precision_acc)


# -----------------------
# test enable_fp_fusion
# -----------------------


@pytest.mark.parametrize("enable_fp_fusion", [False, True])
@pytest.mark.parametrize("default_override", [False, True])
@pytest.mark.parametrize("allow_fusion", [False, True])
def test_enable_fp_fusion(enable_fp_fusion, default_override, allow_fusion, device, fresh_knobs):
    # Sequential multiply add can be fused by backend
    @triton.jit
    def mul_add(data):
        ptrs = data + tl.arange(0, 128)
        tl.store(ptrs, tl.load(ptrs) * 1.5 + 1.0)

    data = torch.randn((128, ), device=device, dtype=torch.float32)
    fresh_knobs.language.allow_fp_fusion = allow_fusion
    if default_override:
        fresh_knobs.language.default_fp_fusion = enable_fp_fusion
        h = mul_add.warmup(data, grid=(1, ))
    else:
        h = mul_add.warmup(data, grid=(1, ), enable_fp_fusion=enable_fp_fusion)

    if not is_cuda():
        return
    found_fma = re.search(r'(mad|fma)\.r[nzmp]\.(ftz\.)?f32', h.asm["ptx"]) is not None
    assert found_fma == (enable_fp_fusion and allow_fusion)


@pytest.mark.parametrize("explicit_fma", [False, True])
@pytest.mark.parametrize("allow_fusion", [False, True])
def test_allow_fp_fusion(explicit_fma, allow_fusion, device, fresh_knobs):

    @triton.jit
    def mul_add(x, y, z, out, EXPLICIT_FMA: tl.constexpr):
        a, b, c = tl.load(x), tl.load(y), tl.load(z)
        value = tl.fma(a, b, c) if EXPLICIT_FMA else a * b + c
        tl.store(out, value)

    x = torch.tensor([1 + 2**-23], device=device, dtype=torch.float32)
    y = torch.tensor([1 - 2**-23], device=device, dtype=torch.float32)
    z = torch.tensor([-1], device=device, dtype=torch.float32)
    out = torch.empty_like(x)
    fresh_knobs.language.allow_fp_fusion = allow_fusion
    kernel = mul_add[(1, )](x, y, z, out, explicit_fma, enable_fp_fusion=True)
    assert kernel.metadata.enable_fp_fusion == allow_fusion
    assert out.item() == (-2**-46 if explicit_fma or allow_fusion else 0)


# -----------------------
# test enable_reflect_ftz
# -----------------------


@pytest.mark.skipif(not is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("enable_reflect_ftz", [False, True])
def test_enable_reflect_ftz(enable_reflect_ftz, device, fresh_knobs):

    @triton.jit
    def exp2(data):
        ptrs = data + tl.arange(0, 128)
        tl.store(ptrs, tl.math.exp2(tl.load(ptrs)))

    data = torch.full((128, ), -127.0, device=device, dtype=torch.float32)
    h = exp2.warmup(data, grid=(1, ), enable_reflect_ftz=enable_reflect_ftz)

    found_ex2_ftz = re.search(r'ex2.approx.ftz.f32', h.asm["ptx"]) is not None
    assert found_ex2_ftz == enable_reflect_ftz


# -----------------------
# test override_arch
# -----------------------


@pytest.mark.parametrize("arch", ["sm70", "sm80", "sm90", "gfx942", "gfx950", "gfx1200"])
@pytest.mark.parametrize("env_var_override", [False, True])
def test_override_arch(arch, env_var_override, device, fresh_knobs):
    if arch.startswith("sm") and not is_cuda():
        pytest.skip(f"{arch} arch only for CUDA")
    elif arch.startswith("gfx") and not is_hip():
        pytest.skip(f"{arch} arch only for HIP")

    @triton.jit
    def simple(data, out):
        in_ptrs = data + tl.arange(0, 128)
        out_ptrs = out + tl.arange(0, 128)
        tl.store(out_ptrs, tl.load(in_ptrs) * 1.5 + 1.0)

    data = torch.randn((128, ), device=device, dtype=torch.float32)
    out = torch.empty_like(data)

    if is_cuda():
        if env_var_override:
            fresh_knobs.runtime.override_arch = str(arch)
            h = simple.warmup(data, out, grid=(1, ))
        else:
            h = simple.warmup(data, out, arch=arch, grid=(1, ))
        ttgir_cc = re.search(r'cuda:(\d+)', h.asm["ttgir"])
        assert ttgir_cc.group(1) == arch[2:]
    elif is_hip():
        # For HIP, the generated kernel is a binary containing the final ISA. So we cannot run
        # them like CUDA side if the chip doesn't match. Here we just check generated ISA.
        if env_var_override:
            fresh_knobs.runtime.override_arch = str(arch)
            h = simple.warmup(data, out, grid=(1, ))
        else:
            h = simple.warmup(data, out, arch=arch, grid=(1, ))
        ttgir_gfx = re.search(r'hip:(\w+)', h.asm["ttgir"])
        ttgir_warp = re.search(r'"ttg.threads-per-warp" = (\d+)', h.asm["ttgir"])
        amdgcn_target = re.search(r'\.amdgcn_target "(amdgpu[^-]*)-amd-amdhsa-[^-]*-(\w+)"', h.asm["amdgcn"])
        expected_triple_arch = {
            "gfx942": "amdgpu9.42",
            "gfx950": "amdgpu9.50",
            "gfx1200": "amdgpu12.00",
        }
        assert ttgir_gfx.group(1) == arch
        assert int(ttgir_warp.group(1)) == (32 if arch == "gfx1200" else 64)
        assert amdgcn_target.group(1) == expected_triple_arch[arch]
        assert amdgcn_target.group(2) == arch


def test_num_ctas_pre_sm90(device, fresh_knobs):
    if not is_cuda() and not is_hip():
        pytest.skip("Only supported on CUDA and HIP")

    @triton.jit
    def _kernel(src):
        pass

    src = torch.empty(1, device=device)
    if is_cuda():
        arch = "sm80"
        msg = r"num_ctas > 1 requires NVIDIA SM90\+ \(Hopper\)"
    else:
        arch = "gfx942"
        msg = r"num_ctas > 1 not supported"

    fresh_knobs.runtime.override_arch = str(arch)
    with pytest.raises(ValueError, match=msg):
        _kernel.warmup(src, grid=(1, ), num_ctas=2)


# -----------------------
# test propagate_nan
# -----------------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", ['bfloat16', 'float16', 'float32'])
@pytest.mark.parametrize("propagate_nan", ['NONE', 'ALL'])
@pytest.mark.parametrize("func", ['minimum', 'maximum', 'clamp'])
def test_propagate_nan(dtype, propagate_nan, func, device):
    check_type_supported(dtype, device)

    @triton.jit
    def kernel(A, B, C, propagate_nan: tl.constexpr, func: tl.constexpr):
        if func == 'clamp':
            tl.store(
                C,
                getattr(tl, func)(tl.load(A), -tl.load(B), tl.load(B),
                                  propagate_nan=getattr(tl.PropagateNan, propagate_nan)))
        else:
            tl.store(C,
                     getattr(tl, func)(tl.load(A), tl.load(B), propagate_nan=getattr(tl.PropagateNan, propagate_nan)))

    for mode in ['A', 'B', 'both']:
        if func == 'clamp' and mode == 'B':
            # clamp does not guarantee propagation from 'min' and 'max' args
            continue
        A = torch.randn((1, ), device=device, dtype=getattr(torch, dtype))
        if mode == 'A' or mode == 'both': A[0] = torch.nan
        B = torch.randn((1, ), device=device, dtype=getattr(torch, dtype))
        if mode == 'B' or mode == 'both': B[0] = torch.nan
        C = torch.zeros_like(A, device=device, dtype=getattr(torch, dtype))
        kernel[(1, )](A, B, C, propagate_nan, func)

        if mode == 'both' or propagate_nan == 'ALL':
            assert torch.isnan(C[0])
        else:
            assert not torch.isnan(C[0])


# -----------------------
# test clamp
# -----------------------


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", dtypes_with_bfloat16 + ['bool'])
@pytest.mark.parametrize("scalar_bounds", [False, True])
@pytest.mark.parametrize("propagate_nan", ['NONE', 'ALL'])
def test_clamp(dtype, scalar_bounds, propagate_nan, device):
    check_type_supported(dtype, device)
    if is_hip_cdna5() and dtype == 'bfloat16' and scalar_bounds and propagate_nan == 'NONE':
        # LLVM lowers scalar BF16 min/max with inline constants to packed ops
        # without the op_sel bits needed to select the constants' upper 16 bits.
        # Remove this skip once LLVM's scalar BF16 constant selection is fixed.
        pytest.skip("gfx1250 scalar BF16 min/max uses incorrect inline-constant selectors")

    @triton.jit
    def kernel(x_ptr, min_ptr, max_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr, SCALAR_BOUNDS: tl.constexpr,
               LOWER: tl.constexpr, UPPER: tl.constexpr, PROPAGATE_NAN: tl.constexpr):
        off = tl.arange(0, BLOCK_SIZE)
        mask = off < N
        x = tl.load(x_ptr + off, mask=mask)
        if SCALAR_BOUNDS:
            result = tl.clamp(x, LOWER, UPPER, propagate_nan=PROPAGATE_NAN)
        else:
            _min = tl.load(min_ptr + off, mask=mask)
            _max = tl.load(max_ptr + off, mask=mask)
            result = tl.clamp(x, _min, _max, propagate_nan=PROPAGATE_NAN)
        tl.static_assert(result.dtype == x.dtype)
        tl.store(out_ptr + off, result, mask=mask)

    size = 128
    rs = RandomState(17)
    x = numpy_random(size, dtype_str=dtype, rs=rs)
    a = numpy_random(size, dtype_str=dtype, rs=rs)
    b = numpy_random(size, dtype_str=dtype, rs=rs)
    if dtype in integral_dtypes:
        limits = np.iinfo(dtype)
        x[:5] = [limits.min, limits.min + 1, 0, limits.max - 1, limits.max]
        a[:5] = limits.min
        b[:5] = limits.max
    lower, upper = (-1, 1) if dtype not in uint_dtypes else (1, 7)
    if dtype == 'bool':
        lower, upper = False, True
    _min = np.minimum(a, b)
    _max = np.maximum(a, b)
    out = to_triton(np.empty_like(x), device=device, dst_type=dtype)
    kernel[(1, )](to_triton(x, device=device, dst_type=dtype), to_triton(_min, device=device, dst_type=dtype),
                  to_triton(_max, device=device,
                            dst_type=dtype), out, size, BLOCK_SIZE=size, SCALAR_BOUNDS=scalar_bounds, LOWER=lower,
                  UPPER=upper, PROPAGATE_NAN=getattr(tl.PropagateNan, propagate_nan))

    ref = np.clip(x, lower, upper) if scalar_bounds else np.clip(x, _min, _max)
    np.testing.assert_array_equal(to_numpy(out), ref)


# Test for symmetric clamp(x, -limit, limit), as it may go through optimized
# codegen in the backends
@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", float_dtypes_with_bfloat16)
def test_clamp_symmetric(dtype, device):
    check_type_supported(dtype, device)

    @triton.jit
    def kernel(x_ptr, limit_ptr, out_ptr, ref_ptr, N, BLOCK_SIZE: tl.constexpr):

        off = tl.arange(0, BLOCK_SIZE)
        mask = off < N
        x = tl.load(x_ptr + off, mask=mask)
        limit = tl.load(limit_ptr + off, mask=mask)
        out = out_ptr + off
        ref = ref_ptr + off

        tl.store(out, tl.clamp(x, -limit, limit), mask=mask)
        ref_val = tl.minimum(tl.maximum(x, -limit), limit)
        tl.store(ref, ref_val, mask=mask)

    size = 128

    x = torch.randn((size, ), device=device, dtype=getattr(torch, dtype))
    limit = torch.randn((size, ), device=device, dtype=getattr(torch, dtype)).abs()
    out = torch.zeros_like(x, device=device, dtype=getattr(torch, dtype))
    ref = torch.zeros_like(x, device=device, dtype=getattr(torch, dtype))

    kernel[(size, )](x, limit, out, ref, x.numel(), BLOCK_SIZE=size)

    torch.testing.assert_close(out, ref)


# -----------------------
# test iterators
# -----------------------


@pytest.mark.interpreter
def test_static_range(device):

    @triton.jit
    def loop_kernel(Z, N: tl.constexpr, step: tl.constexpr):
        acc = 0
        for i in tl.static_range(0, N, step=step):
            acc += i
        tl.store(Z, acc)

    N = 100
    step = 7
    Out = torch.empty(1, dtype=torch.int32, device=device)
    loop_kernel[(1, )](Out, N, step)
    Acc = torch.tensor([0], dtype=torch.int32, device=device)
    for i in range(0, N, step):
        Acc += i
    assert (Out == Acc).all(), (Out, Acc)


@pytest.mark.interpreter
def test_tl_range_num_stages(device):
    if is_hip():
        pytest.skip("test_tl_range is not supported in HIP")
    M, N, K = 64, 64, 512
    BLOCK_M, BLOCK_N, BLOCK_K = M, N, 64
    a = torch.randn((M, K), device=device, dtype=torch.float16)
    b = torch.randn((K, N), device=device, dtype=torch.float16)
    c = torch.empty((M, N), dtype=torch.float32, device=device)
    pgm = matmul_kernel[
        1,
    ](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1), BLOCK_M, BLOCK_N,
      BLOCK_K, 0, num_stages=5)
    ref_out = torch.matmul(a, b).to(torch.float32)
    if is_interpreter():
        # GPU invokes tensor core for float16 matmul, which is not supported in interpreter.
        # Thus we use a higher tolerance
        torch.testing.assert_close(ref_out, c, rtol=1e-2, atol=1e-1)
    else:
        torch.testing.assert_close(ref_out, c, rtol=1e-3, atol=1e-3)
        if device in ['cuda']:
            capability = torch.cuda.get_device_capability()
            if capability[0] >= 8:
                ptx = pgm.asm['ptx']
                # check that the loop got pipelined with the right number of stages.
                assert 'cp.async.wait_group \t6' in ptx


def test_tl_range_fuse(device):

    @triton.jit
    def kernel(ub, out_ptr):
        k = 1
        for i in tl.range(0, ub, flatten=True):
            for j in tl.range(0, ub):
                tl.store(out_ptr + i * 32 + j, k)
                k += 1

    ub = 10
    out = torch.zeros((32, 32), dtype=torch.int32, device=device)
    compiled_kernel = kernel[(1, )](ub, out)
    assert "tt.flatten" in compiled_kernel.asm["ttir"]
    assert compiled_kernel.asm["ttgir"].count("scf.for") == 1

    ref = torch.zeros((32, 32), dtype=torch.int32, device=device)
    k = 1
    for i in range(ub):
        for j in range(ub):
            ref[i, j] = k
            k += 1
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.parametrize("bounds", [(2, 5, 1), (5, 5, 1), (5, 2, 1), (5, 2, 2), (5, 4, 2), (2, 5, 2)])
@pytest.mark.parametrize("flatten", [False, True])
def test_tl_range_fuse_empty_inner_bounds(bounds, flatten, device):

    @triton.jit
    def kernel(x_ptr, out_ptr, lower, upper, step, FLATTEN: tl.constexpr):
        acc = 7
        for i in tl.range(3, flatten=FLATTEN):
            acc += 10
            for j in range(lower, upper, step):
                acc += tl.load(x_ptr + j)
            acc += 100
        tl.store(out_ptr, acc)

    lower, upper, step = bounds
    x = torch.arange(32, dtype=torch.int32, device=device)
    out = torch.empty((), dtype=torch.int32, device=device)
    kernel[(1, )](x, out, lower, upper, step, flatten)
    # Empty inner loops must still preserve the outer prologue and epilogue.
    expected = 7 + 3 * (110 + sum(range(lower, upper, step)))
    assert out.item() == expected


def test_tl_range_fuse_dependent(device):

    @triton.jit
    def kernel(ub, out_i_ptr, out_j_ptr):
        k = 0
        for i in tl.range(0, ub, flatten=True):
            lower_bound = i * 2
            upper_bound = lower_bound + i + 1
            tl.assume(upper_bound > lower_bound)
            for j in tl.range(lower_bound, upper_bound):
                tl.store(out_i_ptr + k, i)
                tl.store(out_j_ptr + k, j)
                k += 1

    ub = 10
    out_i = torch.zeros(1024, dtype=torch.int32, device=device)
    out_j = torch.zeros(1024, dtype=torch.int32, device=device)
    compiled_kernel = kernel[(1, )](ub, out_i, out_j)
    assert "tt.flatten" in compiled_kernel.asm["ttir"]
    ttgir = compiled_kernel.asm["ttgir"]
    ttgir = ttgir[ttgir.find("scf.for"):]
    assert ttgir[:ttgir.find("}")].count("scf.for") == 1
    ttgir = ttgir[ttgir.find("}"):]
    assert ttgir.count("scf.for") == 1

    ref_i = torch.zeros(1024, dtype=torch.int32, device=device)
    ref_j = torch.zeros(1024, dtype=torch.int32, device=device)
    k = 0
    for i in range(ub):
        lower_bound = i * 2
        upper_bound = lower_bound + i + 1
        assert upper_bound > lower_bound
        for j in range(lower_bound, upper_bound):
            ref_i[k] = i
            ref_j[k] = j
            k += 1
    torch.testing.assert_close(out_i, ref_i, atol=0, rtol=0)
    torch.testing.assert_close(out_j, ref_j, atol=0, rtol=0)


def test_tl_range_option_none():

    @triton.jit
    def kernel(ub):
        for i in tl.range(0, ub, num_stages=None, loop_unroll_factor=None):
            print("i", i)

    compiled_kernel = kernel.warmup(10, grid=(1, ))
    assert "num_stages" not in compiled_kernel.asm["ttir"]
    assert "loop_unroll_factor" not in compiled_kernel.asm["ttir"]


def test_disable_licm():

    @triton.jit
    def while_no_licm(n):
        i = 0
        while tl.condition(i < n, disable_licm=True):
            i = i + 1
            print("i", i)

    @triton.jit
    def while_default(n):
        i = 0
        while tl.condition(i < n):
            i = i + 1
            print("i", i)

    @triton.jit
    def for_no_licm(n):
        for i in tl.range(0, n, disable_licm=True):
            print("i", i)

    compiled_kernel1 = while_no_licm.warmup(10, grid=(1, ))
    assert "llvm.licm.disable" in compiled_kernel1.asm["llir"]

    compiled_kernel2 = while_default.warmup(10, grid=(1, ))
    assert "llvm.licm.disable" not in compiled_kernel2.asm["llir"]

    compiled_kernel3 = for_no_licm.warmup(10, grid=(1, ))
    assert "llvm.licm.disable" in compiled_kernel3.asm["llir"]


@triton.jit(noinline=True)
def maxnreg_noinline1(X):
    tl.store(X, 0)


@triton.jit(noinline=True)
def maxnreg_noinline2(X):
    tl.store(X, 0)


@pytest.mark.interpreter
def test_maxnreg(device):
    if not is_cuda():
        pytest.skip('maxnreg only works on CUDA')

    # triton kernel
    @triton.jit
    def kernel(X):
        maxnreg_noinline1(X)
        tl.store(X, 0)
        maxnreg_noinline2(X)

    X = torch.empty(1, dtype=torch.int32, device=device)
    k = kernel[(1, )](X, maxnreg=42)

    if not is_interpreter():
        # Ensure that .maxnreg is set on the kernel function (marked with .entry)
        # and not on either of the noinline functions (marked with .func).
        try:
            assert re.search(r'\.visible \.entry [^{;]*\.maxnreg 42', k.asm["ptx"])
            assert not re.search(r'\.visible \.func [^{;]*\.maxnreg', k.asm["ptx"])
        except AssertionError:
            print("Failing ptx:\n", k.asm["ptx"])
            raise


@pytest.mark.interpreter
def test_temp_var_in_loop(device):

    @triton.jit
    def temp_in_loop(Z, N: tl.constexpr, BLOCK: tl.constexpr):
        acc = tl.full((BLOCK, ), 0, dtype=tl.int32)
        for i in range(N):
            if i == 0:
                temp = tl.full((BLOCK, ), 2, dtype=tl.int32)
                acc = temp
            else:
                acc += tl.full((BLOCK, ), 1, dtype=tl.int32)
            # reuse the temp variable and make sure to check that it isn't creating incorrect IR.
            temp = tl.full((BLOCK, ), 1, dtype=tl.int32)
            acc += temp
        z = Z + tl.arange(0, BLOCK)
        tl.store(z, acc)

    N = 10
    BLOCK = 32
    out = torch.empty((BLOCK, ), dtype=torch.int32, device=device)
    temp_in_loop[(1, )](out, N, BLOCK)
    acc = torch.full((BLOCK, ), 0, dtype=torch.int32, device=device)
    for i in range(N):
        if i == 0:
            temp = torch.full((BLOCK, ), 2, dtype=torch.int32, device=device)
            acc = temp
        else:
            acc += torch.full((BLOCK, ), 1, dtype=torch.int32, device=device)
        temp = torch.full((BLOCK, ), 1, dtype=torch.int32, device=device)
        acc += temp
    assert (acc == out).all()


@pytest.mark.interpreter
def test_num_programs(device):
    # Assuming that the kernel is launched with a grid of (11, 21, 31)
    grid = (11, 21, 31)
    input = torch.empty((3, ), dtype=torch.int32, device=device)

    @triton.jit
    def kernel(input):
        num_programs_0 = tl.num_programs(0)
        num_programs_1 = tl.num_programs(1)
        num_programs_2 = tl.num_programs(2)
        tl.store(input, num_programs_0)
        tl.store(input + 1, num_programs_1)
        tl.store(input + 2, num_programs_2)

    kernel[grid](input)
    assert torch.all(input == torch.tensor(grid, device=device))


# -----------------------
# test loop unrolling
# -----------------------


def test_unroll_attr(device):

    @triton.jit
    def _kernel(dst, unroll_factor: tl.constexpr):
        pid = tl.program_id(axis=0)
        for i in tl.range(0, 10, loop_unroll_factor=unroll_factor):
            tl.atomic_add(dst + pid, i + pid)

    def check_loop_unroll_count(ir, opStr, loop_unroll_factor):
        for line in ir.splitlines():
            if opStr in line:
                loop_unroll_factor = loop_unroll_factor - 1
        # Sometimes we get a remainder loop
        assert loop_unroll_factor <= 0

    # Try for all different loop unroll factors (compile-only):
    tmp = torch.empty(1, device=device)
    for unroll_factor in [1, 2, 4, 5, 8]:
        h = _kernel.warmup(tmp, unroll_factor, grid=(1, ))
        check_loop_unroll_count(h.asm["ttir"], 'tt.atomic_rmw', unroll_factor)


@triton.jit
def sanitize_add(a, b):
    a64 = a.to(tl.int64)
    b64 = b.to(tl.int64)
    r64 = a64 + b64
    tl.device_assert((r64 >= -2**31) & (r64 <= 2**31 - 1))
    return a + b


def test_side_effectful_reduction(device):
    if device != "cuda":
        pytest.skip()

    @triton.jit(debug=True)
    def sanitize_sum_kernel(Z, X, BLOCK: tl.constexpr):
        vals = tl.load(X + tl.arange(0, BLOCK))
        z = tl.reduce(vals, 0, sanitize_add)
        tl.store(Z, z)

    BLOCK = 512
    torch.manual_seed(42)
    X = torch.randint(0, 10, [BLOCK], device="cuda", dtype=torch.int32)
    X[:300] = 32
    X[300:] = 0
    Z = torch.zeros((), device="cuda", dtype=torch.int32)
    sanitize_sum_kernel[(1, )](Z, X, BLOCK=BLOCK)
    torch.testing.assert_close(Z, X.sum().to(torch.int32))


@pytest.mark.parametrize("reduce_dim", [0, 1])
def test_side_effectful_reduction_2d(device, reduce_dim):
    if device != "cuda":
        pytest.skip()

    @triton.jit(debug=True)
    def sanitize_sum_2d_kernel(Z, X, BLOCK_0: tl.constexpr, BLOCK_1: tl.constexpr, reduce_dim: tl.constexpr,
                               NON_REDUCE_DIM: tl.constexpr):
        offsets = tl.arange(0, BLOCK_0)[:, None] * BLOCK_1 + tl.arange(0, BLOCK_1)[None, :]
        vals = tl.load(X + offsets)
        z = tl.reduce(vals, reduce_dim, sanitize_add)
        tl.store(Z + tl.arange(0, NON_REDUCE_DIM), z)

    BLOCK_0 = 16
    BLOCK_1 = 32
    NON_REDUCE_DIM = BLOCK_1 if reduce_dim == 0 else BLOCK_0
    torch.manual_seed(42)
    X = torch.randint(0, 10, [BLOCK_0, BLOCK_1], device="cuda", dtype=torch.int32)
    Z = torch.zeros([NON_REDUCE_DIM], device="cuda", dtype=torch.int32)
    sanitize_sum_2d_kernel[(1, )](Z, X, BLOCK_0=BLOCK_0, BLOCK_1=BLOCK_1, reduce_dim=reduce_dim,
                                  NON_REDUCE_DIM=NON_REDUCE_DIM)
    torch.testing.assert_close(Z, X.sum(reduce_dim).to(torch.int32))


@pytest.mark.interpreter
def test_dtype(device):

    @triton.jit
    def kernel(X):
        dtype_x: tl.constexpr = X.dtype.element_ty
        tl.static_assert(dtype_x == tl.int32)
        tl.static_assert(dtype_x == tl.constexpr(tl.int32))
        tl.static_assert(dtype_x == tl.int8 or (dtype_x == tl.int16 or dtype_x == tl.int32))

    X = torch.empty(1, dtype=torch.int32, device=device)
    kernel[(1, )](X)


def test_side_effectful_scan(device):
    if device != "cuda":
        pytest.skip()

    @triton.jit(debug=True)
    def sanitize_cumsum_kernel(Z, X, BLOCK: tl.constexpr):
        vals = tl.load(X + tl.arange(0, BLOCK))
        z = tl.associative_scan(vals, 0, sanitize_add)
        tl.store(Z + tl.arange(0, BLOCK), z)

    BLOCK = 512
    torch.manual_seed(42)
    X = torch.randint(0, 10, [BLOCK], device="cuda", dtype=torch.int32)
    X[:300] = 32
    X[300:] = 0
    Z = torch.zeros_like(X)
    sanitize_cumsum_kernel[(1, )](Z, X, BLOCK=BLOCK)
    torch.testing.assert_close(Z, X.cumsum(0).to(torch.int32))


# stress test slice layout usages in reductions.
@pytest.mark.parametrize("in_shape, perm, red_dims", [
    ((4, 32, 32, 4, 2), [2, 1, 0, 3, 4], [3, 1, 0]),
    ((8, 2, 32, 4, 16), [4, 0, 1, 3, 2], [0, 2, 0]),
])
def test_chained_reductions(in_shape, perm, red_dims, device):

    @triton.jit
    def kernel(In, Out,  #
               dim_0: tl.constexpr, dim_1: tl.constexpr, dim_2: tl.constexpr, dim_3: tl.constexpr, dim_4: tl.constexpr,
               perm_0: tl.constexpr, perm_1: tl.constexpr, perm_2: tl.constexpr, perm_3: tl.constexpr,
               perm_4: tl.constexpr, red_dim_0: tl.constexpr, red_dim_1: tl.constexpr, red_dim_2: tl.constexpr):
        idx = tl.arange(0, dim_0 * dim_1 * dim_2 * dim_3 * dim_4)
        idx = idx.reshape(dim_0, dim_1, dim_2, dim_3, dim_4)
        vals = tl.load(In + idx)
        vals = tl.permute(vals, [perm_0, perm_1, perm_2, perm_3, perm_4])
        r = tl.sum(tl.sum(tl.sum(vals, red_dim_0), red_dim_1), red_dim_2)
        st_idx = tl.arange(0, r.shape[0] * r.shape[1]).reshape(r.shape)
        tl.store(Out + st_idx, r)

    input = torch.randint(0, 1000, in_shape, device=device, dtype=torch.int32)
    temp = torch.permute(input, perm).contiguous()
    ref = torch.sum(torch.sum(torch.sum(temp, dim=red_dims[0]), dim=red_dims[1]), dim=red_dims[2])
    result = torch.empty_like(ref)
    kernel[(1, )](input, result, input.shape[0], input.shape[1], input.shape[2], input.shape[3], input.shape[4],
                  perm[0], perm[1], perm[2], perm[3], perm[4], red_dims[0], red_dims[1], red_dims[2])

    assert torch.all(ref == result)


@triton.jit
def gather_test_kernel(src_ptr, idx_ptr, out_ptr, axis: tl.constexpr, src_dim0: tl.constexpr, src_dim1: tl.constexpr,
                       src_stride0: tl.constexpr, src_stride1: tl.constexpr, idx_dim0: tl.constexpr,
                       idx_dim1: tl.constexpr, idx_stride0: tl.constexpr, idx_stride1: tl.constexpr,
                       out_dim0: tl.constexpr, out_dim1: tl.constexpr, out_stride0: tl.constexpr,
                       out_stride1: tl.constexpr):
    src_offs = (tl.arange(0, src_dim0)[:, None] * src_stride0 + tl.arange(0, src_dim1)[None, :] * src_stride1)
    src = tl.load(src_ptr + src_offs)

    idx_offs = (tl.arange(0, idx_dim0)[:, None] * idx_stride0 + tl.arange(0, idx_dim1)[None, :] * idx_stride1)
    idx = tl.load(idx_ptr + idx_offs)

    out = tl.gather(src, idx, axis)

    out_offs = (tl.arange(0, out_dim0)[:, None] * out_stride0 + tl.arange(0, out_dim1)[None, :] * out_stride1)
    tl.store(out_ptr + out_offs, out)


@triton.jit
def gather_test_kernel_1d(src_ptr, idx_ptr, out_ptr, axis: tl.constexpr, src_dim0: tl.constexpr, idx_dim0: tl.constexpr,
                          out_dim0: tl.constexpr):
    src_offs = tl.arange(0, src_dim0)
    src = tl.load(src_ptr + src_offs)

    idx_offs = tl.arange(0, idx_dim0)
    idx = tl.load(idx_ptr + idx_offs)

    out = tl.gather(src, idx, axis)

    out_offs = tl.arange(0, out_dim0)
    tl.store(out_ptr + out_offs, out)


@pytest.mark.interpreter
@pytest.mark.parametrize("src_shape, indices_shape, axis", [
    ([32], [64], 0),
    ([4, 4], [8, 4], 0),
    ([4, 4], [4096, 4], 0),
    ([128, 64], [256, 64], 0),
    ([128, 64], [128, 128], 1),
])
@pytest.mark.enable_warmup
def test_gather(src_shape, indices_shape, axis, device):
    if (is_hip_cdna2() or is_hip_cdna3() or is_hip_rdna3() or is_hip_rdna4m()
            or is_hip_rdna4()) and src_shape == [128, 64] and indices_shape == [256, 64]:
        # This could be solved by reducing vectorization in general swizzling algorithm.
        # We will do this if any relevant workload suffers from large LDS consumption of the algorithm.
        pytest.skip('Not enough LDS.')

    def triton_gather(src: torch.Tensor, axis: int, indices: torch.Tensor):
        output = torch.empty(indices.shape, dtype=src.dtype, device=src.device)

        if len(src_shape) == 1:
            gather_test_kernel_1d[(1, )](src, indices, output, axis, src.shape[0], indices.shape[0], output.shape[0])
        else:
            gather_test_kernel[(1, )](src, indices, output, axis, src.shape[0], src.shape[1], src.stride(0),
                                      src.stride(1), indices.shape[0], indices.shape[1], indices.stride(0),
                                      indices.stride(1), output.shape[0], output.shape[1], output.stride(0),
                                      output.stride(1))

        return output

    src = torch.randn(src_shape, device=device)
    indices = torch.randint(0, src.shape[axis], indices_shape, device=device)
    ref = torch.gather(src, axis, indices)
    result = triton_gather(src, axis, indices)
    torch.testing.assert_close(result, ref, rtol=0, atol=0)


@triton.jit
def mul_jit_function(x, y):
    return x * y


@triton.jit
def apply_binary_op(x, combine_op):
    return combine_op(x, x)


def test_jit_function_arg(device):

    @triton.jit
    def square_kernel_jit_function(in_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        in_data = tl.load(in_ptr + offsets)
        out_data = apply_binary_op(in_data, mul_jit_function)  # pass a JITFunction into another JITFunction
        tl.store(out_ptr + offsets, out_data)

    BLOCK_SIZE = 16
    x = torch.full((BLOCK_SIZE, ), 3.0, device=device)
    out = torch.empty((BLOCK_SIZE, ), device=device)
    expect = torch.full((BLOCK_SIZE, ), 9.0, dtype=x.dtype, device=device)

    square_kernel_jit_function[(1, )](x, out, BLOCK_SIZE)

    torch.testing.assert_close(out, expect)


@pytest.mark.interpreter
def test_zero_strided_tensors(device):

    @triton.jit
    def _simple_add(
        X,
        stride_x_a,
        stride_x_b,
    ):
        pid_a = tl.program_id(0)
        pid_b = tl.program_id(1)

        # doesn't directly index c dim, so relies on 0-strided c dim to affect every element
        x_ptr = X + pid_a * stride_x_a + pid_b * stride_x_b

        tl.atomic_add(x_ptr, 1)

    x = torch.zeros((2, 2, 1), device=device)
    c_dim = 3
    x = x.expand((2, 2, c_dim))

    a, b, c = x.shape
    grid = (a, b, c)
    with torch.cuda.device(x.device.index):
        _simple_add[grid](x, x.stride(0), x.stride(1))

    assert torch.allclose(x, torch.ones_like(x) * c_dim)


@pytest.mark.interpreter
def test_aliasing(device):

    @triton.jit
    def aliasing_kernel(buffer, buffer2):
        triton.language.store(buffer, 1)

    buffer = torch.zeros(1, device=device)
    aliasing_kernel[(1, )](buffer, buffer)
    assert buffer[0] == 1


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", list(dtypes) + ["bfloat16"])
def test_strided_load(dtype, device):

    @triton.jit
    def take_every_second_element(x_ptr, output_ptr, BLOCK_SIZE: tl.constexpr):
        strided_offsets = tl.arange(0, BLOCK_SIZE) * 2
        linear_offsets = tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + strided_offsets)
        tl.store(output_ptr + linear_offsets, x)

    STRIDE = 2
    SIZE = 512
    OUT_SIZE = SIZE // STRIDE

    x = numpy_random(SIZE, dtype_str=dtype)
    x_tri = to_triton(x, device)
    out_tri = torch.empty(OUT_SIZE, device=device)
    take_every_second_element[(1, 1)](x_tri, out_tri, OUT_SIZE)

    # Test that every second element (starting from [0]) from x is stored in out_tri
    np.testing.assert_allclose(x[::2], to_numpy(out_tri))


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", list(dtypes) + ["bfloat16"])
def test_strided_store(dtype, device):

    @triton.jit
    def store_into_every_second(x_ptr, output_ptr, BLOCK_SIZE: tl.constexpr):
        strided_offsets = tl.arange(0, BLOCK_SIZE) * 2
        linear_offsets = tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + linear_offsets)
        tl.store(output_ptr + strided_offsets, x)

    STRIDE = 2
    SIZE = 512
    OUT_SIZE = SIZE * STRIDE

    x = numpy_random(SIZE, dtype_str=dtype)
    x_tri = to_triton(x, device)
    out_tri = torch.zeros(OUT_SIZE, device=device)
    store_into_every_second[(1, 1)](x_tri, out_tri, SIZE)

    # Test that every second element (starting from [0]) is the same as in x
    np.testing.assert_allclose(x, to_numpy(out_tri)[::2])
    # Test that every second element (starting from [1]) is still zero
    np.testing.assert_allclose(np.zeros_like(x), to_numpy(out_tri)[1::2])


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", list(dtypes) + ["bfloat16"])
def test_indirect_load(dtype, device):

    @triton.jit
    def indirect_load(offset_ptr, x_ptr, output_ptr, SIZE: tl.constexpr):
        linear_offsets = tl.arange(0, SIZE)
        offsets = tl.load(offset_ptr + linear_offsets)
        x = tl.load(x_ptr + offsets)
        tl.store(output_ptr + linear_offsets, x)

    SIZE = 512
    x = numpy_random(SIZE, dtype_str=dtype)
    x_tri = to_triton(x, device)
    # Flip the range to load the tensor in reverse order
    ptr = torch.arange(SIZE, device=device, dtype=torch.int32).flip(0)
    out_tri = torch.empty(SIZE, device=device)
    indirect_load[(1, 1)](ptr, x_tri, out_tri, SIZE)

    np.testing.assert_allclose(np.flip(x), to_numpy(out_tri))


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype", list(dtypes) + ["bfloat16"])
def test_indirect_store(dtype, device):

    @triton.jit
    def indirect_store(offset_ptr, x_ptr, output_ptr, SIZE: tl.constexpr):
        linear_offsets = tl.arange(0, SIZE)
        offsets = tl.load(offset_ptr + linear_offsets)
        x = tl.load(x_ptr + linear_offsets)
        tl.store(output_ptr + offsets, x)

    SIZE = 512
    x = numpy_random(SIZE, dtype_str=dtype)
    x_tri = to_triton(x, device)
    # Flip the range to store the tensor in reverse order
    ptr = torch.arange(SIZE, device=device, dtype=torch.int32).flip(0)
    out_tri = torch.empty(SIZE, device=device)
    indirect_store[(1, 1)](ptr, x_tri, out_tri, SIZE)

    np.testing.assert_allclose(np.flip(x), to_numpy(out_tri))


@pytest.mark.interpreter
@pytest.mark.parametrize("dtype",
                         list(map(tl.dtype, tl.dtype.SINT_TYPES + tl.dtype.UINT_TYPES + tl.dtype.STANDARD_FP_TYPES)))
def test_dtype_tensor(device, dtype):

    @triton.jit
    def dtype_tensor_kernel(dtype: tl.constexpr):
        tensor = tl.zeros((1, ), dtype)

    dtype_tensor_kernel[(1, )](dtype)


@pytest.mark.interpreter
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("mode", ["range", "long", "mixed", "constexpr"])
def test_chained_comparison_values(device, scalar, mode):

    @triton.jit
    def kernel(X, Y, SCALAR: tl.constexpr, MODE: tl.constexpr):
        offsets = tl.program_id(0) if SCALAR else tl.arange(0, 16)
        x = tl.load(X + offsets)
        if MODE == "range":
            result = 0 <= x <= 8
        elif MODE == "long":
            result = -2 < x <= 8 < x + 4
        elif MODE == "mixed":
            result = 8 >= x != 2 == x % 3
        else:
            result = -1 < 0 <= x <= 8 < 10
        tl.store(Y + offsets, result)

    x = torch.arange(-4, 12, device=device, dtype=torch.int32)
    y = torch.empty_like(x, dtype=torch.bool)
    kernel[(16 if scalar else 1, )](x, y, scalar, mode)
    if mode == "long":
        expected = (-2 < x) & (x <= 8) & (8 < x + 4)
    elif mode == "mixed":
        expected = (8 >= x) & (x != 2) & (2 == torch.fmod(x, 3))
    else:
        expected = (0 <= x) & (x <= 8)
    torch.testing.assert_close(y, expected)


@pytest.mark.interpreter
@pytest.mark.parametrize("initialize", [False, True])
@pytest.mark.parametrize("position", ["middle", "left", "right", "dependent", "nested"])
def test_chained_comparison_assignment_scope(device, initialize, position):

    @triton.jit
    def kernel(X, Values, Result, INITIALIZE: tl.constexpr, POSITION: tl.constexpr):
        offsets = tl.arange(0, 16)
        if INITIALIZE:
            value = tl.full((16, ), -42, tl.int32)
        if POSITION == "middle":
            result = 0 < (value := tl.load(X + offsets)) < 8
        elif POSITION == "left":
            result = (value := tl.load(X + offsets)) > 0 < 8
        elif POSITION == "right":
            result = 0 < 8 > (value := tl.load(X + offsets))
        elif POSITION == "dependent":
            result = 0 < (value := tl.load(X + offsets)) < value + 1
        else:
            result = (0 < (value := tl.load(X + offsets)) < 8) == 1 != 0
        tl.store(Values + offsets, value)
        tl.store(Result + offsets, result)

    x = torch.arange(-4, 12, device=device, dtype=torch.int32)
    values = torch.empty_like(x)
    result = torch.empty_like(x, dtype=torch.bool)
    kernel[(1, )](x, values, result, initialize, position)
    torch.testing.assert_close(values, x)
    if position in ("left", "dependent"):
        expected = x > 0
    elif position == "right":
        expected = x < 8
    else:
        expected = (0 < x) & (x < 8)
    torch.testing.assert_close(result, expected)


@pytest.mark.interpreter
def test_chained_comparison_broadcast(device):

    @triton.jit
    def kernel(Y):
        rows = tl.arange(0, 8)[:, None]
        cols = tl.arange(0, 8)[None, :]
        tl.store(Y + rows * 8 + cols, 0 <= rows < cols <= 6)

    y = torch.empty((8, 8), device=device, dtype=torch.bool)
    kernel[(1, )](y)
    x = torch.arange(8, device=device)
    torch.testing.assert_close(y, (x[:, None] < x[None, :]) & (x[None, :] <= 6))


@pytest.mark.interpreter
@pytest.mark.parametrize("start", [0, 4])
@pytest.mark.parametrize("descending", [False, True])
def test_chained_comparison_evaluation_order(device, start, descending):

    @triton.jit
    def kernel(Counter, Y, DESCENDING: tl.constexpr):
        if DESCENDING:
            result = tl.atomic_add(Counter, 1) > tl.atomic_add(Counter, 1) > tl.atomic_add(Counter, 1)
        else:
            result = tl.atomic_add(Counter, 1) < tl.atomic_add(Counter, 1) < tl.atomic_add(Counter, 1) < 4
        tl.store(Y, result)

    counter = torch.full((), start, device=device, dtype=torch.int32)
    y = torch.empty((), device=device, dtype=torch.bool)
    kernel[(1, )](counter, y, descending)
    assert counter.item() == start + 3
    assert y.item() == (not descending and start + 2 < 4)


@pytest.mark.interpreter
def test_chained_comparison_short_circuit(device):

    @triton.jit
    def kernel(Counter, Y):
        result = 1 < 0 < tl.atomic_add(Counter, 1)
        tl.store(Y, result)
        tl.store(Y + 1, 0 < 1 > 2 < tl.atomic_add(Counter, 1))

    counter = torch.zeros((), device=device, dtype=torch.int32)
    y = torch.empty((2, ), device=device, dtype=torch.bool)
    kernel[(1, )](counter, y)
    assert counter.item() == 0
    assert not y.any().item()


@pytest.mark.interpreter
def test_short_circuiting(device):

    @triton.jit
    def short_circuiting_kernel(x):
        if (x is not None) and hasattr(x, "dtype") and isinstance(
                x.dtype, tl.pointer_type) and (x.dtype.element_ty == tl.int32) and (tl.load(x) > 42):
            tl.store(x, 42)

    def f(x):
        short_circuiting_kernel[(1, )](x, num_warps=1)

    f(None)  # should succeed with NoneType
    f(1)  # should succeed with tl.constexpr type
    f(2)  # should succeed with integer type

    def g(y, dtype):
        x = torch.full((1, ), y, device=device, dtype=dtype)
        f(x)
        return x.item()

    assert g(37.5, torch.float32) == 37.5
    assert g(84.0, torch.float32) == 84.0
    assert g(-76893, torch.int32) == -76893
    assert g(100000, torch.int32) == 42
    assert g(100000, torch.int64) == 100000


@pytest.mark.interpreter
@pytest.mark.filterwarnings("ignore:If conditional called with multidimensional Tensor*")
def test_unsplat(device):

    @triton.jit
    def unsplat_kernel(x, explicit: tl.constexpr):

        # this is a single-element tensor:
        condition = tl.load(x + tl.arange(0, 1)) > 42

        if explicit:
            condition = condition.item()

        if condition:
            tl.store(x, 42)

    def g(y, explicit):
        x = torch.full((1, ), y, device=device, dtype=torch.int32)
        unsplat_kernel[(1, )](x, explicit, num_warps=1)
        return x.item()

    assert g(41, False) == 41
    assert g(43, False) == 42
    assert g(41, True) == 41
    assert g(43, True) == 42


@pytest.mark.interpreter
@pytest.mark.parametrize("op", ["cumsum", "cumprod"])
@pytest.mark.parametrize("in_dtype", [tl.int1, tl.int8, tl.uint8], ids=str)
@pytest.mark.parametrize("dtype", [None, tl.int8, tl.int64], ids=str)
@pytest.mark.parametrize("member", [False, True])
def test_scan_dtype(op, in_dtype, dtype, member, device):

    @triton.jit
    def kernel(X, Z, OP: tl.constexpr, DTYPE: tl.constexpr, MEMBER: tl.constexpr, EXPECTED_DTYPE: tl.constexpr):
        x = tl.load(X + tl.arange(0, 4))
        if MEMBER:
            if OP == "cumsum":
                z = x.cumsum(axis=0, dtype=DTYPE)
            else:
                z = x.cumprod(axis=0, dtype=DTYPE)
        else:
            z = getattr(tl, OP)(x, axis=0, dtype=DTYPE)
        tl.static_assert(z.dtype == EXPECTED_DTYPE)
        tl.store(Z + tl.arange(0, 4), z.to(tl.int64))

    expected_dtype = dtype
    if expected_dtype is None:
        expected_dtype = tl.int32 if in_dtype == tl.int8 else tl.uint32
    value = 1 if in_dtype == tl.int1 else 8
    torch_dtype = torch.bool if in_dtype == tl.int1 else getattr(torch, in_dtype.name)
    x = torch.full((4, ), value, dtype=torch_dtype, device=device)
    z = torch.empty(4, dtype=torch.int64, device=device)
    kernel[(1, )](x, z, op, dtype, member, expected_dtype)
    expected = getattr(np, op)(np.full(4, value, dtype=np.int64))
    if expected_dtype == tl.int8:
        expected = expected.astype(np.int8).astype(np.int64)
    np.testing.assert_array_equal(to_numpy(z), expected)


@pytest.mark.interpreter
@pytest.mark.parametrize("rank", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("num_ctas", [1, 2, 4])
def test_dot_multidim(rank, trans_a, trans_b, num_ctas, device):

    if is_interpreter():
        pytest.skip("bfloat16 is not supported in the interpreter")
    if num_ctas > 1 and (not is_cuda() or torch.cuda.get_device_capability()[0] < 9):
        pytest.skip("num_ctas > 1 requires NVIDIA SM90+")

    @triton.jit
    def kernel(X, Y, Z, RANK: tl.constexpr, TRANS_A: tl.constexpr, TRANS_B: tl.constexpr):
        x = tl.load(X + tl.arange(0, 256 << RANK)).reshape([2] * (RANK - 2) + [32, 32])
        y = tl.load(Y + tl.arange(0, 256 << RANK)).reshape([2] * (RANK - 2) + [32, 32])
        if TRANS_A:
            x = tl.trans(x)
        if TRANS_B:
            y = tl.trans(y)
        z = tl.dot(x, y)
        tl.store(Z + tl.arange(0, 256 << RANK), z.reshape([256 << RANK]))

    shape = (2, ) * (rank - 2) + (32, 32)

    a = torch.randint(-4, 5, shape, dtype=torch.bfloat16, device=device)
    b = torch.randint(-4, 5, shape, dtype=torch.bfloat16, device=device)
    c = torch.empty(shape, dtype=torch.float32, device=device)
    kernel[(1, )](a, b, c, rank, trans_a, trans_b, num_ctas=num_ctas)

    if trans_a:
        a = torch.transpose(a, -1, -2)
    if trans_b:
        b = torch.transpose(b, -1, -2)

    d = a.to(torch.float32) @ b.to(torch.float32)

    assert torch.allclose(c, d, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("dtype_str", ["float32", "float64"])
def test_libdevice_rint(dtype_str, device):
    iinfo32 = np.iinfo(np.int32)
    iinfo64 = np.iinfo(np.int64)
    size = 1000
    x0_np = np.random.uniform(iinfo32.min, iinfo32.max + 1, size)
    x1_np = np.random.uniform(iinfo64.min, iinfo64.max + 1, size)
    x2_np = np.array([-2.5, -1.5, -0.5, -0., 0., 0.5, 1.5, 2.5, float("inf"), -float("inf"), float("nan")])
    x_np = np.concatenate((x0_np, x1_np, x2_np)).astype(dtype_str)
    x_tri = to_triton(x_np, device=device, dst_type=dtype_str)

    @triton.jit
    def rint_kernel(outp, inp, n, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offset < n
        inp_tile = tl.load(inp + offset, mask=mask)
        outp_tile = tl.extra.libdevice.rint(inp_tile)
        tl.store(outp + offset, outp_tile, mask=mask)

    res_out = torch.empty_like(x_tri)
    numel = x_tri.numel()
    BLOCK_SIZE = 512
    rint_kernel[(triton.cdiv(numel, BLOCK_SIZE), )](res_out, x_tri, numel, BLOCK_SIZE)
    ref_out = np.rint(x_np)
    np.testing.assert_allclose(to_numpy(res_out), ref_out, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA thread region lowering")
@pytest.mark.parametrize("width", [1, 32, 64, 128])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.int64, torch.float16, torch.float32])
def test_thread_regions_scalar_consumers(width, atomic, dtype, device, fresh_knobs):
    fresh_knobs.compilation.instrumentation_mode = ""

    @triton.jit
    def kernel(A, B, WIDTH: tl.constexpr, ATOMIC: tl.constexpr):
        if ATOMIC:
            a = tl.atomic_load(A, sem="relaxed")
        else:
            a = tl.load(A)
        if WIDTH == 1:
            tl.store(B, a + 1)
        else:
            offsets = tl.arange(0, WIDTH)
            tl.store(B + offsets, a)

    value = (1 << 40) + 41 if dtype == torch.int64 else 41
    a = torch.tensor([value], device=device, dtype=dtype)
    b = torch.empty((width, ), device=device, dtype=dtype)
    compiled = kernel[(1, )](a, b, width, atomic, num_warps=4)
    expected = a + 1 if width == 1 else a.expand(width)
    torch.testing.assert_close(b, expected)
    if width <= 32:
        ptx = compiled.asm["ptx"]
        assert compiled.metadata.shared == 0
        assert "bar.sync" not in ptx
        assert re.search(r"@%p\d+\s+ld(?:\.relaxed\.gpu)?\.global\.", ptx)
        assert "shfl.sync.idx" in ptx


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA thread region lowering")
@pytest.mark.parametrize("num_warps", [1, 4])
def test_thread_regions_atomic_loop_handoff(num_warps, device, fresh_knobs):
    fresh_knobs.compilation.instrumentation_mode = ""

    @triton.jit
    def kernel(Flag, Out, Limit):
        one = tl.full((), 1, tl.int64)
        seen = tl.atomic_cas(Flag, one, one)
        iteration = 0
        # A volatile load keeps the scalar CAS inside a block-wide loop.
        while (seen == 0) & (iteration < tl.load(Limit, volatile=True)):
            seen = tl.atomic_cas(Flag, one, one)
            iteration += 1
        tl.store(Out + tl.arange(0, 1), seen)
        tl.store(Out + tl.arange(0, 1) + 1, iteration)

    flag = torch.zeros((), device=device, dtype=torch.int64)
    limit = torch.full((), 16, device=device, dtype=torch.int32)
    out = torch.full((2, ), -1, device=device, dtype=torch.int64)
    kernel[(1, )](flag, out, limit, num_warps=num_warps)
    assert out.tolist() == [0, 16]


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA thread region lowering")
@pytest.mark.parametrize("width", [32, 128])
def test_thread_regions_pointer_handoff(width, device, fresh_knobs):
    fresh_knobs.compilation.instrumentation_mode = ""

    @triton.jit
    def kernel(Index, Out, WIDTH: tl.constexpr):
        index = tl.atomic_load(Index, sem="relaxed")
        destination = Out + index
        offsets = tl.arange(0, WIDTH)
        tl.store(destination + offsets, offsets)

    index = torch.tensor([7], device=device, dtype=torch.int32)
    out = torch.full((width + 14, ), -1, device=device, dtype=torch.int32)
    kernel[(1, )](index, out, width, num_warps=4)
    expected = torch.full_like(out, -1)
    expected[7:7 + width] = torch.arange(width, device=device, dtype=torch.int32)
    torch.testing.assert_close(out, expected)


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA thread region lowering")
@pytest.mark.parametrize("num_ctas", [1, 2, 4])
def test_thread_regions_scalar_shift(num_ctas, device, fresh_knobs):
    skip_if_unsupported_cluster_size(num_ctas)
    fresh_knobs.compilation.instrumentation_mode = ""

    @triton.jit
    def kernel(A, B):
        amount = tl.load(A)
        shifted = 1 << (amount - 1)
        offsets = tl.arange(0, 16)
        tl.store(B + offsets, shifted + offsets)

    amount = torch.tensor([3], device=device, dtype=torch.int32)
    out = torch.empty(16, device=device, dtype=torch.int32)
    compiled = kernel[(1, )](amount, out, num_warps=4, num_ctas=num_ctas)
    torch.testing.assert_close(out, torch.arange(16, device=device, dtype=torch.int32) + 4)
    if num_ctas == 1:
        assert compiled.metadata.shared == 0
        assert "shfl.sync" in compiled.asm["ptx"]


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA thread region lowering")
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("num_ctas", [1, 2, 4])
def test_thread_regions_explicit_scalar_mask(enabled, num_ctas, device, fresh_knobs):
    skip_if_unsupported_cluster_size(num_ctas)
    fresh_knobs.compilation.instrumentation_mode = ""

    @triton.jit
    def kernel(Enabled, A, B, C):
        mask = tl.load(Enabled)
        old = tl.atomic_add(A, 1, mask=mask, sem="relaxed")
        tl.store(B, old, mask=mask)
        tl.atomic_store(C, old, mask=mask, sem="relaxed")

    flag = torch.tensor([enabled], device=device, dtype=torch.bool)
    a = torch.tensor([7], device=device, dtype=torch.int32)
    b = torch.full_like(a, -1)
    c = torch.full_like(a, -1)
    compiled = kernel[(1, )](flag, a, b, c, num_warps=4, num_ctas=num_ctas)
    assert (a.item(), b.item(), c.item()) == ((8, 7, 7) if enabled else (7, -1, -1))
    assert compiled.metadata.shared == 0


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA thread region lowering")
@pytest.mark.parametrize("result_width", [0, 1, 32, 64, 128])
@pytest.mark.parametrize("num_ctas", [1, 2])
def test_thread_regions_poll_acquire(result_width, num_ctas, device, fresh_knobs):
    skip_if_unsupported_cluster_size(num_ctas)
    fresh_knobs.compilation.instrumentation_mode = ""

    @triton.jit
    def kernel(Flag, Payload, Out, RESULT_WIDTH: tl.constexpr):
        offsets = tl.arange(0, 128)
        if tl.program_id(0) == 0:
            tl.store(Payload + offsets, offsets + 17)
            tl.atomic_store(Flag, 7, sem="release")
        else:
            value = tl.atomic_load(Flag, sem="acquire")
            while value < 7:
                value = tl.atomic_load(Flag, sem="acquire")
            data = tl.load(Payload + offsets)
            tl.store(Out + offsets, data)
            if RESULT_WIDTH == 1:
                tl.store(Out + 128, value)
            elif RESULT_WIDTH > 1:
                result_offsets = tl.arange(0, RESULT_WIDTH)
                tl.store(Out + 128 + result_offsets, value + result_offsets)

    flag = torch.zeros((), device=device, dtype=torch.int32)
    payload = torch.zeros((128, ), device=device, dtype=torch.int32)
    out = torch.zeros((128 + max(result_width, 1), ), device=device, dtype=torch.int32)
    compiled = kernel[(2, )](flag, payload, out, result_width, num_warps=4, num_ctas=num_ctas)
    if num_ctas == 1:
        assert (compiled.metadata.shared > 0) == (result_width > 32)
    ptx = compiled.asm["ptx"]
    assert count_ptx_loop_instructions(ptx, "shfl.sync.idx") > 0
    assert_no_collectives_in_ptx_loop(ptx, allow_shuffle=True)
    torch.testing.assert_close(out[:128], torch.arange(128, device=device, dtype=torch.int32) + 17)
    if result_width:
        torch.testing.assert_close(out[128:], torch.arange(result_width, device=device, dtype=torch.int32) + 7)
    else:
        assert out[128].item() == 0


@pytest.mark.skipif(not is_cuda(), reason="Requires NVIDIA thread region lowering")
@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("num_warps", [1, 4])
def test_thread_regions_conditional_poll(abort, num_warps, device, fresh_knobs):
    fresh_knobs.compilation.instrumentation_mode = ""

    @triton.jit
    def kernel(Flags, Out, ABORT: tl.constexpr):
        if tl.program_id(0) == 0:
            value = tl.atomic_load(Flags, sem="acquire", scope="sys")
            aborted = False
            spins = 0
            while value < 7 and not aborted:
                value = tl.atomic_load(Flags, sem="acquire", scope="sys")
                spins += 1
                if (spins & 3) == 0:
                    aborted = tl.atomic_load(Flags + 1, sem="acquire", scope="sys") != 0
            tl.store(Out, value)
            tl.store(Out + 1, aborted)
        else:
            if ABORT:
                tl.atomic_store(Flags + 1, 1, sem="release", scope="sys")
            else:
                tl.atomic_store(Flags, 7, sem="release", scope="sys")

    flags = torch.zeros(2, dtype=torch.int32, device=device)
    out = torch.empty(2, dtype=torch.int32, device=device)
    compiled = kernel[(2, )](flags, out, abort, num_warps=num_warps)
    assert out.tolist() == ([0, 1] if abort else [7, 0])
    assert compiled.metadata.shared == 0
    ptx = compiled.asm["ptx"]
    assert count_ptx_loop_instructions(ptx, "shfl.sync.idx") > 0
    assert_no_collectives_in_ptx_loop(ptx, allow_shuffle=True)

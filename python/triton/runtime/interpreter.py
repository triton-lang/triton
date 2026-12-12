from __future__ import annotations
import ast
import textwrap
import inspect
from collections import ChainMap
from types import CellType, CodeType, FunctionType
from typing import Tuple, List, Dict, Callable, TypeVar, Optional

import math
import numpy as np
import time

import triton
import triton.language as tl
import dataclasses
from dataclasses import dataclass

from triton.language.semantic import TritonSemantic
from triton.runtime.jit import KernelInterface
from triton.tools.tensor_descriptor import TensorDescriptor
from .errors import InterpreterError
from functools import partial
from .._C.libtriton import interpreter as _interpreter  # type: ignore
from .._C.libtriton import ir as _ir  # type: ignore
from .._utils import _tuple_create

T = TypeVar("T")


@dataclass
class TensorHandle:
    '''
        data: numpy array
        dtype: triton type, either pointer_type or scalar_type.
        we don't store block_type here because the shape information is already available in the data field
        attr: a dictionary of attributes
    '''
    data: np.ndarray
    dtype: tl.dtype
    attr: Dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if not _validate_np_data_size(self.data, self.dtype):
            raise ValueError(f"numpy data itemsize ({self.data.itemsize * 8} bits) exceeds dtype primitive_bitwidth "
                             f"({self.dtype.primitive_bitwidth} bits) for triton type {self.dtype}")

    def __bool__(self):
        return bool(self.data.all())

    def get_element_ty(self):
        dtype = self.dtype
        while hasattr(dtype, "element_ty"):
            dtype = dtype.element_ty
        return dtype

    def clone(self):
        return TensorHandle(self.data.copy(), self.dtype)

    def set_attr(self, key, value):
        self.attr[key] = value


class TensorDescHandle:

    def __init__(self, base: TensorHandle, shape: List[TensorHandle], strides: List[TensorHandle],
                 block_shape: List[int], padding, round_f32_to_tf32: bool = False):
        self.base = base
        self.ndim = len(shape)
        self.shape = shape
        self.strides = strides
        self.block_shape = block_shape
        self.padding = padding
        self.round_f32_to_tf32 = round_f32_to_tf32

    def validate(self):
        assert self.base.data.item() % 16 == 0, "base must be 16-byte aligned"
        assert len(self.strides) == self.ndim
        assert len(self.block_shape) == self.ndim
        assert self.ndim >= 1, "descriptor cannot be 0 dimensional"

        scalar_ty = self.base.dtype.element_ty
        itemsize = scalar_ty.primitive_bitwidth // 8
        for stride in self.strides[:-1]:
            byte_stride = stride.data.item() * itemsize
            assert byte_stride % 16 == 0, "stride must be 16-byte aligned"
        assert self.strides[-1].data.item() == 1, "last dim must be contiguous"

    def materialize_pointers(self, offsets: List[TensorHandle]):
        assert len(offsets) == self.ndim
        scalar_ty = self.base.dtype.element_ty
        itemsize = scalar_ty.primitive_bitwidth // 8
        assert (offsets[-1].data * itemsize) % 16 == 0, "block offset start must be 16-byte aligned"

        ptrs_data = np.broadcast_to(self.base.data, self.block_shape)
        masks = np.ones(self.block_shape, dtype=bool)
        for dim in range(len(self.block_shape)):
            bcast_dims = [1] * len(self.block_shape)
            bcast_dims[dim] = self.block_shape[dim]
            off = (offsets[dim].data + np.arange(self.block_shape[dim])).reshape(bcast_dims)
            ptrs_data = ptrs_data + (itemsize * off * self.strides[dim].data).astype(np.uint64)
            masks = masks & (0 <= off) & (off < self.shape[dim].data)
        assert ptrs_data.dtype == np.uint64
        ptrs_handle = TensorHandle(ptrs_data, self.base.dtype.scalar)
        return ptrs_handle, TensorHandle(masks, tl.int1)


@dataclass(frozen=True)
class InterpreterOptions:
    extern_libs: Optional[dict] = None
    debug: bool = False
    sanitize_overflow: bool = True
    arch: Optional[str] = None
    supported_fp8_dtypes: Tuple[str, ...] = ("fp8e5", "fp8e5b16", "fp8e4nv", "fp8e4b8", "fp8e4b15")
    deprecated_fp8_dot_operand_dtypes: Tuple[str, ...] = ()
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: Tuple[str, ...] = ("tf32", "tf32x3", "ieee")
    max_num_imprecise_acc_default: int = 0
    backend_name: str = "interpreter"


def _validate_np_data_size(np_array, tl_dtype):
    if isinstance(tl_dtype, tl.pointer_type):
        return True

    np_dtype_bitwidth = np_array.itemsize * 8
    tl_dtype_bitwidth = tl_dtype.primitive_bitwidth

    # numpy lowest itemsize is at least 8 bits
    if tl_dtype_bitwidth < 8:
        tl_dtype_bitwidth = 8

    if np_dtype_bitwidth > tl_dtype_bitwidth:
        return False
    return True


def _int_constant(value, np_dtype):
    # The compiled builder takes the value as an int64 (signed types) or a
    # uint64 (unsigned types) and arith.constant keeps its low bits, so e.g.
    # tl.full(shape, 0xFFFFFFFF, tl.int32) is -1.
    wide_dtype = np.int64 if np.issubdtype(np_dtype, np.signedinteger) else np.uint64
    return np.array([value], dtype=wide_dtype).astype(np_dtype)


def _get_signed_np_dtype(dtype):
    if dtype == np.uint8:
        return np.int8
    if dtype == np.uint16:
        return np.int16
    if dtype == np.uint32:
        return np.int32
    if dtype == np.uint64:
        return np.int64
    return dtype


def _round_f32_to_tf32(data):
    # TMA loads through a TFLOAT32 tensor map round to nearest even at 10 mantissa bits, with
    # Inf and NaN left as they are; RewriteTensorDescriptorToPointer emits the same arithmetic.
    bits = np.asarray(data, dtype=np.float32).view(np.uint32)
    special = (bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    round_bias = ((bits >> np.uint32(13)) & np.uint32(1)) + np.uint32(0x00000FFF)
    rounded = (bits + round_bias) & np.uint32(0xFFFFE000)
    return np.where(special, bits, rounded).view(np.float32)


def _get_np_dtype(tt_dtype):
    if isinstance(tt_dtype, tl.pointer_type):
        return np.dtype(np.uint64)
    np_types = {
        tl.int1: np.dtype(bool),
        tl.float16: np.dtype(np.float16),
        tl.float32: np.dtype(np.float32),
        tl.float64: np.dtype(np.float64),
        tl.int8: np.dtype(np.int8),
        tl.uint8: np.dtype(np.uint8),
        tl.int16: np.dtype(np.int16),
        tl.uint16: np.dtype(np.uint16),
        tl.int32: np.dtype(np.int32),
        tl.uint32: np.dtype(np.uint32),
        tl.int64: np.dtype(np.int64),
        tl.uint64: np.dtype(np.uint64),
        # bfloat16 types are stored as uint16
        tl.bfloat16: np.dtype(np.uint16),
        # float8 types are stored as uint8
        tl.float8e5: np.dtype(np.uint8),
        tl.float8e5b16: np.dtype(np.uint8),
        tl.float8e4nv: np.dtype(np.uint8),
        tl.float8e4b8: np.dtype(np.uint8),
        tl.float8e4b15: np.dtype(np.uint8),
    }
    if isinstance(tt_dtype, tl.block_type):
        if isinstance(tt_dtype.element_ty, tl.pointer_type):
            return np.dtype(np.uint64)
        return np_types[tt_dtype.element_ty]
    return np_types[tt_dtype]


def _convert_float(input, input_dtype, output_dtype, rounding_mode):
    input_uint_dtype = getattr(np, f"uint{input_dtype.primitive_bitwidth}")
    output_unint_dtype = getattr(np, f"uint{output_dtype.primitive_bitwidth}")
    input_bin = np.frombuffer(input.tobytes(), dtype=input_uint_dtype).astype(np.int64)
    sign = (input_bin >> (input_dtype.primitive_bitwidth - 1)) & 0x01
    input_exponent_width = input_dtype.primitive_bitwidth - input_dtype.fp_mantissa_width - 1
    output_exponent_width = output_dtype.primitive_bitwidth - output_dtype.fp_mantissa_width - 1
    significand = input_bin & ((1 << input_dtype.fp_mantissa_width) - 1)
    bias_input = input_dtype.exponent_bias
    bias_output = output_dtype.exponent_bias
    input_exponent = (input_bin >> input_dtype.fp_mantissa_width) & ((1 << input_exponent_width) - 1)
    exponent = input_exponent.copy()
    subnormal_index = exponent == 0
    if np.any(subnormal_index):
        # Credit to Phil: phil@openai.com
        # subnormal repr: ((-1.0)**sign) * (2.0**(1 - exp_bias)) * (2^(m0) + 2^(m1) + ... + 2^(mn))
        # where m0, m1, ..., mn are the 1-bit of the mantissa
        # convert it to normal repr: ((-1.0)**sign) * (2.0**(1 + m0 - exp_bias)) * (1 + 2^(m1 - m0) + ... + 2^(mn - m0))
        bit_pos = np.zeros_like(input_bin)
        # Find the most significant bit of the mantissa in the significand
        for i in range(input_dtype.fp_mantissa_width):
            bit_index = ((significand >> i) & 0x01)
            # pos should be >= 1
            bit_pos[bit_index == 1] = input_dtype.fp_mantissa_width - i
        zero_significand_index = significand == 0
        exponent[subnormal_index] = 1 - bit_pos[subnormal_index]
        # 0 significand and subnormal should be treated as 0
        exponent[zero_significand_index & subnormal_index] = bias_input - bias_output
        significand[subnormal_index] = (significand[subnormal_index] << bit_pos[subnormal_index]) & (
            (1 << input_dtype.fp_mantissa_width) - 1)
    if input_dtype == tl.float8e4nv:
        magnitude = input_bin & ((1 << (input_dtype.primitive_bitwidth - 1)) - 1)
        input_nan = magnitude == (1 << (input_dtype.primitive_bitwidth - 1)) - 1
        input_inf = np.zeros(input_bin.shape, dtype=bool)
    elif input_dtype in (tl.float8e4b8, tl.float8e5b16):
        input_nan = input_bin == (1 << (input_dtype.primitive_bitwidth - 1))
        input_inf = np.zeros(input_bin.shape, dtype=bool)
    elif input_dtype == tl.float8e4b15:
        input_nan = np.zeros(input_bin.shape, dtype=bool)
        input_inf = np.zeros(input_bin.shape, dtype=bool)
    else:
        nonfinite_input = input_exponent == (1 << input_exponent_width) - 1
        input_nan = nonfinite_input & ((input_bin & ((1 << input_dtype.fp_mantissa_width) - 1)) != 0)
        input_inf = nonfinite_input & ((input_bin & ((1 << input_dtype.fp_mantissa_width) - 1)) == 0)
    sign_output = sign
    # Include the leading bit and align subnormal results before rounding.
    full_significand = significand | (1 << input_dtype.fp_mantissa_width)
    full_significand[(input_bin & ((1 << (input_dtype.primitive_bitwidth - 1)) - 1)) == 0] = 0
    output_exponent = exponent - bias_input + bias_output
    shift = input_dtype.fp_mantissa_width - output_dtype.fp_mantissa_width + np.maximum(1 - output_exponent, 0)
    # Larger right shifts necessarily round to zero; widening shifts left instead.
    right_shift = np.clip(shift, 0, input_dtype.fp_mantissa_width + 2)
    left_shift = np.maximum(-shift, 0)
    retained = (full_significand >> right_shift) << left_shift
    if rounding_mode == _ir.ROUNDING_MODE.RTNE:
        discarded = full_significand & ((1 << right_shift) - 1)
        halfway = 1 << (np.maximum(right_shift, 1) - 1)
        retained += (right_shift > 0) & ((discarded > halfway) | ((discarded == halfway) & ((retained & 1) != 0)))
    carry = retained >= (1 << (output_dtype.fp_mantissa_width + 1))
    retained >>= carry
    output_exponent = np.maximum(output_exponent, 1) + carry
    max_exponent = (1 << output_exponent_width) - 1
    exponent_output = np.minimum(output_exponent, max_exponent)
    exponent_output[retained < (1 << output_dtype.fp_mantissa_width)] = 0
    significand_output = retained & ((1 << output_dtype.fp_mantissa_width) - 1)
    if not output_dtype.is_fp8():
        nonfinite = input_nan | input_inf
        overflow = (output_exponent >= max_exponent) & ~nonfinite
        if rounding_mode == _ir.ROUNDING_MODE.RTNE:
            exponent_output[overflow] = max_exponent
            significand_output[overflow] = 0
        else:
            exponent_output[overflow] = max_exponent - 1
            significand_output[overflow] = (1 << output_dtype.fp_mantissa_width) - 1
        exponent_output[nonfinite] = max_exponent
        significand_output[input_inf] = 0
        # if the input was NaN but conversion erased all its mantissa bits,
        # set one bit so the output remains NaN.
        significand_output[input_nan] = 1 << (output_dtype.fp_mantissa_width - 1)
    if output_dtype in (tl.float8e4b8, tl.float8e5b16):
        # FNUZ formats have only unsigned zero; the sign bit alone encodes NaN.
        zero_output = (exponent_output == 0) & (significand_output == 0)
        if input_dtype in (tl.float8e4b8, tl.float8e5b16):
            zero_output &= input_bin != 0x80
        sign_output[zero_output] = 0
    output = (sign_output << (output_dtype.primitive_bitwidth - 1)) | (
        exponent_output << output_dtype.fp_mantissa_width) | significand_output
    return output.astype(output_unint_dtype).reshape(input.shape)


def _erf(x):
    # Numpy does not support erf
    return math.erf(x)


def _umulhi_64(a, b):
    # Numpy does not support 128-bit multiplication
    # So we have to implement it manually
    mask = (1 << 64) - 1
    return ((int(a) & mask) * (int(b) & mask)) >> 64


def _dot_scaled_scale_to_f32(scale_handle, compute_type):
    scale = scale_handle.data
    assert scale.dtype in (np.uint8, np.int8)
    bits = scale.view(np.uint8).astype(np.int32) << 23
    if compute_type == tl.bfloat16 and scale_handle.dtype.is_int():
        # E8M0 byte zero is 2^-127, which rounds to zero in FP16.
        bits = np.maximum(bits, 0x00400000)
    scale = bits.view(np.float32)
    if scale_handle.dtype.is_int():
        # FMA turns byte 255's infinity into NaN while preserving finite scales.
        scale = _interpreter.fma_fp32(scale, np.zeros_like(scale), scale)
    return scale


def _e2m1_to_f32(value):
    assert value.dtype == np.uint8

    low = value & np.uint8(0x0F)
    high = value >> np.uint8(4)

    unpacked_shape = value.shape[:-1] + (value.shape[-1] * 2, )
    unpacked_val = np.empty(unpacked_shape, dtype=np.uint8)
    unpacked_val[..., 0::2] = low
    unpacked_val[..., 1::2] = high

    # 0->0, 1->0.5, 2->1, 3->1.5, 4->2, 5->3, 6->4, 7->6 (from Onnx)
    positive_e2m1_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    abs_values = positive_e2m1_lut[(unpacked_val & np.uint8(0x07))]
    signs = (unpacked_val & np.uint8(0x08)) != 0
    return np.where(signs, -abs_values, abs_values)


def _mxfp_value_handle_to_float32(value_handle):
    if value_handle.dtype == tl.uint8:
        value_float = _e2m1_to_f32(value_handle.data)
    else:
        # Decode fp8 values through float16 first, then widen to float32.
        # This preserves the same intermediate rounding used by the reference
        # path, which is especially visible for float8e5m2.
        value_float = _convert_float(
            value_handle.data,
            value_handle.dtype,
            tl.float16,
            _ir.ROUNDING_MODE.RTNE,
        ).view(np.float16).astype(np.float32)

    # Handle inf/nan for e5m2/e4m3
    if value_handle.dtype == tl.float8e5:
        pos_inf_mask = value_handle.data == np.uint8(0x7C)
        value_float = np.where(pos_inf_mask, np.float32('inf'), value_float)

        neg_inf_mask = value_handle.data == np.uint8(0xFC)
        value_float = np.where(neg_inf_mask, -np.float32('inf'), value_float)

        nan_mask = np.logical_and((value_handle.data & np.uint8(0x7C)) == np.uint8(0x7C),
                                  (value_handle.data & np.uint8(3)) != np.uint8(0))
        value_float = np.where(nan_mask, np.float32('nan'), value_float)
    elif value_handle.dtype == tl.float8e4nv:
        nan_mask = value_handle.data & np.uint8(0x7F) == np.uint8(0x7F)
        value_float = np.where(nan_mask, np.float32('nan'), value_float)

    return value_float


def _unpack_e2m1(data, axis):
    # E2M1 stores two logical 4-bit values per byte; unpack on the physical
    # axis that carries the packed logical matrix dimension.
    data = np.moveaxis(data, axis, -1)
    unpacked = _e2m1_to_f32(data)
    return np.moveaxis(unpacked, -1, axis)


def _prepare_dot_scaled_operand(value_handle, scale_handle, format_enum, k_pack, compute_type, is_rhs):
    if format_enum == _ir.ScaleDotElemTypeTY.E2M1:
        if is_rhs:
            unpack_axis = -2 if k_pack else -1
        else:
            unpack_axis = -1 if k_pack else -2
        value = _unpack_e2m1(value_handle.data, unpack_axis)
    else:
        value = _mxfp_value_handle_to_float32(value_handle)

    if scale_handle is None:
        return value

    scale_factor = value.shape[-2 if is_rhs else -1] // scale_handle.data.shape[-1]
    scale = _dot_scaled_scale_to_f32(scale_handle, compute_type)
    scale = np.repeat(scale, scale_factor, axis=-1)

    if is_rhs:
        # rhs is in [K, N] layout, but rhs_scale is supplied as [N, K / group].
        scale = np.swapaxes(scale, -1, -2)

    return value * scale


np_erf_fp32 = np.vectorize(_erf, otypes=[np.float32])
np_erf_fp64 = np.vectorize(_erf, otypes=[np.float64])
np_umulhi_u64 = np.vectorize(_umulhi_64, otypes=[np.uint64])


class ExtraFunctions:

    @staticmethod
    def _convert_custom_types(input, dst_ty, fp_downcast_rounding, _semantic):
        return tl.tensor(_semantic.builder.create_fp_to_fp(input.handle, dst_ty, fp_downcast_rounding), dst_ty)


class InterpreterBuilder:
    ir_sem_to_interpreter_sem = {
        _ir.MEM_SEMANTIC.ACQUIRE: _interpreter.MEM_SEMANTIC.ACQUIRE,
        _ir.MEM_SEMANTIC.RELEASE: _interpreter.MEM_SEMANTIC.RELEASE,
        _ir.MEM_SEMANTIC.RELAXED: _interpreter.MEM_SEMANTIC.RELAXED,
        _ir.MEM_SEMANTIC.ACQUIRE_RELEASE: _interpreter.MEM_SEMANTIC.ACQUIRE_RELEASE,
    }

    ir_rmw_op_to_interpreter_rmw_op = {
        _ir.ATOMIC_OP.ADD: _interpreter.RMW_OP.ADD,
        _ir.ATOMIC_OP.FADD: _interpreter.RMW_OP.FADD,
        _ir.ATOMIC_OP.MIN: _interpreter.RMW_OP.MIN,
        _ir.ATOMIC_OP.UMIN: _interpreter.RMW_OP.UMIN,
        _ir.ATOMIC_OP.MAX: _interpreter.RMW_OP.MAX,
        _ir.ATOMIC_OP.UMAX: _interpreter.RMW_OP.UMAX,
        _ir.ATOMIC_OP.AND: _interpreter.RMW_OP.AND,
        _ir.ATOMIC_OP.OR: _interpreter.RMW_OP.OR,
        _ir.ATOMIC_OP.XOR: _interpreter.RMW_OP.XOR,
        _ir.ATOMIC_OP.XCHG: _interpreter.RMW_OP.XCHG,
    }

    def __init__(self) -> None:
        self.arch = None
        self.options = InterpreterOptions()
        self.codegen_fns = {}
        self.codegen_fns["convert_custom_types"] = ExtraFunctions._convert_custom_types
        self.codegen_fns["min_dot_size"] = lambda lhsType, rhsType: (1, 1, 1)

    def set_grid_idx(self, x, y, z):
        if not x < self.grid_dim[0]:
            raise ValueError("x >= grid_dim[0]")
        if not y < self.grid_dim[1]:
            raise ValueError("y >= grid_dim[1]")
        if not z < self.grid_dim[2]:
            raise ValueError("z >= grid_dim[2]")
        self.grid_idx = (x, y, z)

    def set_grid_dim(self, nx, ny, nz):
        self.grid_dim = (nx, ny, nz)

    # constants

    def get_half_ty(self):
        return tl.float16

    def get_bf16_ty(self):
        return tl.bfloat16

    def get_float_ty(self):
        return tl.float32

    def get_double_ty(self):
        return tl.float64

    def get_int1_ty(self):
        return tl.int1

    def get_int8_ty(self):
        return tl.int8

    def get_uint8_ty(self):
        return tl.uint8

    def get_int16_ty(self):
        return tl.int16

    def get_uint16_ty(self):
        return tl.uint16

    def get_int32_ty(self):
        return tl.int32

    def get_uint32_ty(self):
        return tl.uint32

    def get_int64_ty(self):
        return tl.int64

    def get_uint64_ty(self):
        return tl.uint64

    def get_fp8e4nv_ty(self):
        return tl.float8e4nv

    def get_fp8e4b15_ty(self):
        return tl.float8e4b15

    def get_fp8e4b8_ty(self):
        return tl.float8e4b8

    def get_fp8e5_ty(self):
        return tl.float8e5

    def get_fp8e5b16_ty(self):
        return tl.float8e5b16

    def get_ptr_ty(self, elt_ty, addr_space):
        return tl.pointer_type(elt_ty, addr_space)

    def get_block_ty(self, dtype, shape):
        return tl.block_type(dtype, shape)

    def get_int1(self, value):
        return TensorHandle(np.array([value], dtype=np.bool_), tl.int1)

    def get_uint8(self, value):
        return TensorHandle(_int_constant(value, np.uint8), tl.uint8)

    def get_int8(self, value):
        return TensorHandle(_int_constant(value, np.int8), tl.int8)

    def get_uint16(self, value):
        return TensorHandle(_int_constant(value, np.uint16), tl.uint16)

    def get_int16(self, value):
        return TensorHandle(_int_constant(value, np.int16), tl.int16)

    def get_uint32(self, value):
        return TensorHandle(_int_constant(value, np.uint32), tl.uint32)

    def get_int32(self, value):
        return TensorHandle(_int_constant(value, np.int32), tl.int32)

    def get_uint64(self, value):
        return TensorHandle(_int_constant(value, np.uint64), tl.uint64)

    def get_int64(self, value):
        return TensorHandle(_int_constant(value, np.int64), tl.int64)

    def get_fp16(self, value):
        return TensorHandle(np.array([value], dtype=np.float16), tl.float16)

    def get_bf16(self, value):
        return self.create_fp_trunc(self.get_fp64(value), tl.bfloat16)

    def get_fp32(self, value):
        return TensorHandle(np.array([value], dtype=np.float32), tl.float32)

    def get_fp64(self, value):
        return TensorHandle(np.array([value], dtype=np.float64), tl.float64)

    def get_null_value(self, type):
        return TensorHandle(np.array([0], dtype=_get_np_dtype(type)), type)

    # programming model
    def create_get_program_id(self, axis):
        if self.grid_idx is None:
            raise ValueError("grid_idx is None")
        return TensorHandle(np.array([self.grid_idx[axis]], dtype=np.int32), tl.int32)

    def create_get_num_programs(self, axis):
        return TensorHandle(np.array([self.grid_dim[axis]], dtype=np.int32), tl.int32)

    # memory ops
    def get_cache_policy(self, cache_modifier, eviction_policy):
        return None

    def create_load(self, ptr, cache_policy, is_volatile):
        mask = TensorHandle(np.ones_like(ptr.data, dtype=bool), tl.int1)
        other = None
        return self.create_masked_load(ptr, mask, other, cache_policy, is_volatile)

    def create_store(self, ptr, val, cache_policy):
        mask = TensorHandle(np.ones_like(ptr.data, dtype=bool), tl.int1)
        return self.create_masked_store(ptr, val, mask, cache_policy)

    def create_masked_load(self, ptrs, mask, other, cache_policy, is_volatile):
        dtype_tt = ptrs.get_element_ty()
        dtype_np = _get_np_dtype(dtype_tt)
        if other is None:
            other = TensorHandle(np.zeros_like(ptrs.data, dtype=dtype_np), dtype_tt)
        ret = _interpreter.load(ptrs.data, mask.data, other.data, dtype_np)
        return TensorHandle(ret, dtype_tt)

    def create_masked_store(self, ptrs, value, mask, cache_policy):
        return _interpreter.store(ptrs.data, value.data, mask.data)

    # casting ops
    def cast_impl(self, src, dst_type, rounding_mode=None):
        src_element_type = src.dtype.scalar
        dst_element_type = dst_type.scalar
        data = src.data
        dst_np_dtype = _get_np_dtype(dst_type)
        if src_element_type.is_floating() and np.issubdtype(data.dtype, np.integer) and dst_element_type.is_int():
            data = _convert_float(data, src_element_type, tl.float32, None).view(np.float32)
            src_element_type = tl.float32
        elif src_element_type.is_int() and dst_element_type.is_floating() and np.issubdtype(dst_np_dtype, np.integer):
            data = data.astype(np.float64)
            if src_element_type.int_bitwidth == 64:
                # int64 to fp8/bf16 is not exact, round to odd first
                magnitude = src.data.astype(np.uint64)
                if src_element_type.is_int_signed():
                    magnitude = np.where(src.data < 0, -magnitude, magnitude)
                shift = np.maximum(np.frexp(data)[1] - 53, 0).astype(np.uint64)
                significand = magnitude >> shift
                discarded = magnitude & ((np.uint64(1) << shift) - np.uint64(1))
                significand |= (discarded != 0).astype(np.uint64)
                data = np.copysign(np.ldexp(significand.astype(np.float64), shift.astype(np.int32)), data)
            src_element_type = tl.float64
            rounding_mode = _ir.ROUNDING_MODE.RTNE
        if src_element_type.is_floating() and dst_element_type.is_floating():
            data = _convert_float(data, src_element_type, dst_element_type, rounding_mode).view(dst_np_dtype)
        else:
            data = data.astype(dst_np_dtype)
        return TensorHandle(data, dst_element_type)

    create_si_to_fp = lambda self, src, dst_type: self.cast_impl(src, dst_type)
    create_ui_to_fp = lambda self, src, dst_type: self.cast_impl(src, dst_type)
    create_fp_to_si = lambda self, src, dst_type: self.cast_impl(src, dst_type)
    create_fp_to_ui = lambda self, src, dst_type: self.cast_impl(src, dst_type)
    create_fp_ext = lambda self, src, dst_type: self.cast_impl(src, dst_type)
    create_fp_trunc = lambda self, src, dst_type: self.cast_impl(src, dst_type, _ir.ROUNDING_MODE.RTNE)
    create_fp_to_fp = lambda self, src, dst_type, rounding_mode: self.cast_impl(src, dst_type, rounding_mode)
    create_int_cast = lambda self, src, dst_type, is_signed: self.cast_impl(src, dst_type)

    def create_bitcast(self, src, dst_type):
        return TensorHandle(src.data.view(_get_np_dtype(dst_type)), dst_type.scalar)

    # binary operators
    def binary_op(self, lhs, rhs, op, ret_type=None):
        tl_dtype = lhs.dtype.scalar if ret_type is None else ret_type

        if lhs.data.dtype == np.bool_ and rhs.data.dtype == np.bool_:
            # numpy uses logical/saturating semantics for bool arithmetic
            # (True + True == True) and rejects bool subtraction outright, but
            # Triton treats int1 as a 1-bit integer that wraps around like any
            # other integer type. Compute in a wider integer domain and
            # truncate back to one bit to match the GPU backend (issue #10919).
            output = (op(lhs.data.astype(np.int8), rhs.data.astype(np.int8)) & 1).astype(np.bool_)
        else:
            output = op(lhs.data, rhs.data)

        if not _validate_np_data_size(output, tl_dtype):
            output = output.astype(_get_np_dtype(tl_dtype))

        return TensorHandle(output, tl_dtype)

    def comparison_op(self, lhs, rhs, op):
        return self.binary_op(lhs, rhs, op, tl.int1)

    create_fadd = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.add)
    create_fmul = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.multiply)
    create_fdiv = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.divide)
    create_frem = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.fmod)
    create_fsub = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.subtract)
    create_fneg = lambda self, input: self.unary_op(input, np.negative)
    create_mul = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.multiply)
    create_precise_divf = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.divide)
    create_approx_divf = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.divide)
    create_sdiv = lambda self, lhs, rhs: self.create_idiv(lhs, rhs)
    create_udiv = lambda self, lhs, rhs: self.create_idiv(lhs, rhs)
    # LLVM has 'numpy.fmod', not 'numpy.remainder', semantics on integer remainders.
    create_srem = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.fmod)
    create_urem = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.fmod)
    create_add = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.add)
    create_sub = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.subtract)
    create_shl = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.left_shift)
    create_lshr = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.right_shift)
    create_minsi = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.minimum)
    create_minui = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.minimum)
    create_minimumf = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.minimum)
    create_minnumf = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.fmin)
    create_maxsi = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.maximum)
    create_maxui = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.maximum)
    create_maximumf = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.maximum)
    create_maxnumf = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.fmax)
    create_icmpSLE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.less_equal)
    create_icmpSLT = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.less)
    create_icmpSGE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.greater_equal)
    create_icmpSGT = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.greater)
    create_icmpULE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.less_equal)
    create_icmpULT = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.less)
    create_icmpUGE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.greater_equal)
    create_icmpUGT = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.greater)
    create_icmpEQ = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.equal)
    create_icmpNE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.not_equal)
    create_fcmpOLT = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.less)
    create_fcmpOGT = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.greater)
    create_fcmpOLE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.less_equal)
    create_fcmpOGE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.greater_equal)
    create_fcmpOEQ = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.equal)
    create_fcmpONE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.not_equal)
    create_fcmpULT = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.less)
    create_fcmpUGT = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.greater)
    create_fcmpULE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.less_equal)
    create_fcmpUGE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.greater_equal)
    create_fcmpUEQ = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.equal)
    create_fcmpUNE = lambda self, lhs, rhs: self.comparison_op(lhs, rhs, np.not_equal)
    create_and = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.bitwise_and)
    create_xor = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.bitwise_xor)
    create_or = lambda self, lhs, rhs: self.binary_op(lhs, rhs, np.bitwise_or)
    create_int_to_ptr = create_bitcast
    create_ptr_to_int = create_bitcast

    def create_idiv(self, lhs, rhs):
        # Triton has IEEE, not numpy/torch, semantics for %, and those carry
        # through to //, so we have to use a nonstandard expression to get a
        # reference result for //.
        return TensorHandle((lhs.data - np.fmod(lhs.data, rhs.data)) // rhs.data, lhs.dtype.scalar)

    def create_ashr(self, lhs, rhs):
        # Triton's rshift operator depends on the signedness of the left operand
        lhs_dtype = _get_signed_np_dtype(lhs.data.dtype)
        rhs_dtype = _get_signed_np_dtype(rhs.data.dtype)
        lhs_data = lhs.data.astype(lhs_dtype)
        rhs_data = rhs.data.astype(rhs_dtype)
        lhs = TensorHandle(lhs_data, lhs.dtype)
        rhs = TensorHandle(rhs_data, rhs.dtype)
        return self.binary_op(lhs, rhs, np.right_shift)

    def create_clmul(self, lhs, rhs):
        if lhs.dtype.scalar.is_int1():
            return self.binary_op(lhs, rhs, np.bitwise_and)
        dtype = lhs.data.dtype
        bits = dtype.itemsize * 8
        unsigned_dtype = getattr(np, f"uint{bits}")
        x = lhs.data.view(unsigned_dtype)
        y = rhs.data.view(unsigned_dtype)
        result = np.zeros_like(x)
        for bit in range(bits):
            result ^= np.where((y >> bit) & 1, x << bit, 0)
        return TensorHandle(result.view(dtype), lhs.dtype.scalar)

    def create_umulhi(self, lhs, rhs):
        # umulhi multiplies the operands as unsigned integers, so signed inputs
        # take part through their bit pattern: reinterpret them at their own
        # width before widening, and reinterpret the high half back at the end.
        dtype = lhs.data.dtype
        unsigned_dtype = getattr(np, f"uint{dtype.itemsize * 8}")
        if dtype == np.int64 or dtype == np.uint64:
            ret_data = np_umulhi_u64(lhs.data, rhs.data)
        else:
            compute_dtype = getattr(np, f"uint{dtype.itemsize * 8 * 2}")
            lhs_data = lhs.data.view(unsigned_dtype).astype(compute_dtype)
            rhs_data = rhs.data.view(unsigned_dtype).astype(compute_dtype)
            ret_data = np.multiply(lhs_data, rhs_data) >> (dtype.itemsize * 8)
            ret_data = ret_data.astype(unsigned_dtype)
        return TensorHandle(ret_data.view(dtype), lhs.dtype.scalar)

    # ternary functions
    def ternary_op(self, lhs, rhs, other, op):
        output = op(lhs.data, rhs.data, other.data)
        tl_dtype = other.dtype.scalar

        if not _validate_np_data_size(output, tl_dtype):
            output = output.astype(_get_np_dtype(tl_dtype))

        return TensorHandle(output, tl_dtype)

    def create_clampf(self, arg, lo, hi, propagate_nans):
        if propagate_nans == _ir.PROPAGATE_NAN.NONE:
            return self.binary_op(self.binary_op(arg, lo, np.fmax), hi, np.fmin)
        else:
            return self.ternary_op(arg, lo, hi, np.clip)

    create_select = lambda self, cond, lhs, rhs: self.ternary_op(cond, lhs, rhs, np.where)

    def create_fma(self, x, y, z, rounding_mode="rn"):
        # An fma rounds once, but multiplying and then adding rounds twice.
        # float64 intermediate rounding is safe for float16, but not float32.
        rounding = {"rn": 0, "rz": 1, "rd": 2, "ru": 3}[rounding_mode]
        dtype = z.data.dtype
        if dtype == np.float64:
            ret = _interpreter.fma_fp64(*np.broadcast_arrays(x.data, y.data, z.data), rounding)
        elif dtype == np.float32:
            ret = _interpreter.fma_fp32(*np.broadcast_arrays(x.data, y.data, z.data), rounding)
        else:
            assert rounding == 0, "directed fma rounding is only supported for fp32/fp64"
            product = np.multiply(x.data, y.data, dtype=np.float64)
            ret = np.add(product, z.data, dtype=np.float64).astype(dtype)
        return TensorHandle(ret, z.dtype.scalar)

    # unary functions
    def unary_op(self, arg, op):
        return TensorHandle(op(arg.data), arg.dtype.scalar)

    def create_fabs(self, arg):
        # Mask out the sign bit based on the primitive length
        dtype_tt = arg.dtype
        mask_bitwidth = dtype_tt.primitive_bitwidth - 1
        np_uint_dtype = getattr(np, f"uint{dtype_tt.primitive_bitwidth}")
        data = arg.data.view(np_uint_dtype)
        mask = (1 << mask_bitwidth) - 1
        ret = (data & mask).view(_get_np_dtype(dtype_tt))
        if dtype_tt in (tl.float8e4b8, tl.float8e5b16):
            # FNUZ encodes NaN as the sign bit alone.
            ret = np.where(data == 0x80, data, ret)
        return TensorHandle(ret, arg.dtype.scalar)

    create_cos = lambda self, arg: self.unary_op(arg, np.cos)
    create_exp = lambda self, arg: self.unary_op(arg, np.exp)
    create_exp2 = lambda self, arg: self.unary_op(arg, np.exp2)
    create_iabs = lambda self, arg: self.unary_op(arg, np.abs)
    create_floor = lambda self, arg: self.unary_op(arg, np.floor)
    create_ceil = lambda self, arg: self.unary_op(arg, np.ceil)
    create_log = lambda self, arg: self.unary_op(arg, np.log)
    create_log2 = lambda self, arg: self.unary_op(arg, np.log2)
    create_precise_sqrt = lambda self, arg: self.unary_op(arg, np.sqrt)
    create_sqrt = lambda self, arg: self.unary_op(arg, np.sqrt)
    create_sin = lambda self, arg: self.unary_op(arg, np.sin)

    def create_erf(self, arg):
        ret = np_erf_fp32(arg.data) if arg.data.dtype == np.float32 else np_erf_fp64(arg.data)
        return TensorHandle(ret, arg.dtype.scalar)

    def create_rsqrt(self, arg):
        return TensorHandle(1 / np.sqrt(arg.data), arg.dtype.scalar)

    # tensor operators
    create_reshape = lambda self, arg, shape: TensorHandle(arg.data.reshape(shape), arg.dtype.scalar)

    def create_trans(self, arg, perm):
        return TensorHandle(np.transpose(arg.data, perm), arg.dtype.scalar)

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        a_data = a.data
        b_data = b.data
        if (a.dtype.primitive_bitwidth == 8 and a.dtype.is_floating()) or \
           (b.dtype.primitive_bitwidth == 8 and b.dtype.is_floating()):
            a_data = _convert_float(a_data, a.dtype, tl.float16, None).view(np.float16)
            b_data = _convert_float(b_data, b.dtype, tl.float16, None).view(np.float16)
        return TensorHandle(np.matmul(a_data, b_data, dtype=d.data.dtype) + d.data, d.dtype.scalar)

    def create_make_range(self, ret_ty, start, stop):
        return TensorHandle(np.arange(start, stop, dtype=np.int32), tl.int32)

    def create_histogram(self, data, bins, mask):
        if mask is None:
            mask = TensorHandle(np.ones_like(data.data, dtype=bool), tl.int1)

        # By default np.histogram returns int64 dtype values
        # Docs specify that returned dtype is taken based on optional weights.dtype
        # This is fix for interpreter cases where for example int32 tensor is being passed
        # But unexpectedly int64 values are being returned causing
        # tl.store to write 8 bytes instead of 4 bytes which lead to silent data corruption
        dummy_weights = np.ones_like(data.data, dtype=np.int32)

        # np.histogram's last bin is a closed interval [bins - 1, bins], so a
        # value equal to `bins` would be counted there. The GPU drops every
        # out-of-range value, so exclude such elements like masked ones.
        valid = np.logical_and(mask.data, data.data < bins)

        # force all masked elements to zero
        data = np.where(valid, data.data, np.zeros_like(data.data))
        histogram = np.histogram(data, bins=bins, range=(0, bins), weights=dummy_weights)[0]
        # remove overcounted elements
        histogram[0] -= np.logical_not(valid).sum()
        return TensorHandle(histogram, tl.int32)

    def create_gather(self, src, indices, axis):
        return TensorHandle(np.take_along_axis(src.data, indices.data, axis=axis), src.dtype.scalar)

    # pointer arithmetic

    def create_addptr(self, ptr, offset):
        dtype_tt = ptr.get_element_ty()
        element_bitwidth = dtype_tt.primitive_bitwidth
        # int1's bitwidth is 1, but we need to use 8 for pointer arithmetic
        element_bytewidth = max(1, element_bitwidth // 8)
        return TensorHandle(ptr.data + element_bytewidth * offset.data.astype(np.uint64), ptr.dtype)

    def create_expand_dims(self, arg, axis):
        return TensorHandle(np.expand_dims(arg.data, axis), arg.dtype.scalar)

    def create_broadcast(self, arg, shape):
        return TensorHandle(np.broadcast_to(arg.data, shape), arg.dtype.scalar)

    def create_join(self, lhs, rhs):
        # Triton only supports joining two original tensors into a new one along the last axis
        return TensorHandle(np.stack([lhs.data, rhs.data], axis=-1), lhs.dtype.scalar)

    def create_split(self, val):
        # Triton only supports splitting the original tensor into two along the last axis
        return (TensorHandle(val.data[..., 0], val.dtype.scalar), TensorHandle(val.data[..., 1], val.dtype.scalar))

    def create_splat(self, ret_ty, arg):
        shape = ret_ty.shape
        if isinstance(arg.dtype, tl.block_type):
            return TensorHandle(np.full(shape, arg.data[0], dtype=_get_np_dtype(arg.dtype)), arg.dtype.scalar)
        else:  # scalar
            return TensorHandle(np.full(shape, arg.data, dtype=_get_np_dtype(arg.dtype)), arg.dtype.scalar)

    def create_unsplat(self, arg):
        return TensorHandle(np.full((1, ), arg.data[0], dtype=_get_np_dtype(arg.dtype)), arg.dtype.scalar)

    def create_atomic_cas(self, ptr, cmp, val, sem, scope):
        if sem not in self.ir_sem_to_interpreter_sem:
            raise ValueError(f"unsupported semantic {sem}")
        sem = self.ir_sem_to_interpreter_sem[sem]
        return TensorHandle(_interpreter.atomic_cas(ptr.data, cmp.data, val.data, sem), cmp.dtype.scalar)

    def create_atomic_load(self, ptr, mask, sem, scope):
        return self.create_masked_load(ptr, mask, None, None, True)

    def create_atomic_store(self, ptr, val, mask, sem, scope):
        return self.create_masked_store(ptr, val, mask, None)

    def create_atomic_poll(self, ptr, expected, timeout_ns, sem, scope):
        matched = np.zeros(ptr.data.shape, dtype=np.bool_)
        start_ns = time.perf_counter_ns() if timeout_ns is not None else None
        for index in np.ndindex(ptr.data.shape):
            element_ptr = TensorHandle(np.asarray(ptr.data[index]), ptr.dtype)
            while True:
                value = self.create_load(element_ptr, None, True)
                if value.data.item() == expected.data[index]:
                    matched[index] = True
                    break
                if timeout_ns is not None and time.perf_counter_ns() - start_ns >= timeout_ns.data.item():
                    break
        return TensorHandle(matched, tl.int1)

    def create_atomic_rmw(self, rmwOp, ptr, val, mask, sem, scope):
        if rmwOp not in self.ir_rmw_op_to_interpreter_rmw_op:
            raise ValueError(f"unsupported rmwOp {rmwOp}")
        if sem not in self.ir_sem_to_interpreter_sem:
            raise ValueError(f"unsupported semantic {sem}")
        rmwOp = self.ir_rmw_op_to_interpreter_rmw_op[rmwOp]
        sem = self.ir_sem_to_interpreter_sem[sem]
        return TensorHandle(_interpreter.atomic_rmw(rmwOp, ptr.data, val.data, mask.data, sem), val.dtype.scalar)

    def create_extern_elementwise(self, libName, libPath, symbol, argList, retType, isPure):
        raise NotImplementedError("extern_elementwise not supported in interpreter mode")

    def create_inline_asm(self, inlineAsm, constraints, values, type, isPure, pack):
        raise NotImplementedError("inline_asm not supported in interpreter mode")

    def create_print(self, prefix, hex, values, isSigned):
        # NOTE: the `isSigned` variable is not really used here; because Signness is already known
        # by `values` themselves in python interpreter, thus not really needed here;
        # it is only used for triton PrintOpToLLVM to correctly construct the format specifier.
        # Interpreter's device_print function has a different format than Triton's device_print
        msg = f"({self.grid_idx[0]}, {self.grid_idx[1]}, {self.grid_idx[2]})"
        if prefix:
            msg += f" {prefix}"
        if hex:

            def _to_hex(x):
                if isinstance(x, np.floating):
                    return float(x).hex()
                width = x.dtype.itemsize * 2
                return f"0x{int(x):0{width}x}"

            np.set_printoptions(formatter={'all': _to_hex})
        for value in values:
            print(msg + f" {value.data}")
        if hex:
            np.set_printoptions(formatter=None)

    def create_assert(self, condition, message):
        # Interpreter's device_assert function has a different format than Triton's device_assert
        assert condition, f"{message}"

    def create_assume(self, condition):
        assert condition, "Assume failed"

    def create_barrier(self):
        # Triton's barrier applies to each program in a grid, so it's a no-op in the interpreter
        pass

    def create_tensor_descriptor_type(self, block_type, is_signed, fp6_format=None):
        elem_ty = block_type.element_ty
        if elem_ty.is_int() and elem_ty.is_int_signed() != is_signed:
            block_type = block_type.with_element_ty(tl.core.get_int_dtype(elem_ty.primitive_bitwidth, is_signed))
        return tl.core.tensor_descriptor_base_type(block_type, fp6_format)

    def create_make_tensor_descriptor(self, *args, **kwargs):
        if args and isinstance(args[0], tl.core.tensor_descriptor_base_type):
            desc_ty, base, shape, strides, *padding = args
            desc = TensorDescHandle(base, shape, strides, desc_ty.block_type.shape, *padding, **kwargs)
        else:
            desc = self._make_tensor_descriptor_from_shape(*args, **kwargs)
        desc.validate()
        return desc

    def _make_tensor_descriptor_from_shape(self, base: TensorHandle, shape: List[TensorHandle],
                                           strides: List[TensorHandle], tensor_shape: List[int], is_signed: bool,
                                           padding: str = "zero"):
        return TensorDescHandle(base, shape, strides, tensor_shape, padding)

    def create_descriptor_load(self, desc: TensorDescHandle, indices: List[TensorHandle], cache_policy):
        ptrs, mask = desc.materialize_pointers(indices)
        dtype_tt = ptrs.get_element_ty()
        dtype_np = _get_np_dtype(dtype_tt)
        padding = desc.padding
        if padding == _ir.PADDING_OPTION.PAD_ZERO:
            other = TensorHandle(np.zeros_like(ptrs.data, dtype=dtype_np), dtype_tt)
        elif padding == _ir.PADDING_OPTION.PAD_NAN:
            other = TensorHandle(np.full_like(ptrs.data, float('nan'), dtype=dtype_np), dtype_tt)
        else:
            raise ValueError(f"unsupported padding {padding}")
        result = self.create_masked_load(ptrs, mask, other, cache_policy=cache_policy, is_volatile=False)
        if desc.round_f32_to_tf32 and dtype_tt == tl.float32:
            result = TensorHandle(_round_f32_to_tf32(result.data), dtype_tt)
        return result

    def create_descriptor_store(self, desc: TensorDescHandle, value: TensorHandle, indices: List[TensorHandle]):
        ptrs, mask = desc.materialize_pointers(indices)
        return self.create_masked_store(ptrs, value, mask, None)

    def create_descriptor_gather(self, desc: TensorDescHandle, x_offsets: TensorHandle, y_offset: TensorHandle, type):
        dtype = desc.base.dtype.element_ty
        np_dtype = _get_np_dtype(dtype)
        result = np.zeros([x_offsets.data.shape[0], desc.block_shape[-1]], dtype=np_dtype)
        cache_policy = None
        for i, x_offset in enumerate(x_offsets.data):
            indices = [TensorHandle(x_offset, tl.int32), y_offset]
            result[i, :] = self.create_descriptor_load(desc, indices, cache_policy).data
        return TensorHandle(result, dtype)

    def create_descriptor_scatter(self, desc: TensorDescHandle, value: TensorHandle, x_offsets: TensorHandle,
                                  y_offset: TensorHandle):
        for i, x_offset in enumerate(x_offsets.data):
            slice = TensorHandle(value.data[i], value.dtype)
            indices = [TensorHandle(x_offset, tl.int32), y_offset]
            self.create_descriptor_store(desc, slice, indices)

    def get_all_ones_value(self, type):
        np_type = _get_np_dtype(type)
        if np.issubdtype(np_type, np.unsignedinteger):
            return TensorHandle(np.full(1, np.iinfo(np_type).max, dtype=np_type), type.scalar)
        elif np.issubdtype(np_type, np.signedinteger):
            return TensorHandle(np.full(1, -1, dtype=np_type), type.scalar)
        elif np_type == np.bool_:
            return TensorHandle(np.full(1, True, dtype=np_type), type.scalar)
        else:
            raise TypeError(f"unsupported type {type}")

    def create_dot_scaled(self, lhs: TensorHandle, lhs_scale_handle: Optional[TensorHandle],
                          lhs_format_enum: _ir.ScaleDotElemTypeTY, rhs: TensorHandle,
                          rhs_scale_handle: Optional[TensorHandle], rhs_format_enum: _ir.ScaleDotElemTypeTY,
                          fast_math: bool, lhs_k_pack: bool, rhs_k_pack: bool,
                          acc_handle: TensorHandle) -> TensorHandle:
        compute_type = tl.float16 if _ir.ScaleDotElemTypeTY.FP16 in (lhs_format_enum, rhs_format_enum) else tl.bfloat16
        lhs_data = _prepare_dot_scaled_operand(lhs, lhs_scale_handle, lhs_format_enum, lhs_k_pack, compute_type,
                                               is_rhs=False)
        rhs_data = _prepare_dot_scaled_operand(rhs, rhs_scale_handle, rhs_format_enum, rhs_k_pack, compute_type,
                                               is_rhs=True)

        result = np.matmul(lhs_data, rhs_data) + acc_handle.data
        return TensorHandle(result, tl.float32)


_MISSING = object()
interpreter_builder = InterpreterBuilder()
interpreter_semantic: TritonSemantic = TritonSemantic(interpreter_builder)


class _LangPatchScope:
    """Tracks patched attributes so they can be restored."""

    def __init__(self) -> None:
        self._changes: list[tuple[object, str, object]] = []

    def set_attr(self, obj: object, name: str, value: object) -> None:
        original = getattr(obj, name, _MISSING)
        self._changes.append((obj, name, original))
        setattr(obj, name, value)

    def restore(self) -> None:
        while self._changes:
            obj, name, original = self._changes.pop()
            if original is _MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, original)


def _patch_attr(obj, name, member, builder, scope: _LangPatchScope):
    new_member = lambda *args, member=member, **kwargs: (member(*args, **
                                                                {k: v
                                                                 for k, v in kwargs.items()
                                                                 if k != "_semantic"}, _semantic=interpreter_semantic))
    scope.set_attr(obj, name, new_member)


def _patch_builtin(pkg, builder, scope: _LangPatchScope):
    for name, member in inspect.getmembers(pkg):
        if tl.core.is_builtin(member):
            _patch_attr(pkg, name, member, builder, scope)


def _patch_lang_tensor(tensor, scope: _LangPatchScope):

    def _get_bool(self):
        data = self.handle.data
        # in triton, only scalars can be converted to booleans
        # here we need this hack because all scalars are tensors
        return bool(data) if data.size == 1 else True

    def _get_transpose(self):
        handle = TensorHandle(np.transpose(self.handle.data), self.handle.dtype)
        block_shape = list(self.type.shape)
        block_shape[-1], block_shape[-2] = block_shape[-2], block_shape[-1]
        res_ty = tl.core.block_type(self.dtype, block_shape)
        return tl.core.tensor(handle, res_ty)

    scope.set_attr(tensor, "__index__", lambda self: int(self.handle.data.squeeze()))
    scope.set_attr(tensor, "__bool__", lambda self: _get_bool(self))
    scope.set_attr(tensor, "__repr__", lambda self: repr(self.handle.data))
    scope.set_attr(tensor, "__str__", lambda self: str(self.handle.data))
    scope.set_attr(tensor, "T", property(_get_transpose))


class ReduceScanOpInterface:

    def __init__(self, axis, combine_fn):
        self.axis = axis
        self.combine_fn = combine_fn

    def check_axis(self, shape, axis):
        axis = tl.core._unwrap_if_constexpr(axis)
        if axis is not None:
            self.axis = tl.core._wrap_axis(axis, len(shape))

    def check_tensor(self, input):
        for arg in input:
            if not isinstance(arg, tl.core.tensor):
                raise ValueError(f"input must be a tensor, got {type(arg)}")
            self.check_axis(arg.shape, self.axis)

    def to_tensor(self, ret, dtype):
        np_dtype = _get_np_dtype(dtype)
        if hasattr(ret, "shape") and ret.shape:
            ret = ret.astype(np_dtype)
            ret_type = tl.block_type(dtype, list(ret.shape))
        else:
            # Match the shaped path above. NumPy 2 rejects out-of-range Python
            # integers in array(..., dtype=...), while astype narrows instead.
            ret = np.array([ret]).astype(np_dtype)
            ret_type = dtype
        return tl.core.tensor(TensorHandle(ret, dtype.scalar), ret_type)

    def apply_impl(self, input):
        raise NotImplementedError("apply_impl must be implemented by subclasses")

    def apply(self, input):
        if not isinstance(input, tuple):
            return self.apply((input, ))[0]
        self.check_tensor(input)
        ret = self.apply_impl(input)
        return tuple(ret) if isinstance(ret, (list, tuple)) else (ret, )


class ReduceOps(ReduceScanOpInterface):

    def __init__(self, axis, combine_fn, keep_dims):
        super().__init__(axis, combine_fn)
        self.keep_dims = keep_dims

    def unravel(self, input, axis):
        if axis is not None:
            return input, axis
        return tuple(self.to_tensor(data.handle.data.flatten(), data.dtype) for data in input), 0

    def generic_reduce(self, input):
        original_axis = self.axis
        original_ndim = len(input[0].handle.data.shape)
        input, axis = self.unravel(input, self.axis)
        input_data = []
        output_data = []
        input_shape = input[0].handle.data.shape
        output_shape = input_shape[0:axis] + input_shape[axis + 1:]
        for arg in input:
            input_data.append(arg.handle.data)
            output_data.append(np.zeros(output_shape, dtype=arg.handle.data.dtype))
        # Reduce on axis
        for i in range(input_data[0].size):
            # Recover input_index from i using input_shape
            input_index = np.unravel_index(i, input_shape)
            output_index = input_index[0:axis] + input_index[axis + 1:]
            input_tuple = tuple(self.to_tensor(d[input_index], input[ii].dtype) for ii, d in enumerate(input_data))
            if input_index[axis] == 0:
                # First element
                for j in range(len(output_data)):
                    output_data[j][output_index] = input_tuple[j].handle.data.item()
            else:
                acc_tuple = tuple(self.to_tensor(o[output_index], input[oi].dtype) for oi, o in enumerate(output_data))
                combine_fn_ret = self.combine_fn.fn(*acc_tuple, *input_tuple)
                acc_tuple = (combine_fn_ret, ) if not isinstance(combine_fn_ret, tuple) else combine_fn_ret
                for j in range(len(output_data)):
                    output_data[j][output_index] = acc_tuple[j].handle.data.item() if isinstance(
                        acc_tuple[j], tl.core.tensor) else acc_tuple[j]
        # Pack output
        ret = []
        for i, data in enumerate(output_data):
            if self.keep_dims:
                if original_axis is not None:
                    data = np.expand_dims(data, axis)
                else:
                    for _ in range(original_ndim):
                        data = np.expand_dims(data, 0)

            elif original_axis is None:
                # Take a scalar
                data = data.item()
            ret.append(self.to_tensor(data, input[i].dtype))
        return ret

    def min_max(self, input, reduce_op):
        return self.to_tensor(reduce_op(input.handle.data, axis=self.axis, keepdims=self.keep_dims), input.dtype)

    def sum(self, input):
        return self.to_tensor(np.sum(input.handle.data, axis=self.axis, keepdims=self.keep_dims), input.dtype)

    def apply_impl(self, input):
        if self.combine_fn is tl.standard._elementwise_max_ignore_nan:
            return self.min_max(input[0], np.nanmax)
        elif self.combine_fn is tl.standard._elementwise_min_ignore_nan:
            return self.min_max(input[0], np.nanmin)
        elif self.combine_fn is tl.standard._elementwise_max_propagate_nan:
            return self.min_max(input[0], np.max)
        elif self.combine_fn is tl.standard._elementwise_min_propagate_nan:
            return self.min_max(input[0], np.min)
        elif self.combine_fn is tl.standard._sum_combine:
            return self.sum(input[0])
        else:
            # Fall back to the slow mode
            return self.generic_reduce(input)


class ScanOps(ReduceScanOpInterface):

    def __init__(self, axis, combine_fn, reverse):
        super().__init__(axis, combine_fn)
        self.reverse = reverse

    def cumsum(self, input):
        return [self.to_tensor(np.cumsum(input.handle.data, axis=self.axis), dtype=input.dtype)]

    def cumprod(self, input):
        return [self.to_tensor(np.cumprod(input.handle.data, axis=self.axis), dtype=input.dtype)]

    def generic_scan(self, input):
        input_data = []
        output_data = []
        shape = input[0].handle.data.shape
        for arg in input:
            input_data.append(arg.handle.data)
            output_data.append(np.zeros(shape, dtype=arg.handle.data.dtype))
        # Scan on axis
        for i in range(input_data[0].size):
            # Recover index from i using shape
            index = np.unravel_index(i, shape)
            data = tuple(self.to_tensor(d[index], input[ii].dtype) for ii, d in enumerate(input_data))
            if index[self.axis] == 0:
                # First element
                for j in range(len(output_data)):
                    output_data[j][index] = data[j].handle.data.item()
            else:
                prev_index = tuple(index[i] - 1 if i == self.axis else index[i] for i in range(len(index)))
                acc_tuple = tuple(self.to_tensor(o[prev_index], input[oi].dtype) for oi, o in enumerate(output_data))
                combine_fn_ret = self.combine_fn.fn(*acc_tuple, *data)
                acc_tuple = (combine_fn_ret, ) if not isinstance(combine_fn_ret, tuple) else combine_fn_ret
                for j in range(len(output_data)):
                    output_data[j][index] = acc_tuple[j].handle.data.item() if isinstance(
                        acc_tuple[j], tl.core.tensor) else acc_tuple[j]
        # Pack output
        ret = []
        for i, data in enumerate(output_data):
            ret.append(self.to_tensor(data, input[i].dtype))
        return ret

    def apply_impl(self, input):
        new_input = []
        if self.reverse:
            for arg in input:
                new_input.append(
                    self.to_tensor(np.ascontiguousarray(np.flip(arg.handle.data, axis=self.axis)), arg.dtype))
        else:
            new_input = input
        if self.combine_fn == tl.standard._sum_combine:
            ret = self.cumsum(new_input[0])
        elif self.combine_fn == tl.standard._prod_combine:
            ret = self.cumprod(new_input[0])
        else:
            # Fall back to the slow mode
            ret = self.generic_scan(new_input)
        if self.reverse:
            for arg in ret:
                arg.handle.data = np.ascontiguousarray(np.flip(arg.handle.data, axis=self.axis))
        return ret


def _patch_reduce_scan(scope: _LangPatchScope):
    # Because interpreter doesn't support region_builder_fn, we cannot patch the builder
    # to use the new reduce and scan functions.
    # Instead, we need to patch reduce and reduce functions in tl and tl.core
    def _new_reduce(input, axis, combine_fn, keep_dims=False, **kwargs):
        return ReduceOps(axis, combine_fn, keep_dims).apply(input)

    def _new_scan(input, axis, combine_fn, reverse=False, **kwargs):
        return ScanOps(axis, combine_fn, reverse).apply(input)

    scope.set_attr(tl, "reduce", _new_reduce)
    scope.set_attr(tl, "associative_scan", _new_scan)
    scope.set_attr(tl.core, "reduce", _new_reduce)
    scope.set_attr(tl.core, "associative_scan", _new_scan)


def _patch_lang_core(lang, scope: _LangPatchScope):

    def _new_to_ir(self, builder):
        # We need to specify signedness for integer types in the numpy mode
        if self.name == 'void':
            return builder.get_void_ty()
        elif self.name == 'int1':
            return builder.get_int1_ty()
        elif self.name == 'int8':
            return builder.get_int8_ty()
        elif self.name == 'uint8':
            return builder.get_uint8_ty()
        elif self.name == 'int16':
            return builder.get_int16_ty()
        elif self.name == 'uint16':
            return builder.get_uint16_ty()
        elif self.name == 'int32':
            return builder.get_int32_ty()
        elif self.name == 'uint32':
            return builder.get_uint32_ty()
        elif self.name == 'int64':
            return builder.get_int64_ty()
        elif self.name == 'uint64':
            return builder.get_uint64_ty()
        elif self.name == 'fp8e5':
            return builder.get_fp8e5_ty()
        elif self.name == 'fp8e4nv':
            return builder.get_fp8e4nv_ty()
        elif self.name == 'fp8e4b15':
            return builder.get_fp8e4b15_ty()
        elif self.name == 'fp8e5b16':
            return builder.get_fp8e5b16_ty()
        elif self.name == 'fp8e4b8':
            return builder.get_fp8e4b8_ty()
        elif self.name == 'fp16':
            return builder.get_half_ty()
        elif self.name == 'bf16':
            return builder.get_bf16_ty()
        elif self.name == 'fp32':
            return builder.get_float_ty()
        elif self.name == 'fp64':
            return builder.get_double_ty()
        raise ValueError(f'fail to convert {self} to ir type')

    # can't just map lang.static_range to `range`, because `tl.static_range`
    # can get `step` passed by keyword
    def _new_range(arg1, arg2=None, step=None, **kwargs):
        if step is None:
            step = 1
        if arg2 is None:
            start, end = 0, arg1
        else:
            start, end = arg1, arg2
        return range(start, end, step)

    def _new_static_assert(cond, msg=""):
        assert cond, msg

    def _set_attr(input, values, name):
        # skip non tensor types. This may happen for induction variables.
        if not isinstance(input, tl.tensor):
            return input
        # Unwrap constexpr
        values = [values] if not isinstance(values, (list, tuple)) else values
        values = [v.value if isinstance(v, tl.constexpr) else v for v in values]
        if len(values) != max(1, len(input.shape)):
            raise ValueError(f"len(values) != len(input.shape) for {name}")
        input.handle.set_attr(name, values)
        return input

    scope.set_attr(lang, "range", _new_range)
    scope.set_attr(lang, "static_range", _new_range)
    scope.set_attr(lang.condition, "__bool__", lambda self: bool(self.condition))
    scope.set_attr(lang, "static_assert", _new_static_assert)
    scope.set_attr(lang, "static_print", print)
    scope.set_attr(lang.dtype, "to_ir", _new_to_ir)
    scope.set_attr(lang, "multiple_of", partial(_set_attr, name="tt.divisibility"))
    scope.set_attr(lang, "max_contiguous", partial(_set_attr, name="tt.contiguity"))
    scope.set_attr(lang, "max_constancy", partial(_set_attr, name="tt.constancy"))

    _patch_reduce_scan(scope)


def _patch_lang(fn):
    scope = _LangPatchScope()
    langs = [value for _, value in fn.__globals__.items() if inspect.ismodule(value) and value in [tl, tl.core]]
    if not langs or "tl" not in fn.__globals__:
        langs.append(tl)
    for lang in langs:
        _patch_builtin(lang, interpreter_builder, scope)
        _patch_builtin(lang.tensor, interpreter_builder, scope)
        if lang == tl:
            _patch_builtin(lang.math, interpreter_builder, scope)
            _patch_builtin(lang.fpsan, interpreter_builder, scope)
        _patch_lang_tensor(lang.tensor, scope)
        _patch_lang_core(lang, scope)
    _patch_builtin(tl.core.tensor_descriptor_base, interpreter_builder, scope)
    return scope


# TODO: wrap everything in triton tensors
def _implicit_cvt(arg, annotation=None):
    if isinstance(arg, bool):
        handle = TensorHandle(np.array([arg], dtype=np.bool_), tl.int1)
        return tl.tensor(handle, tl.int1)
    if isinstance(arg, int):
        ty = tl.str_to_ty(triton.runtime.jit.mangle_type(arg), None)
        dtype = np.int32
        if -2**31 <= arg < 2**31:
            dtype = np.int32
        elif 2**31 <= arg < 2**32:
            dtype = np.uint32
        elif -2**63 <= arg < 2**63:
            dtype = np.int64
        elif 2**63 <= arg < 2**64:
            dtype = np.uint64
        else:
            raise ValueError(f"Unsupported integer value {arg}")
        handle = TensorHandle(np.array([arg], dtype=dtype), ty)
        return tl.tensor(handle, ty)
    if isinstance(arg, float):
        ty_name = annotation if annotation in ("fp16", "bf16", "fp32", "fp64") else "fp32"
        if ty_name == "bf16":
            # As the launchers' extractBF16 does: round to fp32, then keep its upper 16 bits.
            bits = np.array([arg], dtype=np.float32).view(np.uint32) >> 16
            handle = TensorHandle(bits.astype(np.uint16), tl.bfloat16)
        else:
            handle = getattr(interpreter_builder, f"get_{ty_name}")(arg)
        return tl.tensor(handle, tl.str_to_ty(ty_name, None))
    if hasattr(arg, "data_ptr"):
        ty = tl.str_to_ty(triton.runtime.jit.mangle_type(arg), None)
        handle = TensorHandle(np.array([arg.data_ptr()], dtype=np.uint64), ty)
        return tl.tensor(handle, ty)
    elif isinstance(arg, tuple):
        return _tuple_create(arg, map(_implicit_cvt, arg))
    elif isinstance(arg, TensorDescriptor):
        strides = [_implicit_cvt(s) for s in arg.strides]
        assert arg.strides[-1] == 1
        strides[-1] = tl.constexpr(1)
        desc = interpreter_semantic.make_tensor_descriptor(base=_implicit_cvt(arg.base),
                                                           shape=[_implicit_cvt(s) for s in arg.shape], strides=strides,
                                                           block_shape=[tl.constexpr(b) for b in arg.block_shape],
                                                           padding_option=arg.padding, fp6_format=arg.fp6_format)
        desc.handle.round_f32_to_tf32 = arg.round_f32_to_tf32
        return desc
    return arg


def _unwrap_tensor(t):
    if isinstance(t, triton.runtime.jit.TensorWrapper):
        return t.base
    return t


def _rewrap_tensor(t, original_tensor):
    if isinstance(original_tensor, triton.runtime.jit.TensorWrapper):
        return triton.runtime.jit.TensorWrapper(t, original_tensor.dtype)
    return t


class GridExecutor:

    def __init__(self, fn, arg_names, grid, pre_run_hooks=[]):
        from .jit import _normalize_ty  # TODO: modularize

        self.fn = fn
        self.arg_names = arg_names
        self.grid = grid
        self.pre_run_hooks = pre_run_hooks
        self.annotations = {name: _normalize_ty(ty) for name, ty in inspect.get_annotations(fn).items()}
        self.constexprs = [name for name in arg_names if self.annotations.get(name) == "constexpr"]

    def _init_args_hst(self, args_dev, kwargs):
        storages = {}

        def _to_cpu(arg):
            if isinstance(arg, tuple):
                return _tuple_create(arg, map(_to_cpu, arg))
            elif isinstance(arg, TensorDescriptor):
                return TensorDescriptor(
                    _to_cpu(arg.base),
                    arg.shape,
                    arg.strides,
                    arg.block_shape,
                    arg.padding,
                    arg.round_f32_to_tf32,
                    arg.fp6_format,
                )
            elif not hasattr(arg, "data_ptr"):
                return arg

            unwrapped_arg = _unwrap_tensor(arg)
            if unwrapped_arg.untyped_storage().data_ptr() not in storages:
                storage = unwrapped_arg.untyped_storage()
                storages[storage.data_ptr()] = storage.cpu()

            storage = storages[unwrapped_arg.untyped_storage().data_ptr()]
            cpu_arg = unwrapped_arg.new_empty(0, device='cpu')
            cpu_arg.set_(storage, unwrapped_arg.storage_offset(), unwrapped_arg.size(), unwrapped_arg.stride())
            cpu_arg = _rewrap_tensor(cpu_arg, original_tensor=arg)
            return cpu_arg

        args_hst = [_to_cpu(arg) for arg in args_dev]

        # Process keyword arguments
        kwargs_hst = {}
        for key, value in kwargs.items():
            kwargs_hst[key] = _to_cpu(value)
        return args_hst, kwargs_hst

    def _restore_args_dev(self, args_dev, args_hst, kwargs, kwargs_hst):
        storages = {}

        def _from_cpu(arg_dev, arg_hst):
            if hasattr(arg_dev, "data_ptr"):
                # No need to rewrap because this just modifies internal
                arg_dev, arg_hst = _unwrap_tensor(arg_dev), _unwrap_tensor(arg_hst)
                storages[arg_dev.untyped_storage().data_ptr()] = (arg_dev.untyped_storage(), arg_hst.untyped_storage())
            elif isinstance(arg_dev, tuple):
                for (arg_dev, arg_hst) in zip(arg_dev, arg_hst):
                    _from_cpu(arg_dev, arg_hst)
            elif isinstance(arg_dev, TensorDescriptor):
                _from_cpu(arg_dev.base, arg_hst.base)

        for arg_dev, arg_hst in zip(args_dev, args_hst):
            _from_cpu(arg_dev, arg_hst)

        # Restore keyword arguments
        for key, kwarg_dev in kwargs.items():
            kwarg_hst = kwargs_hst[key]
            _from_cpu(kwarg_dev, kwarg_hst)

        for (arg_dev, arg_hst) in storages.values():
            arg_dev.copy_(arg_hst)

    def __call__(self, *args_dev, **kwargs):
        # Removes not used reserved keywords from kwargs
        # Triton doesn't support variable positional or variable keyword arguments
        # Keep both positional-or-keyword and keyword-only arguments.
        argspec = inspect.getfullargspec(self.fn)
        kwargs = {k: v for k, v in kwargs.items() if k in argspec.args or k in argspec.kwonlyargs}
        # copy arguments to the host
        args_hst, kwargs_hst = self._init_args_hst(args_dev, kwargs)
        # run pre-run hooks
        for hook in self.pre_run_hooks:
            hook(*args_hst, **kwargs_hst)
        # Callable grids inspect the original launch arguments and tensor metadata.
        if callable(self.grid):
            grid = self.grid(inspect.getcallargs(self.fn, *args_dev, **kwargs))
        else:
            grid = self.grid
        # remaps core language functions to interpreted ones
        patch_scope = _patch_lang(self.fn)
        try:
            # we need to copy arguments to the host for the interpreter
            # implicitly convert tensor arguments to their base pointers
            args = inspect.getcallargs(self.fn, *args_hst, **kwargs_hst)
            args = {
                name: arg if name in self.constexprs else _implicit_cvt(arg, self.annotations.get(name))
                for name, arg in args.items()
            }
            # iterate through grid
            assert len(grid) <= 3, "grid must have at most 3 dimensions"
            grid = grid + (1, ) * (3 - len(grid))
            interpreter_builder.set_grid_dim(*grid)
            try:
                for x in range(grid[0]):
                    for y in range(grid[1]):
                        for z in range(grid[2]):
                            interpreter_builder.set_grid_idx(x, y, z)
                            self.fn(**args)
            except Exception as e:
                if triton.knobs.compilation.front_end_debugging:
                    raise
                raise InterpreterError(repr(e)) from e
        finally:
            patch_scope.restore()
        # copy arguments back to propagate side-effects
        self._restore_args_dev(args_dev, args_hst, kwargs, kwargs_hst)


class _InterpreterComparison:
    """Adapt native Python comparison chaining to Triton's tensor semantics."""

    def __init__(self, value, comparison=None):
        self.value = value
        self.comparison = comparison
        self.result = None
        self.tensor_results = []

    def __lt__(self, rhs):
        # Python reuses the right operand for the next comparison. Carry the
        # accumulated results with it, delegating to the original operator.
        rhs.result = rhs.comparison(self.value, rhs.value)
        rhs.tensor_results = self.tensor_results
        if isinstance(rhs.result, tl.tensor):
            rhs.tensor_results.append(rhs.result)
        return rhs

    def __bool__(self):
        # Only compile-time false comparisons short-circuit the native chain.
        return isinstance(self.result, tl.tensor) or bool(self.result)

    def get_result(self):
        if not self or not self.tensor_results:
            return self.result
        result = self.tensor_results[-1]
        for value in reversed(self.tensor_results[:-1]):
            result = value.logical_and(result)
        return result


class ASTTransformer(ast.NodeTransformer):
    helper_scope = "<interpreter helpers>"

    @staticmethod
    def _helper(name):
        # Keep generated references separate from captured names.
        return ast.Subscript(value=ast.Name(id=ASTTransformer.helper_scope, ctx=ast.Load()), slice=ast.Constant(name),
                             ctx=ast.Load())

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if len(node.ops) == 1:
            return node

        def wrap_operand(value, op=None):
            args = [value]
            if op is not None:
                parameters = ast.arguments(posonlyargs=[], args=[ast.arg(arg="lhs"),
                                                                 ast.arg(arg="rhs")], kwonlyargs=[], kw_defaults=[],
                                           defaults=[])
                comparison = ast.Compare(left=ast.Name(id="lhs", ctx=ast.Load()), ops=[op],
                                         comparators=[ast.Name(id="rhs", ctx=ast.Load())])
                args.append(ast.Lambda(args=parameters, body=comparison))
            return ast.Call(func=self._helper("_InterpreterComparison"), args=args, keywords=[])

        # Keep operand expressions in their original scope so assignment
        # expressions still bind there. Python's native chain evaluates each
        # operand once and uses the wrappers' truthiness to short-circuit.
        chain = ast.Compare(left=wrap_operand(node.left), ops=[ast.Lt() for _ in node.ops],
                            comparators=[wrap_operand(value, op) for op, value in zip(node.ops, node.comparators)])
        return ast.copy_location(
            ast.Call(func=ast.Attribute(value=chain, attr="get_result", ctx=ast.Load()), args=[], keywords=[]), node)

    def visit_Assign(self, node):
        names = []
        for target in node.targets:
            names += [self.visit(target)]
        if len(names) > 1:
            raise ValueError("Multiple assignments are not supported")
        # Modify the assignment x = value to
        # interpreter_semantic.to_tensor(value, False)
        node.value = ast.Call(
            func=ast.Attribute(value=self._helper("interpreter_semantic"), attr="to_tensor", ctx=ast.Load()),
            args=[self.visit(node.value), ast.Constant(value=False)], keywords=[])
        return node


class FunctionRewriter:
    ast_transformer = ASTTransformer()

    def __init__(self, fn, **kwargs):
        self.fn = fn
        self.kwargs = kwargs
        self.filename: str = ""
        # Absolute line number in the file
        self.def_file_lineno: int = 0

    def rewrite_ast(self):
        # If exception is raise, it means the function does not have source code available,
        # e.g., dynamically generated functions, we cannot rewrite it so just return the original function
        try:
            lines, _ = inspect.getsourcelines(self.fn)
        except Exception:
            return self.fn

        # truncate lines before def
        # @triton.autotune(...)
        # ...
        # @triton.jit
        # ...
        # def foo(...): <- this line is the function definition
        self.filename, self.def_file_lineno = self._get_jit_fn_file_line()
        self.def_lineno = self._find_def(lines)
        src = self._prepare_source(lines)
        transformed_ast = self._transform_ast(src)
        return self._compile_and_exec(transformed_ast)

    def _get_jit_fn_file_line(self):
        from .jit import JITFunction
        jit_func = JITFunction(self.fn)
        return jit_func.file_name, jit_func.def_file_line_number

    def _find_def(self, lines):
        def_lineno = 0
        # Line numbers start from 1
        for i, line in enumerate(lines):
            if line.strip().startswith("def "):
                def_lineno = i + 1
        return def_lineno

    def _prepare_source(self, lines):
        lines = lines[self.def_lineno - 1:]
        src = ''.join(lines)
        return textwrap.dedent(src)

    def _transform_ast(self, src):
        # src is like:
        # 1: def foo(...):
        # 2:  ...
        parsed_ast = ast.parse(src)
        transformed_ast = self.ast_transformer.visit(parsed_ast)
        ast.fix_missing_locations(transformed_ast)
        inc_lineno = self.def_file_lineno - 1
        ast.increment_lineno(transformed_ast, inc_lineno)
        return transformed_ast

    def _compile_and_exec(self, transformed_ast):
        fn = self.fn
        fn_globals = fn.__globals__
        # Bind free names as cells so cached rewrites still see changes to both
        # the original closure and the module globals.
        names = {node.id for node in ast.walk(transformed_ast) if isinstance(node, ast.Name)}
        cells = {name: CellType(globals()[name]) for name in names & (globals().keys() - fn_globals.keys())}
        cells.update(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
        helpers = ChainMap(fn_globals, globals())
        if ASTTransformer.helper_scope in names:
            cells[ASTTransformer.helper_scope] = CellType(helpers)
        namespace = self.kwargs.copy()
        if not cells and "__builtins__" in fn_globals:
            exec(compile(transformed_ast, self.filename, 'exec'), fn_globals, namespace)
            return namespace[fn.__name__]

        # Evaluate defaults once in the usual definition-time namespace. The
        # uncalled outer function gives the body its lexical scope at compile time.
        definition = transformed_ast.body[0]
        scope = ast.parse("def _scope(): pass")
        scope.body[0].args.args = [ast.arg(arg=name) for name in cells]
        scope.body[0].body = [definition]
        if fn.__name__ not in cells:
            scope.body[0].body.insert(0, ast.Global(names=[fn.__name__]))
        factory = {}
        exec(compile(ast.fix_missing_locations(scope), self.filename, 'exec'), factory)
        code = next(const for const in factory["_scope"].__code__.co_consts
                    if isinstance(const, CodeType) and const.co_name == fn.__name__)

        if fn.__closure__:
            # Defaults may refer to factory locals absent from co_freevars. Keep
            # their original values unless the rewrite provides an explicit name.
            def bind_default(expr, value):
                if expr is None:
                    return None
                refs = {node.id for node in ast.walk(expr) if isinstance(node, ast.Name)}
                if refs & self.kwargs.keys():
                    for name in refs.intersection(fn.__code__.co_freevars) - self.kwargs.keys():
                        namespace[name] = cells[name].cell_contents
                    return expr
                name = f"<default {len(namespace)}>"
                namespace[name] = value
                return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), expr)

            args = definition.args
            args.defaults = [bind_default(expr, value) for expr, value in zip(args.defaults, fn.__defaults__ or ())]
            args.kw_defaults = [
                bind_default(expr, (fn.__kwdefaults__ or {}).get(arg.arg))
                for arg, expr in zip(args.kwonlyargs, args.kw_defaults)
            ]
        definition.body = [ast.copy_location(ast.Pass(), definition)]
        definition_globals = globals() | fn_globals | {ASTTransformer.helper_scope: helpers}
        exec(compile(transformed_ast, self.filename, 'exec'), definition_globals, namespace)
        prototype = namespace[fn.__name__]
        closure = tuple(cells[name] for name in code.co_freevars) or None
        rewritten = FunctionType(code, fn_globals, fn.__name__, prototype.__defaults__, closure)
        rewritten.__qualname__ = prototype.__qualname__
        rewritten.__kwdefaults__ = prototype.__kwdefaults__
        rewritten.__annotations__ = prototype.__annotations__
        return rewritten


class InterpretedFunction(KernelInterface[T]):
    # Cache all rewritten functions
    rewritten_fn: Dict[Callable, Callable] = {}

    def __init__(self, fn, **kwargs) -> None:
        self.fn = fn
        self.rewriter = FunctionRewriter(fn, **kwargs)
        self.kwargs = kwargs
        self.pre_run_hooks = []

        signature = inspect.signature(fn)
        self.arg_names = [v.name for v in signature.parameters.values()]

    def run(self, *args, grid, warmup, **kwargs):
        if warmup:
            return
        fn = self.rewrite()
        # Match JITFunction.run's debug precedence.
        debug = kwargs.get("debug", self.kwargs.get("debug")) or triton.knobs.runtime.debug
        interpreter_builder.options = InterpreterOptions(debug=bool(debug))
        return GridExecutor(fn, self.arg_names, grid, self.pre_run_hooks)(*args, **kwargs)

    def add_pre_run_hook(self, hook):
        assert callable(hook)
        self.pre_run_hooks.append(hook)

    def rewrite(self):
        if self.fn not in self.rewritten_fn:
            self.rewritten_fn[self.fn] = self.rewriter.rewrite_ast()
        return self.rewritten_fn[self.fn]

    @property
    def __name__(self):
        return self.fn.__name__

    def __call__(self, *args, **kwargs):
        # This is a device function call
        scope = _patch_lang(self.fn)
        try:
            fn = self.rewrite()
            return fn(*args, **kwargs)
        except Exception as e:
            raise InterpreterError(repr(e)) from e
        finally:
            scope.restore()

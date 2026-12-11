import builtins
import numpy
import pytest
import torch
import triton.language as tl
from collections import namedtuple
from triton._C.libtriton import native_specialize_impl
from triton.runtime.jit import MockTensor, JITCallable, compute_cache_key
from triton._utils import canonicalize_dtype
from triton.backends.compiler import BaseBackend
from triton.backends.nvidia.compiler import CUDABackend
from triton.backends.amd.compiler import HIPBackend
from triton.language import constexpr
from triton.language import target_info
from triton.tools.tensor_descriptor import TensorDescriptor
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GluonTensorDescriptor
from triton.experimental.gluon.nvidia.hopper import TensorDescriptorIm2Col as GluonTensorDescriptorIm2Col
from triton.experimental.gluon.language._layouts import NVMMASharedLayout


def mock_tensor_from_tensor(tensor):
    return MockTensor(tensor.dtype, tensor.shape)


class MockJITCallable(JITCallable):

    def __init__(self):
        pass

    def cache_key(self):
        return "mock_jit_callable"


class MockFloat(float):

    def __new__(cls, value):
        return super().__new__(cls, value)


class MockInt(int):

    def __new__(cls, value):
        return super().__new__(cls, value)


def reference_tensordesc_key(backend, arg, specialize_value, align):
    if not specialize_value:
        return None
    if getattr(backend, "supports_native_tensordesc_specialization", True):
        return None
    return backend.get_tensordesc_specialization(arg, align=align)


def reference_specialize_impl(backend, arg, is_const, specialize_value, align, *, nested=False):
    if arg is None:
        return ("constexpr", None)
    elif isinstance(arg, bool):
        return ("u1", None)
    elif isinstance(arg, int):
        key = backend.get_int_specialization(arg, align=align) if specialize_value else None
        if arg == 1 and specialize_value:
            return ("constexpr", 1)
        elif -(2**31) <= arg and arg <= 2**31 - 1:
            return ("i32", key)
        elif 2**63 <= arg and arg <= 2**64 - 1:
            return ("u64", key)
        else:
            return ("i64", key)
    elif isinstance(arg, float):
        return ("fp32", None)
    elif hasattr(arg, "data_ptr"):
        dsk = (arg.dtype, is_const)
        res = ("*k" if dsk[1] else "*") + canonicalize_dtype(dsk[0])
        key = backend.get_tensor_specialization(arg, align=align) if specialize_value else None
        return (res, key)
    elif isinstance(arg, JITCallable):
        return ("constexpr", arg.cache_key)
    elif isinstance(arg, constexpr):
        return ("constexpr", arg)
    elif isinstance(arg, tuple):
        fields = getattr(arg, "_fields", ())
        skip = getattr(type(arg), "__triton_do_not_specialize__", ())
        spec = []
        for i, x in enumerate(arg):
            specialize = (not nested or specialize_value) and not (fields and fields[i] in skip)
            spec.append(reference_specialize_impl(backend, x, False, specialize, True, nested=True))
        make_tuple = lambda vals: type(arg)(*vals) if hasattr(arg, "_fields") else tuple(vals)
        tys = make_tuple([x[0] for x in spec])
        keys = make_tuple([x[1] for x in spec])
        return (tys, keys)
    elif isinstance(arg, TensorDescriptor):
        assert hasattr(arg.base, "data_ptr")
        inner = canonicalize_dtype(arg.base.dtype)
        key = reference_tensordesc_key(backend, arg, specialize_value, align)
        return (f"tensordesc<{inner}{list(arg.block_shape)}>", key)
    elif isinstance(arg, GluonTensorDescriptor):
        assert hasattr(arg.base, "data_ptr")
        inner = canonicalize_dtype(arg.base.dtype)
        is_im2col = arg.__class__.__name__ == "TensorDescriptorIm2Col"
        type_name = "tensordesc_im2col" if is_im2col else "tensordesc"
        # For im2col mode, include the original tensor rank in the signature
        rank_suffix = f",input_rank={len(arg.shape)}" if is_im2col else ""
        key = reference_tensordesc_key(backend, arg, specialize_value, align)
        return (f"{type_name}<{inner}{list(arg.block_shape)}{rank_suffix},{arg.layout!r}>", key)
    else:
        raise TypeError("Unsupported type: %s" % type(arg))


def native_inputs_to_specialize():
    return [
        1.0,
        None,
        False,
        True,
        1,
        0,
        -1,
        16,
        17,
        2**31 - 1,
        2**31,
        -2 * 31 - 1,
        2**63 - 1,
        2**63,
        2**63 + 1,
        2**64 - 1,
    ]


def derived_inputs_to_specialize():
    return [
        constexpr(1),
        constexpr(False),
        constexpr(1.0),
        numpy.float64(1.0),
        MockFloat(1.0),
        MockInt(1),
        MockJITCallable(),
    ]


def tuples_to_specialize():
    return [
        (1, 1),
        (False, True),
        namedtuple('strides', ['x', 'y'])(1, 1),
        namedtuple('flags', ['x', 'y'])(False, True),
    ]


def tensors_to_specialize():
    return [
        torch.empty(shape, dtype=dtype, device="cpu")
        for shape in [(1, ), (1, 1), (16, ), (16, 16), (128, ), (128, 128)]
        for dtype in [torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64]
    ]


def tensordescriptors_to_specialize():
    return [
        TensorDescriptor.from_tensor(tensor, block_shape=tensor.shape)
        for tensor in tensors_to_specialize()
        if tensor.shape[-1] % 16 == 0
    ]


def gluon_tensordescriptors_to_specialize():
    return [
        GluonTensorDescriptor.from_tensor(
            tensor,
            block_shape=tensor.shape,
            layout=NVMMASharedLayout(0, tensor.dtype.itemsize * 8, len(tensor.shape)),
        ) for tensor in tensors_to_specialize() if tensor.shape[-1] % 16 == 0 and tensor.dtype.itemsize <= 4
    ]


@pytest.mark.parametrize("storage_bytes", [2**31 - 1, 2**31, 2**31 + 1])
def test_hip_pointer_range_without_importing_torch(monkeypatch, storage_bytes):

    class Tensor:

        def untyped_storage(self):
            pytest.fail("Only torch.Tensor storage should be inspected")

    tensor = torch.empty(2**31 - 2, dtype=torch.uint8, device="meta")
    large_storage_view = torch.empty(storage_bytes, dtype=torch.uint8, device="meta")[:1]
    parameter = torch.nn.Parameter(torch.empty(1))
    original_import = builtins.__import__

    def forbid_torch(name, *args, **kwargs):
        assert name != "torch" and not name.startswith("torch."), "HIP specialization imported torch"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_torch)
    assert not HIPBackend.is_within_2gb(Tensor())
    assert HIPBackend.is_within_2gb(tensor)
    assert not HIPBackend.is_within_2gb(large_storage_view)
    assert HIPBackend.is_within_2gb(parameter)


def test_specialize_gluon_fp4_descriptor_without_active_target(monkeypatch):
    monkeypatch.setattr(target_info, "current_target", lambda: None)
    tensor = torch.empty((128, 128), dtype=torch.uint8)
    layout = NVMMASharedLayout(128, 8, fp4_padded=True)

    descriptor = GluonTensorDescriptor.from_tensor(tensor, [128, 64], layout)

    assert native_specialize_impl(CUDABackend, descriptor, False, True,
                                  True) == reference_specialize_impl(CUDABackend, descriptor, False, True, True)


def mock_tensors_to_specialize():
    return [mock_tensor_from_tensor(tensor) for tensor in tensors_to_specialize()]


@pytest.mark.parametrize("handle", [1, 7, 16])
def test_namedtuple_do_not_specialize(handle):

    class Arguments(namedtuple("Arguments", "handle dynamic default")):
        __triton_do_not_specialize__ = ("handle", "dynamic")

    pointer = torch.empty(1, device="cpu", dtype=torch.float32)
    constant = constexpr(3)
    arg = Arguments(handle, (pointer, constant), (pointer, 1))
    (types, ), (keys, ) = native_specialize_impl(CUDABackend, (arg, ), False, True, True)
    assert types == Arguments("i32", ("*fp32", "constexpr"), ("*fp32", "constexpr"))
    assert keys == Arguments(None, (None, constant), ("D", 1))
    assert ((types, ), (keys, )) == reference_specialize_impl(CUDABackend, (arg, ), False, True, True)


@pytest.mark.parametrize("names,exc,message", [
    ("handle", TypeError, "must be a tuple of field names"),
    (("unknown", ), ValueError, "unknown field 'unknown'"),
])
def test_namedtuple_do_not_specialize_invalid_fields(names, exc, message):

    class Arguments(namedtuple("Arguments", "handle")):
        __triton_do_not_specialize__ = names

    with pytest.raises(exc, match=message):
        native_specialize_impl(CUDABackend, Arguments(1), False, True, True)


@pytest.mark.parametrize("input_generator", [
    native_inputs_to_specialize,
    tuples_to_specialize,
    tensors_to_specialize,
    tensordescriptors_to_specialize,
    gluon_tensordescriptors_to_specialize,
    mock_tensors_to_specialize,
])
@pytest.mark.parametrize("backend", [CUDABackend, HIPBackend])
@pytest.mark.parametrize("is_const", [True, False])
@pytest.mark.parametrize("specialize_value", [True, False])
@pytest.mark.parametrize("align", [True, False])
def test_specialize_impl(input_generator, backend, is_const, specialize_value, align):
    for arg in input_generator():
        result = native_specialize_impl(backend, arg, is_const, specialize_value, align)
        expected = reference_specialize_impl(backend, arg, is_const, specialize_value, align)
        assert result == expected


class TensordescSpecializingBackend(CUDABackend):
    """A backend that supplies its own descriptor specialization key."""
    supports_native_tensordesc_specialization = False

    @staticmethod
    def get_tensordesc_specialization(arg, **kwargs):
        key = ""
        if all(dim % block == 0 for dim, block in zip(arg.shape, arg.block_shape)):
            key += "B"
        if kwargs.get("align", False):
            key += "A"
        return key


def im2col_tensordescriptor():
    tensor = torch.empty((2, 4, 4, 32), dtype=torch.float32)
    layout = NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)
    return GluonTensorDescriptorIm2Col.from_tensor(
        tensor,
        block_shape=[8, 32],
        layout=layout,
        element_strides=[1, 1, 1, 1],
        pixel_box_lower_corner=[0, 0],
        pixel_box_upper_corner=[0, 0],
    )


descriptor_generators = [
    tensordescriptors_to_specialize,
    gluon_tensordescriptors_to_specialize,
]


@pytest.mark.parametrize("input_generator", descriptor_generators)
@pytest.mark.parametrize("specialize_value", [True, False])
@pytest.mark.parametrize("align", [True, False])
def test_specialize_tensordesc_backend_key(input_generator, specialize_value, align):
    """The backend's key must reach the specialization tuple. `specialize_value` False, which is what
    do_not_specialize lowers to, suppresses the key entirely; `align` False, from
    do_not_specialize_on_alignment, only withholds alignment from the backend."""
    backend = TensordescSpecializingBackend
    saw_key = False
    for arg in input_generator():
        result = native_specialize_impl(backend, arg, False, specialize_value, align)
        expected = reference_specialize_impl(backend, arg, False, specialize_value, align)
        assert result == expected
        if not specialize_value:
            assert result[1] is None
            continue
        if align:
            assert "A" in result[1]
        else:
            assert "A" not in result[1]
        saw_key = saw_key or bool(result[1])
    if specialize_value:
        assert saw_key, "expected at least one descriptor to produce a non-empty key"


def test_specialize_tensordesc_key_reaches_the_cache_key():
    """Two descriptors with the same signature but differing in what the backend keys on must get
    different cache keys, which is the point of the key: the signature alone cannot tell them
    apart."""
    block_shape = [64, 32]
    divisible = TensorDescriptor.from_tensor(torch.empty((128, 64), dtype=torch.float32), block_shape)
    indivisible = TensorDescriptor.from_tensor(torch.empty((128, 48), dtype=torch.float32), block_shape)

    backend = TensordescSpecializingBackend
    first = native_specialize_impl(backend, divisible, False, True, True)
    second = native_specialize_impl(backend, indivisible, False, True, True)

    assert first[0] == second[0], "the signature carries the block shape, not the tensor shape"
    assert first[1] == "BA" and second[1] == "A"
    cache = {}
    assert compute_cache_key(cache, [first], "options") != compute_cache_key(cache, [second], "options")

    # A backend on the native path gets no key, so for it the two are indistinguishable.
    native = [native_specialize_impl(CUDABackend, d, False, True, True) for d in (divisible, indivisible)]
    assert [k for _, k in native] == [None, None]
    assert compute_cache_key(cache, [native[0]], "options") == compute_cache_key(cache, [native[1]], "options")


def test_specialize_tensordesc_inside_a_tuple():
    """A descriptor nested in a tuple reaches the hook as well. Tuple elements are specialized with
    the default flags, the same as every other argument kind."""
    arg = (TensorDescriptor.from_tensor(torch.empty((128, 64), dtype=torch.float32), [64, 32]), 7)
    types, keys = native_specialize_impl(TensordescSpecializingBackend, arg, False, True, True)
    assert types[0] == "tensordesc<fp32[64, 32]>"
    assert keys[0] == "BA"


def test_specialize_tensordesc_im2col_reaches_backend():
    """An im2col descriptor is a distinct class and must reach the hook as well."""
    arg = im2col_tensordescriptor()
    assert native_specialize_impl(TensordescSpecializingBackend, arg, False, True, True)[1] == "A"
    assert native_specialize_impl(CUDABackend, arg, False, True, True)[1] is None


@pytest.mark.parametrize("input_generator", descriptor_generators)
def test_specialize_tensordesc_native_flag_skips_backend(input_generator):
    """With the flag left set, the backend's descriptor hook must not be called."""

    class Exploding(CUDABackend):

        @staticmethod
        def get_tensordesc_specialization(arg, **kwargs):
            raise AssertionError("must not be called while the native flag is set")

    assert Exploding.supports_native_tensordesc_specialization
    for arg in input_generator():
        assert native_specialize_impl(Exploding, arg, False, True, True)[1] is None


def test_specialize_tensordesc_base_defaults():
    """A backend that opts out without overriding the method gets the base implementation."""

    class InheritedDefault(CUDABackend):
        supports_native_tensordesc_specialization = False

    assert BaseBackend.supports_native_tensordesc_specialization
    for arg in tensordescriptors_to_specialize():
        assert native_specialize_impl(InheritedDefault, arg, False, True, True)[1] == ""


def test_specialize_tensordesc_flag_errors_are_not_swallowed():
    """Only a missing flag means "native path"; a flag that raises is a real error."""

    class RaisingLookup(type):

        def __getattribute__(cls, name):
            if name == "supports_native_tensordesc_specialization":
                raise RuntimeError("flag lookup failed")
            return super().__getattribute__(name)

    class RaisingFlag(metaclass=RaisingLookup):
        pass

    class RaisesOnBool:

        def __bool__(self):
            raise RuntimeError("flag is not a bool")

    class RaisingTruthTest(CUDABackend):
        supports_native_tensordesc_specialization = RaisesOnBool()

    arg = tensordescriptors_to_specialize()[0]
    for backend in (RaisingFlag, RaisingTruthTest):
        with pytest.raises(RuntimeError):
            native_specialize_impl(backend, arg, False, True, True)


def test_specialize_tensordesc_missing_flag_stays_native():
    """Without the flag the native path is kept, so the key is unchanged."""

    class NoFlag:
        pass

    for arg in tensordescriptors_to_specialize():
        assert native_specialize_impl(NoFlag, arg, False, True, True)[1] is None


@pytest.mark.parametrize("torch_name,dtype,canonical", [
    ("float4_e2m1fn_x2", tl.float4e2m1x2, "fp4e2m1x2"),
    ("float8_e8m0fnu", tl.float8e8m0fnu, "fp8e8m0fnu"),
])
def test_native_dtype_torch_contract(torch_name, dtype, canonical):
    torch_dtype = getattr(torch, torch_name, None)
    if torch_dtype is None:
        pytest.skip(f"Torch does not expose {torch_name}")
    storage = torch.arange(32, dtype=torch.uint8)
    native = storage.view(torch_dtype)
    assert canonicalize_dtype(torch_dtype) == canonicalize_dtype(dtype) == canonical
    assert dtype.itemsize == torch_dtype.itemsize == 1
    for backend in (CUDABackend, HIPBackend):
        for value, name in ((storage, "u8"), (native, canonical), (storage, "u8"), (native, canonical)):
            signature, _ = native_specialize_impl(backend, value, False, True, True)
            assert signature == "*" + name

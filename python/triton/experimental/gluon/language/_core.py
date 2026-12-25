from __future__ import annotations
import inspect
import math
from typing import Callable, TypeVar, List, TYPE_CHECKING, Tuple
from functools import wraps
import warnings

if TYPE_CHECKING:
    from triton._C.libtriton.gluon_ir import GluonOpBuilder
    from ._semantic import GluonSemantic

from ._layouts import (SharedLayout, DistributedLayout, BlockedLayout, DotOperandLayout, AutoLayout, CoalescedLayout,
                       SharedLinearLayout, _get_shape_per_cta)
from triton._C.libtriton import ir
import triton.language.core as tl_core
from triton.language.core import (
    _CachePolicy as CachePolicy,
    _normalize_cache_policy,
    aggregate_replace,
    base_value,
    base_type,
    constexpr,
    dtype,
    block_type,  # TODO: block type with layout info
    pointer_type,
    void,
    int1,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
    float4e2m1x2,
    float8e8m0fnu,
    float8e5,
    float8e5b16,
    float8e4nv,
    float8e4b8,
    float8e4b15,
    float16,
    bfloat16,
    float32,
    float64,
    _unwrap_if_constexpr,
    _unwrap_shape,
    _shape_check_impl,
    static_range,
    tensor,
    tuple,
    tuple_type,
)

# We define __all__ only to appease the python linter, these are not used in
# this file but we want to import them anyway so they are importable from here.
__all__ = [
    "aggregate_replace",
    "CachePolicy",
    "constexpr",
    "pointer_type",
    "void",
    "int1",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float4e2m1x2",
    "float8e8m0fnu",
    "float8e5",
    "float8e5b16",
    "float8e4nv",
    "float8e4b8",
    "float8e4b15",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "distributed_type",
    "shared_memory_descriptor_type",
    "static_range",
    "tuple",
    "tuple_type",
    "num_ctas",
]

T = TypeVar("T", bound=Callable)


class range(tl_core.range):
    """Iterate over a range of integers with optional loop annotations.

    The positional arguments have the same meaning as Python's :class:`range`.

    :param nounroll: If true, disable compiler loop unrolling for this loop.
        This includes the NVIDIA assembler, where it emits a PTX
        ``.pragma "nounroll"`` directive. Nested loops are annotated separately.
        Must be a compile-time boolean.

    .. code-block:: python

        for i in gl.range(0, n, nounroll=True):
            ...
    """

    def __init__(self, arg1, arg2=None, step=None, *, nounroll=False):
        super().__init__(arg1, arg2, step)
        nounroll = _unwrap_if_constexpr(nounroll)
        if not isinstance(nounroll, bool):
            raise TypeError("nounroll must be a compile-time boolean")
        self.nounroll = nounroll


# TODO: split these
GLUON_BUILTIN = "__triton_builtin__"


def builtin(fn: T) -> T:
    """Mark a function as a builtin."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "_semantic" not in kwargs or kwargs["_semantic"] is None:
            raise ValueError("Did you forget to add @triton.gluon.jit ? "
                             "(`_semantic` argument must be provided outside of JIT functions.)")
        return fn(*args, **kwargs)

    setattr(wrapper, GLUON_BUILTIN, True)
    wrapper.signature = inspect.signature(fn)

    return wrapper


# Explicitly import forwarded Triton language symbols so mypy sees them.
add = builtin(tl_core.add)
associative_scan = builtin(tl_core.associative_scan)
assume = builtin(tl_core.assume)
atomic_add = builtin(tl_core.atomic_add)
atomic_and = builtin(tl_core.atomic_and)
atomic_cas = builtin(tl_core.atomic_cas)
atomic_load = builtin(tl_core.atomic_load)
atomic_max = builtin(tl_core.atomic_max)
atomic_min = builtin(tl_core.atomic_min)
atomic_or = builtin(tl_core.atomic_or)
atomic_poll = builtin(tl_core.atomic_poll)
atomic_store = builtin(tl_core.atomic_store)
atomic_xchg = builtin(tl_core.atomic_xchg)
atomic_xor = builtin(tl_core.atomic_xor)
broadcast = builtin(tl_core.broadcast)
cast = builtin(tl_core.cast)
clamp = builtin(tl_core.clamp)
device_assert = builtin(tl_core.device_assert)
device_print = builtin(tl_core.device_print)
expand_dims = builtin(tl_core.expand_dims)
gather = builtin(tl_core.gather)
inline_asm_elementwise = builtin(tl_core.inline_asm_elementwise)
join = builtin(tl_core.join)
map_elementwise = builtin(tl_core.map_elementwise)
max_constancy = builtin(tl_core.max_constancy)
max_contiguous = builtin(tl_core.max_contiguous)
maximum = builtin(tl_core.maximum)
minimum = builtin(tl_core.minimum)
mul = builtin(tl_core.mul)
multiple_of = builtin(tl_core.multiple_of)
num_programs = builtin(tl_core.num_programs)
permute = builtin(tl_core.permute)
program_id = builtin(tl_core.program_id)
reshape = builtin(tl_core.reshape)
split = builtin(tl_core.split)
static_assert = builtin(tl_core.static_assert)
static_print = builtin(tl_core.static_print)
sub = builtin(tl_core.sub)
to_tensor = builtin(tl_core.to_tensor)
expect_zero = builtin(tl_core.expect_zero)
where = builtin(tl_core.where)


@builtin
def reduce(input, axis, combine_fn, keep_dims=False, in_thread_reduction="tree", _semantic=None, _generator=None):
    """Reduce a tensor or tuple of tensors with an associative, commutative combiner.

    :param input: input tensor, or tuple of tensors with the same shape and layout.
    :param axis: dimension to reduce, or None to reduce all dimensions.
    :param combine_fn: pure function marked with ``@gluon.jit``. It may use
        ``assume``, ``device_assert`` and ``device_print``, but no shared-memory scratch.
    :param keep_dims: retain reduced dimensions with length one.
    :param in_thread_reduction: how to combine register-resident values for each
        independent result: ``"tree"`` (default) preserves the target's existing
        tree-based lowering; ``"sequential"`` uses one accumulator chain.
    """
    in_thread_reduction = _unwrap_if_constexpr(in_thread_reduction)
    if in_thread_reduction not in ("tree", "sequential"):
        raise ValueError("in_thread_reduction must be 'tree' or 'sequential'")

    if isinstance(input, tensor):
        return reduce((input, ), axis, combine_fn, keep_dims=keep_dims, in_thread_reduction=in_thread_reduction,
                      _semantic=_semantic, _generator=_generator)[0]

    def make_combine_region(reduce_op):
        param_types = [t.type.scalar for t in input] * 2
        region = reduce_op.get_region(0)
        builder = _semantic.builder
        with tl_core._insertion_guard(builder):
            block = builder.create_block_with_parent(region, [ty.to_ir(builder) for ty in param_types])
            args = [tensor(block.arg(i), ty) for i, ty in enumerate(param_types)]
            results = _generator.call_JitFunction(combine_fn, args, kwargs={})
            handles = [results.handle] if isinstance(results, tensor) else [r.handle for r in results]
            builder.create_reduce_ret(*handles)

    def expand_ndims(t, ndims):
        for _ in range(ndims):
            t = expand_dims(t, 0, _semantic=_semantic)
        return t

    axis = _unwrap_if_constexpr(axis)
    keep_dims = _unwrap_if_constexpr(keep_dims)
    if axis is not None:
        axis = tl_core._wrap_axis(axis, len(input[0].shape))
    ret = _semantic.reduction(input, axis, make_combine_region, in_thread_reduction)
    if keep_dims:
        if axis is not None:
            ret = tuple(expand_dims(t, axis, _semantic=_semantic) for t in ret)
        else:
            ret = tuple(expand_ndims(t, len(input[0].shape)) for t in ret)
    return ret


@builtin
def inline_asm(asm, constraints="", args=(), result_types=(), is_pure=False, _semantic=None):
    """Execute one inline assembly block per participating thread.

    Tensor inputs are unpacked in their layout's register order, including
    replicated register positions. Scalar inputs are uniform and memory
    descriptors become one uniform ``i32`` address of their logical origin.
    Inputs are not broadcast, and elements smaller than 32 bits are not packed.

    ``result_types`` is a scalar dtype, a :class:`distributed_type`, or a
    sequence of these types. A single type returns one tensor; a sequence
    returns a tuple. The default empty sequence produces no results. Tensor
    inputs and outputs require explicit distributed layouts. Scalar outputs
    must be uniform, and replicated tensor elements must agree with the layout.

    ``asm`` may be a string or a ``@gluon.constexpr_function`` returning a
    string. The function receives ``(outputs, inputs)``, each a tuple of
    operand-reference tuples. References are numbered outputs first, then
    inputs, e.g. ``(("$0", "$1"),)``. Only these strings, not runtime values,
    are passed to the function. Normal Python iteration and slicing can be
    used to generate assembly for large groups of per-thread elements.

    ``constraints`` is an LLVM constraint string, or a tuple with one constraint
    per logical output followed by each input. Tuple entries are repeated for
    every element in their group. Use a string for explicitly numbered ties or
    clobbers.

    Descriptor operands require ``is_pure=False``. The compiler treats each
    tensor memory descriptor as both read and written when placing barriers
    and tcgen05 fences. Assembly must complete its own asynchronous accesses,
    including any required ``tcgen05.wait`` instructions. Callers provide shared
    memory synchronization. All accesses must stay within the descriptor views.

    Example::

        @gluon.constexpr_function
        def add_bias(outputs, inputs):
            out, = outputs
            x, bias = inputs
            return "\\n".join(
                f"add.f32 {dst}, {src}, {bias[0]};"
                for dst, src in zip(out, x)
            )

        y = gl.inline_asm(add_bias, ("=&f", "f", "f"), [x, bias],
                          x.type, is_pure=True)
    """
    return _semantic.inline_asm(asm, constraints, args, result_types, is_pure)


@builtin
def load(pointer, mask=None, other=None, *, cache_modifier=None, eviction_policy=None, volatile=False,
         cache_policy=None, _semantic=None):
    """Load from memory, optionally using a cache policy."""
    mask = _unwrap_if_constexpr(mask)
    other = _unwrap_if_constexpr(other)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
    if other is not None:
        other = _semantic.to_tensor(other)
    volatile = _unwrap_if_constexpr(volatile)
    cache_policy = _normalize_cache_policy(cache_policy, cache_modifier, eviction_policy)
    return _semantic.load(pointer, mask, other, cache_policy, volatile)


@builtin
def store(pointer, value, mask=None, *, cache_modifier=None, eviction_policy=None, cache_policy=None, _semantic=None):
    """Store to memory, optionally using a cache policy."""
    value = _semantic.to_tensor(value)
    mask = _unwrap_if_constexpr(mask)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
    cache_policy = _normalize_cache_policy(cache_policy, cache_modifier, eviction_policy)
    return _semantic.store(pointer, value, mask, cache_policy)


class distributed_type(block_type):

    def __init__(self, element_ty: dtype, shape: List[int], layout):
        layout = _unwrap_if_constexpr(layout)
        shape = _unwrap_if_constexpr(shape)
        super().__init__(element_ty, shape)
        self.layout = layout
        self.name = f"<{self.shape}, {self.element_ty}, {self.layout}>"
        assert isinstance(layout, DistributedLayout), "tensor layout must be a DistributedLayout"
        if not isinstance(layout, (AutoLayout, CoalescedLayout)):
            assert len(
                shape
            ) == layout.rank, f"tensor shape and layout rank mismatch: shape={shape}, layout={layout}, shape rank={len(shape)}, layout rank={layout.rank}"

    def to_ir(self, builder: ir.builder) -> ir.type:
        elem_ty = self.element_ty.to_ir(builder)
        layout = self.layout._to_ir(builder)
        return builder.get_distributed_ty(elem_ty, self.shape, layout)

    def mangle(self) -> str:
        elt = self.scalar.mangle()
        shape = "_".join(map(str, self.shape))
        layout = self.layout.mangle()
        return f"{elt}S{shape}SL{layout}L"

    def with_element_ty(self, scalar_ty: dtype) -> block_type:
        return distributed_type(scalar_ty, self.shape, self.layout)

    def __eq__(self, other) -> bool:
        if not isinstance(other, distributed_type):
            return False
        return super().__eq__(other) and self.layout == other.layout


class shared_memory_descriptor_type(base_type):

    def __init__(self, element_ty, shape, layout, alloc_shape):
        shape = _unwrap_if_constexpr(shape)
        alloc_shape = _unwrap_if_constexpr(alloc_shape)
        layout = _unwrap_if_constexpr(layout)
        self.element_ty = element_ty
        self.shape = shape
        self.layout = layout
        self.alloc_shape = alloc_shape
        assert isinstance(layout, SharedLayout)

    def to_ir(self, builder: GluonOpBuilder) -> None:
        return builder.get_shared_mem_desc_ty(
            self.element_ty.to_ir(builder),
            self.shape,
            self.layout._to_ir(builder),
            self.alloc_shape,
        )

    def _unflatten_ir(self, handles: List[ir.Value], cursor: int) -> Tuple[shared_memory_descriptor, int]:
        value = shared_memory_descriptor(handles[cursor], self.element_ty, self.shape, self.layout, self.alloc_shape)
        return value, cursor + 1

    def _flatten_ir_types(self, builder: GluonOpBuilder, out: List[ir.type]) -> None:
        out.append(self.to_ir(builder))

    def __str__(self) -> str:
        return f"shared_memory_descriptor<{self.element_ty}, {self.shape}, {self.layout}, {self.alloc_shape}>"

    @property
    def nbytes_per_cta(self) -> int:
        if isinstance(self.layout, SharedLinearLayout):
            cga_layout = []
            dim_bases = [0] * len(self.shape)
            for basis in self.layout.block_bases:
                cga_basis = [0] * len(self.shape)
                for dim, value in enumerate(basis):
                    if value != 0:
                        cga_basis[dim] = 1 << dim_bases[dim]
                        dim_bases[dim] += 1
                cga_layout.append(cga_basis)
        else:
            cga_layout = self.layout.cga_layout
        shape_per_cta = _get_shape_per_cta(self.shape, cga_layout)
        return math.prod(shape_per_cta) * self.element_ty.primitive_bitwidth // 8

    def __eq__(self, other) -> bool:
        return (type(self) is type(other) and self.shape == other.shape and self.layout == other.layout
                and self.alloc_shape == other.alloc_shape)

    def __neq__(self, other) -> bool:
        return not (self == other)

    def mangle(self) -> str:
        shape_str = "_".join([str(s) for s in self.shape])
        alloc_shape_str = "_".join([str(s) for s in self.alloc_shape])
        return f"MD{self.element_ty.mangle()}S{shape_str}SL{self.layout.mangle()}LAS{alloc_shape_str}ASMD"


def _add_atomic_scatter_docstring(kind: str) -> Callable[[T], T]:

    def _decorator(func: T) -> T:
        integer_only = kind in ("max", "min", "logical and", "logical or", "logical xor")
        value_kind = "integer values" if integer_only else "values"
        value_type = ("Integer tensor broadcast-compatible with :code:`indices`"
                      if integer_only else "Tensor broadcast-compatible with :code:`indices`")
        docstr = f"""
    Performs an atomic scatter {kind} on this shared-memory descriptor.

    For each input position :code:`I`, reads from and writes to the element whose
    coordinate at :code:`axis` is replaced by :code:`indices[I]`:
      :code:`old = dst[I[0], ..., indices[I], ..., I[n]]`
      :code:`dst[I[0], ..., indices[I], ..., I[n]] = op(old, values[I])`
    where :code:`op` is {kind}.

    :code:`values`, :code:`indices`, and optional :code:`mask` are broadcast to a
    common tensor shape before the atomic operation. The returned tensor has that
    broadcasted shape. For example, with :code:`axis=1`, :code:`values` of shape
    :code:`[N, 1]`, and :code:`indices` of shape :code:`[1, M]`, the operation
    behaves as if both operands had shape :code:`[N, M]`:
      :code:`old[i, j] = dst[i, indices[0, j]]`
      :code:`dst[i, indices[0, j]] = op(old[i, j], values[i, 0])`
    A :code:`mask` of shape :code:`[N, 1]` would also broadcast over :code:`M`.

    Return the data stored at the scattered location before the atomic operation.

    :param values: The {value_kind} with which to perform the atomic operation
    :type values: {value_type}
    :param indices: The indices to update along :code:`axis`
    :type indices: Integer tensor
    :param axis: The axis along which to update values
    :type axis: int
    :param mask: Boolean tensor broadcast-compatible with :code:`values` and :code:`indices`,
        selecting which elements to update
    :type mask: Tensor, optional

    :note: This operation currently uses relaxed memory semantics. Users are responsible
        for inserting mbarrier synchronization themselves.
    """
        func.__doc__ = docstr
        return func

    return _decorator


class shared_memory_descriptor(base_value):
    """
    Represents a handle to a shared memory allocation in Gluon IR.
    """

    def __init__(self, handle, element_ty, shape, layout, alloc_shape):
        self.handle = handle
        self.type = shared_memory_descriptor_type(element_ty, shape, layout, alloc_shape)

    def _set_name(self, builder: ir.builder, name: str) -> None:
        self.handle.set_loc(builder.create_name_loc(name, self.handle.get_loc()))

    def _flatten_ir(self, handles: List[ir.value]) -> None:
        handles.append(self.handle)

    @property
    def dtype(self):
        return self.type.element_ty

    @property
    def shape(self):
        return self.type.shape

    @property
    def rank(self):
        return len(self.shape)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes_per_cta(self) -> int:
        return self.type.nbytes_per_cta

    @property
    def layout(self):
        return self.type.layout

    def __str__(self) -> str:
        return str(self.type)

    @builtin
    def load(self, layout, _semantic: GluonSemantic = None) -> tensor:
        """
        Load a tensor from shared memory.

        Args:
            layout (DistributedLayout): The destination layout of the tensor.

        Returns:
            tensor: A Gluon tensor containing the loaded data.
        """
        layout = _unwrap_if_constexpr(layout)
        return _semantic.shared_load(self, layout)

    @builtin
    def store(self, value, _semantic: GluonSemantic = None) -> None:
        """
        Store a tensor into shared memory.

        Args:
            value (tensor): The tensor whose contents to store.
        """
        return _semantic.shared_store(self, value)

    @builtin
    def gather(self, indices, axis, _semantic: GluonSemantic = None) -> tensor:
        """
        Gather elements from shared memory along a specified axis using an indices tensor.

        For each output position I, the operation reads from src where the coordinate at
        the gather axis is replaced by indices[I]:
          result[I] = src[I[0], ..., indices[I], ..., I[n]]

        Args:
            indices (tensor): Tensor specifying which indices to gather along the axis.
            axis (int): The axis along which to gather values.

        Returns:
            tensor: Gluon tensor with the gathered elements (same shape as indices).
        """
        indices = _unwrap_if_constexpr(indices)
        axis = _unwrap_if_constexpr(axis)
        return _semantic.shared_gather(self, indices, axis)

    @builtin
    def scatter(self, values, indices, axis, _semantic: GluonSemantic = None):
        """
        Scatter elements to shared memory along a specified axis using an indices tensor.

        For each input position I, the operation writes to dst where the coordinate at
        the scatter axis is replaced by indices[I]:
          dst[I[0], ..., indices[I], ..., I[n]] = values[I]

        Broadcasting:
            values and indices are broadcast to a common tensor shape before the scatter.
            For example, with axis=1, values of shape [N, 1] and indices of shape
            [1, M] behave as if both operands had shape [N, M]:
              dst[i, indices[0, j]] = values[i, 0]

        Args:
            values (tensor): Tensor with values to scatter (broadcast-compatible with indices).
            indices (tensor): Tensor specifying which indices to scatter to along the axis.
            axis (int): The axis along which to scatter values.
        """
        values = _unwrap_if_constexpr(values)
        indices = _unwrap_if_constexpr(indices)
        axis = _unwrap_if_constexpr(axis)
        return _semantic.shared_scatter(self, values, indices, axis)

    def _atomic_scatter_rmw(self, op, values, indices, axis, mask, _semantic: GluonSemantic = None) -> tensor:
        values = _unwrap_if_constexpr(values)
        indices = _unwrap_if_constexpr(indices)
        axis = _unwrap_if_constexpr(axis)
        mask = _unwrap_if_constexpr(mask)
        if mask is not None:
            mask = _semantic.to_tensor(mask)
        return _semantic.shared_atomic_scatter_rmw(self, op, values, indices, axis, mask)

    @builtin
    @_add_atomic_scatter_docstring("add")
    def atomic_scatter_add(self, values, indices, axis, mask=None, _semantic: GluonSemantic = None) -> tensor:
        return self._atomic_scatter_rmw("add", values, indices, axis, mask, _semantic)

    @builtin
    @_add_atomic_scatter_docstring("max")
    def atomic_scatter_max(self, values, indices, axis, mask=None, _semantic: GluonSemantic = None) -> tensor:
        return self._atomic_scatter_rmw("max", values, indices, axis, mask, _semantic)

    @builtin
    @_add_atomic_scatter_docstring("min")
    def atomic_scatter_min(self, values, indices, axis, mask=None, _semantic: GluonSemantic = None) -> tensor:
        return self._atomic_scatter_rmw("min", values, indices, axis, mask, _semantic)

    @builtin
    @_add_atomic_scatter_docstring("logical and")
    def atomic_scatter_and(self, values, indices, axis, mask=None, _semantic: GluonSemantic = None) -> tensor:
        return self._atomic_scatter_rmw("and", values, indices, axis, mask, _semantic)

    @builtin
    @_add_atomic_scatter_docstring("logical or")
    def atomic_scatter_or(self, values, indices, axis, mask=None, _semantic: GluonSemantic = None) -> tensor:
        return self._atomic_scatter_rmw("or", values, indices, axis, mask, _semantic)

    @builtin
    @_add_atomic_scatter_docstring("logical xor")
    def atomic_scatter_xor(self, values, indices, axis, mask=None, _semantic: GluonSemantic = None) -> tensor:
        return self._atomic_scatter_rmw("xor", values, indices, axis, mask, _semantic)

    @builtin
    @_add_atomic_scatter_docstring("exchange")
    def atomic_scatter_xchg(self, values, indices, axis, mask=None, _semantic: GluonSemantic = None) -> tensor:
        return self._atomic_scatter_rmw("xchg", values, indices, axis, mask, _semantic)

    def slice(self, start, length, dim=0, _semantic: GluonSemantic = None) -> shared_memory_descriptor:
        """
        Create a subview of shared memory by slicing along a given dimension.

        Args:
            start (int): The starting index of the slice.
            length (int): The length of the slice.
            dim (int): The dimension to slice (default: 0).

        Returns:
            shared_memory_descriptor: Descriptor for the sliced subview.
        """
        start = _unwrap_if_constexpr(start)
        length = _unwrap_if_constexpr(length)
        dim = _unwrap_if_constexpr(dim)
        return _semantic.memdesc_slice(self, start, length, dim)

    @builtin
    def index(self, index, _semantic: GluonSemantic = None) -> shared_memory_descriptor:
        """
        Create a subview of shared memory by indexing along the first dimension.

        Args:
            index (int): The index at which to take the subview.

        Returns:
            shared_memory_descriptor: Descriptor for the indexed subview.
        """
        index = _unwrap_if_constexpr(index)
        return _semantic.memdesc_index(self, index)

    @builtin
    def permute(self, order, _semantic: GluonSemantic = None) -> shared_memory_descriptor:
        """
        Permute the dimensions of the shared memory descriptor.

        Args:
            order (List[int]): The new ordering of dimensions.

        Returns:
            shared_memory_descriptor: Descriptor with permuted dimensions.
        """
        order = [_unwrap_if_constexpr(o) for o in order]
        return _semantic.memdesc_trans(self, order)

    @builtin
    def reshape(self, shape, _semantic: GluonSemantic = None) -> shared_memory_descriptor:
        """
        Reshape the shared memory descriptor to a new shape and layout.

        Args:
            shape (List[int]): The target shape.

        Returns:
            shared_memory_descriptor: Descriptor with the new shape and layout.
        """
        shape = [_unwrap_if_constexpr(s) for s in shape]

        return _semantic.memdesc_reshape(self, shape)

    @builtin
    def reinterpret(self, dtype=None, shape=None, layout=None,
                    _semantic: GluonSemantic = None) -> shared_memory_descriptor:
        """
        Reinterpret the shared memory descriptor as a different dtype, shape, or layout.

        Args:
            dtype (dtype): The new data type. Defaults to the descriptor dtype.
            shape (List[int]): The new shape. Defaults to the descriptor shape.
            layout (SharedLayout): The new layout. Defaults to the descriptor layout.

        Returns:
            shared_memory_descriptor: Descriptor with updated type and layout.
        """
        dtype = self.dtype if dtype is None else _unwrap_if_constexpr(dtype)
        shape = self.shape if shape is None else [_unwrap_if_constexpr(s) for s in shape]
        layout = self.layout if layout is None else _unwrap_if_constexpr(layout)

        return _semantic.memdesc_reinterpret(self, dtype, shape, layout)

    @builtin
    def _keep_alive(self, _semantic: GluonSemantic = None) -> None:
        """
        Dummy use to keep the shared memory descriptor alive.
        """
        return _semantic.shared_dealloc(self)


@builtin
def arange(start, end, layout=None, _semantic=None):
    """
    Generate a sequence tensor with values in [start, end) using a specified layout.

    Args:
        start (int): Inclusive start of the sequence.
        end (int): Exclusive end of the sequence.
        layout (DistributedLayout): The layout of the output tensor. Defaults to AutoLayout.

    Returns:
        tensor: A 1D tensor containing sequential values.
    """
    start = _unwrap_if_constexpr(start)
    end = _unwrap_if_constexpr(end)
    layout = _unwrap_if_constexpr(layout)
    return _semantic.arange(start, end, layout)


@builtin
def convert_layout(value, layout, assert_trivial=False, _semantic=None):
    """
    Convert a tensor to a different distributed layout.

    Args:
        value (tensor): The input tensor.
        layout (DistributedLayout): The target layout.
        assert_trivial (bool): If True, asserts that the conversion is trivial (no data movement).

    Returns:
        tensor: The tensor with the new layout.
    """
    layout = _unwrap_if_constexpr(layout)
    return _semantic.convert_layout(value, layout, assert_trivial)


@builtin
def full(shape, value, dtype, layout=None, _semantic=None):
    """
    Create a tensor filled with a scalar value, with specified shape, dtype, and layout.

    Args:
        shape (Sequence[int]): The shape of the tensor.
        value (int or float): The fill value.
        dtype (dtype): The data type for the tensor.
        layout (Optional[DistributedLayout]): The layout of the output tensor, defaults to AutoLayout().

    Returns:
        tensor: A tensor where every element equals value.
    """
    shape = _unwrap_shape(shape)
    value = _unwrap_if_constexpr(value)
    dtype = _unwrap_if_constexpr(dtype)
    layout = _unwrap_if_constexpr(layout)
    return _semantic.full(shape, value, dtype, layout)


@builtin
def histogram(input, num_bins, mask=None, layout=None, _semantic=None, _generator=None):
    """
    Compute a histogram of a 1D integer tensor.

    Args:
        input (tensor): 1D tensor of integer values.
        num_bins (int): Number of bins. Bins have width 1 and start at 0.
        mask (Optional[tensor]): Boolean mask to exclude elements when False.
        layout (DistributedLayout): Destination layout of the output histogram.

    Returns:
        tensor: 1D int32 tensor of length `num_bins` with the requested layout.
    """
    num_bins = _unwrap_if_constexpr(num_bins)
    layout = _unwrap_if_constexpr(layout)
    if mask is not None:
        mask = _semantic.to_tensor(mask)
    return _semantic.histogram(input, num_bins, mask, layout)


@builtin
def allocate_shared_memory(element_ty, shape, layout, value=None, _semantic=None) -> shared_memory_descriptor:
    """
    Allocate shared memory for a tensor with the given element type, shape, and layout.

    Args:
        element_ty (dtype): The element data type.
        shape (Sequence[int]): The dimensions of the shared memory.
        layout (SharedLayout): The shared memory layout.
        value (tensor, optional): Initial value to copy into shared memory.

    Returns:
        shared_memory_descriptor: Descriptor for the allocated memory.
    """
    element_ty = _unwrap_if_constexpr(element_ty)
    shape = _unwrap_if_constexpr(shape)
    shape = [_unwrap_if_constexpr(s) for s in shape]
    layout = _unwrap_if_constexpr(layout)
    return _semantic.allocate_shared(element_ty, shape, layout, value)


@builtin
def set_auto_layout(value, layout, _semantic=None):
    """
    Set a tensor with AutoLayout to a concrete layout

    Args:
        value (tensor): The input tensor.
        layout (DistribtedLayout): The target layout.

    Returns:
        tensor: The tensor with the new layout.
    """
    layout = _unwrap_if_constexpr(layout)
    return _semantic.set_auto_layout(value, layout)


@builtin
def fp4_to_fp(src, elem_type, axis, _semantic=None):
    """
    Upcast a tensor from fp4 (e2m1) to another floating point type.
    """
    axis = _unwrap_if_constexpr(axis)
    elem_type = _unwrap_if_constexpr(elem_type)
    return _semantic.fp4_to_fp(src, elem_type, axis)


@builtin
def warp_specialize(functions_and_args, worker_num_warps, worker_num_regs=None, _semantic=None, _generator=None):
    """
    Create a warp-specialized execution region, partitioning work across warps.

    This forks the current execution into a "default partition" and an arbitrary number of
    "worker partitons". The default partition is executed in the same :code:`num_warps` warps as
    the parent region, and may accept tensor arguments and return tensors. Worker partitions are
    executed in additional warps, which sit idle while executing the parent region.

    Note that calling warp_specialize recursively is not supported.

    Args:
        functions_and_args (List[Tuple[Callable, Any]]): List of functions and arguments for each partition. The first of which is the default partition.
        worker_num_warps (List[int]): Number of warps used for each worker partition.
        worker_num_regs (List[int], optional): Number of registers for each worker partition.
            If not None, will be used by backend for dynamic register reallocation.

    Returns:
        Tuple[Any, ...]: Results from the default partition.
    """
    worker_num_warps = [_unwrap_if_constexpr(w) for w in worker_num_warps]
    if worker_num_regs is not None:
        worker_num_regs = [_unwrap_if_constexpr(r) for r in worker_num_regs]
    return _semantic.warp_specialize(functions_and_args, worker_num_warps, worker_num_regs, _generator)


@builtin
def num_warps(_semantic=None, _generator=None):
    """
    Returns the number of warps that execute the current context, including in warp-specialized regions.
    """
    return _semantic.num_warps(_generator)


@builtin
def num_ctas(_semantic=None):
    """
    Returns the number of CTAs in the current kernel
    """
    return _semantic.num_ctas()


@builtin
def barrier(*, cluster: bool = False, _semantic=None):
    """
    Insert a barrier to synchronize threads within a CTA, or across a cluster.

    Args:
        cluster (bool): Whether to synchronize across the CTA cluster.
    """
    cluster = _unwrap_if_constexpr(cluster)
    num_ctas = _unwrap_if_constexpr(_semantic.num_ctas())
    if num_ctas == 1 or not cluster:
        return _semantic.debug_barrier()
    _semantic.builder.create_cluster_barrier()


@builtin
def bank_conflicts(distr_ty, shared_ty, _semantic=None) -> int:
    """
    Count the bank conflicts per wavefront of each instruction generated when
    reading/writing the distributed tensor from/to the shared memory descriptor
    using ld.shared/st.shared instructions.

    We define a bank conflict of N to be the excess number of memory accesses that each
    wavefront needs to access the shared memory descriptor. When one uses no ld/st
    vectorization, this is equal to t he number of excess memory accesses per instruction.

    Args:
        distr_ty (distributed_type): The distributed tensor.
        shared_ty (shared_memory_descriptor_type): The shared memory descriptor.

    Returns:
        int: The number of bank conflicts.
    """
    distr_ty = _unwrap_if_constexpr(distr_ty)
    shared_ty = _unwrap_if_constexpr(shared_ty)
    return _semantic.bank_conflicts(distr_ty, shared_ty)


@builtin
def to_linear_layout(layout, shape, _semantic=None):
    layout = _unwrap_if_constexpr(layout)
    shape = _shape_check_impl(shape)
    return _semantic.to_linear_layout(layout, shape)


@builtin
def dot_fma(a, b, acc, _semantic=None):
    assert isinstance(a, tensor), "a must be a tensor"
    assert isinstance(b, tensor), "b must be a tensor"
    assert isinstance(acc, tensor), "acc must be a tensor"

    mma_layout = acc.type.layout
    assert isinstance(mma_layout, BlockedLayout), "acc must have a BlockedLayout"
    assert isinstance(a.type.layout, DotOperandLayout), "a must have a DotOperandLayout"
    assert isinstance(b.type.layout, DotOperandLayout), "b must have a DotOperandLayout"
    assert a.type.layout.parent == mma_layout, "a's parent layout must be the same as acc's layout"
    assert b.type.layout.parent == mma_layout, "b's parent layout must be the same as acc's layout"
    assert a.type.layout.operand_index == 0, "a's operand index must be 0"
    assert b.type.layout.operand_index == 1, "b's operand index must be 1"
    assert len(acc.shape) == 2 or len(acc.shape) == 3
    assert len(acc.shape) == len(a.shape) == len(b.shape)

    unified_dot_shape = acc.shape + a.shape[-1:]  # join batch/M/N and K in one list
    if math.prod(unified_dot_shape) > 2**19:
        dot_name = "batched dot" if len(acc.shape) == 3 else "dot"
        shape_str = "x".join([str(x) for x in unified_dot_shape])
        warnings.warn(f"Large {dot_name} FMA instruction size {shape_str} may have slow compile times")

    handle = _semantic.dot(a, b, acc, input_precision=None, max_num_imprecise_acc=None, out_dtype=acc.dtype).handle
    return tensor(handle, acc.type)

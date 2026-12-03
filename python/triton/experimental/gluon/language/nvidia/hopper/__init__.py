from __future__ import annotations
from triton.compiler.code_generator import unflatten_ir_values
from ..ampere import CachePolicy, FractionalEvictionPolicy, async_copy, mma_v2
from . import bulk, cluster, gdc, mbarrier, tma
from ... import _core

from typing import List, Tuple, TYPE_CHECKING
if TYPE_CHECKING:
    from triton._C.libtriton import ir

__all__ = [
    "CachePolicy",
    "FractionalEvictionPolicy",
    "async_copy",
    "async_store",
    "bulk",
    "cluster",
    "fence_async_shared",
    "gdc",
    "mbarrier",
    "mma_v2",
    "tma",
    "warpgroup_mma",
    "warpgroup_sparse_mma",
    "warpgroup_mma_wait",
]


def _check(cond, msg_fn, category=ValueError):
    if not cond:
        raise category(msg_fn())


@_core.builtin
def fence_async_shared(cluster=False, _semantic=None):
    """
    Order generic-proxy and asynchronous-proxy shared memory accesses.

    This fence does not wait for asynchronous operations to complete.

    You must add this fence explicitly to order a generic-proxy access before
    a conflicting async-proxy access across warp-specialized partitions.
    For ``cp.async`` and ``st.async``, the earlier access must have completed
    and be visible to the partition issuing the fence.

    Args:
        cluster (bool): Whether to fence across cluster. Defaults to False.
    """
    cluster = _core._unwrap_if_constexpr(cluster)
    _semantic.builder.create_fence_async_shared(cluster)


@_core.builtin
def async_store(dst, value, mbarrier, _semantic=None):
    """
    Store a tensor to shared memory asynchronously and signal an mbarrier on completion.
    Requires a CTA cluster with at least two CTAs.

    Args:
        dst (shared_memory_descriptor): Destination shared memory descriptor.
        value (tensor): Tensor whose contents to store.
        mbarrier (shared_memory_descriptor): Barrier signaled when the store completes.
    """
    _check(isinstance(value, _core.tensor), lambda: f"expected 'value' to be a tensor, but got a {type(value)}")
    _check(isinstance(mbarrier, _core.shared_memory_descriptor),
           lambda: f"expected 'mbarrier' to be a shared_memory_descriptor, but got a {type(mbarrier)}")
    _check(value.shape == dst.shape, lambda: f"source shape {value.shape} and destination shape {dst.shape} must match")
    _check(value.dtype == dst.dtype, lambda: f"source dtype {value.dtype} and destination dtype {dst.dtype} must match")
    _semantic.builder.create_async_shared_store(dst.handle, value.handle, mbarrier.handle)


class warpgroup_mma_accumulator_type(_core.base_type):
    tensor_type: _core.dtype

    def __init__(self, tensor_type: _core.dtype):
        self.tensor_type = tensor_type

    def __str__(self) -> str:
        return f"warpgroup_mma_accumulator<{self.tensor_type}>"

    def _unflatten_ir(self, handles: List[ir.value], cursor: int) -> Tuple[warpgroup_mma_accumulator, int]:
        return warpgroup_mma_accumulator(handles[cursor], self.tensor_type), cursor + 1

    def _flatten_ir_types(self, builder: ir.builder, out: List[ir.type]) -> None:
        self.tensor_type._flatten_ir_types(builder, out)

    def __eq__(self, other) -> bool:
        return type(self) is type(other) and self.tensor_type == other.tensor_type

    def mangle(self) -> str:
        return f"FT{self.tensor_type.mangle()}FT"


class warpgroup_mma_accumulator(_core.base_value):
    handle: ir.value
    type: warpgroup_mma_accumulator_type

    def __init__(self, handle, tensor_type: _core.dtype):
        self.handle = handle
        self.type = warpgroup_mma_accumulator_type(tensor_type)

    def _set_name(self, builder: ir.builder, name: str) -> None:
        self.handle.set_loc(builder.create_name_loc(name, self.handle.get_loc()))

    def _flatten_ir(self, handles: List[ir.value]) -> None:
        handles.append(self.handle)


@_core.builtin
def warpgroup_mma_init(value, _semantic=None):
    assert isinstance(value, _core.tensor)
    return warpgroup_mma_accumulator(value.handle, value.type)


@_core.builtin
def warpgroup_mma(a, b, acc, *, use_acc=True, precision=None, max_num_imprecise_acc=None, is_async=False,
                  _semantic=None):
    """
    Perform warpgroup MMA (Tensor Core) operations.
    acc = a * b + (acc if use_acc else 0)

    Args:
        a (tensor or shared_memory_descriptor): Left hand side operand.
        b (shared_memory_descriptor): Right hand side operand.
        acc (tensor): Accumulator tensor.
        use_acc (bool): Whether to use the initial value of the accumulator. Defaults to True.
        precision (str, optional): Dot input precision. Defaults to builder default.
        max_num_imprecise_acc (int): Max imprecise accumulations. Used for fp8 -> fp32 dot. Determines how many accumulation are done in limited precision. Defaults to None, which means no upcasting is done.
        is_async (bool): Whether operation is asynchronous. Defaults to False.

    Returns:
        tensor or warpgroup_mma_accumulator: Returns the result if synchronous, or a token to load the value once computed if asynchronous.
    """
    return _warpgroup_mma(a, b, acc, use_acc, precision, max_num_imprecise_acc, is_async, _semantic)


@_core.builtin
def warpgroup_sparse_mma(a, b, acc, sparsity_metadata, *, use_acc=True, max_num_imprecise_acc=None, is_async=False,
                         _semantic=None, _generator=None):
    """Perform Hopper 2:4 sparse WGMMA with an FP32 accumulator.

    A holds the two selected values per group of four, in increasing position order.
    Supply A in registers or shared memory and dense B in shared memory.
    Use one CTA with warps along M and one logical K tile. The MMA layout uses
    the stored K of A. Matching FP16/BF16 inputs use K=32. FP8 inputs use K=64
    and may independently be E4M3 or E5M2. FP8 shared operands must be K-major.
    For FP8, leave max_num_imprecise_acc unset for native accumulation or set it
    to 64 to add the instruction result to the initial accumulator in FP32.

    Pass [M, K // 32] int32 or uint32 metadata in registers. Each nibble encodes
    the first position in bits 0–1 and the second in bits 2–3, low nibble first.
    FP8 words are consecutive along K. For FP16/BF16, pair rows r and r+8 with
    bit 3 of r clear. Word r packs the first four selectors from both rows and
    word r+8 packs the last four. Row r occupies the low half of each word.

    Accumulation and waits follow warpgroup_mma. With is_async=True, pass the
    returned accumulator to warpgroup_mma_wait before reading the result.
    """
    m = a.type.shape[0]
    words = 2 if a.dtype.is_fp8() else 1
    warps = _semantic.num_warps(_generator).value
    if m % 64 or warps % 4:
        raise ValueError("sparse WGMMA requires multiples of 64 rows and four warps")
    if (not isinstance(sparsity_metadata, _core.tensor) or sparsity_metadata.dtype not in (_core.int32, _core.uint32)
            or list(sparsity_metadata.type.shape) != [m, words]):
        raise ValueError(f"sparse WGMMA requires [{m}, {words}] int32 or uint32 metadata")
    return _warpgroup_mma(a, b, acc, use_acc, None, max_num_imprecise_acc, is_async, _semantic, sparsity_metadata,
                          warps)


def _warpgroup_mma(a, b, acc, use_acc, precision, max_num_imprecise_acc, is_async, _semantic, metadata=None,
                   warps=None):
    use_acc = _semantic.to_tensor(use_acc)

    precision = _core._unwrap_if_constexpr(precision)
    if precision is None:
        precision = _semantic.builder.options.default_dot_input_precision

    precision = _semantic._str_to_dot_input_precision(precision)

    K = b.type.shape[-2]
    max_num_imprecise_acc = _core._unwrap_if_constexpr(max_num_imprecise_acc)
    if max_num_imprecise_acc is None:
        if a.dtype.is_fp8() and b.dtype.is_fp8():
            max_num_imprecise_acc = _semantic.builder.options.max_num_imprecise_acc_default
        else:
            max_num_imprecise_acc = 0
    else:
        if a.dtype.is_fp8() and b.dtype.is_fp8() and max_num_imprecise_acc > K:
            raise ValueError(f"max_num_imprecise_acc ({max_num_imprecise_acc}) must be <= K ({K})")

    is_async = _core._unwrap_if_constexpr(is_async)

    args = (a.handle, b.handle, acc.handle, use_acc.handle, precision, max_num_imprecise_acc, is_async)
    if metadata is None:
        handle = _semantic.builder.create_warpgroup_mma(*args)
    else:
        handle = _semantic.builder.create_warpgroup_sparse_mma(*args, metadata.handle, warps)
    tensor_ty = acc.type.tensor_type if isinstance(acc, warpgroup_mma_accumulator) else acc.type
    if is_async:
        return warpgroup_mma_accumulator(handle, tensor_ty)
    else:
        return _core.tensor(handle, tensor_ty)


@_core.builtin
def warpgroup_mma_wait(num_outstanding=0, deps=None, _semantic=None):
    """
    Wait until `num_outstanding` or less warpgroup MMA operations are in-flight.

    Args:
        num_outstanding (int): Number of outstanding warpgroup MMA operations to wait for. Defaults to 0.
        deps (Sequence[tensor]): List of dependencies that need to be kept alive while the mma is unfinished.
    """
    if deps is None:
        raise ValueError("warpgroup_mma_wait deps must be given")
    deps_handles = [x.handle for x in deps] if deps is not None else []
    num_outstanding = _core._unwrap_if_constexpr(num_outstanding)
    results = _semantic.builder.create_warpgroup_mma_wait(deps_handles, num_outstanding)
    result_types = [dep.type.tensor_type if isinstance(dep, warpgroup_mma_accumulator) else dep.type for dep in deps]
    results = unflatten_ir_values(results, result_types)
    if len(deps) == 1:
        return next(results)
    return tuple(results)

from __future__ import annotations
from triton.compiler.code_generator import unflatten_ir_values
from ..ampere import CachePolicy, FractionalEvictionPolicy, async_copy, mma_v2
from . import bulk, cluster, gdc, mbarrier, tma
from ... import _core
from ..._layouts import DotOperandLayout, NVMMADistributedLayout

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
    "fence_async_global",
    "fence_async_shared",
    "fence_sync_restrict",
    "gdc",
    "mbarrier",
    "mma_v2",
    "tma",
    "warpgroup_mma",
    "warpgroup_mma_wait",
]


def _check(cond, msg_fn, category=ValueError):
    if not cond:
        raise category(msg_fn())


@_core.builtin
def fence_async_global(_semantic=None):
    """
    Order generic-proxy and asynchronous-proxy global memory accesses.

    When another CTA publishes generic stores with release/acquire atomics,
    issue this fence in the consuming CTA after the acquire and before TMA
    accesses those stores. This fence does not wait for asynchronous operations
    to complete.
    """
    _semantic.builder.create_fence_async_global()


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
def fence_sync_restrict(kind, _semantic=None):
    """
    Issue a cluster-scope fence restricted to shared memory on SM90 or newer.

    Place a release before signaling or an acquire after observing the signal.
    The fence alone does not synchronize threads or wait for async operations.

    Args:
        kind (constexpr str): Select the ordering and proxy.

            * ``"release"`` releases prior CTA shared-memory accesses.
            * ``"acquire"`` acquires cluster shared memory for subsequent accesses.
            * ``"async_release"`` and ``"async_acquire"`` provide the corresponding
              ordering from the generic proxy to the async proxy.
            * ``"async_release_read"`` releases only the issuing thread's prior
              generic cluster shared-memory reads to the async proxy. This
              non-cumulative fence requires PTX 9.4. Other kinds require PTX 8.6.
    """
    kind = _core._unwrap_if_constexpr(kind)
    _check(isinstance(kind, str), lambda: "fence_sync_restrict kind must be a constexpr string", TypeError)
    _semantic.builder.create_fence_sync_restrict(kind)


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
    use_acc = _semantic.to_tensor(use_acc)

    precision = _core._unwrap_if_constexpr(precision)
    if precision is None:
        precision = _semantic.builder.options.default_dot_input_precision

    precision = _semantic._str_to_dot_input_precision(precision)

    K = a.type.shape[-1]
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

    handle = _semantic.builder.create_warpgroup_mma(a.handle, b.handle, acc.handle, use_acc.handle, precision,
                                                    max_num_imprecise_acc, is_async)
    tensor_ty = acc.type.tensor_type if isinstance(acc, warpgroup_mma_accumulator) else acc.type
    if is_async:
        return warpgroup_mma_accumulator(handle, tensor_ty)
    else:
        return _core.tensor(handle, tensor_ty)


def _guard_wait_fragment(fragment, semantic):
    _check(
        isinstance(fragment, _core.tensor) and isinstance(fragment.type, _core.distributed_type),
        lambda: "schedule_after must select a ready, distributed BF16 tensor")
    layout = fragment.type.layout
    _check(
        fragment.dtype == _core.bfloat16 and isinstance(layout, DotOperandLayout) and layout.operand_index == 0
        and layout.k_width == 2 and isinstance(layout.parent, NVMMADistributedLayout) and layout.parent.version[0] == 3,
        lambda: "schedule_after must select a BF16 register A operand for Hopper WGMMA")
    linear = _core._unwrap_if_constexpr(semantic.to_linear_layout(layout, fragment.type.shape))
    # The elementwise lowering skips replicated register bases and packs BF16 pairs into words.
    elements = 1 << sum(any(basis) for basis in linear.reg_bases)
    _check(elements >= 2, lambda: "schedule_after needs at least two BF16 elements per thread")
    words = elements // 2

    # The predicate is true for every u32, so the branch is uniform even when the
    # fragment is not. Tied inputs and outputs preserve the fragment bit for bit
    # on the taken path. The fallthrough definitions make the remaining words
    # live on that path through the join when PTXAS retains the branch.
    asm = ["{", ".reg .pred ready;", f"setp.le.u32 ready, ${words}, 0xffffffff;", "@ready bra.uni WAIT_FRAGMENT_READY;"]
    asm += [f"mov.b32 ${word}, 0;" for word in range(1, words)]
    asm += ["WAIT_FRAGMENT_READY:", "}"]
    constraints = ",".join(["=r"] * words + [str(word) for word in range(words)])
    return _core.inline_asm_elementwise("\n".join(asm), constraints, [fragment], _core.bfloat16, is_pure=False,
                                        pack=elements, _semantic=semantic)


@_core.builtin
def warpgroup_mma_wait(num_outstanding=0, deps=None, *, schedule_after=None, _semantic=None):
    """
    Wait until `num_outstanding` or less warpgroup MMA operations are in-flight.

    Args:
        num_outstanding (int): Number of outstanding warpgroup MMA operations to wait for. Defaults to 0.
        deps (Sequence[tensor]): Values to keep live across the wait. Use the returned values
            for operations that depend on completion of the outstanding MMAs.
        schedule_after (int, optional): Index of a ready BF16 register A operand in `deps`.
            Apply an experimental PTXAS scheduling hint to keep its producer ahead of the wait.
            The fragment must be safe to read before the wait. Defaults to None.

    PTXAS controls the final instruction order. The scheduling hint depends on
    PTXAS retaining the register dependency through the guard's control flow.
    """
    if deps is None:
        raise ValueError("warpgroup_mma_wait deps must be given")
    schedule_after = _core._unwrap_if_constexpr(schedule_after)
    if schedule_after is not None:
        _check(
            type(schedule_after) is int and 0 <= schedule_after < len(deps),
            lambda: "schedule_after must be an index into deps")
        deps = list(deps)
        deps[schedule_after] = _guard_wait_fragment(deps[schedule_after], _semantic)
    deps_handles = [x.handle for x in deps]
    num_outstanding = _core._unwrap_if_constexpr(num_outstanding)
    results = _semantic.builder.create_warpgroup_mma_wait(deps_handles, num_outstanding)
    result_types = [dep.type.tensor_type if isinstance(dep, warpgroup_mma_accumulator) else dep.type for dep in deps]
    results = unflatten_ir_values(results, result_types)
    if len(deps) == 1:
        return next(results)
    return tuple(results)

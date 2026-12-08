from ..blackwell.tma import (
    async_gather,
    async_scatter,
    async_atomic_add,
    async_atomic_and,
    async_atomic_max,
    async_atomic_min,
    async_atomic_or,
    async_atomic_xor,
    async_load_im2col,
    async_store,
    make_tensor_descriptor,
    store_wait,
    tensor_descriptor,
    tensor_descriptor_type,
)
from ..hopper.tma import (
    _emit_alignment_check,
    _tma_cache_policy,
    tensor_descriptor_im2col,
    tensor_descriptor_im2col_type,
)
from ..._core import _unwrap_if_constexpr, builtin

__all__ = [
    "async_atomic_add",
    "async_atomic_and",
    "async_atomic_max",
    "async_atomic_min",
    "async_atomic_or",
    "async_atomic_xor",
    "async_gather",
    "async_load",
    "async_load_im2col",
    "async_scatter",
    "async_store",
    "store_wait",
    "tensor_descriptor",
    "tensor_descriptor_im2col",
    "tensor_descriptor_type",
    "tensor_descriptor_im2col_type",
    "make_tensor_descriptor",
]


@builtin
def async_load(tensor_desc, coord, barrier, result, pred=True, multicast=False, report_validity="none",
               cache_policy=None, _semantic=None):
    """
    Load data from global memory to shared memory using TMA.

    Args:
        tensor_desc: Tensor descriptor (tiled).
        coord: Coordinates in the source tensor.
        barrier: Barrier for synchronization.
        result: Destination memory descriptor.
        pred: Predicate for conditional execution.
        multicast: Enable multicast.
        cache_policy: Optional compile-time L2 eviction policy.
        report_validity: Optional payload validity mode carried on the TMA
            completion barrier. Validity reporting does not support two-CTA
            TMA mode. Supported values are:

            - ``"none"``: disable payload inspection.
            - ``"auto"``: sample one element in each aligned 16-byte chunk.
              The descriptor dtype selects the sentinel: ``0x8`` for native
              packed ``float4e2m1x2``, ``0x80`` for signed FP8 formats,
              ``0x8000`` for FP16/BF16, and ``0x80000000`` for FP32.
              These patterns encode negative zero, except in FP8 formats
              without signed zero, where ``0x80`` encodes NaN. Integer types
              and unsigned ``float8e8m0fnu`` are unsupported.
            - ``"full"``: match each byte against ``0xff``, regardless of
              the descriptor dtype.

            A sentinel match prevents the mbarrier conditional phase from
            completing. Use
            ``rubin.mbarrier.wait(..., phase_type="conditional")`` to
            consume the load and ``rubin.mbarrier.test_wait_validity(...)`` to
            decide whether to retry it.
    """
    if _semantic.builder.options.enable_iisan:
        _emit_alignment_check(tensor_desc, coord, "async_load", "innermost coordinate", _semantic=_semantic)

    coord = _semantic._convert_to_ir_values(coord, require_i64=False)
    pred = _semantic.to_tensor(pred)
    multicast = _unwrap_if_constexpr(multicast)
    report_validity = _semantic._str_to_report_validity(_unwrap_if_constexpr(report_validity), tensor_desc.dtype)
    cache_policy = _tma_cache_policy(cache_policy, _semantic.builder)

    _semantic.builder.create_async_tma_copy_global_to_local(
        tensor_desc.handle,
        coord,
        barrier.handle,
        result.handle,
        pred.handle,
        multicast,
        None,
        cache_policy,
        report_validity,
    )

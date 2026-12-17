from triton._C.libtriton import ir
from ..ampere.mbarrier import MBarrierLayout, _mbarrier_ordering, allocate_mbarrier, init, invalidate, wait
from ..._core import _unwrap_if_constexpr, builtin

__all__ = [
    "allocate_mbarrier",
    "arrive",
    "expect",
    "init",
    "invalidate",
    "MBarrierLayout",
    "wait",
]


@builtin
def expect(mbarrier, bytes_per_cta=None, pred=True, *, from_cta=None, _semantic=None):
    """
    Expect a specific number of bytes being copied. When they are copied, the barrier is signaled.

    Args:
        mbarrier (shared_memory_descriptor): Barrier that will be signaled when the operation is complete.
        bytes_per_cta (int): Expected byte count per CTA.
        pred (bool): Scalar predicate. Operation is skipped if predicate is False. Defaults to True.
        from_cta (int, optional): Mask of CTA-ID bits preserved when routing the arrival, in
            ``[0, num_ctas - 1]``. Defaults to ``num_ctas - 1``, which arrives from each CTA to itself; ``0``
            routes from CTA 0 to every CTA.
    """
    bytes_per_cta = _unwrap_if_constexpr(bytes_per_cta)
    from_cta = _unwrap_if_constexpr(from_cta)
    pred = _semantic.to_tensor(pred)
    _semantic.builder.create_mbarrier_expect(mbarrier.handle, bytes_per_cta, pred.handle, from_cta)


@builtin
def arrive(mbarrier, *, count=1, pred=True, from_cta=None, sem=None, scope=None, participation="partition",
           _semantic=None):
    """
    Arrive at an mbarrier with a specified count.

    Args:
        mbarrier (shared_memory_descriptor): Barrier to be signalled.
        count (int): Total credits per issuing CTA partition. Defaults to 1.
        sem (str): "release" (default) or "relaxed" to signal without a memory release.
        scope (str): Synchronization scope, "cta" (default) or "cluster". The barrier descriptor determines routing.
        participation (str): Divide count between "warp" leaders or all "thread" lanes.
            Default is "partition". The count must be divisible by the number of issuers.
        pred (bool): Scalar predicate. Operation is skipped if predicate is False. Defaults to True.
        from_cta (int, optional): Mask of CTA-ID bits preserved when routing the arrival, in
            ``[0, num_ctas - 1]``. Defaults to ``num_ctas - 1``, which arrives from each CTA to itself; ``0``
            routes from CTA 0 to every CTA.
    """
    count = _unwrap_if_constexpr(count)
    multicast_cta = 0
    from_cta = _unwrap_if_constexpr(from_cta)
    pred = _semantic.to_tensor(pred)
    sem, cluster = _mbarrier_ordering(sem, scope, "release", _semantic)
    participation = _unwrap_if_constexpr(participation)
    if participation not in ("partition", "warp", "thread"):
        raise ValueError("invalid mbarrier arrival participation")
    if from_cta is not None and (sem == ir.MEM_SEMANTIC.RELAXED or participation != "partition"):
        raise ValueError("relaxed or distributed arrivals do not support from_cta routing")
    _semantic.builder.create_mbarrier_arrive(mbarrier.handle, count, pred.handle, from_cta, multicast_cta, sem=sem,
                                             cluster=cluster, per_warp=participation == "warp",
                                             per_thread=participation == "thread")

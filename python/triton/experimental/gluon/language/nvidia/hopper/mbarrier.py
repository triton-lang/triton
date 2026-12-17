from triton._C.libtriton import gluon_ir, ir
from ..ampere.mbarrier import MBarrierLayout, allocate_mbarrier, init, invalidate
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


def _mbarrier_ordering(sem, scope, default_sem, semantic):
    sem = _unwrap_if_constexpr(sem)
    scope = _unwrap_if_constexpr(scope)
    if sem is None and scope is None:
        return None, None
    if sem is None:
        sem = default_sem
    if not isinstance(sem, str) or sem not in (default_sem, "relaxed"):
        raise ValueError(f'mbarrier sem must be "{default_sem}" or "relaxed"')
    if scope is None:
        scope = "cta"
    scopes = {"cta": gluon_ir.MBARRIER_SCOPE.CTA, "cluster": gluon_ir.MBARRIER_SCOPE.CLUSTER}
    if not isinstance(scope, str) or scope not in scopes:
        raise ValueError('mbarrier scope must be "cta" or "cluster"')
    return semantic._str_to_sem(sem), scopes[scope]


@builtin
def wait(mbarrier, phase, pred=True, deps=(), *, sem=None, scope=None, _semantic=None):
    """
    Wait until the mbarrier completes the requested phase.

    Args:
        mbarrier (shared_memory_descriptor): The barrier to wait on.
        phase (int): The phase parity to wait for.
        pred (bool): Skip the wait if False. Defaults to True.
        deps (Sequence[shared_memory_descriptor]): Allocations to keep live until the wait completes.
        sem (str): "acquire" (default) or "relaxed" to wait without acquiring memory.
            For a TMEM handoff, call ``tcgen05_fence(sem="acquire")`` after a relaxed wait.
        scope (str): Synchronization scope, "cta" (default) or "cluster".
    """
    phase = _semantic.to_tensor(phase)
    pred = _semantic.to_tensor(pred)
    deps = [x.handle for x in deps]
    sem, scope = _mbarrier_ordering(sem, scope, "acquire", _semantic)
    _semantic.builder.create_mbarrier_wait(mbarrier.handle, phase.handle, pred.handle, deps, sem=sem, scope=scope)


@builtin
def arrive(mbarrier, *, count=1, pred=True, from_cta=None, sem=None, scope=None, participation="partition",
           _semantic=None):
    """
    Arrive at an mbarrier with a specified count.

    Args:
        mbarrier (shared_memory_descriptor): Barrier to be signalled.
        count (int): Total credits per issuing CTA partition. Defaults to 1.
        sem (str): "release" (default) or "relaxed" to signal without a memory release.
            For a TMEM handoff, call ``tcgen05_fence(sem="release")`` before a relaxed arrival.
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
    sem, scope = _mbarrier_ordering(sem, scope, "release", _semantic)
    participation = _unwrap_if_constexpr(participation)
    if participation not in ("partition", "warp", "thread"):
        raise ValueError("invalid mbarrier arrival participation")
    if from_cta is not None and (sem == ir.MEM_SEMANTIC.RELAXED or participation != "partition"):
        raise ValueError("relaxed or distributed arrivals do not support from_cta routing")
    _semantic.builder.create_mbarrier_arrive(mbarrier.handle, count, pred.handle, from_cta, multicast_cta, sem=sem,
                                             scope=scope, per_warp=participation == "warp",
                                             per_thread=participation == "thread")

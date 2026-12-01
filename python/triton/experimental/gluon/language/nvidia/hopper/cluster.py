from __future__ import annotations

from triton.language import core
from triton.experimental.gluon.language._core import builtin, _unwrap_if_constexpr

__all__ = ["barrier", "first_ctaid", "num_ctas"]


@builtin
def num_ctas(_semantic=None):
    """
    Return the number of CTAs in the running cluster as a uniform int32 scalar.

    With :ref:`cluster-fallback`, this is either ``gl.num_ctas()`` or 2.
    Use it to select the barrier protocol for the participating CTAs.
    """
    if not _semantic.builder.options.cluster_fallback:
        return _semantic.to_tensor(_semantic.builder.options.num_ctas)
    return core.extern_elementwise("", "", [], {
        (): ("llvm.nvvm.read.ptx.sreg.cluster.nctaid.x", core.int32),
    }, is_pure=True, _semantic=_semantic)


@builtin
def first_ctaid(dim, _semantic=None):
    """Return the running cluster's first CTA grid coordinate along dim (0=x, 1=y, 2=z)."""
    dim = _unwrap_if_constexpr(dim)
    if dim != 0 or _semantic.builder.options.num_ctas == 1:
        return _semantic.program_id(dim)

    # CUDA numbers clusters of each size as if the whole grid used that size.
    cluster_x = core.extern_elementwise("", "", [], {
        (): ("llvm.nvvm.read.ptx.sreg.clusterid.x", core.int32),
    }, is_pure=True, _semantic=_semantic)
    return _semantic.mul(cluster_x, num_ctas(_semantic=_semantic), sanitize_overflow=False)


@builtin
def barrier(relaxed: bool = False, _semantic=None):
    """
    Barrier that synchronizes across the CTA cluster.

    Args:
        relaxed (bool): Whether to use relaxed arrival semantics. Defaults to
            False.
    """
    relaxed = _unwrap_if_constexpr(relaxed)
    _semantic.builder.create_cluster_barrier(relaxed)

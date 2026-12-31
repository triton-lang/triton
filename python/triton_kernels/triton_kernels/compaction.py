import torch
from .compaction_details._masked_compaction import _masked_compaction
from .tensor import Tensor


def compaction(yv, yi, bitmask, sentinel=-1):
    """
    Return compacted copies of *yv* and *yi* based on a per-row bitmask.

    Only the elements whose index appears among the active bits of *bitmask*
    are kept; the rest are replaced by *sentinel*.  Kept elements preserve
    their original left-to-right order.

    Parameters
    ----------
    yv : torch.Tensor, shape (B, K)
        Values tensor.
    yi : torch.Tensor, shape (B, K)
        Integer indices (0 ≤ index < 32 * M, where M = 1 for 1D *bitmask*) associated with *yv*.
    bitmask : torch.Tensor or Tensor, shape (B,) **or** (B, M)
        Per-row packed 32-bit word mask of active indices.
    sentinel : int, default -1
        Value written into dropped positions of the returned tensors.

    Returns
    -------
    (yv_out, yi_out) : Tuple[torch.Tensor, torch.Tensor], each shape (B, K)
        New contiguous tensors with the same dtype/device as the inputs.

    """

    assert yv.ndim == 2 and yv.shape == yi.shape
    n_rows, n_cols = yi.shape
    ret_yv = torch.empty_like(yv, memory_format=torch.contiguous_format)
    ret_yi = torch.empty_like(yi, memory_format=torch.contiguous_format)
    if isinstance(bitmask, Tensor):
        bitmask = bitmask.storage.data
    if bitmask.ndim == 1:
        bitmask = bitmask.unsqueeze(-1)
    assert bitmask.ndim == 2 and bitmask.shape[0] >= n_rows
    if n_rows == 0:
        return ret_yv, ret_yi

    _masked_compaction[(n_rows, )](
        yv, yv.stride(0), yv.stride(1),  # values
        yi, yi.stride(0), yi.stride(1),  # indices
        bitmask, bitmask.stride(0), bitmask.stride(1),  # bitmask
        ret_yv, ret_yi,  # outputs
        sentinel,  # sentinel
        K=n_cols  # constants
    )
    return ret_yv, ret_yi


def compaction_torch(yv: torch.Tensor, yi: torch.Tensor, bitmask: torch.Tensor, sentinel=-1):
    """
    reference implementation of `masked_compact`
    """
    if bitmask.ndim == 1:
        bitmask = bitmask.unsqueeze(-1)
    assert yv.ndim == 2 and yv.shape == yi.shape
    assert bitmask.ndim == 2 and bitmask.shape[0] >= yi.shape[0]
    device = yi.device
    # Expand bitmask to a boolean matrix of active bits  (B, 32)
    w = (1 << torch.arange(32, device=device, dtype=bitmask.dtype))
    bits = (bitmask.unsqueeze(-1) & w) != 0
    mask = bits.flatten(start_dim=1)
    # For every yi element decide whether it should be kept
    keep = mask.gather(1, yi.long())
    # Build a stable permutation that brings all "keep" items forward
    #    False→0, True→1  ==> invert so kept==0, dropped==1, then argsort
    order = (~keep).to(torch.int).argsort(dim=1, stable=True)
    # Re‑order tensors according to above permutation
    yi_sorted = yi.gather(1, order)
    yv_sorted = yv.gather(1, order)
    # fill relevant positions with sentinel
    keep_sorted = keep.gather(1, order)
    yi_sorted[~keep_sorted] = sentinel
    yv_sorted[~keep_sorted] = sentinel
    return yv_sorted, yi_sorted

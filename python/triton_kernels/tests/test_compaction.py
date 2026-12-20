import pytest
import torch
from triton_kernels.compaction import compaction, compaction_torch


@pytest.mark.parametrize("n_tokens, n_cols, k, p", [
    (8192, 64, 4, 0.5),
    (8192, 64, 4, 1.0),
    (131, 128, 16, 0.6),
    (496, 128, 16, 0.),
])
def test_compaction(n_tokens, n_cols, k, p, device):
    yi = torch.rand((n_tokens, n_cols), device=device).argsort(dim=-1)
    yi = yi[:, :k].to(torch.int32)
    yv = torch.randn((n_tokens, k), dtype=torch.bfloat16, device=device)
    # "drop" indices from yi with probability `p`
    mask = torch.zeros((n_tokens, n_cols), dtype=torch.int32, device=device)
    keep = (torch.rand(yi.shape, device=device) < p)
    if keep.any():
        rows = torch.arange(yi.size(0), device=device).unsqueeze(1).expand_as(yi)
        mask[rows[keep], yi[keep]] = 1
    chunks = mask.view(*mask.shape[:-1], -1, 32)
    weights = (1 << torch.arange(32, dtype=torch.int32, device=device))
    bitmask = (chunks.int() * weights).sum(dim=-1)
    yv_ref, yi_ref = compaction_torch(yv, yi, bitmask)
    yv_tri, yi_tri = compaction(yv, yi, bitmask)
    assert torch.all(yi_ref == yi_tri)
    assert torch.all(yv_ref == yv_tri)


@pytest.mark.parametrize("layout", ["contiguous", "strided", "expanded"])
def test_compaction_1d_bitmask(layout, device):
    n_tokens, k = 37, 8
    yi = torch.rand((n_tokens, 32), device=device).argsort(dim=-1)[:, :k].to(torch.int32).contiguous()
    yv = torch.randn((n_tokens, k), dtype=torch.float32, device=device)
    base = torch.randint(-2**31, 2**31 - 1, (n_tokens * 2, ), dtype=torch.int32, device=device)
    bitmask_1d = {
        "contiguous": base[:n_tokens].contiguous(), "strided": base[::2], "expanded":
        torch.tensor([0x8055AA55 - 2**32], dtype=torch.int32, device=device).expand(n_tokens)
    }[layout]
    yv_ref, yi_ref = compaction_torch(yv, yi, bitmask_1d)
    yv_tri, yi_tri = compaction(yv, yi, bitmask_1d)
    yv_2d, yi_2d = compaction(yv, yi, bitmask_1d.unsqueeze(-1))
    assert torch.equal(yi_tri, yi_ref) and torch.equal(yv_tri, yv_ref)
    assert torch.equal(yi_tri, yi_2d) and torch.equal(yv_tri, yv_2d)


@pytest.mark.parametrize("layout", ["sliced", "transposed", "expanded_yi", "expanded_both"])
def test_compaction_non_contiguous_inputs(layout, device):
    b, k = 32, 8
    yv_base = torch.arange(b * 2 * k, dtype=torch.float32, device=device).reshape(b, 2 * k)
    yi_base = (torch.arange(b * 2 * k, dtype=torch.int32, device=device) % 64).reshape(b, 2 * k)
    yv_t = torch.arange(k * b, dtype=torch.float32, device=device).reshape(k, b).T
    yi_t = (torch.arange(k * b, dtype=torch.int32, device=device) % 64).reshape(k, b).T
    yi_row = torch.arange(k, dtype=torch.int32, device=device).expand(b, k)
    yv_row = torch.arange(k, dtype=torch.float32, device=device).expand(b, k)
    yi_col = (torch.arange(b, dtype=torch.int32, device=device) % 64).unsqueeze(1).expand(b, k)
    yv, yi = {
        "sliced": (yv_base[:, :k], yi_base[:, :k]), "transposed": (yv_t, yi_t), "expanded_yi":
        (yv_base[:, :k].contiguous(), yi_row), "expanded_both": (yv_row, yi_col)
    }[layout]
    bitmask = torch.full((b, 2), 0x55AA55AA, dtype=torch.int32, device=device)
    yv_ref, yi_ref = compaction_torch(yv, yi, bitmask)
    yv_tri, yi_tri = compaction(yv, yi, bitmask)
    assert yv_tri.is_contiguous() and yi_tri.is_contiguous()
    assert torch.equal(yi_tri, yi_ref) and torch.equal(yv_tri, yv_ref)

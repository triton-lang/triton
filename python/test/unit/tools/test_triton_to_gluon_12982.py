import importlib.util
import sys

import pytest
import torch
import triton
import triton.language as tl

from triton.tools.triton_to_gluon_translator.target import TranslatorTarget
from triton.tools.triton_to_gluon_translator.translator import convert_triton_to_gluon


@triton.jit
def split_16x2_regression(x_ptr, out_ptr):
    rows = tl.arange(0, 16)[:, None]
    cols = tl.arange(0, 2)[None, :]
    x = tl.load(x_ptr + rows * 2 + cols)
    lhs, rhs = tl.split(x)
    tl.store(out_ptr + tl.arange(0, 16), lhs + rhs)


@triton.jit
def split_8x2x2_regression(x_ptr, out_ptr):
    rows = tl.arange(0, 8)[:, None, None]
    groups = tl.arange(0, 2)[None, :, None]
    cols = tl.arange(0, 2)[None, None, :]
    x = tl.load(x_ptr + rows * 4 + groups * 2 + cols)
    lhs, rhs = tl.split(x)
    out_rows = tl.arange(0, 8)[:, None]
    out_groups = tl.arange(0, 2)[None, :]
    tl.store(out_ptr + out_rows * 2 + out_groups, lhs + rhs)


@triton.jit
def split_4x2_regression(x_ptr, out_ptr):
    rows = tl.arange(0, 4)[:, None]
    cols = tl.arange(0, 2)[None, :]
    x = tl.load(x_ptr + rows * 2 + cols)
    lhs, rhs = tl.split(x)
    tl.store(out_ptr + tl.arange(0, 4), lhs + rhs)


CASES = [
    (split_16x2_regression, (16, 2)),
    (split_8x2x2_regression, (8, 2, 2)),
    (split_4x2_regression, (4, 2)),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kernel, shape", CASES)
@pytest.mark.parametrize("num_warps", [1, 2, 4, 8])
def test_small_split_layouts_sm100(tmp_path, kernel, shape, num_warps):
    source = convert_triton_to_gluon([kernel], target=TranslatorTarget("sm100"))
    mod_path = tmp_path / f"{kernel.__name__}.py"
    mod_path.write_text(source)
    spec = importlib.util.spec_from_file_location(kernel.__name__, mod_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[kernel.__name__] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)

    x = torch.arange(torch.tensor(shape).prod().item(), device="cuda", dtype=torch.float32)
    out = torch.empty(x.numel() // 2, device="cuda", dtype=torch.float32)
    module.__dict__[kernel.__name__][(1,)](x, out, num_warps=num_warps)
    torch.cuda.synchronize()
    expected = x.reshape(-1, 2).sum(dim=-1)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)

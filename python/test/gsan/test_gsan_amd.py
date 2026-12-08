"""GSan tests of AMD-only behavior."""

from __future__ import annotations

import re

import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import (is_hip, is_hip_cdna5)
from triton.backends.compiler import GPUTarget
from triton.experimental.gsan._testing_utils import atomic_poll
from gsan_helpers import _assert_no_gsan_runtime_output, _write_blocks_kernel

pytestmark = pytest.mark.skipif(not is_hip_cdna5(), reason="requires AMD gfx1250")


@triton.jit
def _gsan_empty_tl_kernel(out_ptr):
    # Wave-size agnostic, unlike the Gluon _gsan_empty_kernel's 32-lane layout.
    tl.store(out_ptr, 0)


def test_gsan_uses_all_available_shared_memory(with_gsan):
    out = torch.empty(4, dtype=torch.int32, device="cuda")
    compiled = _gsan_empty_tl_kernel.warmup(out, grid=(1, ))

    device = triton.runtime.driver.active.get_current_device()
    max_shared = triton.runtime.driver.active.utils.get_device_properties(device)["max_shared_mem"]
    assert compiled.metadata.min_shared_mem == max_shared
    # AMD LDS is all static, so the reservation must reach the code object's
    # LDS size to limit residency to one block per CU.  More than half of the
    # limit already prevents a second block; above the limit cannot launch.
    code_object_lds = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", compiled.asm["amdgcn"]).group(1))
    assert max_shared // 2 < code_object_lds <= max_shared


@pytest.mark.skipif(not is_hip(), reason="AMD target check")
def test_gsan_rejects_unsupported_amd_target():
    # Targets other than gfx1250 must fail at compile time.
    src = triton.compiler.ASTSource(fn=_write_blocks_kernel, signature={"ptr": "*i32", "n_elements": "i32"},
                                    constexprs={"BLOCK_SIZE": 128})
    with pytest.raises(ValueError, match="GSan is not supported on gfx1200"):
        triton.compile(src, target=GPUTarget("hip", "gfx1200", 32), options={"instrumentation_mode": "gsan"})


@triton.jit
def _cas_handoff_kernel(payload_ptr, flag_ptr, arrived_ptr, out_ptr):
    pid = tl.program_id(0)
    if pid == 0:
        # Wait until the consumer is resident, so the two blocks hold distinct
        # GSan identities (slots).
        atomic_poll(arrived_ptr, 1)
        tl.store(payload_ptr, 42)
        tl.atomic_cas(flag_ptr, 0, 1, sem="release")
    else:
        tl.atomic_add(arrived_ptr, 1, sem="relaxed")
        # CAS 1 -> 1 succeeds only after the producer published the flag; the
        # successful acquire CAS orders the payload read after the store.
        seen = tl.atomic_cas(flag_ptr, 1, 1, sem="acquire")
        while seen != 1:
            seen = tl.atomic_cas(flag_ptr, 1, 1, sem="acquire")
        tl.store(out_ptr, tl.load(payload_ptr))


def test_atomic_cas_handoff_synchronizes_cross_sm(with_gsan, capfd):
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    arrived = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _cas_handoff_kernel[(2, )](payload, flag, arrived, out, num_warps=1)
    torch.cuda.synchronize()

    assert out.item() == 42
    _assert_no_gsan_runtime_output(capfd)

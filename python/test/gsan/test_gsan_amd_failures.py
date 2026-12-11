"""GSan race-report tests of AMD-only behavior."""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import is_hip_cdna5
from triton.experimental.gsan._testing_utils import atomic_poll
from gsan_helpers import _run_failure_case, run_with_gsan

pytestmark = pytest.mark.skipif(not is_hip_cdna5(), reason="requires AMD gfx1250")


@triton.jit
def _store_after_all_blocks_arrive_kernel(ptr, value, arrived_ptr, BLOCK: tl.constexpr):
    # Keep every block resident until all have started, so the blocks of a
    # launch hold distinct GSan identities; relaxed atomics add no ordering.
    tl.atomic_add(arrived_ptr, 1, sem="relaxed")
    atomic_poll(arrived_ptr, tl.num_programs(0))
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offsets, value)


@run_with_gsan
def _run_independent_streams_waw_case() -> None:
    num_blocks = 4
    target = torch.zeros(num_blocks, dtype=torch.int32, device="cuda")
    arrived = torch.zeros(2, dtype=torch.int32, device="cuda")
    # The side streams do not wait for the zero fills (which GSan does not see).
    torch.cuda.synchronize()
    # Nothing orders the two side streams, whichever kernel runs first.
    with torch.cuda.stream(torch.cuda.Stream()):
        _store_after_all_blocks_arrive_kernel[(1, )](target, 1, arrived[0:1], BLOCK=num_blocks, num_warps=1)
    # A block that takes over the first launch's GSan identity (slot) shares
    # its epoch, so the earlier store looks like its own and is not reported.
    # Co-resident blocks hold distinct slots, so at most one of them can
    # (needs 4 free slots).
    with torch.cuda.stream(torch.cuda.Stream()):
        _store_after_all_blocks_arrive_kernel[(num_blocks, )](target, 2, arrived[1:2], BLOCK=1, num_warps=1)


def test_independent_streams_write_after_write():
    _run_failure_case("independent_streams_waw", runner=_run_independent_streams_waw_case,
                      source_function=_store_after_all_blocks_arrive_kernel.fn, marker="tl.store(ptr + offsets, value)",
                      error="Write after write race detected")


@triton.jit
def _relaxed_cas_handoff_kernel(payload_ptr, flag_ptr, arrived_ptr, out_ptr):
    pid = tl.program_id(0)
    if pid == 0:
        # Wait until the consumer is resident, so it cannot take over this
        # block's GSan identity (slot) after it exits and miss the race.
        atomic_poll(arrived_ptr, 1)
        tl.store(payload_ptr, 42)
        tl.atomic_cas(flag_ptr, 0, 1, sem="release")
    else:
        tl.atomic_add(arrived_ptr, 1, sem="relaxed")
        # A relaxed CAS observes the flag but does not acquire the payload.
        seen = tl.atomic_cas(flag_ptr, 1, 1, sem="relaxed")
        while seen != 1:
            seen = tl.atomic_cas(flag_ptr, 1, 1, sem="relaxed")
        tl.store(out_ptr, tl.load(payload_ptr))


@run_with_gsan
def _run_relaxed_cas_handoff_case() -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    arrived = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _relaxed_cas_handoff_kernel[(2, )](payload, flag, arrived, out, num_warps=1)


def test_relaxed_cas_handoff_read_after_write():
    _run_failure_case("relaxed_cas_handoff", runner=_run_relaxed_cas_handoff_case,
                      source_function=_relaxed_cas_handoff_kernel.fn, marker="tl.store(out_ptr, tl.load(payload_ptr))",
                      error="Read after write race detected")

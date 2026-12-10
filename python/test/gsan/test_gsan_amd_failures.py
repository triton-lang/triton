"""GSan race-report tests of AMD-only behavior and features: buffer ops and direct-to-LDS copies."""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from triton._internal_testing import is_hip_cdna5
from triton.experimental.gsan._testing_utils import atomic_poll
from triton.experimental.gsan import create_mem_pool
from gsan_helpers import (THREADS_PER_WARP, _assert_buffer_ops, _run_failure_case, amd_global_load_to_shared, run_clean,
                          run_with_gsan)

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


@triton.jit
def _buffer_race_kernel(ptr, scratch_ptr, counter_ptr, KIND: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    pid = tl.program_id(0)
    if pid == 0:
        if KIND == "war":
            first_read = tl.load(ptr + offsets)
            tl.store(scratch_ptr + offsets, first_read)
        else:
            tl.store(ptr + offsets, offsets)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        atomic_poll(counter_ptr, 1)
        if KIND == "raw":
            second_read = tl.load(ptr + offsets)
            tl.store(scratch_ptr + offsets, second_read)
        else:
            tl.store(ptr + offsets, offsets + 1)


@run_with_gsan
def _run_buffer_race_case(kind: str) -> None:
    block = 64
    target = torch.zeros(block, dtype=torch.int32, device="cuda")
    scratch = torch.zeros_like(target)
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    args = (target, scratch, counter)
    compiled = _buffer_race_kernel.warmup(*args, KIND=kind, BLOCK=block, num_warps=1, grid=(2, ))
    _assert_buffer_ops(compiled, "buffer_load" if kind != "waw" else "buffer_store", "buffer_store")
    _buffer_race_kernel[(2, )](*args, KIND=kind, BLOCK=block, num_warps=1)
    torch.cuda.synchronize()


@pytest.mark.parametrize("kind,marker,error", [
    ("raw", "second_read = tl.load(ptr + offsets)", "Read after write race detected"),
    ("war", "tl.store(ptr + offsets, offsets + 1)", "Write after read race detected"),
    ("waw", "tl.store(ptr + offsets, offsets + 1)", "Write after write race detected"),
])
def test_buffer_op_race(kind, marker, error):
    _run_failure_case(f"buffer_{kind}", runner=_run_buffer_race_case, runner_args=(kind, ),
                      source_function=_buffer_race_kernel.fn, marker=marker, error=error)


@gluon.jit
def _gluon_buffer_desc_race_kernel(ptr, scratch_ptr, counter_ptr):
    offsets = gl.arange(0, 64, layout=gl.BlockedLayout([1], [THREADS_PER_WARP], [1], [0]))
    pid = gl.program_id(0)
    if pid == 0:
        gl.store(ptr + 64 + offsets, 1)
        gl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        while gl.atomic_add(counter_ptr, 0, sem="relaxed") != 1:
            pass
        desc = gl.amd.cdna4.buffer.make_buffer_descriptor(ptr, 128 * 4)
        # Only the scalar offset moves these reads onto block 0's writes.
        values = gl.amd.cdna4.buffer.load(desc, offsets, soffset=64)
        gl.store(scratch_ptr + offsets, values)


@run_with_gsan
def _run_gluon_buffer_desc_race_case() -> None:
    target = torch.zeros(128, dtype=torch.int32, device="cuda")
    scratch = torch.zeros(64, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    _gluon_buffer_desc_race_kernel[(2, )](target, scratch, counter, num_warps=1)
    torch.cuda.synchronize()


def test_gluon_buffer_descriptor_soffset_read_after_write():
    _run_failure_case("gluon_buffer_desc_raw", runner=_run_gluon_buffer_desc_race_case,
                      source_function=_gluon_buffer_desc_race_kernel.fn,
                      marker="values = gl.amd.cdna4.buffer.load(desc, offsets, soffset=64)",
                      error="Read after write race detected")


@triton.jit
def _buffer_atomic_handoff_kernel(payload_ptr, flag_ptr, counter_ptr, scratch_ptr, PRODUCER_SEM: tl.constexpr,
                                  CONSUMER_SEM: tl.constexpr, CONSUMER_OP: tl.constexpr):
    # The flag is element 0 of a pair; element 1 stays 0, and masked-off
    # atomic results are undefined. (A one-element tensor offset folds away,
    # and only base + tensor offset becomes a buffer op.)
    pair = tl.arange(0, 2)
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(payload_ptr + pair, 1000)
        tl.atomic_xchg(flag_ptr + pair, 1, mask=pair < 1, sem=PRODUCER_SEM)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        atomic_poll(counter_ptr, 1)
        ready = 0
        while ready != 1:
            if CONSUMER_OP == "cas":
                ready = tl.sum(tl.atomic_cas(flag_ptr + pair, 1, 1, sem=CONSUMER_SEM))
            else:
                ready = tl.sum(tl.where(pair < 1, tl.atomic_add(flag_ptr + pair, 0, mask=pair < 1, sem=CONSUMER_SEM),
                                        0))
        result = tl.load(payload_ptr + pair)
        tl.store(scratch_ptr + pair, result)


@run_with_gsan
def _run_buffer_atomic_handoff_case(producer_sem: str, consumer_sem: str, consumer_op: str) -> None:
    payload = torch.zeros(2, dtype=torch.int32, device="cuda")
    flag = torch.zeros(2, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.full((2, ), -1, dtype=torch.int32, device="cuda")
    args = (payload, flag, counter, scratch, producer_sem, consumer_sem, consumer_op)
    compiled = _buffer_atomic_handoff_kernel.warmup(*args, num_warps=1, grid=(2, ))
    _assert_buffer_ops(compiled, "buffer_atomic_rmw", "buffer_load",
                       *(["buffer_atomic_cas"] if consumer_op == "cas" else []))
    _buffer_atomic_handoff_kernel[(2, )](*args, num_warps=1)
    torch.cuda.synchronize()


@pytest.mark.parametrize("producer_sem, consumer_sem", [("relaxed", "acquire"), ("release", "relaxed")])
@pytest.mark.parametrize("consumer_op", ["rmw", "cas"])
def test_buffer_atomic_semantic_mismatch_read_after_write(producer_sem, consumer_sem, consumer_op):
    _run_failure_case(f"buffer_atomic_handoff_{producer_sem}_{consumer_sem}_{consumer_op}",
                      runner=_run_buffer_atomic_handoff_case, runner_args=(producer_sem, consumer_sem, consumer_op),
                      source_function=_buffer_atomic_handoff_kernel.fn, marker="result = tl.load(payload_ptr + pair)",
                      error="Read after write race detected")


@gluon.jit
def _buffer_i64_bound_kernel(data, out, num_records, KIND: gl.constexpr, MASK_PARTIAL: gl.constexpr,
                             CONSTANT_BOUND: gl.constexpr):
    offsets = gl.arange(0, 64, layout=gl.BlockedLayout([1], [THREADS_PER_WARP], [1], [0]))
    if CONSTANT_BOUND:
        num_records = 12
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(data, num_records)
    mask = (offsets == 0) | ((offsets == 1) & MASK_PARTIAL)
    if KIND == "store":
        values = gl.full((64, ), 0x4444444433333333, gl.int64, layout=gl.BlockedLayout([1], [THREADS_PER_WARP], [1],
                                                                                       [0]))
        gl.amd.cdna4.buffer.atomic_store(values, desc, offsets, mask=mask, sem="release")
    else:
        values = gl.amd.cdna4.buffer.atomic_load(desc, offsets, mask=mask, sem="acquire")
        gl.store(out + offsets, values)


def _run_buffer_i64_bound_case(kind, num_records, mask_partial, gsan, constant_bound=False):
    triton.knobs.compilation.instrumentation_mode = "gsan" if gsan else ""
    pool = create_mem_pool(shadow_granularity=4)
    with torch.cuda.use_mem_pool(pool):
        data = torch.full((64, ), 0x2222222211111111, dtype=torch.int64, device="cuda")
        out = torch.full_like(data, -1)
        _buffer_i64_bound_kernel[(1, )](data, out, num_records, kind, mask_partial, constant_bound, num_warps=1)
        torch.cuda.synchronize()
        data, out = data.tolist(), out.tolist()
        expected_data = [0x2222222211111111] * 64
        expected_out = [-1] * 64 if kind == "store" else [0] * 64
        bound = 12 if constant_bound else num_records
        if bound >= 8:
            if kind == "store":
                expected_data[0] = 0x4444444433333333
            else:
                expected_out[0] = 0x2222222211111111
        if mask_partial and bound >= 16:
            if kind == "store":
                expected_data[1] = 0x4444444433333333
            else:
                expected_out[1] = 0x2222222211111111
        assert data == expected_data
        assert out == expected_out


@pytest.mark.parametrize("kind", ["load", "store"])
@pytest.mark.parametrize("num_records,mask_partial,constant_bound", [
    (16, True, False),
    (12, False, False),
    (0, True, False),
    (12, True, False),
    (12, True, True),
])
def test_buffer_i64_atomic_full_or_dropped_accesses_preserved(kind, num_records, mask_partial, constant_bound):
    # Full accesses, masked partial elements, and wholly out-of-bounds accesses
    # remain supported. Compare actual bits and every byte of the allocation.
    for sanitized in (False, True):
        run_clean(_run_buffer_i64_bound_case, kind, num_records, mask_partial, sanitized, constant_bound)


@gluon.jit
def _amd_direct_async_handoff_kernel(payload, flag, output, ORDERED: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [THREADS_PER_WARP], [1], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    index = gl.arange(0, 64, layout)
    if gl.program_id(0) == 0:
        gl.store(payload + index, 7)
        gl.atomic_add(flag, 1, sem="release" if ORDERED else "relaxed")
    else:
        while gl.atomic_add(flag, 0, sem="acquire" if ORDERED else "relaxed") == 0:
            pass
        smem = gl.allocate_shared_memory(gl.int32, [64], shared)
        amd_global_load_to_shared(smem, payload + index)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.store(output + index, smem.load(layout))


@run_with_gsan
def _run_amd_direct_async_handoff(ordered):
    payload = torch.zeros(64, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    output = torch.zeros_like(payload)
    _amd_direct_async_handoff_kernel[(2, )](payload, flag, output, ordered, num_warps=1)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, torch.full_like(output, 7))


def test_gsan_amd_direct_async_read_after_write():
    # The relaxed flag forces the writer to run first without ordering its
    # payload.  The async issue must report a source-located RAW diagnostic.
    _run_failure_case("amd direct async raw", runner=_run_amd_direct_async_handoff,
                      source_function=_amd_direct_async_handoff_kernel.fn, marker="amd_global_load_to_shared",
                      error="Read after write race detected", runner_args=(False, ))


def test_gsan_amd_direct_async_release_acquire_handoff():
    run_clean(_run_amd_direct_async_handoff, True)

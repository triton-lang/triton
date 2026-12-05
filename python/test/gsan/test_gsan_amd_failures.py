"""GSan race-report tests of AMD-only features: buffer ops, direct-to-LDS copies, TDM, and gfx1250 clusters."""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from triton._internal_testing import (is_hip_cdna4, is_hip_cdna5, run_in_process)
from triton.experimental.gsan._testing_utils import atomic_poll
from triton.experimental.gsan import create_mem_pool
from gsan_helpers import (HIP_DEFAULT_PROCESS_TIMEOUT_S, THREADS_PER_WARP, _run_failure_case, run_with_gsan)

pytestmark = pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="requires AMD gfx950/gfx1250")
amd_global_load_to_shared = (gl.amd.cdna5.async_copy.global_to_shared
                             if is_hip_cdna5() else gl.amd.cdna4.async_copy.global_load_to_shared)


# On AMD, tensor accesses through a kernel-argument base are converted to
# buffer ops (amdg.buffer_*), which GSan checks on the reconstructed addresses.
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


def _assert_buffer_ops(compiled, *ops) -> None:
    ttgir = compiled.asm["ttgir"]
    for op in ops:
        assert f"amdg.{op} " in ttgir, f"expected amdg.{op} in TTGIR:\n{ttgir}"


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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer ops")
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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer ops")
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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer atomics")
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
        if mask_partial and bound >= 12 and (bound >= 16 or not is_hip_cdna5()):
            if kind == "store":
                expected_data[1] = 0x4444444433333333 if bound >= 16 else 0x2222222233333333
            else:
                expected_out[1] = 0x2222222211111111 if bound >= 16 else 0x11111111
        assert data == expected_data
        assert out == expected_out


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer atomics")
@pytest.mark.parametrize("kind", ["load", "store"])
@pytest.mark.parametrize("num_records,mask_partial,constant_bound", [
    (16, True, False),
    (12, False, False),
    (0, True, False),
    pytest.param(12, True, False, marks=pytest.mark.skipif(not is_hip_cdna5(),
                                                           reason="gfx950 accesses a partial dword")),
    pytest.param(12, True, True, marks=pytest.mark.skipif(not is_hip_cdna5(),
                                                          reason="gfx950 accesses a partial dword")),
])
def test_buffer_i64_atomic_full_or_dropped_accesses_preserved(kind, num_records, mask_partial, constant_bound,
                                                              monkeypatch):
    # Full accesses, masked partial elements, and wholly out-of-bounds accesses
    # remain supported. Compare actual bits and every byte of the allocation.
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", HIP_DEFAULT_PROCESS_TIMEOUT_S)
    baseline = run_in_process(_run_buffer_i64_bound_case, args=(kind, num_records, mask_partial, False, constant_bound))
    sanitized = run_in_process(_run_buffer_i64_bound_case, args=(kind, num_records, mask_partial, True, constant_bound))
    assert baseline.exc is None, baseline.exc
    assert sanitized.exc is None, sanitized.exc


@pytest.mark.skipif(not is_hip_cdna4(), reason="gfx950 accesses partial buffer atomics")
@pytest.mark.parametrize("kind", ["load", "store"])
@pytest.mark.parametrize("constant_bound", [False, True], ids=["dynamic-bound", "constant-bound"])
def test_buffer_i64_atomic_partial_access_rejected(kind, constant_bound, monkeypatch):
    # Off: the low dword is accessed, the high dword is zero on loads and
    # untouched on stores. On: fail clearly instead of issuing a global i64
    # access that would change those memory effects.
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", HIP_DEFAULT_PROCESS_TIMEOUT_S)
    baseline = run_in_process(_run_buffer_i64_bound_case, args=(kind, 12, True, False, constant_bound))
    assert baseline.exc is None, baseline.exc
    _run_failure_case("buffer_i64_partial", runner=_run_buffer_i64_bound_case,
                      source_function=_buffer_i64_bound_kernel.fn, marker="gl.amd.cdna4.buffer.atomic_" + kind + "(",
                      error="GSan on AMD does not support partially in-bounds buffer atomics",
                      runner_args=(kind, 12, True, True, constant_bound))


@gluon.jit
def _amd_direct_async_handoff_kernel(payload, flag, output, BUFFER: gl.constexpr, ORDERED: gl.constexpr):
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
        if BUFFER:
            desc = gl.amd.cdna4.buffer.make_buffer_descriptor(payload, 64 * 4)
            gl.amd.cdna4.buffer.load_to_shared(smem, desc, index)
        else:
            amd_global_load_to_shared(smem, payload + index)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.store(output + index, smem.load(layout))


@run_with_gsan
def _run_amd_direct_async_handoff(buffer, ordered):
    payload = torch.zeros(64, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    output = torch.zeros_like(payload)
    _amd_direct_async_handoff_kernel[(2, )](payload, flag, output, buffer, ordered, num_warps=1)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, torch.full_like(output, 7))


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD gfx950/gfx1250 direct async GSan")
@pytest.mark.parametrize("buffer", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not is_hip_cdna4(), reason="Buffer-to-LDS instructions require gfx950"))
])
def test_gsan_amd_direct_async_read_after_write(buffer):
    # The relaxed flag forces the writer to run first without ordering its
    # payload.  The async issue must report a source-located RAW diagnostic.
    marker = "buffer.load_to_shared" if buffer else "amd_global_load_to_shared"
    _run_failure_case("amd direct async raw", runner=_run_amd_direct_async_handoff,
                      source_function=_amd_direct_async_handoff_kernel.fn, marker=marker,
                      error="Read after write race detected", runner_args=(buffer, False))


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD gfx950/gfx1250 direct async GSan")
@pytest.mark.parametrize("buffer", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not is_hip_cdna4(), reason="Buffer-to-LDS instructions require gfx950"))
])
def test_gsan_amd_direct_async_release_acquire_handoff(buffer, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", HIP_DEFAULT_PROCESS_TIMEOUT_S)
    result = run_in_process(_run_amd_direct_async_handoff, args=(buffer, True), allow_abort=True)
    assert result.exc is None, result.driver_stderr_output


@gluon.jit
def _amd_tdm_handoff_kernel(payload, flag, output, KIND: gl.constexpr, ORDERED: gl.constexpr,
                            COMPLETION: gl.constexpr = False):
    parent: gl.constexpr = gl.BlockedLayout([16, 1], [1, 32], [1, 4], [1, 0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    row = gl.arange(0, 16, gl.SliceLayout(1, parent))
    col = gl.arange(0, 64, gl.SliceLayout(0, parent))
    ptrs = payload + row[:, None] * 64 + col[None, :]
    desc = gl.amd.cdna5.tdm.make_tensor_descriptor(payload, [16, 64], [64, 1], [16, 64], shared)
    if gl.program_id(0) == 0:
        if KIND == "raw" or KIND == "fused":
            gl.store(ptrs, 7)
        elif KIND == "war":
            gl.store(output + row[:, None] * 64 + col[None, :], gl.load(ptrs))
        else:
            gl.store(ptrs, 3)
        gl.atomic_add(flag, 1, sem="release" if ORDERED else "relaxed")
    else:
        while gl.atomic_add(flag, 0, sem="acquire" if ORDERED else "relaxed") == 0:
            pass
        smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
        bar = gl.allocate_shared_memory(gl.int64, [1], gl.amd.cdna5.mbarrier.MBarrierLayout())
        if COMPLETION:
            gl.amd.cdna5.mbarrier.init(bar, count=gl.num_warps())
        if KIND == "raw":
            gl.amd.cdna5.tdm.async_gather(desc, row, smem, mbarrier=bar if COMPLETION else None)
            if COMPLETION:
                gl.amd.cdna5.mbarrier.wait(bar, 0)
            else:
                gl.amd.cdna5.tdm.async_wait(0)
            gl.store(output + row[:, None] * 64 + col[None, :], smem.load(parent))
        elif KIND == "fused":
            out_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(output, [16, 64], [64, 1], [16, 64], shared)
            other = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
            gl.amd.cdna5.tdm.async_load_fused([(out_desc, other, 3), (desc, smem, 12)])
            gl.amd.cdna5.tdm.async_wait(0)
            gl.store(output + row[:, None] * 64 + col[None, :], smem.load(parent))
        else:
            smem.store(gl.full([16, 64], 7, gl.int32, parent))
            gl.amd.cdna5.tdm.async_scatter(desc, row, smem, mbarrier=bar if COMPLETION else None)
            if COMPLETION:
                gl.amd.cdna5.mbarrier.wait(bar, 0)
            else:
                gl.amd.cdna5.tdm.async_wait(0)


@run_with_gsan
def _run_amd_tdm_handoff(kind, ordered, completion=False):
    payload = torch.full((16, 64), 1, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    output = torch.zeros_like(payload)
    _amd_tdm_handoff_kernel[(2, )](payload, flag, output, kind, ordered, completion)
    torch.cuda.synchronize()
    if kind in ("raw", "fused"):
        torch.testing.assert_close(output, torch.full_like(output, 7))
    else:
        torch.testing.assert_close(payload, torch.full_like(payload, 7))
        if kind == "war":
            torch.testing.assert_close(output, torch.full_like(output, 1))


@pytest.mark.skipif(not is_hip_cdna5(), reason="TDM requires AMD gfx1250")
@pytest.mark.parametrize("kind", ["raw", "war", "waw", "fused"])
def test_gsan_gfx1250_tdm_unordered_handoff(kind, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    marker = {
        "raw": "tdm.async_gather", "war": "tdm.async_scatter", "waw": "tdm.async_scatter", "fused":
        "tdm.async_load_fused"
    }[kind]
    error = {
        "raw": "Read after write", "war": "Write after read", "waw": "Write after write", "fused": "Read after write"
    }[kind] + " race detected"
    _run_failure_case("amd advanced tdm " + kind, runner=_run_amd_tdm_handoff,
                      source_function=_amd_tdm_handoff_kernel.fn, marker=marker, error=error, runner_args=(kind, False))


@pytest.mark.skipif(not is_hip_cdna5(), reason="TDM requires AMD gfx1250")
@pytest.mark.parametrize("kind", ["raw", "war", "waw", "fused"])
def test_gsan_gfx1250_tdm_ordered_handoff(kind, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_amd_tdm_handoff, args=(kind, True), allow_abort=True)
    assert result.exc is None, result.driver_stderr_output


@pytest.mark.skipif(not is_hip_cdna5(), reason="Completion barriers require AMD gfx1250")
@pytest.mark.parametrize("kind", ["raw", "war", "waw"])
@pytest.mark.parametrize("ordered", [False, True])
def test_gsan_gfx1250_local_completion_barrier_handoff(kind, ordered, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    if ordered:
        result = run_in_process(_run_amd_tdm_handoff, args=(kind, True, True), allow_abort=True)
        assert result.exc is None, result.driver_stderr_output
    else:
        marker = "tdm.async_gather" if kind == "raw" else "tdm.async_scatter"
        error = {"raw": "Read after write", "war": "Write after read", "waw": "Write after write"}[kind]
        # A local completion wait orders no producer in another logical block.
        _run_failure_case("amd local completion " + kind, runner=_run_amd_tdm_handoff,
                          source_function=_amd_tdm_handoff_kernel.fn, marker=marker, error=error + " race detected",
                          runner_args=(kind, False, True))


@gluon.jit
def _amd_warp_pipeline_handoff_kernel(payload, flag, output, ORDERED: gl.constexpr):
    offsets = gl.arange(0, 256, layout=gl.BlockedLayout([1], [32], [8], [0]))
    if gl.program_id(0) == 0:
        gl.store(payload + offsets, offsets)
        gl.atomic_xchg(flag, 1, sem="release" if ORDERED else "relaxed")
    else:
        while gl.atomic_add(flag, 0, sem="acquire") != 1:
            pass
        for iteration in range(4):
            with gl.amd.warp_pipeline_stage("read"):
                values = gl.load(payload + offsets)
            with gl.amd.warp_pipeline_stage("write"):
                gl.store(output + iteration * 256 + offsets, values + iteration)


@run_with_gsan
def _run_amd_warp_pipeline_handoff(ordered):
    payload = torch.zeros(256, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    output = torch.zeros(4 * 256, dtype=torch.int32, device="cuda")
    compiled = _amd_warp_pipeline_handoff_kernel[(2, )](payload, flag, output, ordered, num_warps=8)
    torch.cuda.synchronize()
    expected = torch.cat([torch.arange(256, dtype=torch.int32, device="cuda") + i for i in range(4)])
    torch.testing.assert_close(output, expected)
    return compiled.asm["llir"], compiled.asm["amdgcn"]


@pytest.mark.skipif(not is_hip_cdna5(), reason="requires MI450 warp pipelining")
def test_gsan_amd_warp_pipeline_repeated_handoff(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_amd_warp_pipeline_handoff, args=(True, ), allow_abort=True)
    assert result.exc is None, result.driver_stderr_output


@pytest.mark.skipif(not is_hip_cdna5(), reason="requires MI450 warp pipelining")
def test_gsan_amd_warp_pipeline_missing_release(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    _run_failure_case("warp pipeline missing release", runner=_run_amd_warp_pipeline_handoff,
                      source_function=_amd_warp_pipeline_handoff_kernel.fn, marker="values = gl.load",
                      error="Read after write race detected", runner_args=(False, ))


@gluon.jit(noinline=True)
def _amd_ws_tdm_completion_worker(src, dst):
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    source = gl.amd.cdna5.tdm.make_tensor_descriptor(src, [16, 64], [64, 1], [16, 64], shared)
    destination = gl.amd.cdna5.tdm.make_tensor_descriptor(dst, [16, 64], [64, 1], [16, 64], shared)
    smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    bar = gl.allocate_shared_memory(gl.int64, [1], gl.amd.cdna5.mbarrier.MBarrierLayout())
    gl.amd.cdna5.mbarrier.init(bar, count=gl.num_warps())
    for iteration in range(4):
        gl.amd.cdna5.tdm.async_load(source, [0, 0], smem, mbarrier=bar)
        gl.amd.cdna5.mbarrier.wait(bar, 0)
        gl.amd.cdna5.tdm.async_store(destination, [0, 0], smem, mbarrier=bar)
        gl.amd.cdna5.mbarrier.wait(bar, 1)


@gluon.jit
def _amd_ws_tdm_completion_default(src, dst):
    pass


@gluon.jit
def _amd_ws_tdm_completion_kernel(src, dst):
    gl.warp_specialize([(_amd_ws_tdm_completion_default, (src, dst)), (_amd_ws_tdm_completion_worker, (src, dst))], [4],
                       [24])


@run_with_gsan
def _run_amd_ws_tdm_completion():
    src = torch.arange(16 * 64, dtype=torch.int32, device="cuda")
    dst = torch.full_like(src, -1)
    compiled = _amd_ws_tdm_completion_kernel[(1, )](src, dst, num_warps=4)
    torch.cuda.synchronize()
    torch.testing.assert_close(dst, src)
    return compiled.asm["llir"], compiled.asm["amdgcn"]


@pytest.mark.skipif(not is_hip_cdna5(), reason="requires MI450 TDM and warp specialization")
def test_gsan_amd_warp_specialize_noinline_tdm_completion(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_amd_ws_tdm_completion, allow_abort=True)
    assert result.exc is None, result.driver_stderr_output


@gluon.jit
def _gsan_gfx1250_cluster_execution_race_kernel(payload, out):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=[[1]])
    offsets = gl.arange(0, 256, layout)
    gl.store(payload + offsets * 0, 7, mask=offsets == 0)
    gl.amd.cdna5.cluster.arrive()
    gl.amd.cdna5.cluster.wait()
    value = gl.load(payload + offsets * 0, mask=offsets == 128, other=0)
    gl.store(out + offsets * 0, value, mask=offsets == 128)


@run_with_gsan
def _run_gsan_gfx1250_cluster_execution_race():
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros_like(payload)
    _gsan_gfx1250_cluster_execution_race_kernel[(1, )](payload, out, num_ctas=2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Clusters require AMD gfx1250")
@pytest.mark.gsan_fine_granularity("The payload uses 4-byte cells")
def test_gsan_gfx1250_cluster_execution_barrier_does_not_acquire(shadow_granularity, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    _run_failure_case("gfx1250_execution_cluster", shadow_granularity, runner=_run_gsan_gfx1250_cluster_execution_race,
                      source_function=_gsan_gfx1250_cluster_execution_race_kernel.fn, marker="value = gl.load(payload",
                      error="Read after write race detected")


@gluon.jit
def _gsan_gfx1250_cluster_replicated_load_race_kernel(payload, out):
    # Both CTAs hold the whole tensor: the store issues only from the
    # representative CTA, while the load issues from both.
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=[[0]])
    offsets = gl.arange(0, 128, layout)
    gl.store(payload + offsets * 0, 7, mask=offsets == 0)
    # Execution-only rendezvous: it does not order the other CTA's load after
    # the store.
    gl.amd.cdna5.cluster.arrive()
    gl.amd.cdna5.cluster.wait()
    value = gl.load(payload + offsets * 0, mask=offsets == 0, other=0)
    gl.store(out + offsets * 0, value, mask=offsets == 0)


@run_with_gsan
def _run_gsan_gfx1250_cluster_replicated_load_race():
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros_like(payload)
    _gsan_gfx1250_cluster_replicated_load_race_kernel[(1, )](payload, out, num_ctas=2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Clusters require AMD gfx1250")
def test_gsan_gfx1250_cluster_replicated_load_checked_in_each_cta(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    _run_failure_case("gfx1250_replicated_cluster_load", 4, runner=_run_gsan_gfx1250_cluster_replicated_load_race,
                      source_function=_gsan_gfx1250_cluster_replicated_load_race_kernel.fn,
                      marker="value = gl.load(payload", error="Read after write race detected")


@gluon.jit
def _gsan_gfx1250_cluster_duplicate_tdm_store_kernel(dst):
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0], ((0, 0), ))
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0], cga_layout=((0, 0), ))
    desc = gl.amd.cdna5.tdm.make_tensor_descriptor(dst, [16, 64], [64, 1], [16, 64], shared)
    smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    smem.store(gl.full((16, 64), 7, gl.int32, layout))
    gl.amd.cdna5.cluster.arrive()
    gl.amd.cdna5.cluster.wait()
    # TDM stores issue in both CTAs; replicated shared storage is not a
    # license to suppress an actual second global writer.
    gl.amd.cdna5.tdm.async_store(desc, src=smem)
    gl.amd.cdna5.tdm.async_wait(0)


@run_with_gsan
def _run_gsan_gfx1250_cluster_duplicate_tdm_store():
    dst = torch.zeros((16, 64), dtype=torch.int32, device="cuda")
    _gsan_gfx1250_cluster_duplicate_tdm_store_kernel[(1, )](dst, num_ctas=2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Cluster TDM requires AMD gfx1250")
def test_gsan_gfx1250_cluster_duplicate_tdm_writers_detected(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    _run_failure_case("gfx1250_duplicate_cluster_tdm_store", 4, runner=_run_gsan_gfx1250_cluster_duplicate_tdm_store,
                      source_function=_gsan_gfx1250_cluster_duplicate_tdm_store_kernel.fn,
                      marker="gl.amd.cdna5.tdm.async_store(desc", error="Write after write race detected")

"""GSan tests of AMD-only behavior and features: buffer ops and direct-to-LDS copies."""

from __future__ import annotations

import re

import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import (is_hip, is_hip_cdna5)
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gsan import create_mem_pool
from triton.experimental.gsan._testing_utils import atomic_poll
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async_copy
from gsan_helpers import (THREADS_PER_WARP, _assert_buffer_ops, _assert_no_gsan_runtime_output, _assert_shadow_mask,
                          _shadow_cells_for_tensor, _write_blocks_kernel, amd_global_load_to_shared)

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


# On AMD, tensor accesses through a kernel-argument base are converted to
# buffer ops (amdg.buffer_*), which GSan checks on the reconstructed addresses.
@triton.jit
def _buffer_write_blocks_kernel(ptr, arrived_ptr, BLOCK: tl.constexpr):
    # Keep both blocks resident at once; the relaxed atomics order nothing.
    tl.atomic_add(arrived_ptr, 1, sem="relaxed")
    atomic_poll(arrived_ptr, tl.num_programs(0))
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offsets, offsets)


@triton.jit
def _buffer_read_other_block_kernel(ptr, out_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = (tl.num_programs(0) - 1 - pid) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offsets, tl.load(ptr + offsets) + 1)


@pytest.mark.parametrize("shadow_granularity", [4, 16], indirect=True)
def test_buffer_ops_disjoint_or_launch_ordered_accesses_do_not_race(with_gsan, capfd):
    # Two concurrent blocks write disjoint ranges from the same base (a check
    # on the scalar base alone would see a write-write race), then a second
    # launch on the same stream reads the other block's range. In 16-byte
    # pools this also needs the per-element checks merged into whole 16-byte
    # accesses.
    block = 256
    data = torch.zeros(2 * block, dtype=torch.int32, device="cuda")
    out = torch.zeros_like(data)
    # Atomics need a pool finer than 16 bytes.
    with torch.cuda.use_mem_pool(create_mem_pool(shadow_granularity=4)):
        arrived = torch.zeros(1, dtype=torch.int32, device="cuda")
    _assert_buffer_ops(_buffer_write_blocks_kernel.warmup(data, arrived, BLOCK=block, num_warps=1, grid=(2, )),
                       "buffer_store")
    _assert_buffer_ops(_buffer_read_other_block_kernel.warmup(data, out, BLOCK=block, num_warps=1, grid=(2, )),
                       "buffer_load", "buffer_store")
    _buffer_write_blocks_kernel[(2, )](data, arrived, BLOCK=block, num_warps=1)
    _buffer_read_other_block_kernel[(2, )](data, out, BLOCK=block, num_warps=1)
    torch.cuda.synchronize()
    expected = torch.arange(2 * block, dtype=torch.int32, device="cuda")
    assert torch.equal(data, expected)
    assert torch.equal(out, expected + 1)
    _assert_no_gsan_runtime_output(capfd)


@triton.jit
def _buffer_atomic_handoff_kernel(payload_ptr, flag_ptr, out_ptr, CONSUMER_OP: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    # The flag is element 0 of a pair; element 1 stays 0, and masked-off
    # atomic results are undefined. (A one-element tensor offset folds away,
    # and only base + tensor offset becomes a buffer atomic.)
    pair = tl.arange(0, 2)
    if tl.program_id(0) == 0:
        tl.store(payload_ptr + offsets, offsets + 1000)
        tl.atomic_xchg(flag_ptr + pair, 1, mask=pair < 1, sem="release")
    else:
        ready = 0
        while ready != 1:
            if CONSUMER_OP == "cas":
                ready = tl.sum(tl.atomic_cas(flag_ptr + pair, 1, 1, sem="acquire"))
            else:
                ready = tl.sum(tl.where(pair < 1, tl.atomic_add(flag_ptr + pair, 0, mask=pair < 1, sem="acquire"), 0))
        tl.store(out_ptr + offsets, tl.load(payload_ptr + offsets))


@pytest.mark.parametrize("consumer_op", ["rmw", "cas"])
def test_buffer_atomic_release_acquire_handoff_does_not_race(with_gsan, capfd, consumer_op):
    block = 64
    payload = torch.zeros(block, dtype=torch.int32, device="cuda")
    flag = torch.zeros(2, dtype=torch.int32, device="cuda")
    out = torch.zeros_like(payload)
    args = (payload, flag, out, consumer_op)
    compiled = _buffer_atomic_handoff_kernel.warmup(*args, BLOCK=block, num_warps=1, grid=(2, ))
    _assert_buffer_ops(compiled, "buffer_load", "buffer_store", "buffer_atomic_rmw",
                       *(["buffer_atomic_cas"] if consumer_op == "cas" else []))
    _buffer_atomic_handoff_kernel[(2, )](*args, BLOCK=block, num_warps=1)
    torch.cuda.synchronize()
    assert torch.equal(out, torch.arange(block, dtype=torch.int32, device="cuda") + 1000)
    _assert_no_gsan_runtime_output(capfd)


@triton.jit
def _buffer_atomic_results_kernel(counter_ptr, cas_ptr, old_ptr, cas_old_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    old = tl.atomic_add(counter_ptr + offsets, offsets, mask=offsets < BLOCK - 8, sem="relaxed")
    tl.store(old_ptr + offsets, old, mask=offsets < BLOCK - 8)
    # Only even elements hold the compare value 0.
    cas_old = tl.atomic_cas(cas_ptr + offsets, 0, offsets + 100, sem="acq_rel")
    tl.store(cas_old_ptr + offsets, cas_old)


def test_buffer_atomic_results_are_preserved(with_gsan, capfd):
    block = 64
    idx = torch.arange(block, dtype=torch.int32, device="cuda")
    counter = torch.full((block, ), 5, dtype=torch.int32, device="cuda")
    cas = (idx % 2).clone()
    old = torch.full_like(idx, -1)
    cas_old = torch.full_like(idx, -1)
    args = (counter, cas, old, cas_old)
    _assert_buffer_ops(_buffer_atomic_results_kernel.warmup(*args, BLOCK=block, num_warps=1, grid=(1, )),
                       "buffer_atomic_rmw", "buffer_atomic_cas")
    _buffer_atomic_results_kernel[(1, )](*args, BLOCK=block, num_warps=1)
    torch.cuda.synchronize()
    active = idx < block - 8
    assert torch.equal(counter, torch.where(active, 5 + idx, 5))
    assert torch.equal(old, torch.where(active, 5, -1))
    assert torch.equal(cas_old, idx % 2)
    assert torch.equal(cas, torch.where(idx % 2 == 0, idx + 100, 1))
    _assert_no_gsan_runtime_output(capfd)


@gluon.jit
def _gluon_buffer_bounds_kernel(ptr, out_ptr, arrived_ptr):
    offsets = gl.arange(0, 64, layout=gl.BlockedLayout([1], [THREADS_PER_WARP], [1], [0]))
    # Keep both blocks resident at once; the relaxed atomics order nothing.
    gl.atomic_add(arrived_ptr, 1, sem="relaxed")
    while gl.atomic_add(arrived_ptr, 0, sem="relaxed") != 2:
        pass
    if gl.program_id(0) == 0:
        # Unsynchronized writes to elements 12..63.
        gl.store(ptr + 12 + offsets, 1, mask=offsets < 52)
    else:
        # Element i is base[8 + i]. Elements 0..3 are accessed. Elements 4..7
        # (base[12..15]) are in bounds but masked off, and elements 8.. lie
        # past the 16-element bound; both overlap block 0's writes.
        desc = gl.amd.cdna4.buffer.make_buffer_descriptor(ptr, 16 * 4)
        mask = offsets < 4
        values = gl.amd.cdna4.buffer.load(desc, offsets, mask=mask, soffset=8)
        gl.amd.cdna4.buffer.store(values + 1, desc, offsets, mask=mask, soffset=8)
        gl.store(out_ptr + offsets, values)


def test_gluon_buffer_masked_and_out_of_bounds_lanes_do_not_race(with_gsan, capfd):
    data = torch.arange(64, dtype=torch.int32, device="cuda")
    out = torch.full((64, ), -1, dtype=torch.int32, device="cuda")
    arrived = torch.zeros(1, dtype=torch.int32, device="cuda")
    _gluon_buffer_bounds_kernel[(2, )](data, out, arrived, num_warps=1)
    torch.cuda.synchronize()
    idx = torch.arange(64, dtype=torch.int32, device="cuda")
    assert torch.equal(out, torch.where(idx < 4, idx + 8, 0))
    assert torch.equal(data, torch.where(idx < 8, idx, torch.where(idx < 12, idx + 1, 1)))
    _assert_no_gsan_runtime_output(capfd)


@gluon.jit
def _gluon_buffer_runs_kernel(ptr, bound, soffset, OFFSET: gl.constexpr, RUN: gl.constexpr):
    # Each lane accesses runs of RUN contiguous elements.
    layout: gl.constexpr = gl.BlockedLayout([RUN], [THREADS_PER_WARP], [1], [0])
    offsets = gl.arange(0, RUN * THREADS_PER_WARP, layout) + OFFSET
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(ptr, bound)
    values = gl.amd.cdna4.buffer.load(desc, offsets, soffset=soffset)
    gl.amd.cdna4.buffer.store(values + 1, desc, offsets, soffset=soffset)


@pytest.mark.parametrize("bound_elems", [42, 64])
@pytest.mark.parametrize("shadow_granularity", [1, 4, 16], indirect=True)
def test_gluon_buffer_bound_cut_run_footprint(with_gsan, bound_elems):
    # With 42 elements, num_records ends inside the run of elements 40..43.
    # The hardware never accesses elements 42 and 43, so their shadow must not
    # change; GSan counts every in-bounds dword of the cut access (40 and 41),
    # although hardware may drop some of them too (gfx1250 drops 41).
    # With 64 elements (a multiple of 16 bytes) no run is cut, and each run
    # must be checked as one 16-byte access, as 16-byte pools require.
    if with_gsan == 16 and bound_elems * 4 % 16:
        pytest.skip("16-byte pools require whole 16-byte accesses")
    n = 4 * THREADS_PER_WARP.value
    data = torch.arange(n, dtype=torch.int32, device="cuda")
    before = [_shadow_cells_for_tensor(data)]
    _gluon_buffer_runs_kernel[(1, )](data, bound_elems * 4, 0, 0, 4, num_warps=1)
    idx = torch.arange(n, dtype=torch.int32, device="cuda")
    accessed = idx < bound_elems
    cut_run = (idx // 4 == bound_elems // 4) & (bound_elems % 4 != 0)
    assert torch.equal(data[~cut_run], torch.where(accessed, idx + 1, idx)[~cut_run])
    assert torch.equal(data[~accessed], idx[~accessed])
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(data)], accessed.cpu()[None, :], access_kind="write")


@pytest.mark.parametrize("shadow_granularity", [1, 4], indirect=True)
def test_gluon_buffer_negative_offsets_footprint(with_gsan):
    # Offsets -2 and -1 scale to byte offsets 2^32 - 8 and 2^32 - 4, which
    # the hardware adds to the soffset bytes without wrapping, so those
    # elements are out of bounds although soffset + offset >= 0: data[14] and
    # data[15] are not accessed. They share a lane's run of four with the
    # in-bounds offsets 0 and 1 (data[16] and data[17]).
    n = 4 * THREADS_PER_WARP.value
    data = torch.arange(n, dtype=torch.int32, device="cuda")
    before = [_shadow_cells_for_tensor(data)]
    _gluon_buffer_runs_kernel[(1, )](data, n * 4, 16, -2, 4, num_warps=1)
    idx = torch.arange(n, dtype=torch.int32, device="cuda")
    accessed = idx >= 16
    assert torch.equal(data, torch.where(accessed, idx + 1, idx))
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(data)], accessed.cpu()[None, :], access_kind="write")


@gluon.jit
def _gluon_buffer_atomic_load_store_kernel(ptr, out_ptr):
    offsets = gl.arange(0, 64, layout=gl.BlockedLayout([1], [THREADS_PER_WARP], [1], [0]))
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(ptr, 32 * 4)
    # Elements 32..47 are out of bounds and dropped; 48.. are masked off.
    gl.amd.cdna4.buffer.atomic_store(offsets + 100, desc, offsets, mask=offsets < 48, sem="release")
    # Masked-off and out-of-bounds elements read zero.
    loaded = gl.amd.cdna4.buffer.atomic_load(desc, offsets, mask=offsets % 2 == 0, sem="acquire")
    gl.store(out_ptr + offsets, loaded)


@pytest.mark.gsan_fine_granularity("16-byte pools do not support atomics")
def test_gluon_buffer_atomic_load_store_results(with_gsan, capfd):
    data = torch.full((64, ), -1, dtype=torch.int32, device="cuda")
    out = torch.full((64, ), -1, dtype=torch.int32, device="cuda")
    _gluon_buffer_atomic_load_store_kernel[(1, )](data, out, num_warps=1)
    torch.cuda.synchronize()
    idx = torch.arange(64, dtype=torch.int32, device="cuda")
    assert torch.equal(data, torch.where(idx < 32, idx + 100, -1))
    assert torch.equal(out, torch.where((idx < 32) & (idx % 2 == 0), idx + 100, 0))
    _assert_no_gsan_runtime_output(capfd)


@pytest.mark.parametrize("shadow_granularity", [1, 4], indirect=True)
def test_gluon_buffer_bound_cut_wide_element_footprint(with_gsan):
    # A 41-dword bound ends after the first dword of element 20, inside the
    # access to elements 20..21 (dwords 40..43). The hardware never accesses
    # dwords 41..43, so GSan must count dword 40 but not the whole element,
    # although hardware may drop dword 40 too (gfx1250 does). Inspect i32
    # storage and its shadow cells to tell that from a check of the element.
    words = torch.arange(4 * THREADS_PER_WARP.value, dtype=torch.int32, device="cuda")
    before = [_shadow_cells_for_tensor(words)]
    _gluon_buffer_runs_kernel[(1, )](words.view(torch.int64), 41 * 4, 0, 0, 2, num_warps=1)
    idx = torch.arange(words.numel(), dtype=torch.int32, device="cuda")
    accessed = idx < 41
    cut_access = idx // 4 == 10
    # Adding one to an i64 changes only its low (even) dword here.
    expected = torch.where(accessed & (idx % 2 == 0), idx + 1, idx)
    assert torch.equal(words[~cut_access], expected[~cut_access])
    assert torch.equal(words[~accessed], idx[~accessed])
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(words)], accessed.cpu()[None, :], access_kind="write")


@triton.jit
def _packed_fp4_copy_kernel(src, dst):
    offsets = tl.arange(0, 1024)
    tl.store(dst + offsets, tl.load(src + offsets))


@gluon.jit
def _gluon_packed_fp4_copy_kernel(src, dst):
    offsets = gl.arange(0, 1024, layout=gl.BlockedLayout([16], [THREADS_PER_WARP], [1], [0]))
    src_desc = gl.amd.cdna4.buffer.make_buffer_descriptor(src, 1024)
    dst_desc = gl.amd.cdna4.buffer.make_buffer_descriptor(dst, 1024)
    values = gl.amd.cdna4.buffer.load(src_desc, offsets)
    gl.amd.cdna4.buffer.store(values, dst_desc, offsets)


@pytest.mark.parametrize("explicit_buffer", [False, True], ids=["automatic", "gluon"])
def test_buffer_packed_fp4_bytes_preserved(with_gsan, capfd, explicit_buffer):
    src = torch.arange(1024, dtype=torch.int32, device="cuda").to(torch.uint8)
    dst = torch.zeros_like(src)
    kernel = _gluon_packed_fp4_copy_kernel if explicit_buffer else _packed_fp4_copy_kernel
    args = (triton.reinterpret(src, tl.float4e2m1x2), triton.reinterpret(dst, tl.float4e2m1x2))
    triton.knobs.amd.use_buffer_ops = True
    for mode in ("", "gsan"):
        triton.knobs.compilation.instrumentation_mode = mode
        dst.zero_()
        compiled = kernel[(1, )](*args, num_warps=1)
        _assert_buffer_ops(compiled, "buffer_load", "buffer_store")
        torch.cuda.synchronize()
        assert torch.equal(src, dst)
    _assert_no_gsan_runtime_output(capfd)


@gluon.jit
def _gluon_amd_direct_async_kernel(src, dst, n_elements, soffset):
    layout: gl.constexpr = gl.BlockedLayout([1], [THREADS_PER_WARP], [1], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    index = gl.arange(0, 64, layout)
    mask = index % 2 == 0
    smem = gl.allocate_shared_memory(gl.int32, [64], shared)
    amd_global_load_to_shared(smem, src + index + soffset, mask=mask & (index + soffset < n_elements), other=0)
    cdna4_async_copy.commit_group()
    cdna4_async_copy.wait_group(0)
    gl.store(dst + index, smem.load(layout))


@pytest.mark.parametrize("shadow_granularity", [1, 2, 4], indirect=True)
def test_gsan_amd_direct_async_masks_bounds_update_shadow(with_gsan):
    # Both the alternating user mask and the dynamic bound must
    # leave untouched shadow cells unchanged, even in byte-granular pools.
    src = torch.arange(80, dtype=torch.int32, device="cuda")
    dst = torch.empty(64, dtype=torch.int32, device="cuda")
    before = [_shadow_cells_for_tensor(src)]
    _gluon_amd_direct_async_kernel[(1, )](src, dst, 43, 5, num_warps=1)
    index = torch.arange(64, device="cuda")
    active = (index % 2 == 0) & (index + 5 < 43)
    expected = torch.where(active, src[index + 5], 0)
    torch.testing.assert_close(dst, expected)
    changed = torch.zeros((1, src.numel()), dtype=torch.bool)
    changed[0, 5:69] = active.cpu()
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(src)], changed, access_kind="read")


@gluon.jit
def _gsan_gfx1250_async_store_kernel(src, dst):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    index = gl.arange(0, 64, layout)
    values = gl.load(src + index)
    smem = gl.allocate_shared_memory(gl.int32, [64], gl.SwizzledSharedLayout(1, 1, 1, [0]), values)
    gl.amd.cdna5.async_copy.shared_to_global(dst + index, smem, mask=index % 2 == 0)
    gl.amd.cdna5.async_copy.commit_group()
    gl.amd.cdna5.async_copy.wait_group(0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Async LDS-to-global requires AMD gfx1250")
def test_gsan_gfx1250_async_store_mask_updates_shadow(with_gsan):
    src = torch.arange(64, dtype=torch.int32, device="cuda")
    dst = torch.full_like(src, -1)
    before = [_shadow_cells_for_tensor(dst)]
    _gsan_gfx1250_async_store_kernel[(1, )](src, dst, num_warps=1)
    active = torch.arange(64) % 2 == 0
    expected = torch.full_like(src, -1)
    expected[::2] = src[::2]
    torch.testing.assert_close(dst, expected)
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(dst)], active[None, :], access_kind="write")

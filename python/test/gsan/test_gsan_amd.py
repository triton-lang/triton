"""GSan tests of AMD-only features: buffer ops, direct-to-LDS copies, TDM, and gfx1250 clusters."""

from __future__ import annotations

import re

import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import (is_hip, is_hip_cdna4, is_hip_cdna5, run_in_process)
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gsan import create_mem_pool
from triton.experimental.gsan._testing_utils import (atomic_poll, shadow_cell_from_address,
                                                     thread_state_from_participant)
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async_copy
from triton.experimental.gsan._testing import shadow_granularity as get_shadow_granularity
from gsan_helpers import (THREADS_PER_WARP, _assert_no_gsan_runtime_output, _assert_shadow_mask, _graph_copy_kernel,
                          _shadow_cells_for_tensor, _write_blocks_kernel)

pytestmark = pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="requires AMD gfx950/gfx1250")
amd_global_load_to_shared = (gl.amd.cdna5.async_copy.global_to_shared
                             if is_hip_cdna5() else gl.amd.cdna4.async_copy.global_load_to_shared)


@triton.jit
def _gsan_empty_tl_kernel(out_ptr):
    # Wave-size agnostic, unlike the Gluon _gsan_empty_kernel's 32-lane layout.
    tl.store(out_ptr, 0)


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD GSan LDS reservation")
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
    # Targets beyond gfx950 and gfx1250 must fail at compile time.
    src = triton.compiler.ASTSource(fn=_write_blocks_kernel, signature={"ptr": "*i32", "n_elements": "i32"},
                                    constexprs={"BLOCK_SIZE": 128})
    with pytest.raises(ValueError, match="GSan is not supported on gfx1200"):
        triton.compile(src, target=GPUTarget("hip", "gfx1200", 32), options={"instrumentation_mode": "gsan"})


# On AMD, tensor accesses through a kernel-argument base are converted to
# buffer ops (amdg.buffer_*), which GSan checks on the reconstructed addresses.
def _assert_buffer_ops(compiled, *ops) -> None:
    ttgir = compiled.asm["ttgir"]
    for op in ops:
        assert f"amdg.{op} " in ttgir, f"expected amdg.{op} in TTGIR:\n{ttgir}"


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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer ops")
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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer atomics")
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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer atomics")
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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer ops")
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
def _gluon_buffer_runs_kernel(ptr, bound, soffset, OFFSET: gl.constexpr):
    # Each lane accesses runs of four contiguous elements.
    layout: gl.constexpr = gl.BlockedLayout([4], [THREADS_PER_WARP], [1], [0])
    offsets = gl.arange(0, 4 * THREADS_PER_WARP, layout) + OFFSET
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(ptr, bound)
    values = gl.amd.cdna4.buffer.load(desc, offsets, soffset=soffset)
    gl.amd.cdna4.buffer.store(values + 1, desc, offsets, soffset=soffset)


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer ops")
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
    _gluon_buffer_runs_kernel[(1, )](data, bound_elems * 4, 0, 0, num_warps=1)
    idx = torch.arange(n, dtype=torch.int32, device="cuda")
    accessed = idx < bound_elems
    cut_run = (idx // 4 == bound_elems // 4) & (bound_elems % 4 != 0)
    assert torch.equal(data[~cut_run], torch.where(accessed, idx + 1, idx)[~cut_run])
    assert torch.equal(data[~accessed], idx[~accessed])
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(data)], accessed.cpu()[None, :], access_kind="write")


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer ops")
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
    _gluon_buffer_runs_kernel[(1, )](data, n * 4, 16, -2, num_warps=1)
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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer atomics")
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


@gluon.jit
def _gluon_buffer_wide_runs_kernel(ptr, bound):
    layout: gl.constexpr = gl.BlockedLayout([2], [THREADS_PER_WARP], [1], [0])
    offsets = gl.arange(0, 2 * THREADS_PER_WARP, layout)
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(ptr, bound)
    values = gl.amd.cdna4.buffer.load(desc, offsets)
    gl.amd.cdna4.buffer.store(values + 1, desc, offsets)


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD buffer ops")
@pytest.mark.parametrize("shadow_granularity", [1, 4], indirect=True)
def test_gluon_buffer_bound_cut_wide_element_footprint(with_gsan):
    # A 41-dword bound ends after the first dword of element 20, inside the
    # access to elements 20..21 (dwords 40..43). The hardware never accesses
    # dwords 41..43, so GSan must count dword 40 but not the whole element,
    # although hardware may drop dword 40 too (gfx1250 does). Inspect i32
    # storage and its shadow cells to tell that from a check of the element.
    words = torch.arange(4 * THREADS_PER_WARP.value, dtype=torch.int32, device="cuda")
    before = [_shadow_cells_for_tensor(words)]
    _gluon_buffer_wide_runs_kernel[(1, )](words.view(torch.int64), 41 * 4, num_warps=1)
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


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="AMD packed FP4 buffer ops")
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
def _gluon_amd_direct_async_kernel(src, dst, n_elements, soffset, BUFFER: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [THREADS_PER_WARP], [1], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    index = gl.arange(0, 64, layout)
    mask = index % 2 == 0
    smem = gl.allocate_shared_memory(gl.int32, [64], shared)
    if BUFFER:
        desc = gl.amd.cdna4.buffer.make_buffer_descriptor(src, n_elements * 4)
        gl.amd.cdna4.buffer.load_to_shared(smem, desc, index, mask=mask, soffset=soffset)
    else:
        amd_global_load_to_shared(smem, src + index + soffset, mask=mask & (index + soffset < n_elements), other=0)
    cdna4_async_copy.commit_group()
    cdna4_async_copy.wait_group(0)
    gl.store(dst + index, smem.load(layout))


@pytest.mark.skipif(not (is_hip_cdna4() or is_hip_cdna5()), reason="Direct async GSAN requires AMD gfx950/gfx1250")
@pytest.mark.parametrize("buffer", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not is_hip_cdna4(), reason="Buffer-to-LDS instructions require gfx950"))
])
@pytest.mark.parametrize("shadow_granularity", [1, 2, 4], indirect=True)
def test_gsan_amd_direct_async_masks_bounds_update_shadow(with_gsan, buffer):
    # Both the alternating user mask and the dynamic descriptor tail must
    # leave untouched shadow cells unchanged, even in byte-granular pools.
    src = torch.arange(80, dtype=torch.int32, device="cuda")
    dst = torch.empty(64, dtype=torch.int32, device="cuda")
    before = [_shadow_cells_for_tensor(src)]
    _gluon_amd_direct_async_kernel[(1, )](src, dst, 43, 5, buffer, num_warps=1)
    index = torch.arange(64, device="cuda")
    active = (index % 2 == 0) & (index + 5 < 43)
    expected = torch.where(active, src[index + 5], 0)
    torch.testing.assert_close(dst, expected)
    changed = torch.zeros((1, src.numel()), dtype=torch.bool)
    changed[0, 5:69] = active.cpu()
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(src)], changed, access_kind="read")


@gluon.jit
def _gluon_amd_buffer_async_wide_kernel(src, dst, bound, scalar_offset):
    layout: gl.constexpr = gl.BlockedLayout([2], [THREADS_PER_WARP], [1], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    index = gl.arange(0, 128, layout)
    smem = gl.allocate_shared_memory(gl.float64, [128], shared)
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(src, bound)
    # Scaling each element offset by eight wraps independently in the two
    # hardware i32 offset fields, leaving effective offsets index and three.
    gl.amd.cdna4.buffer.load_to_shared(smem, desc, index + (1 << 29), soffset=scalar_offset)
    cdna4_async_copy.commit_group()
    cdna4_async_copy.wait_group(0)
    gl.store(dst + index, smem.load(layout))


@pytest.mark.skipif(not is_hip_cdna4(), reason="Buffer-to-LDS instructions require gfx950")
@pytest.mark.parametrize("shadow_granularity", [1, 2, 4], indirect=True)
def test_gsan_amd_buffer_async_partial_dwords_wrapped_offsets(with_gsan):
    # The 260-byte bound cuts an f64 element after its first dword.  Inspect
    # integer storage and its shadow cells to distinguish that partial access
    # from an incorrectly checked full f64 element or signed i32 address.
    src_words = torch.arange(320, dtype=torch.int32, device="cuda")
    dst_words = torch.empty(256, dtype=torch.int32, device="cuda")
    before = [_shadow_cells_for_tensor(src_words)]
    _gluon_amd_buffer_async_wide_kernel[(1, )](src_words.view(torch.float64), dst_words.view(torch.float64), 65 * 4,
                                               (1 << 29) + 3, num_warps=1)
    expected = torch.zeros_like(dst_words)
    expected[:59] = src_words[6:65]
    torch.testing.assert_close(dst_words, expected)
    changed = torch.zeros((1, src_words.numel()), dtype=torch.bool)
    changed[0, 6:65] = True
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(src_words)], changed, access_kind="read")


@gluon.jit
def _gluon_amd_buffer_async_subword_kernel(src, dst, bound, soffset, PACK: gl.constexpr, RANK: gl.constexpr):
    if RANK == 1:
        layout: gl.constexpr = gl.BlockedLayout([PACK], [THREADS_PER_WARP], [1], [0])
        shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
        index = gl.arange(0, 64 * PACK, layout)
        smem = gl.allocate_shared_memory(src.dtype.element_ty, [64 * PACK], shared)
    else:
        layout: gl.constexpr = gl.BlockedLayout([1, PACK], [1, THREADS_PER_WARP], [1, 1], [1, 0])
        shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        row = gl.arange(0, 16, gl.SliceLayout(1, layout))
        col = gl.arange(0, 64 * PACK, gl.SliceLayout(0, layout))
        index = row[:, None] * (64 * PACK) + col[None, :]
        smem = gl.allocate_shared_memory(src.dtype.element_ty, [16, 64 * PACK], shared)
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(src, bound)
    gl.amd.cdna4.buffer.load_to_shared(smem, desc, index, soffset=gl.cast(soffset, gl.uint32))
    cdna4_async_copy.commit_group()
    cdna4_async_copy.wait_group(0)
    gl.store(dst + index, smem.load(layout))


@pytest.mark.skipif(not is_hip_cdna4(), reason="Buffer-to-LDS instructions require gfx950")
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.float16])
@pytest.mark.parametrize("rank,soffset,bound", [(1, 0, 3), (1, 0, 5), (1, 0, 7), (2, 1, 519), (2, (1 << 31) + 1, 519)])
@pytest.mark.parametrize("shadow_granularity", [1, 2, 4], indirect=True)
def test_gsan_amd_buffer_async_subwords_obey_dword_bounds(with_gsan, dtype, rank, soffset, bound):
    # Subword elements share each issued dword.  A bound that admits an
    # element but drops its dword must leave all its shadow cells untouched.
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    pack = 4 // elem_bytes
    n = 64 * pack * (16 if rank == 2 else 1)
    src = torch.arange(n + 8, dtype=torch.int32, device="cuda").to(dtype)
    dst = torch.empty(n, dtype=dtype, device="cuda")
    before = [_shadow_cells_for_tensor(src)]
    _gluon_amd_buffer_async_subword_kernel[(1, )](src, dst, bound, soffset, pack, rank, num_warps=1)
    effective_soffset = ((soffset * elem_bytes) % (1 << 32)) // elem_bytes
    count = max(0, (bound - effective_soffset * elem_bytes) // 4) * pack
    expected = torch.zeros_like(dst)
    expected[:count] = src[effective_soffset:effective_soffset + count]
    torch.testing.assert_close(dst, expected)
    changed = torch.zeros((1, src.numel()), dtype=torch.bool)
    changed[0, effective_soffset:effective_soffset + count] = True
    _assert_shadow_mask(before, [_shadow_cells_for_tensor(src)], changed, access_kind="read")


@gluon.jit
def _gsan_gfx1250_tdm_copy_kernel(src, dst, row, enabled, COMPLETION: gl.constexpr):
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    src_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(src, [32, 128], [128, 1], [16, 64], shared)
    dst_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(dst, [32, 128], [128, 1], [16, 64], shared)
    smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    bar = gl.allocate_shared_memory(gl.int64, [1], gl.amd.cdna5.mbarrier.MBarrierLayout())
    if COMPLETION:
        gl.amd.cdna5.mbarrier.init(bar, count=gl.num_warps())
    gl.amd.cdna5.tdm.async_load(src_desc, offsets=[row, 32], dest=smem, pred=enabled,
                                mbarrier=bar if COMPLETION else None)
    if COMPLETION:
        if enabled:
            gl.amd.cdna5.mbarrier.wait(bar, 0)
    else:
        gl.amd.cdna5.tdm.async_wait(0)
    dst_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(dst_desc, add_offsets=[row, 16], pred=enabled,
                                                         clamp_bounds=True)
    gl.amd.cdna5.tdm.async_store(dst_desc, src=smem, mbarrier=bar if COMPLETION else None)
    if COMPLETION:
        if enabled:
            gl.amd.cdna5.mbarrier.wait(bar, 1)
    else:
        gl.amd.cdna5.tdm.async_wait(0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="TDM requires AMD gfx1250")
@pytest.mark.parametrize("row", [0, 24])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("completion", [False, True])
def test_gsan_gfx1250_tdm_offsets_bounds_predicate(with_gsan, row, enabled, completion):
    src = torch.arange(32 * 128, dtype=torch.int32, device="cuda").reshape(32, 128)
    dst = torch.full_like(src, -1)
    before_src = _shadow_cells_for_tensor(src)
    before_dst = _shadow_cells_for_tensor(dst)
    _gsan_gfx1250_tdm_copy_kernel[(1, )](src, dst, row, enabled, completion)
    expected = torch.full_like(src, -1)
    reads = torch.zeros((32, 128), dtype=torch.bool)
    writes = torch.zeros_like(reads)
    if enabled:
        expected[row:row + 16, 16:80] = src[row:row + 16, 32:96]
        reads[row:row + 16, 32:96] = True
        writes[row:row + 16, 16:80] = True
    torch.testing.assert_close(dst, expected)
    _assert_shadow_mask(before_src, _shadow_cells_for_tensor(src), reads, access_kind="read")
    _assert_shadow_mask(before_dst, _shadow_cells_for_tensor(dst), writes, access_kind="write")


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


@pytest.mark.skipif(not is_hip(), reason="Uses HIP native invalid-executable rejection")
def test_explicit_graph_native_rejection_preserves_stream_order(with_gsan, monkeypatch):
    from triton.experimental.gsan import graph, _stream_sync
    from triton.experimental.gsan._testing_utils import ExplicitGraph

    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream().cuda_stream
    values = torch.zeros(512, device="cuda", dtype=torch.int32)
    result = torch.empty_like(values)
    _write_blocks_kernel[(4, )](values, values.numel(), BLOCK_SIZE=128)
    expected = _stream_sync._current_stream_clock(device, stream).clone()
    with ExplicitGraph(graph.GraphPlan(device, ())) as executable:
        executable.instantiate()
        native_call = executable._call

        def reject_launch(name, *args):
            # Node updates succeed; the actual HIP launch rejects a null exec.
            if name == "cuGraphLaunch":
                args = (executable.C.c_void_p(), *args[1:])
            return native_call(name, *args)

        monkeypatch.setattr(executable, "_call", reject_launch)
        with pytest.raises(RuntimeError, match="hipGraphLaunch failed"):
            executable.launch()
        # Consume the expected HIP last-error status before further torch work.
        executable.cuda.hipGetLastError()
        torch.cuda.synchronize()
        torch.testing.assert_close(_stream_sync._current_stream_clock(device, stream), expected)
        _graph_copy_kernel[(values.numel(), )](values, result, ADD=0, num_warps=1)
        torch.cuda.synchronize()
        torch.testing.assert_close(result, values.flip(0))


@gluon.jit
def _gsan_gfx1250_tdm_indexed_kernel(src, dst, enabled, COL: gl.constexpr, INDEX16: gl.constexpr, PADDED: gl.constexpr,
                                     ROW_BASE: gl.constexpr = 0, COMPLETION: gl.constexpr = False):
    shared: gl.constexpr = (gl.PaddedSharedLayout.with_identity_for([[64, 4]], [16, 64], [1, 0])
                            if PADDED else gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    parent: gl.constexpr = gl.BlockedLayout([16, 1], [1, 32], [1, 4], [1, 0])
    rows = ROW_BASE + 2 * gl.arange(0, 16, gl.SliceLayout(1, parent))
    if INDEX16:
        rows = rows.to(gl.uint16)
    src_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(src, [ROW_BASE + 29, 128], [144, 1], [16, 64], shared)
    dst_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(dst, [ROW_BASE + 29, 128], [144, 1], [16, 64], shared)
    src_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(src_desc, add_offsets=[0, COL], pred=enabled,
                                                         clamp_bounds=True)
    dst_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(dst_desc, add_offsets=[0, COL], pred=enabled,
                                                         clamp_bounds=True)
    if PADDED:
        smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    else:
        parent_smem = gl.allocate_shared_memory(gl.int32, [32, 64], shared)
        smem = parent_smem.slice(16, 16, dim=0)
    bar = gl.allocate_shared_memory(gl.int64, [1], gl.amd.cdna5.mbarrier.MBarrierLayout())
    if COMPLETION:
        gl.amd.cdna5.mbarrier.init(bar, count=gl.num_warps())
    gl.amd.cdna5.tdm.async_gather(src_desc, rows, smem, mbarrier=bar if COMPLETION else None)
    if COMPLETION:
        if enabled:
            gl.amd.cdna5.mbarrier.wait(bar, 0)
    else:
        gl.amd.cdna5.tdm.async_wait(0)
    gl.amd.cdna5.tdm.async_scatter(dst_desc, rows, smem, mbarrier=bar if COMPLETION else None)
    if COMPLETION:
        if enabled:
            gl.amd.cdna5.mbarrier.wait(bar, 1)
    else:
        gl.amd.cdna5.tdm.async_wait(0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="TDM requires AMD gfx1250")
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("col", [32, 112])
@pytest.mark.parametrize("index16", [False, True])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("completion", [False, True])
def test_gsan_gfx1250_tdm_indexed_footprints(with_gsan, enabled, col, index16, padded, completion):
    src = torch.arange(32 * 144, dtype=torch.int32, device="cuda").reshape(32, 144)
    dst = torch.full_like(src, -1)
    before_src = _shadow_cells_for_tensor(src)
    before_dst = _shadow_cells_for_tensor(dst)
    kernel = _gsan_gfx1250_tdm_indexed_kernel[(1, )](src, dst, enabled, col, index16, padded, COMPLETION=completion)
    expected = torch.full_like(src, -1)
    touched = torch.zeros((32, 144), dtype=torch.bool)
    if enabled:
        expected[:29:2, col:min(col + 64, 128)] = src[:29:2, col:min(col + 64, 128)]
        touched[:29:2, col:min(col + 64, 128)] = True
    torch.testing.assert_close(dst, expected)
    _assert_shadow_mask(before_src, _shadow_cells_for_tensor(src), touched, access_kind="read")
    _assert_shadow_mask(before_dst, _shadow_cells_for_tensor(dst), touched, access_kind="write")
    assert "__triton_gsan_load_indexed_tensor_desc" in kernel.asm["llir"]
    assert "__triton_gsan_store_indexed_tensor_desc" in kernel.asm["llir"]


@gluon.jit
def _gsan_gfx1250_tdm_fused_kernel(src0, src1, dst0, dst1, enabled):
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    desc0 = gl.amd.cdna5.tdm.make_tensor_descriptor(src0, [32, 128], [128, 1], [16, 64], shared)
    desc1 = gl.amd.cdna5.tdm.make_tensor_descriptor(src1, [32, 128], [128, 1], [16, 64], shared)
    desc0 = gl.amd.cdna5.tdm.update_tensor_descriptor(desc0, add_offsets=[0, 16], clamp_bounds=True)
    desc1 = gl.amd.cdna5.tdm.update_tensor_descriptor(desc1, add_offsets=[24, 64], pred=enabled, clamp_bounds=True)
    smem0 = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    smem1 = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    gl.amd.cdna5.tdm.async_load_fused([(desc0, smem0, 3), (desc1, smem1, 12)])
    gl.amd.cdna5.tdm.async_wait(0)
    out0 = gl.amd.cdna5.tdm.make_tensor_descriptor(dst0, [16, 64], [64, 1], [16, 64], shared)
    out1 = gl.amd.cdna5.tdm.make_tensor_descriptor(dst1, [16, 64], [64, 1], [16, 64], shared)
    out1 = gl.amd.cdna5.tdm.update_tensor_descriptor(out1, pred=enabled)
    gl.amd.cdna5.tdm.async_store(out0, src=smem0)
    gl.amd.cdna5.tdm.async_store(out1, src=smem1)
    gl.amd.cdna5.tdm.async_wait(0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="TDM requires AMD gfx1250")
@pytest.mark.parametrize("enabled", [False, True])
def test_gsan_gfx1250_tdm_fused_member_footprints(with_gsan, enabled):
    src0 = torch.arange(32 * 128, dtype=torch.int32, device="cuda").reshape(32, 128)
    src1 = src0 + 10000
    dst0 = torch.full((16, 64), -1, dtype=torch.int32, device="cuda")
    dst1 = torch.full_like(dst0, -1)
    before0, before1 = _shadow_cells_for_tensor(src0), _shadow_cells_for_tensor(src1)
    _gsan_gfx1250_tdm_fused_kernel[(1, )](src0, src1, dst0, dst1, enabled)
    torch.testing.assert_close(dst0, src0[:16, 16:80])
    expected1 = torch.zeros_like(dst1) if enabled else torch.full_like(dst1, -1)
    if enabled:
        expected1[:8] = src1[24:, 64:]
    torch.testing.assert_close(dst1, expected1)
    reads0 = torch.zeros((32, 128), dtype=torch.bool)
    reads1 = torch.zeros_like(reads0)
    reads0[:16, 16:80] = True
    if enabled:
        reads1[24:, 64:] = True
    _assert_shadow_mask(before0, _shadow_cells_for_tensor(src0), reads0, access_kind="read")
    _assert_shadow_mask(before1, _shadow_cells_for_tensor(src1), reads1, access_kind="read")


@pytest.mark.skipif(not is_hip_cdna5(), reason="TDM requires AMD gfx1250")
def test_gsan_gfx1250_tdm_unsigned16_row_indices(with_gsan):
    # A signed extension would drop every high-bit index while hardware reads
    # rows >= 32768.  Inspect only that tail's shadow cells.
    src = torch.arange((32768 + 32) * 144, dtype=torch.int32, device="cuda").reshape(-1, 144)
    dst = torch.full_like(src, -1)
    before_src = _shadow_cells_for_tensor(src[32768:])
    before_dst = _shadow_cells_for_tensor(dst[32768:])
    _gsan_gfx1250_tdm_indexed_kernel[(1, )](src, dst, True, 32, True, False, 32768)
    expected = torch.full_like(dst[32768:], -1)
    expected[:29:2, 32:96] = src[32768:32797:2, 32:96]
    torch.testing.assert_close(dst[32768:], expected)
    touched = torch.zeros((32, 144), dtype=torch.bool)
    touched[:29:2, 32:96] = True
    _assert_shadow_mask(before_src, _shadow_cells_for_tensor(src[32768:]), touched, access_kind="read")
    _assert_shadow_mask(before_dst, _shadow_cells_for_tensor(dst[32768:]), touched, access_kind="write")


@gluon.jit
def _gsan_gfx1250_tdm_unsigned32_broadcast_kernel(src, dst, nrows):
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    parent: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    # Broadcast rows map to the same allocated row.  One indexed row avoids
    # conflicting scatter destinations, while exercising bit31 of the index.
    rows = gl.full([1], 0x80000000, gl.uint32, gl.SliceLayout(1, parent))
    nrows = nrows.to(gl.uint32)
    src_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(src, [nrows, 64], [0, 1], [1, 64], shared)
    dst_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(dst, [nrows, 64], [0, 1], [1, 64], shared)
    smem = gl.allocate_shared_memory(gl.int32, [1, 64], shared)
    gl.amd.cdna5.tdm.async_gather(src_desc, rows, smem)
    gl.amd.cdna5.tdm.async_wait(0)
    gl.amd.cdna5.tdm.async_scatter(dst_desc, rows, smem)
    gl.amd.cdna5.tdm.async_wait(0)


@pytest.mark.skipif(not is_hip_cdna5(), reason="TDM requires AMD gfx1250")
@pytest.mark.parametrize("sanitized", [False, True])
@pytest.mark.parametrize("in_bounds", [False, True])
def test_gsan_gfx1250_tdm_unsigned32_broadcast_footprint(with_gsan, sanitized, in_bounds):
    triton.knobs.compilation.instrumentation_mode = "gsan" if sanitized else ""
    src = torch.arange(64, dtype=torch.int32, device="cuda").reshape(1, 64)
    dst = torch.full_like(src, -1)
    before_src = _shadow_cells_for_tensor(src)
    before_dst = _shadow_cells_for_tensor(dst)
    _gsan_gfx1250_tdm_unsigned32_broadcast_kernel[(1, )](src, dst, 0x80000010 if in_bounds else 0x80000000)
    torch.testing.assert_close(dst, src if in_bounds else torch.full_like(src, -1))
    if sanitized:
        touched = torch.full((1, 64), in_bounds, dtype=torch.bool)
        _assert_shadow_mask(before_src, _shadow_cells_for_tensor(src), touched, access_kind="read")
        _assert_shadow_mask(before_dst, _shadow_cells_for_tensor(dst), touched, access_kind="write")


@gluon.jit
def _gsan_gfx1250_named_barrier_kernel(out, selector):
    bars = gl.allocate_shared_memory(gl.int64, [2, 1], gl.amd.cdna5.mbarrier.MBarrierLayout())
    gl.amd.cdna5.mbarrier.init(bars.index(0), count=256)
    gl.amd.cdna5.mbarrier.init(bars.index(1), count=256)
    gl.amd.cdna5.mbarrier.wait(bars.index(selector), 1)
    for iteration in range(8):
        bar = bars.index((iteration + selector) % 2)
        gl.amd.cdna5.mbarrier.arrive(bar, count=1)
        phase = gl.amd.cdna5.mbarrier.arrive(bar, count=1)
        gl.amd.cdna5.mbarrier.wait(bar, phase)
        gl.amd.cdna5.mbarrier.wait(bar, phase)
        gl.store(out + iteration, phase)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Named barriers require AMD gfx1250")
@pytest.mark.parametrize("selector", [0, 1])
def test_gsan_gfx1250_named_barrier_dynamic_alias_phases(with_gsan, selector):
    out = torch.empty(8, dtype=torch.int32, device="cuda")
    _gsan_gfx1250_named_barrier_kernel[(1, )](out, selector, num_warps=4)
    torch.testing.assert_close(out, torch.tensor([0, 0, 1, 1, 0, 0, 1, 1], dtype=torch.int32, device="cuda"))


@gluon.jit
def _gsan_gfx1250_async_completion_kernel(src, dst):
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    rows = gl.arange(0, 16, gl.SliceLayout(1, layout))
    cols = gl.arange(0, 64, gl.SliceLayout(0, layout))
    indices = rows[:, None] * 64 + cols[None, :]
    smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    bar = gl.allocate_shared_memory(gl.int64, [1], gl.amd.cdna5.mbarrier.MBarrierLayout())
    gl.amd.cdna5.mbarrier.init(bar, count=256)
    gl.amd.cdna5.async_copy.global_to_shared(smem, src + indices)
    gl.amd.cdna5.async_copy.mbarrier_arrive(bar)
    phase = gl.amd.cdna5.mbarrier.arrive(bar)
    gl.amd.cdna5.mbarrier.wait(bar, phase)
    gl.store(dst + indices, smem.load(layout))


@pytest.mark.skipif(not is_hip_cdna5(), reason="Completion barriers require AMD gfx1250")
def test_gsan_gfx1250_async_completion_barrier_payload(with_gsan):
    src = torch.arange(1024, dtype=torch.int32, device="cuda")
    dst = torch.empty_like(src)
    _gsan_gfx1250_async_completion_kernel[(1, )](src, dst, num_warps=4)
    torch.testing.assert_close(dst, src)


@pytest.mark.skipif(not is_hip_cdna5(), reason="TDM requires AMD gfx1250")
def test_gsan_gfx1250_tdm_mixed_pools(fresh_knobs):
    triton.knobs.compilation.instrumentation_mode = "gsan"
    fine_pool = create_mem_pool(shadow_granularity=4)
    coarse_pool = create_mem_pool(shadow_granularity=16)
    with torch.cuda.use_mem_pool(coarse_pool):
        src = torch.arange(32 * 128, dtype=torch.int32, device="cuda").reshape(32, 128)
    with torch.cuda.use_mem_pool(fine_pool):
        dst = torch.full_like(src, -1)
    assert get_shadow_granularity(src.data_ptr()) == 16
    assert get_shadow_granularity(dst.data_ptr()) == 4
    before_src = _shadow_cells_for_tensor(src)
    before_dst = _shadow_cells_for_tensor(dst)
    _gsan_gfx1250_tdm_copy_kernel[(1, )](src, dst, 24, True, False)
    expected = torch.full_like(dst, -1)
    expected[24:, 16:80] = src[24:, 32:96]
    torch.testing.assert_close(dst, expected)
    reads = torch.zeros((32, 128), dtype=torch.bool)
    writes = torch.zeros_like(reads)
    reads[24:, 32:96] = True
    writes[24:, 16:80] = True
    _assert_shadow_mask(before_src, _shadow_cells_for_tensor(src), reads, access_kind="read")
    _assert_shadow_mask(before_dst, _shadow_cells_for_tensor(dst), writes, access_kind="write")


@gluon.jit
def _gsan_gfx1250_cluster_copy_kernel(src, dst, CTAS: gl.constexpr, REPLICATED: gl.constexpr):
    distributed: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0],
                                                 cga_layout=(((1, ), ) if CTAS == 2 else
                                                             ((1, ), (2, )) if CTAS == 4 else
                                                             ((1, ), (2, ), (4, )) if CTAS == 8 else
                                                             ((1, ), (2, ), (4, ), (8, ))))
    replicated: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=((0, ), ) if CTAS == 2 else
                                                ((0, ), (0, )))
    offsets = gl.program_id(0) * (128 * CTAS) + gl.arange(0, 128 * CTAS, distributed)
    if REPLICATED:
        read_offsets = gl.program_id(0) * (128 * CTAS) + gl.arange(0, 128 * CTAS, replicated)
        values = gl.load(src + read_offsets)
        values = gl.convert_layout(values, distributed)
    else:
        values = gl.load(src + offsets)
    # This rendezvous aligns execution; it does not publish global clocks.
    gl.amd.cdna5.cluster.arrive()
    gl.amd.cdna5.cluster.wait()
    gl.store(dst + offsets, values)


def _run_gsan_gfx1250_cluster_copy(ctas, replicated, sanitized, granularity):
    from triton.experimental.gsan import configure
    configure(num_slots=max(1024, 256 * ctas), clock_buffer_size=4)
    triton.knobs.compilation.instrumentation_mode = "gsan" if sanitized else ""
    pool = create_mem_pool(shadow_granularity=granularity)
    with torch.cuda.use_mem_pool(pool):
        src = torch.arange(128 * ctas, dtype=torch.int32, device="cuda")
        dst = torch.empty_like(src)
        triton.knobs.compilation.instrumentation_mode = "gsan" if sanitized else ""
        compiled = _gsan_gfx1250_cluster_copy_kernel[(1, )](src, dst, ctas, replicated, num_ctas=ctas,
                                                            instrumentation_mode="gsan" if sanitized else "")
        torch.testing.assert_close(dst, src)
        if not sanitized:
            return
        assert compiled.metadata.num_ctas == ctas
        # Each CTA reserves its share of the LDS, so a CU holds one cluster.
        per_cta = 320 * 1024 // ctas
        code_object_lds = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", compiled.asm["amdgcn"]).group(1))
        assert per_cta // 2 < code_object_lds <= per_cta
        writers = {
            shadow_cell_from_address(dst.data_ptr() + 128 * cta * 4).write_clock.thread_id
            for cta in range(ctas)
        }
        assert len(writers) == ctas
        for offset in [0, 127, 128 * ctas - 1]:
            cell = shadow_cell_from_address(src.data_ptr() + offset * 4)
            readers = {clock.thread_id for clock in cell.read_clocks if clock.epoch != 0}
            assert len(readers) == (ctas if replicated else 1)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Clusters require AMD gfx1250")
@pytest.mark.parametrize("ctas", [2, 4])
@pytest.mark.parametrize("replicated", [False, True])
@pytest.mark.parametrize("sanitized", [False, True])
@pytest.mark.gsan_fine_granularity("White-box reader checks use 4-byte elements")
def test_gsan_gfx1250_cluster_copy_participants(shadow_granularity, ctas, replicated, sanitized, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_copy, args=(ctas, replicated, sanitized, shadow_granularity))
    assert result.exc is None, result.exc


@gluon.jit
def _gsan_gfx1250_cluster_tdm_kernel(src, dst, CTAS: gl.constexpr, MULTICAST: gl.constexpr,
                                     COMPLETION: gl.constexpr = False):
    cga: gl.constexpr = ((((0, 1), (0, 0)) if CTAS == 4 else ((0, 1), (0, 0), (0, 0)) if CTAS == 8 else
                          ((0, 1), (0, 2), (0, 0), (0, 0))) if MULTICAST == 2 else ((0, 1), ) if CTAS == 2 else
                         ((0, 1), (0, 2)))
    shared_cga: gl.constexpr = (cga if MULTICAST == 2 else (((0, 0), ) if CTAS == 2 else
                                                            ((0, 0), (0, 0))) if MULTICAST else cga)
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0], cga_layout=cga)
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0], shared_cga)
    desc = gl.amd.cdna5.tdm.make_tensor_descriptor(src, [16, 64], [64, 1], [16, 64], shared)
    smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    if COMPLETION:
        bar_cga: gl.constexpr = ((0, ), ) if CTAS == 2 else ((0, ), (0, ))
        bar = gl.allocate_shared_memory(gl.int64, [1], gl.amd.cdna5.mbarrier.MBarrierLayout(bar_cga))
        gl.amd.cdna5.mbarrier.init(bar, count=gl.num_warps())
        gl.amd.cdna5.tdm.async_load(desc, [0, 0], smem, mbarrier=bar)
        gl.amd.cdna5.mbarrier.wait(bar, 0)
        gl.amd.cdna5.mbarrier.wait(bar, 0)
    else:
        gl.amd.cdna5.tdm.async_load(desc, [0, 0], smem)
        gl.amd.cdna5.tdm.async_wait(0)
    gl.amd.cdna5.cluster.arrive()
    gl.amd.cdna5.cluster.wait()
    rows = gl.arange(0, 16, gl.SliceLayout(1, layout))
    cols = gl.arange(0, 64, gl.SliceLayout(0, layout))
    read_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0], cga_layout=shared_cga)
    values = gl.convert_layout(smem.load(read_layout), layout)
    gl.store(dst + rows[:, None] * 64 + cols[None, :], values)


def _run_gsan_gfx1250_cluster_tdm(ctas, multicast, granularity, completion=False):
    from triton.experimental.gsan import configure
    configure(num_slots=max(1024, ctas * 256), clock_buffer_size=16)
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool(shadow_granularity=granularity)
    with torch.cuda.use_mem_pool(pool):
        src = torch.arange(1024, dtype=torch.int32, device="cuda").reshape(16, 64)
        dst = torch.empty_like(src)
        _gsan_gfx1250_cluster_tdm_kernel[(1, )](src, dst, ctas, multicast, completion, num_ctas=ctas)
        torch.testing.assert_close(dst, src)
        for offset in [0, 63, 1023]:
            cell = shadow_cell_from_address(src.data_ptr() + offset * 4)
            readers = {clock.thread_id for clock in cell.read_clocks if clock.epoch != 0}
            assert len(readers) == ((2 if ctas == 4 else 4) if multicast == 2 else ctas if multicast else 1)

        if multicast == 2:
            first = shadow_cell_from_address(src.data_ptr())
            last = shadow_cell_from_address(src.data_ptr() + 63 * 4)
            first_readers = {clock.thread_id for clock in first.read_clocks if clock.epoch}
            last_readers = {clock.thread_id for clock in last.read_clocks if clock.epoch}
            assert first_readers.isdisjoint(last_readers)
            for reader in first_readers:
                state = thread_state_from_participant(reader)
                assert all(state.vector_clock[other] == 0 for other in last_readers)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Cluster TDM requires AMD gfx1250")
@pytest.mark.parametrize("ctas", [2, 4])
@pytest.mark.parametrize("multicast", [False, True])
@pytest.mark.gsan_fine_granularity("White-box reader checks use 4-byte elements")
def test_gsan_gfx1250_cluster_tdm_recipient_footprints(shadow_granularity, ctas, multicast, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_tdm, args=(ctas, multicast, shadow_granularity))
    assert result.exc is None, result.exc


@gluon.jit
def _gsan_gfx1250_cluster_atomic_handoff_kernel(payload, flag, out, CTAS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=((1, ), ) if CTAS == 2 else ((1, ), (2, )))
    offsets = gl.arange(0, 128 * CTAS, layout)
    consumer = (offsets > 0) & (offsets % 128 == 0)
    gl.store(payload + offsets * 0, 7, mask=offsets == 0)
    gl.atomic_add(flag + offsets * 0, 1, mask=offsets == 0, sem="release", scope="gpu")
    gl.amd.cdna5.cluster.arrive()
    gl.amd.cdna5.cluster.wait()
    gl.atomic_add(flag + offsets * 0, 0, mask=consumer, sem="acquire", scope="gpu")
    value = gl.load(payload + offsets * 0, mask=consumer, other=0)
    gl.store(out + offsets // 128, value, mask=consumer)


def _run_gsan_gfx1250_cluster_atomic_handoff(ctas):
    from triton.experimental.gsan import configure
    configure(num_slots=1024, clock_buffer_size=16)
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool()
    with torch.cuda.use_mem_pool(pool):
        payload = torch.zeros(1, dtype=torch.int32, device="cuda")
        flag = torch.zeros_like(payload)
        out = torch.zeros(ctas, dtype=torch.int32, device="cuda")
        _gsan_gfx1250_cluster_atomic_handoff_kernel[(1, )](payload, flag, out, ctas, num_ctas=ctas)
        torch.testing.assert_close(out[1:], torch.full_like(out[1:], 7))
        cell = shadow_cell_from_address(payload.data_ptr())
        readers = [clock for clock in cell.read_clocks if clock.epoch != 0]
        assert len(readers) == ctas - 1
        for reader in readers:
            assert reader.thread_id != cell.write_clock.thread_id
            state = thread_state_from_participant(reader.thread_id)
            assert state.vector_clock[cell.write_clock.thread_id] >= cell.write_clock.epoch


@pytest.mark.skipif(not is_hip_cdna5(), reason="Cluster atomics require AMD gfx1250")
@pytest.mark.parametrize("ctas", [2, 4])
def test_gsan_gfx1250_cluster_atomic_release_acquire(ctas, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_atomic_handoff, args=(ctas, ))
    assert result.exc is None, result.exc


@pytest.mark.skipif(not is_hip_cdna5(), reason="Cluster completion TDM requires AMD gfx1250")
@pytest.mark.parametrize("ctas", [2, 4])
def test_gsan_gfx1250_cluster_tdm_local_completion(ctas, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_tdm, args=(ctas, True, 4, True))
    assert result.exc is None, result.exc


def _run_gsan_gfx1250_cluster_streams(ctas):
    from triton.experimental.gsan import configure
    configure(num_slots=1024, clock_buffer_size=16)
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool()
    with torch.cuda.use_mem_pool(pool):
        src = torch.arange(300 * 128 * ctas, dtype=torch.int32, device="cuda")
        outputs = [torch.empty_like(src), torch.empty_like(src)]
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for stream, out in zip(streams, outputs):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                _gsan_gfx1250_cluster_copy_kernel[(300, )](src, out, ctas, False, num_ctas=ctas)
        for stream in streams:
            stream.synchronize()
        for out in outputs:
            torch.testing.assert_close(out, src)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Clusters require AMD gfx1250")
@pytest.mark.parametrize("ctas", [2, 4])
def test_gsan_gfx1250_cluster_oversubscribed_streams(ctas, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_streams, args=(ctas, ))
    assert result.exc is None, result.exc


def _run_gsan_gfx1250_cluster_insufficient_slots():
    from triton.experimental.gsan import configure
    configure(num_slots=2, clock_buffer_size=16)
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool()
    with torch.cuda.use_mem_pool(pool):
        src = torch.zeros(256, dtype=torch.int32, device="cuda")
        out = torch.empty_like(src)
        with pytest.raises(RuntimeError, match="GSan cluster launch needs at least .*runtime slots"):
            _gsan_gfx1250_cluster_copy_kernel[(1, )](src, out, 2, False, num_ctas=2)


@pytest.mark.skipif(not is_hip_cdna5(), reason="Clusters require AMD gfx1250")
def test_gsan_gfx1250_cluster_insufficient_slots_rejected(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_insufficient_slots)
    assert result.exc is None, result.exc


@pytest.mark.skipif(not is_hip_cdna5(), reason="Clusters require AMD gfx1250")
@pytest.mark.parametrize("ctas", [8, 16])
def test_gsan_gfx1250_cluster_large_launch_contract(ctas, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_copy, args=(ctas, False, True, 4))
    assert result.exc is None, result.exc


@gluon.jit
def _gsan_gfx1250_cluster_region_default(src, dst, layout: gl.constexpr):
    pass


@gluon.jit(noinline=True)
def _gsan_gfx1250_cluster_region_worker(src, dst, layout: gl.constexpr):
    offsets = gl.arange(0, 256, layout)
    gl.store(dst + offsets, gl.load(src + offsets))


@gluon.jit
def _gsan_gfx1250_cluster_region_kernel(src, dst):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=((1, ), ))
    gl.warp_specialize([(_gsan_gfx1250_cluster_region_default, (src, dst, layout)),
                        (_gsan_gfx1250_cluster_region_worker, (src, dst, layout))], [4], [24])
    gl.amd.cdna5.cluster.arrive()
    gl.amd.cdna5.cluster.wait()


def _run_gsan_gfx1250_cluster_region():
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool()
    with torch.cuda.use_mem_pool(pool):
        src = torch.arange(256, dtype=torch.int32, device="cuda")
        dst = torch.empty_like(src)
        compiled = _gsan_gfx1250_cluster_region_kernel[(1, )](src, dst, num_ctas=2)
        torch.testing.assert_close(dst, src)
        assert "tt.call" in compiled.asm["ttgir"]
        writers = {shadow_cell_from_address(dst.data_ptr() + cta * 128 * 4).write_clock.thread_id for cta in range(2)}
        assert len(writers) == 2


@pytest.mark.skipif(not is_hip_cdna5(), reason="Cluster regions require AMD gfx1250")
def test_gsan_gfx1250_cluster_noinline_worker_region(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_region)
    assert result.exc is None, result.exc


@gluon.jit
def _gsan_gfx1250_cluster_indexed_kernel(src, dst, CTAS: gl.constexpr):
    cga: gl.constexpr = ((0, 1), ) if CTAS == 2 else ((0, 1), (0, 2))
    idx_cga: gl.constexpr = ((0, 0), ) if CTAS == 2 else ((0, 0), (0, 0))
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0], cga)
    parent: gl.constexpr = gl.BlockedLayout([16, 1], [1, 32], [1, 4], [1, 0], cga_layout=idx_cga)
    rows = 2 * gl.arange(0, 16, gl.SliceLayout(1, parent))
    src_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(src, [31, 64], [80, 1], [16, 64], shared)
    dst_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(dst, [31, 64], [80, 1], [16, 64], shared)
    src_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(src_desc, add_offsets=[0, 8], clamp_bounds=True)
    dst_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(dst_desc, add_offsets=[0, 8], clamp_bounds=True)
    smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    gl.amd.cdna5.tdm.async_gather(src_desc, rows, smem)
    gl.amd.cdna5.tdm.async_wait(0)
    gl.amd.cdna5.tdm.async_scatter(dst_desc, rows, smem)
    gl.amd.cdna5.tdm.async_wait(0)


def _run_gsan_gfx1250_cluster_indexed(ctas):
    from triton.experimental.gsan import configure
    configure(num_slots=1024, clock_buffer_size=16)
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool()
    with torch.cuda.use_mem_pool(pool):
        src = (1 + torch.arange(32 * 80, dtype=torch.int32, device="cuda")).reshape(32, 80)
        dst = torch.zeros_like(src)
        _gsan_gfx1250_cluster_indexed_kernel[(1, )](src, dst, ctas, num_ctas=ctas)
        expected = torch.zeros_like(src)
        expected[:31:2, 8:64] = src[:31:2, 8:64]
        torch.testing.assert_close(dst, expected)
        writers = {
            shadow_cell_from_address(dst.data_ptr() + (8 + cta * (64 // ctas)) * 4).write_clock.thread_id
            for cta in range(ctas)
        }
        assert len(writers) == ctas
        for offset in [0, 64, 80, 31 * 80]:
            cell = shadow_cell_from_address(src.data_ptr() + offset * 4)
            assert all(clock.epoch == 0 for clock in cell.read_clocks)
        for offset in [8, 30 * 80 + 63]:
            cell = shadow_cell_from_address(src.data_ptr() + offset * 4)
            assert len({clock.thread_id for clock in cell.read_clocks if clock.epoch}) == 1


@pytest.mark.skipif(not is_hip_cdna5(), reason="Cluster indexed TDM requires AMD gfx1250")
@pytest.mark.parametrize("ctas", [2, 4])
def test_gsan_gfx1250_cluster_indexed_column_footprints(ctas, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_indexed, args=(ctas, ))
    assert result.exc is None, result.exc


@pytest.mark.skipif(not is_hip_cdna5(), reason="Multicast subgroups require AMD gfx1250")
@pytest.mark.parametrize("ctas", [4, 8, 16])
def test_gsan_gfx1250_cluster_multicast_nonrecipient_independence(ctas, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_cluster_tdm, args=(ctas, 2, 4))
    assert result.exc is None, result.exc


@gluon.jit
def _gsan_gfx1250_acceptance_initialize_kernel(ptr):
    offsets = gl.arange(0, 2048, gl.BlockedLayout([1], [32], [4], [0]))
    gl.store(ptr + offsets, offsets * 3 + 11)


@gluon.jit
def _gsan_gfx1250_acceptance_tdm_worker(src, dst):
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    layout: gl.constexpr = gl.BlockedLayout([16, 1], [1, 32], [1, 4], [1, 0])
    rows = gl.arange(0, 16, gl.SliceLayout(1, layout))
    source = gl.amd.cdna5.tdm.make_tensor_descriptor(src, [32, 64], [64, 1], [16, 64], shared)
    destination = gl.amd.cdna5.tdm.make_tensor_descriptor(dst, [16, 64], [64, 1], [16, 64], shared)
    smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    bar = gl.allocate_shared_memory(gl.int64, [1], gl.amd.cdna5.mbarrier.MBarrierLayout())
    gl.amd.cdna5.mbarrier.init(bar, count=gl.num_warps())
    for iteration in range(3):
        gl.amd.cdna5.tdm.async_gather(source, rows * 2, smem, mbarrier=bar)
        gl.amd.cdna5.mbarrier.wait(bar, 0)
        gl.amd.cdna5.tdm.async_scatter(destination, 15 - rows, smem, mbarrier=bar)
        gl.amd.cdna5.mbarrier.wait(bar, 1)


@gluon.jit
def _gsan_gfx1250_acceptance_default(src, dst):
    pass


@gluon.jit
def _gsan_gfx1250_acceptance_region_kernel(src, dst):
    gl.warp_specialize([(_gsan_gfx1250_acceptance_default, (src, dst)),
                        (_gsan_gfx1250_acceptance_tdm_worker, (src, dst))], [4], [24])


@gluon.jit(noinline=True)
def _gsan_gfx1250_acceptance_rectangular_worker(src, dst):
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    source = gl.amd.cdna5.tdm.make_tensor_descriptor(src, [16, 64], [64, 1], [16, 64], shared)
    destination = gl.amd.cdna5.tdm.make_tensor_descriptor(dst, [16, 64], [64, 1], [16, 64], shared)
    smem = gl.allocate_shared_memory(gl.int32, [16, 64], shared)
    bar = gl.allocate_shared_memory(gl.int64, [1], gl.amd.cdna5.mbarrier.MBarrierLayout())
    gl.amd.cdna5.mbarrier.init(bar, count=gl.num_warps())
    gl.amd.cdna5.tdm.async_load(source, [0, 0], smem, mbarrier=bar)
    gl.amd.cdna5.mbarrier.wait(bar, 0)
    gl.amd.cdna5.tdm.async_store(destination, [0, 0], smem, mbarrier=bar)
    gl.amd.cdna5.mbarrier.wait(bar, 1)


@gluon.jit
def _gsan_gfx1250_acceptance_noinline_region_kernel(src, dst):
    gl.warp_specialize([(_gsan_gfx1250_acceptance_default, (src, dst)),
                        (_gsan_gfx1250_acceptance_rectangular_worker, (src, dst))], [4], [24])


@gluon.jit
def _gsan_gfx1250_acceptance_consumer_kernel(src, dst):
    offsets = gl.arange(0, 1024, gl.BlockedLayout([1], [32], [4], [0]))
    gl.store(dst + offsets, gl.load(src + offsets) + 1)


def _run_gsan_gfx1250_composed_graph_cluster(ctas):
    from triton.experimental.gsan import configure, graph
    from triton.experimental.gsan._testing_utils import ExplicitGraph, shadow_tensor_for

    if ctas == 4:
        configure(num_slots=1024)
    triton.knobs.compilation.instrumentation_mode = "gsan"
    normal_pool = create_mem_pool()
    compact_pool = create_mem_pool(write_once=True)
    with torch.cuda.use_mem_pool(normal_pool):
        with torch.cuda.use_mem_pool(compact_pool):
            source = torch.empty((32, 64), dtype=torch.int32, device="cuda")
        middle, rectangular_result, graph_result, cluster_result, result = [
            torch.empty((16, 64), dtype=torch.int32, device="cuda") for _ in range(5)
        ]
        # Instrumented initialization publishes both write-once history and
        # the eager predecessor consumed by graph entry.
        _gsan_gfx1250_acceptance_initialize_kernel[(1, )](source)
        compact_shadow = shadow_tensor_for(source).cpu().clone()
        assert torch.all(compact_shadow.view(torch.int32) != 0)
        plan = graph.GraphPlan(torch.cuda.current_device(),
                               [graph.GraphNode(), graph.GraphNode(
                                   (0, )), graph.GraphNode((1, ))])
        worker = _gsan_gfx1250_acceptance_region_kernel.warmup(source, middle, grid=(1, ))
        rectangular = _gsan_gfx1250_acceptance_noinline_region_kernel.warmup(middle, rectangular_result, grid=(1, ))
        consumer = _gsan_gfx1250_acceptance_consumer_kernel.warmup(rectangular_result, graph_result, grid=(1, ))
        other_stream = torch.cuda.Stream()
        expected = ((torch.arange(2048, dtype=torch.int32).reshape(32, 64)[::2].flip(0) * 3 + 11) + 2).cuda()
        with ExplicitGraph(plan) as executable:
            executable.add_kernel(worker, (source, middle), 1)
            executable.add_kernel(rectangular, (middle, rectangular_result), 1)
            executable.add_kernel(consumer, (rectangular_result, graph_result), 1)
            executable.instantiate()
            for iteration in range(3):
                stream = other_stream if iteration % 2 else torch.cuda.current_stream()
                if stream != torch.cuda.current_stream():
                    stream.wait_stream(torch.cuda.current_stream())
                completion = executable.launch(stream)
            torch.cuda.current_stream().wait_stream(other_stream)
            graph.acquire_completions(torch.cuda.current_device(),
                                      torch.cuda.current_stream().cuda_stream, (completion, ))
            # Native multicast recipients execute after actual graph completion.
            # The raw cluster rendezvous inside this kernel is execution-only.
            _gsan_gfx1250_cluster_tdm_kernel[(1, )](graph_result, cluster_result, ctas, True, True, num_ctas=ctas)
            _gsan_gfx1250_acceptance_consumer_kernel[(1, )](cluster_result, result)
            torch.testing.assert_close(result, expected)
            assert torch.equal(shadow_tensor_for(source).cpu(), compact_shadow)
            cell = shadow_cell_from_address(graph_result.data_ptr())
            readers = [clock for clock in cell.read_clocks if clock.epoch]
            assert len({clock.thread_id for clock in readers}) == ctas
            for reader in readers:
                state = thread_state_from_participant(reader.thread_id)
                assert state.vector_clock[cell.write_clock.thread_id] >= cell.write_clock.epoch


@pytest.mark.skipif(not is_hip_cdna5(), reason="Composed TDM/graph/cluster acceptance requires AMD gfx1250")
@pytest.mark.parametrize("ctas", [2, 4])
def test_gsan_gfx1250_composed_write_once_graph_cluster(ctas, monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_gsan_gfx1250_composed_graph_cluster, args=(ctas, ))
    assert result.exc is None, (result.exc, result.driver_stderr_output)

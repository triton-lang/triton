# ruff: noqa: E402
"""Scenarios for test_gluon_cdna4_consan.py. Each one runs in its own process."""
import os
import sys

os.environ["TRITON_INSTRUMENTATION_MODE"] = "consan"
import torch
from triton import knobs
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna4 import async_copy, buffer
from triton.runtime._allocation import set_profile_allocator

knobs.compilation.instrumentation_mode = "consan"
knobs.refresh_knobs()

PENDING_COPY = "Accessing buffer with pending access. Pending access type: async_copy_global_to_shared"


def alloc_fn(size, alignment, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)


set_profile_allocator(alloc_fn)


@gluon.jit
def _copy(dest, source, offsets, BUFFER: gl.constexpr, VALID: gl.constexpr):
    if BUFFER:
        desc = buffer.make_buffer_descriptor(source, VALID * 4)
        buffer.load_to_shared(dest, desc, offsets, mask=offsets < VALID)
    else:
        async_copy.global_load_to_shared(dest, source + offsets, mask=offsets < VALID, other=0)


@gluon.jit
def _access_kernel(source, output, BUFFER: gl.constexpr, MODE: gl.constexpr, WAIT: gl.constexpr, VEC: gl.constexpr,
                   VALID: gl.constexpr, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([VEC], [64], [gl.num_warps()], [0])
    # Reading with a different distribution also exercises ordinary block-level
    # LDS synchronization; there are no lane-varying source-level scalars.
    read_layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    offsets = gl.arange(0, BLOCK, layout)
    read_offsets = gl.arange(0, BLOCK, read_layout)
    smem = gl.allocate_shared_memory(gl.float32, [BLOCK], shared)
    if MODE == "ordinary":
        smem.store(offsets.to(gl.float32) + 7)
        before = smem.load(read_layout)
    _copy(smem, source, offsets, BUFFER, VALID)
    async_copy.commit_group()
    if WAIT:
        async_copy.wait_group(0)
    if MODE == "copy_overwrite":
        _copy(smem, source + BLOCK, offsets, BUFFER, VALID)
        async_copy.commit_group()
        async_copy.wait_group(0)
    elif MODE == "store_overwrite":
        smem.store(offsets.to(gl.float32) + 11)
        # Keep the first copy alive across the ordinary store even when it
        # would otherwise have no observable user; safe mode waited above.
        async_copy.wait_group(0)
    values = smem.load(read_layout)
    if MODE == "ordinary":
        values += before
        smem.store(gl.convert_layout(values, layout))
        values = smem.load(read_layout)
    gl.store(output + read_offsets, values)
    async_copy.wait_group(0)


@gluon.jit
def _partial_wait_kernel(source, output, trips, BUFFER: gl.constexpr, WAIT: gl.constexpr, BUFFERS: gl.constexpr,
                         BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [4], [0])
    # The leading dimension selects buffers; only each payload is laid out in
    # LDS. Keeping the layout rank one makes index(b) a valid rank-one view.
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    offsets = gl.arange(0, BLOCK, layout)
    smem = gl.allocate_shared_memory(gl.float32, [BUFFERS, BLOCK], shared)
    # Reuse the same descriptors across a runtime loop. Every group targets a
    # distinct subview, so a partial wait must make precisely the oldest safe.
    for i in range(trips):
        for b in gl.static_range(BUFFERS):
            _copy(smem.index(b), source + (i * BUFFERS + b) * BLOCK, offsets, BUFFER, BLOCK)
            async_copy.commit_group()
        async_copy.wait_group(WAIT)
        first = smem.index(0).load(layout)
        async_copy.wait_group(0)
        gl.store(output + i * BUFFERS * BLOCK + offsets, first)
        for b in gl.static_range(1, BUFFERS):
            values = smem.index(b).load(layout)
            gl.store(output + (i * BUFFERS + b) * BLOCK + offsets, values)


def _run_access(copy_path, mode, wait, vec, num_warps, valid):
    block = 2048
    source = torch.arange(2 * block, device="cuda", dtype=torch.float32)
    output = torch.empty((block, ), device="cuda", dtype=torch.float32)
    options = {
        "BUFFER": copy_path == "buffer", "MODE": mode, "WAIT": wait, "VEC": vec, "VALID": valid, "BLOCK": block,
        "num_warps": num_warps
    }
    _access_kernel[(1, )](source, output, **options)
    torch.cuda.synchronize()
    if mode == "copy_overwrite":
        expected = source[block:].clone()
    elif mode == "store_overwrite":
        expected = source[:block] + 11
    else:
        expected = source[:block].clone()
    if valid < block:
        expected[valid:] = 0
    if mode == "ordinary":
        expected += source[:block] + 7
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def _run_partial_wait(copy_path, mode, buffers):
    block, trips = 1024, 9
    source = torch.arange(trips * buffers * block, device="cuda", dtype=torch.float32)
    output = torch.empty_like(source)
    wait = {"full": 0, "partial": buffers - 1, "off_by_one": buffers}[mode]
    options = {"BUFFER": copy_path == "buffer", "WAIT": wait, "BUFFERS": buffers, "BLOCK": block, "num_warps": 4}
    _partial_wait_kernel[(1, )](source, output, trips, **options)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, source, rtol=0, atol=0)


def async_copy_access():
    copy_path, mode, wait, vec, num_warps, valid = sys.argv[2:]
    _run_access(copy_path, mode, wait == "True", int(vec), int(num_warps), int(valid))


def async_copy_partial_wait_loop():
    copy_path, mode, buffers = sys.argv[2:]
    _run_partial_wait(copy_path, mode, int(buffers))


if __name__ == "__main__":
    tests = {
        "async_copy_access": async_copy_access,
        "async_copy_partial_wait_loop": async_copy_partial_wait_loop,
    }
    tests[sys.argv[1]]()
    torch.cuda.synchronize()
    print("ConSan helper completed", flush=True)

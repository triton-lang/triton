from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import hopper
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    tcgen05_commit,
    tcgen05_mma,
)

from triton._internal_testing import is_blackwell, is_cuda, is_hip_cdna4, is_hip_cdna5, is_hopper_or_newer, run_in_process
from triton.experimental.gsan import configure, create_mem_pool
from triton.experimental.gsan._testing_utils import atomic_poll, shadow_cell_from_address
from triton.tools.tensor_descriptor import TensorDescriptor
from gsan_helpers import (THREADS_PER_WARP, _run_failure_case, run_with_gsan)

# Cross-block atomic_load spin loops run on gfx1250. On gfx950 they may hang
# under GSan (unresolved), so they are not run there.
_GFX950_ATOMIC_LOAD_SPIN_HANG = "GSan atomic_load spin loops may hang on gfx950 (unresolved)"

pytestmark = pytest.mark.skipif(not (is_cuda() or is_hip_cdna4() or is_hip_cdna5()),
                                reason="requires CUDA or AMD gfx950/gfx1250 backend")

RELEASE_ACQUIRE_SYNC_CASES = (
    pytest.param("release", "acquire", id="release-acquire"),
    pytest.param("acq_rel", "acq_rel", id="acq-rel-acq-rel"),
)

# Missing release and missing acquire are distinct failures; exercise each once
# per operation, with both scopes represented rather than crossed with each case.
CROSS_SM_SEMANTIC_MISMATCH_CASES = (
    pytest.param("relaxed", "acquire", "gpu", id="producer-relaxed-consumer-acquire-scope-gpu"),
    pytest.param("release", "relaxed", "sys", id="producer-release-consumer-relaxed-scope-sys"),
)

TRANSITIVE_RELAY_MISMATCH_CASES = (
    pytest.param("release", "relaxed", "gpu", id="relay-relaxed-scope-gpu"),
    pytest.param("acq_rel", "release", "sys", id="relay-release-scope-sys"),
)


@gluon.jit
def _raw_kernel(ptr, scratch_ptr, counter_ptr, WIDTH: gl.constexpr):
    offsets = gl.arange(0, WIDTH, layout=gl.BlockedLayout([16], [THREADS_PER_WARP], [1], [0]))
    pid = gl.program_id(0)
    if pid == 0:
        gl.store(ptr + offsets, 1)
        gl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        while gl.atomic_add(counter_ptr, 0, sem="relaxed") != 1:
            pass
        value = gl.load(ptr + offsets)
        gl.store(scratch_ptr + offsets, value)


@gluon.jit
def _war_kernel(ptr, scratch_ptr, counter_ptr, WIDTH: gl.constexpr):
    offsets = gl.arange(0, WIDTH, layout=gl.BlockedLayout([16], [THREADS_PER_WARP], [1], [0]))
    pid = gl.program_id(0)
    if pid == 0:
        value = gl.load(ptr + offsets)
        gl.store(scratch_ptr + offsets, value)
        gl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        while gl.atomic_add(counter_ptr, 0, sem="relaxed") != 1:
            pass
        gl.store(ptr + offsets, 1)


@gluon.jit
def _waw_kernel(ptr, scratch_ptr, counter_ptr, WIDTH: gl.constexpr):
    offsets = gl.arange(0, WIDTH, layout=gl.BlockedLayout([16], [THREADS_PER_WARP], [1], [0]))
    pid = gl.program_id(0)
    if pid == 0:
        gl.store(ptr + offsets, 1)
        gl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        while gl.atomic_add(counter_ptr, 0, sem="relaxed") != 1:
            pass
        gl.store(ptr + offsets, 2)


@triton.jit
def _store_after_all_blocks_arrive_kernel(ptr, value, arrived_ptr, BLOCK: tl.constexpr):
    # Keep every block resident until all have started, so the blocks of a
    # launch hold distinct GSan identities; relaxed atomics add no ordering.
    tl.atomic_add(arrived_ptr, 1, sem="relaxed")
    atomic_poll(arrived_ptr, tl.num_programs(0))
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offsets, value)


@triton.jit
def _release_loop_kernel(flag_ptr, num_iters):
    for _ in range(num_iters):
        tl.atomic_add(flag_ptr, 1, sem="release")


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


@triton.jit
def _pdl_producer_kernel(payload_ptr):
    pid = tl.program_id(0)
    tl.store(payload_ptr + pid, 1000 + pid)
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _pdl_consumer_without_wait_kernel(payload_ptr, scratch_ptr):
    value = tl.load(payload_ptr + 1)
    tl.store(scratch_ptr, value)


@triton.jit
def _pdl_conditional_wait_kernel(should_wait_ptr, scratch_ptr):
    if tl.load(should_wait_ptr) != 0:
        tl.extra.cuda.gdc_wait()
    tl.store(scratch_ptr, 1)


@triton.jit
def _pdl_transitively_acquired_producer_kernel(payload_ptr, flag_ptr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(payload_ptr, 1000)
        tl.atomic_xchg(flag_ptr, 1, sem="release", scope="gpu")
    else:
        atomic_poll(flag_ptr, 1, sem="acquire", scope="gpu")
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _pdl_transitively_acquired_consumer_without_wait_kernel(payload_ptr, scratch_ptr):
    value = tl.load(payload_ptr)
    tl.store(scratch_ptr + tl.program_id(0), value)


@triton.jit
def _cross_sm_atomic_sync_kernel(payload_ptr, flag_ptr, counter_ptr, scratch_ptr, producer_sem: tl.constexpr,
                                 consumer_sem: tl.constexpr, scope: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(payload_ptr, 1000)
        tl.atomic_xchg(flag_ptr, 1, sem=producer_sem, scope=scope)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    elif pid == 1:
        atomic_poll(counter_ptr, 1)
        ready = 0
        while ready != 1:
            ready = tl.atomic_add(flag_ptr, 0, sem=consumer_sem, scope=scope)
        result = tl.load(payload_ptr)
        tl.store(scratch_ptr, result)


@triton.jit
def _atomic_poll_cross_sm_sync_kernel(payload_ptr, flag_ptr, scratch_ptr, producer_sem: tl.constexpr,
                                      consumer_sem: tl.constexpr, scope: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(payload_ptr, 1000)
        tl.atomic_xchg(flag_ptr, 1, sem=producer_sem, scope=scope)
    elif pid == 1:
        tl.atomic_poll(flag_ptr, 1, sem=consumer_sem, scope=scope)
        result = tl.load(payload_ptr)
        tl.store(scratch_ptr, result)


@triton.jit
def _atomic_load_store_cross_sm_sync_kernel(payload_ptr, flag_ptr, counter_ptr, scratch_ptr, producer_sem: tl.constexpr,
                                            consumer_sem: tl.constexpr, scope: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(payload_ptr, 1000)
        tl.atomic_store(flag_ptr, 1, sem=producer_sem, scope=scope)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    elif pid == 1:
        atomic_poll(counter_ptr, 1)
        ready = tl.atomic_load(flag_ptr, sem=consumer_sem, scope=scope)
        while ready != 1:
            ready = tl.atomic_load(flag_ptr, sem=consumer_sem, scope=scope)
        result = tl.load(payload_ptr)
        tl.store(scratch_ptr, result)


@triton.jit
def _transitive_atomic_sync_kernel(payload_ptr, flag0_ptr, flag1_ptr, counter_ptr, scratch_ptr,
                                   release_sem: tl.constexpr, relay_sem: tl.constexpr, scope: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(payload_ptr, 1000)
        tl.atomic_xchg(flag0_ptr, 1, sem=release_sem, scope=scope)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    elif pid == 1:
        atomic_poll(counter_ptr, 1)
        ready = 0
        while ready != 1:
            ready = tl.atomic_add(flag0_ptr, 0, sem=relay_sem, scope=scope)
        tl.atomic_xchg(flag1_ptr, 1, sem=release_sem, scope=scope)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    elif pid == 2:
        atomic_poll(counter_ptr, 2)
        ready = 0
        while ready != 1:
            ready = tl.atomic_add(flag1_ptr, 0, sem="acquire", scope=scope)
        result = tl.load(payload_ptr)
        tl.store(scratch_ptr, result)


@triton.jit
def _tma_raw_kernel(ptr, scratch_ptr, counter_ptr, m_size, n_size, row_idx, col_idx, stride_0, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        desc = tl.make_tensor_descriptor(ptr, [m_size, n_size], [stride_0, 1], [BLOCK, BLOCK])
        values = tl.full((BLOCK, BLOCK), 1, dtype=tl.int32)
        desc.store([row_idx, col_idx], values)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        atomic_poll(counter_ptr, 1)
        value = tl.load(ptr + row_idx * stride_0 + col_idx)
        tl.store(scratch_ptr, value)


@triton.jit
def _host_tma_war_kernel(target_ptr, target_desc, scratch_desc, counter_ptr, row_idx, col_idx, stride_0):
    pid = tl.program_id(0)
    if pid == 0:
        block = target_desc.load([row_idx, col_idx])
        scratch_desc.store([row_idx, col_idx], block)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        atomic_poll(counter_ptr, 1)
        tl.store(target_ptr + row_idx * stride_0 + col_idx, 1)


@triton.jit
def _host_tma_gather_war_kernel(target_ptr, target_desc, x_offsets_ptr, scratch_ptr, counter_ptr, row_idx, y_offset,
                                stride_0, scratch_stride_0, scratch_stride_1, BLOCK_X: tl.constexpr):
    BLOCK_Y: tl.constexpr = target_desc.block_shape[1]
    pid = tl.program_id(0)
    if pid == 0:
        x_offsets = tl.load(x_offsets_ptr + tl.arange(0, BLOCK_X))
        values = target_desc.gather(x_offsets, y_offset)
        indices_x = tl.arange(0, BLOCK_X)[:, None] * scratch_stride_0
        indices_y = tl.arange(0, BLOCK_Y)[None, :] * scratch_stride_1
        tl.store(scratch_ptr + indices_x + indices_y, values)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        atomic_poll(counter_ptr, 1)
        tl.store(target_ptr + row_idx * stride_0 + y_offset, 1)


@triton.jit
def _host_tma_scatter_war_kernel(target_ptr, target_desc, x_offsets_ptr, src_ptr, src_stride_0, src_stride_1,
                                 scratch_ptr, counter_ptr, row_idx, y_offset, stride_0, BLOCK_X: tl.constexpr):
    BLOCK_Y: tl.constexpr = target_desc.block_shape[1]
    pid = tl.program_id(0)
    if pid == 0:
        value = tl.load(target_ptr + row_idx * stride_0 + y_offset)
        tl.store(scratch_ptr, value)
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        atomic_poll(counter_ptr, 1)
        x_offsets = tl.load(x_offsets_ptr + tl.arange(0, BLOCK_X))
        indices_x = tl.arange(0, BLOCK_X)[:, None] * src_stride_0
        indices_y = tl.arange(0, BLOCK_Y)[None, :] * src_stride_1
        values = tl.load(src_ptr + indices_x + indices_y)
        target_desc.scatter(values, x_offsets, y_offset)


@triton.jit
def _host_tma_atomic_flag_publish_kernel(payload_ptr, flag_ptr, flag_desc, counter_ptr, scratch_ptr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(payload_ptr, 1000)
        tl.atomic_xchg(flag_ptr, 1, sem="release", scope="gpu")
        tl.atomic_add(counter_ptr, 1, sem="relaxed")
    else:
        atomic_poll(counter_ptr, 1)
        BLOCK_X: tl.constexpr = flag_desc.block_shape[0]
        BLOCK_Y: tl.constexpr = flag_desc.block_shape[1]
        values = tl.full((BLOCK_X, BLOCK_Y), 1, dtype=tl.int32)
        # TMA atomics on the released flag are relaxed.gpu and must not acquire
        # the producer's prior payload store.
        flag_desc.atomic_add([0, 0], values)
        result = tl.load(payload_ptr)
        tl.store(scratch_ptr, result)


@triton.jit
def _mixed_scope_release_rmw_kernel(counter_ptr, ready_ptr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.atomic_add(counter_ptr, 1, sem="release", scope="gpu")
        tl.atomic_xchg(ready_ptr, 1, sem="relaxed", scope="gpu")
    elif pid == 1:
        atomic_poll(ready_ptr, 1)
        tl.atomic_add(counter_ptr, 1, sem="release", scope="sys")


@gluon.jit
def _gluon_cluster_barrier_kernel(payload_ptr, out_ptr, RELAXED: gl.constexpr):
    data_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=[[1]])

    offsets = gl.arange(0, 256, data_layout)
    payload_ptrs = payload_ptr + offsets * 0
    out_ptrs = out_ptr + offsets * 0
    gl.barrier(cluster=True)
    gl.store(payload_ptrs, 1, mask=offsets == 0)
    if RELAXED:
        hopper.cluster.barrier(relaxed=True)
    else:
        gl.barrier(cluster=True)
    value = gl.load(payload_ptrs, mask=offsets == 128, other=0)
    gl.store(out_ptrs, value, mask=offsets == 128)


@gluon.jit
def _gluon_mbarrier_current_epoch_kernel(payload_ptr, out_ptr, AFTER_ARRIVAL: gl.constexpr):
    data_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=[[1]])

    barrier = hopper.mbarrier.allocate_mbarrier(two_ctas=True)
    hopper.mbarrier.init(barrier, count=1)
    offsets = gl.arange(0, 256, data_layout)

    payload_ptrs = payload_ptr + offsets * 0
    if not AFTER_ARRIVAL:
        gl.store(payload_ptrs, 1, mask=offsets == 128)
    hopper.mbarrier.arrive(barrier, count=1)
    hopper.mbarrier.wait(barrier, phase=0)
    if AFTER_ARRIVAL:
        gl.store(payload_ptrs, 1, mask=offsets == 128)
    hopper.cluster.barrier(relaxed=True)
    value = gl.load(payload_ptrs, mask=offsets == 0, other=0)
    gl.store(out_ptr + offsets * 0, value, mask=offsets == 0)
    hopper.mbarrier.invalidate(barrier)


@gluon.jit
def _gluon_tcgen05_commit_no_release_kernel(payload_ptr, out_ptr):
    data_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=[[1]])
    signal_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([128, 128], gl.float16, cga_layout=((0, 0), ))
    signal_desc = gl.allocate_shared_memory(gl.float16, [128, 128], signal_layout)

    barrier = hopper.mbarrier.allocate_mbarrier()
    hopper.mbarrier.init(barrier, count=2)
    offsets = gl.arange(0, 256, data_layout)
    payload_ptrs = payload_ptr + offsets * 0
    out_ptrs = out_ptr + offsets * 0
    gl.store(payload_ptrs, 1, mask=offsets == 0)
    tcgen05_commit(barrier, descs=[signal_desc])
    hopper.mbarrier.wait(barrier, phase=0)
    value = gl.load(payload_ptrs, mask=offsets == 128, other=0)
    gl.store(out_ptrs, value, mask=offsets == 128)
    hopper.mbarrier.invalidate(barrier)


@gluon.jit
def _gluon_mbarrier_multicast_partial_wait_kernel(input_desc, payload_ptr, out_ptr):
    data_layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0], cga_layout=[[1], [2]])
    signal = gl.allocate_shared_memory(gl.float16, [256, 128], input_desc.layout)
    b_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([128, 256], gl.float16, cga_layout=((0, 1), (0, 2)))
    b = gl.allocate_shared_memory(gl.float16, [128, 256], b_layout)
    acc_layout: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1, cga_layout=((1, 0), (0, 1)), two_ctas=True)
    acc = allocate_tensor_memory(gl.float32, [256, 256], acc_layout)

    # Four CTAs lower this to a two-element mbarrier with CGA layout [[0], [1]].
    # Each pair of CTAs arrives on a different barrier, and only its leader CTA
    # executes the lowered wait because the first CTA-layout basis is zero.
    barrier = hopper.mbarrier.allocate_mbarrier(two_ctas=True)
    hopper.mbarrier.init(barrier, count=1)
    offsets = gl.arange(0, 512, data_layout)
    payload_ptrs = payload_ptr + offsets * 0
    out_ptrs = out_ptr + offsets * 0
    gl.store(payload_ptrs, 1, mask=offsets == 0)
    hopper.cluster.barrier(relaxed=True)
    hopper.mbarrier.expect(barrier, input_desc.nbytes_per_cta)
    hopper.tma.async_load(input_desc, [0, 0], barrier, signal, multicast=True)
    hopper.mbarrier.wait(barrier, phase=0, deps=[signal])
    value = gl.load(payload_ptrs, mask=offsets == 128, other=0)
    gl.store(out_ptrs, value, mask=offsets == 128)
    tcgen05_mma(signal, b, acc, use_acc=False)
    hopper.cluster.barrier(relaxed=True)
    hopper.mbarrier.invalidate(barrier)


def _cuda_byte_allocator(size: int, _align: int, _stream):
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _run_race_case(kernel, dtype, shadow_granularity):
    triton.knobs.compilation.instrumentation_mode = "gsan"
    width = 16 // torch.empty((), dtype=dtype).element_size() if shadow_granularity == 16 else 1
    pool = create_mem_pool(shadow_granularity=shadow_granularity)
    auxiliary_pool = create_mem_pool(shadow_granularity=min(shadow_granularity, 4))
    with torch.cuda.use_mem_pool(pool):
        target = torch.zeros(width, dtype=dtype, device="cuda")
    # The relaxed scheduling flag does not establish a happens-before edge.
    # Keep it in a fine pool because coarse pools cannot contain atomic flags.
    with torch.cuda.use_mem_pool(auxiliary_pool):
        scratch = torch.zeros(width, dtype=torch.int32, device="cuda")
        counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    kernel[(2, )](target, scratch, counter, WIDTH=width, num_warps=1)
    torch.cuda.synchronize()


def _run_raw_case(dtype=torch.int32, shadow_granularity=4) -> None:
    _run_race_case(_raw_kernel, dtype, shadow_granularity)


def _run_war_case(dtype=torch.int32, shadow_granularity=4) -> None:
    _run_race_case(_war_kernel, dtype, shadow_granularity)


def _run_waw_case(dtype=torch.int32, shadow_granularity=4) -> None:
    _run_race_case(_waw_kernel, dtype, shadow_granularity)


@run_with_gsan
def _run_pdl_without_wait_case() -> None:
    # Keep the producer CTAs in separate cells even in an 8-byte pool so the
    # failure comes from the missing consumer wait, not producer false sharing.
    payload = torch.zeros(2, dtype=torch.int64, device="cuda")
    scratch = torch.zeros(1, dtype=torch.int32, device="cuda")
    _pdl_producer_kernel[(2, )](payload, num_warps=1)
    _pdl_consumer_without_wait_kernel[(1, )](payload, scratch, num_warps=1, launch_pdl=True)
    torch.cuda.synchronize()


@run_with_gsan
def _run_pdl_missing_wait_case() -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    should_wait = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.zeros(1, dtype=torch.int32, device="cuda")
    _pdl_producer_kernel[(1, )](payload, num_warps=1)
    _pdl_conditional_wait_kernel[(1, )](should_wait, scratch, num_warps=1, launch_pdl=True)
    torch.cuda.synchronize()


@triton.jit
def _graph_unordered_write_kernel(payload, REVERSE: tl.constexpr):
    pid = tl.program_id(0)
    if REVERSE:
        pid = tl.num_programs(0) - 1 - pid
    tl.store(payload + pid, 1)


@triton.jit
def _graph_pdl_consumer_before_wait_kernel(payload_ptr, scratch_ptr, BLOCK: tl.constexpr):
    # Read every producer CTA's output so the race does not depend on a single
    # writer and this consumer being scheduled on different SMs.
    offsets = tl.arange(0, BLOCK)
    values = tl.load(payload_ptr + offsets)
    # Wait after the read so only the access ordering is invalid.
    tl.extra.cuda.gdc_wait()
    tl.store(scratch_ptr + offsets, values)


@run_with_gsan
def _run_explicit_graph_failure_case(kind: str) -> None:
    from triton.experimental.gsan import graph
    from triton.experimental.gsan._testing_utils import ExplicitGraph

    n = 512
    payload = torch.zeros(n, dtype=torch.int32, device="cuda")
    scratch = torch.zeros(n, dtype=torch.int32, device="cuda")
    should_wait = torch.zeros(1, dtype=torch.int32, device="cuda")
    pdl = kind != "unordered"
    nodes = [graph.GraphNode(), graph.GraphNode((), (0, )) if pdl else graph.GraphNode()]
    plan = graph.GraphPlan(torch.cuda.current_device(), nodes)
    with ExplicitGraph(plan) as executable:
        if pdl:
            producer = _pdl_producer_kernel.warmup(payload, grid=(n, ), num_warps=1)
            if kind == "missing_wait":
                consumer = _pdl_conditional_wait_kernel.warmup(should_wait, scratch, grid=(1, ), num_warps=1,
                                                               launch_pdl=True)
                arguments = (should_wait, scratch)
            else:
                consumer = _graph_pdl_consumer_before_wait_kernel.warmup(payload, scratch, BLOCK=n, grid=(1, ),
                                                                         num_warps=1, launch_pdl=True)
                arguments = (payload, scratch)
            executable.add_kernel(producer, (payload, ), n)
            executable.add_kernel(consumer, arguments, 1)
        else:
            for reverse in (False, True):
                kernel = _graph_unordered_write_kernel.warmup(payload, REVERSE=reverse, grid=(n, ), num_warps=1)
                executable.add_kernel(kernel, (payload, ), n)
        executable.instantiate()
        executable.launch()
        torch.cuda.synchronize()


@run_with_gsan
def _run_pdl_persistent_state_without_wait_case() -> None:
    num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.zeros(num_sms, dtype=torch.int32, device="cuda")
    _pdl_transitively_acquired_producer_kernel[(num_sms, )](payload, flag, num_warps=1)
    _pdl_transitively_acquired_consumer_without_wait_kernel[(num_sms, )](payload, scratch, num_warps=1, launch_pdl=True)
    torch.cuda.synchronize()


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
    # The co-resident blocks of this launch hold distinct slots, so at most
    # one of them can (this needs at least 4 free slots; with fewer, slot
    # acquisition fails after 20 s).
    with torch.cuda.stream(torch.cuda.Stream()):
        _store_after_all_blocks_arrive_kernel[(num_blocks, )](target, 2, arrived[1:2], BLOCK=1, num_warps=1)


@run_with_gsan
def _run_relaxed_cas_handoff_case() -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    arrived = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    _relaxed_cas_handoff_kernel[(2, )](payload, flag, arrived, out, num_warps=1)


@run_with_gsan
def _run_release_epoch_overflow_case() -> None:
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    # Every release advances the block's 16-bit epoch; wrapping it silently
    # would make later accesses look ordered.
    _release_loop_kernel[(1, )](flag, 70000, num_warps=1)


@run_with_gsan
def _run_mixed_scope_release_rmw_case() -> None:
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    ready = torch.zeros(1, dtype=torch.int32, device="cuda")
    _mixed_scope_release_rmw_kernel[(2, )](counter, ready, num_warps=1)


@run_with_gsan
def _run_gluon_relaxed_cluster_barrier_case() -> None:
    probe_payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    probe_out = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _gluon_cluster_barrier_kernel[(1, )](probe_payload, probe_out, RELAXED=False, num_warps=4, num_ctas=2)
    torch.cuda.synchronize()
    probe_cell = shadow_cell_from_address(probe_payload.data_ptr())
    assert probe_cell.write_clock.thread_id != probe_cell.read_clocks[0].thread_id

    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _gluon_cluster_barrier_kernel[(1, )](payload, out, RELAXED=True, num_warps=4, num_ctas=2)


@run_with_gsan
def _run_gluon_mbarrier_current_epoch_case(after_arrival: bool) -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _gluon_mbarrier_current_epoch_kernel[(1, )](payload, out, after_arrival, num_warps=4, num_ctas=2)


@run_with_gsan
def _run_gluon_tcgen05_commit_no_release_case() -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _gluon_tcgen05_commit_no_release_kernel[(1, )](payload, out, num_warps=4, num_ctas=2)


@run_with_gsan
def _run_gluon_mbarrier_multicast_partial_wait_case() -> None:
    source = torch.zeros((256, 128), dtype=torch.float16, device="cuda")
    signal_layout = gl.NVMMASharedLayout.get_default_for([256, 128], gl.float16, cga_layout=((1, 0), (0, 0)))
    input_desc = gluon.nvidia.hopper.TensorDescriptor.from_tensor(source, [256, 128], signal_layout)
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _gluon_mbarrier_multicast_partial_wait_kernel[(1, )](input_desc, payload, out, num_warps=4, num_ctas=4)


@run_with_gsan
def _run_tma_raw_case() -> None:
    block = 32
    m_size = 35
    n_size = 37
    padded_n = 40
    row_idx = 5
    col_idx = 8

    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    target_storage = torch.zeros((m_size, padded_n), dtype=torch.int32, device="cuda")
    target = target_storage[:, :n_size]
    scratch = torch.zeros(1, dtype=torch.int32, device="cuda")
    triton.set_allocator(_cuda_byte_allocator)
    _tma_raw_kernel[(2, )](target, scratch, counter, m_size, n_size, row_idx, col_idx, target.stride(0), BLOCK=block)


@run_with_gsan
def _run_host_tma_war_case() -> None:
    block = 32
    m_size = 35
    n_size = 37
    padded_n = 40
    row_idx = 5
    col_idx = 8

    target_storage = torch.zeros((m_size, padded_n), dtype=torch.int32, device="cuda")
    scratch_storage = torch.zeros_like(target_storage)
    target = target_storage[:, :n_size]
    scratch = scratch_storage[:, :n_size]
    target_desc = TensorDescriptor.from_tensor(target, [block, block])
    scratch_desc = TensorDescriptor.from_tensor(scratch, [block, block])
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    _host_tma_war_kernel[(2, )](target, target_desc, scratch_desc, counter, row_idx, col_idx, target.stride(0))


@run_with_gsan
def _run_host_tma_gather_war_case() -> None:
    block_x = 8
    block_y = 8
    m_size = 11
    n_size = 13
    padded_m = 16
    padded_n = 16
    row_idx = 5
    y_offset = 8
    x_offsets_values = [5, 7, 9, 10, 1, 3, 11, 13]

    target_storage = torch.zeros((padded_m, padded_n), dtype=torch.int32, device="cuda")
    target = target_storage[:m_size, :n_size]
    x_offsets = torch.tensor(x_offsets_values, dtype=torch.int32, device="cuda")
    target_desc = TensorDescriptor.from_tensor(target, [1, block_y])
    scratch = torch.zeros((block_x, block_y), dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    _host_tma_gather_war_kernel[(2, )](target, target_desc, x_offsets, scratch, counter, row_idx, y_offset,
                                       target.stride(0), scratch.stride(0), scratch.stride(1), BLOCK_X=block_x)


@run_with_gsan
def _run_host_tma_scatter_war_case() -> None:
    block_x = 8
    block_y = 8
    m_size = 11
    n_size = 13
    padded_m = 16
    padded_n = 16
    row_idx = 5
    y_offset = 8
    x_offsets_values = [5, 7, 9, 10, 1, 3, 11, 13]

    target_storage = torch.zeros((padded_m, padded_n), dtype=torch.int32, device="cuda")
    target = target_storage[:m_size, :n_size]
    x_offsets = torch.tensor(x_offsets_values, dtype=torch.int32, device="cuda")
    target_desc = TensorDescriptor.from_tensor(target, [1, block_y])
    src = torch.arange(1, block_x * block_y + 1, dtype=torch.int32, device="cuda").reshape(block_x, block_y)
    scratch = torch.zeros(1, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    _host_tma_scatter_war_kernel[(2, )](target, target_desc, x_offsets, src, src.stride(0), src.stride(1), scratch,
                                        counter, row_idx, y_offset, target.stride(0), BLOCK_X=block_x)


@run_with_gsan
def _run_host_tma_atomic_flag_publish_case() -> None:
    flag = torch.zeros((1, 16), dtype=torch.int32, device="cuda")
    flag_desc = TensorDescriptor.from_tensor(flag, [1, 16])
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _host_tma_atomic_flag_publish_kernel[(2, )](payload, flag, flag_desc, counter, scratch, num_warps=1)


@run_with_gsan
def _run_cross_sm_atomic_sync_case(producer_sem: str, consumer_sem: str, scope: str) -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    flags = torch.zeros(1, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _cross_sm_atomic_sync_kernel[(2, )](
        payload,
        flags,
        counter,
        scratch,
        producer_sem=producer_sem,
        consumer_sem=consumer_sem,
        scope=scope,
        num_warps=1,
    )


@run_with_gsan
def _run_atomic_poll_cross_sm_sync_case(producer_sem: str, consumer_sem: str, scope: str) -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _atomic_poll_cross_sm_sync_kernel[(2, )](
        payload,
        flag,
        scratch,
        producer_sem=producer_sem,
        consumer_sem=consumer_sem,
        scope=scope,
        num_warps=4,
    )


@run_with_gsan
def _run_atomic_load_store_cross_sm_sync_case(producer_sem: str, consumer_sem: str, scope: str) -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _atomic_load_store_cross_sm_sync_kernel[(2, )](
        payload,
        flag,
        counter,
        scratch,
        producer_sem=producer_sem,
        consumer_sem=consumer_sem,
        scope=scope,
        num_warps=1,
    )


@run_with_gsan
def _run_transitive_atomic_sync_case(release_sem: str, relay_sem: str, scope: str) -> None:
    payload = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag0 = torch.zeros(1, dtype=torch.int32, device="cuda")
    flag1 = torch.zeros(1, dtype=torch.int32, device="cuda")
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    scratch = torch.full((1, ), -1, dtype=torch.int32, device="cuda")
    _transitive_atomic_sync_kernel[(3, )](
        payload,
        flag0,
        flag1,
        counter,
        scratch,
        release_sem=release_sem,
        relay_sem=relay_sem,
        scope=scope,
        num_warps=1,
    )


# Test races at every cell size with byte accesses, plus the default-pool word
# case. Multi-cell word accesses are checked by the shadow-update tests.
RACE_ACCESS_CASES = [(granularity, torch.int8) for granularity in (1, 2, 4, 8, 16)] + [(4, torch.int32)]


@pytest.mark.parametrize("shadow_granularity,dtype", RACE_ACCESS_CASES, indirect=["shadow_granularity"])
def test_read_after_write(shadow_granularity, dtype):
    _run_failure_case("raw", shadow_granularity, runner=_run_raw_case, source_function=_raw_kernel.fn,
                      marker="value = gl.load(ptr + offsets)", error="Read after write race detected",
                      runner_kwargs={"dtype": dtype})


@pytest.mark.parametrize("shadow_granularity,dtype", RACE_ACCESS_CASES, indirect=["shadow_granularity"])
def test_write_after_read(shadow_granularity, dtype):
    _run_failure_case("war", shadow_granularity, runner=_run_war_case, source_function=_war_kernel.fn,
                      marker="gl.store(ptr + offsets, 1)", error="Write after read race detected",
                      runner_kwargs={"dtype": dtype})


@pytest.mark.parametrize("shadow_granularity,dtype", RACE_ACCESS_CASES, indirect=["shadow_granularity"])
def test_write_after_write(shadow_granularity, dtype):
    _run_failure_case("waw", shadow_granularity, runner=_run_waw_case, source_function=_waw_kernel.fn,
                      marker="gl.store(ptr + offsets, 2)", error="Write after write race detected",
                      runner_kwargs={"dtype": dtype})


@triton.jit
def _coarse_pool_access_kernel(ptr, out, KIND: tl.constexpr):
    if KIND == "load":
        value = tl.load(ptr)
        tl.store(out, value)
    elif KIND == "store":
        tl.store(ptr, 1)
    else:
        tl.atomic_add(ptr, 1)


@triton.jit
def _coarse_pool_tma_tail_kernel(ptr):
    desc = tl.make_tensor_descriptor(ptr, shape=[32, 37], strides=[40, 1], block_shape=[32, 32])
    desc.store([0, 32], tl.full((32, 32), 1, tl.int32))


@gluon.jit
def _atomic_granularity_kernel(ptr, out, KIND: gl.constexpr):
    offsets = gl.arange(0, 256, layout=gl.BlockedLayout([8], [THREADS_PER_WARP], [1], [0]))
    if KIND == "load":
        value = gl.atomic_load(ptr + offsets, sem="relaxed")
        gl.store(out + offsets, value)
    elif KIND == "store":
        gl.atomic_store(ptr + offsets, 1, sem="relaxed")
    elif KIND == "rmw":
        gl.atomic_add(ptr, 1, sem="relaxed")
    elif KIND == "cas":
        gl.atomic_cas(ptr, 0, 1, sem="relaxed")
    else:
        gl.atomic_poll(ptr, 0, sem="relaxed")


@triton.jit
def _atomic_granularity_tma_kernel(desc):
    values = tl.full((1, 32), 1, desc.dtype)
    desc.atomic_add([0, 0], values)


@run_with_gsan
def _run_atomic_granularity_case(kind, dtype):
    target = torch.zeros((1, 256), dtype=dtype, device="cuda")
    if kind == "tma":
        desc = TensorDescriptor.from_tensor(target, [1, 32])
        _atomic_granularity_tma_kernel[(1, )](desc)
    else:
        output = torch.empty_like(target)
        _atomic_granularity_kernel[(1, )](target, output, kind, num_warps=1)
    torch.cuda.synchronize()


@pytest.mark.parametrize("kind,marker", [
    ("load", "value = gl.atomic_load"),
    ("store", "gl.atomic_store"),
    ("rmw", "gl.atomic_add"),
    ("cas", "gl.atomic_cas"),
    ("poll", "gl.atomic_poll"),
])
def test_atomic_access_rejects_coarser_granularity(kind, marker):
    _run_failure_case("atomic_granularity", 8, runner=_run_atomic_granularity_case,
                      source_function=_atomic_granularity_kernel.fn, marker=marker,
                      error="GSan shadow granularity exceeds atomic access size", runner_args=(kind, torch.int32))


@pytest.mark.parametrize("kind", ["load", "store"])
@pytest.mark.parametrize("dtype,granularity", [(torch.int8, 2), (torch.int16, 4)])
def test_subword_atomic_access_rejects_coarser_granularity(kind, dtype, granularity):
    _run_failure_case("subword_atomic_granularity", granularity, runner=_run_atomic_granularity_case,
                      source_function=_atomic_granularity_kernel.fn, marker=f"gl.atomic_{kind}",
                      error="GSan shadow granularity exceeds atomic access size", runner_args=(kind, dtype))


@pytest.mark.skipif(not is_hopper_or_newer(), reason="TMA requires Hopper or newer")
@pytest.mark.parametrize("dtype,granularity", [(torch.float16, 4), (torch.int32, 8)])
def test_tma_atomic_access_rejects_coarser_granularity(dtype, granularity):
    _run_failure_case("tma_atomic_granularity", granularity, runner=_run_atomic_granularity_case,
                      source_function=_atomic_granularity_tma_kernel.fn, marker="desc.atomic_add",
                      error="GSan shadow granularity exceeds atomic access size", runner_args=("tma", dtype))


@run_with_gsan
def _run_coarse_pool_access_case(kind):
    target = torch.zeros((32, 40), dtype=torch.int32, device="cuda")
    output = torch.empty_like(target)
    if kind == "tma_tail":
        triton.set_allocator(_cuda_byte_allocator)
        _coarse_pool_tma_tail_kernel[(1, )](target)
    else:
        _coarse_pool_access_kernel[(1, )](target, output, kind, num_warps=1)


@pytest.mark.parametrize("kind,marker", [
    ("load", "value = tl.load(ptr)"),
    ("store", "tl.store(ptr, 1)"),
    ("atomic", "tl.atomic_add(ptr, 1)"),
])
@pytest.mark.parametrize("shadow_granularity", [4, 16], indirect=True)
def test_pool_partial_and_atomic_access_restrictions(shadow_granularity, kind, marker):
    if shadow_granularity != 16:
        result = run_in_process(_run_coarse_pool_access_case, args=(kind, ),
                                kwargs={"shadow_granularity": shadow_granularity})
        assert result.exc is None, result.driver_stderr_output
        return
    error = ("GSan shadow granularity exceeds atomic access size"
             if kind == "atomic" else "GSan 16-byte pools require complete aligned 16-byte accesses")
    _run_failure_case("coarse_pool", shadow_granularity, runner=_run_coarse_pool_access_case,
                      source_function=_coarse_pool_access_kernel.fn, marker=marker, error=error, runner_args=(kind, ))


@pytest.mark.skipif(not (is_hopper_or_newer() or is_hip_cdna5()), reason="Requires TMA or TDM")
@pytest.mark.parametrize("shadow_granularity", [4, 16], indirect=True)
def test_pool_partial_tma_tail_restrictions(shadow_granularity):
    if shadow_granularity != 16:
        result = run_in_process(_run_coarse_pool_access_case, args=("tma_tail", ),
                                kwargs={"shadow_granularity": shadow_granularity})
        assert result.exc is None, result.driver_stderr_output
        return
    _run_failure_case("coarse_pool_tma", shadow_granularity, runner=_run_coarse_pool_access_case,
                      source_function=_coarse_pool_tma_tail_kernel.fn, marker="desc.store",
                      error="GSan 16-byte pools require complete aligned 16-byte accesses", runner_args=("tma_tail", ))


def test_explicit_graph_unordered_nodes_report_race():
    _run_failure_case("graph_unordered", runner=_run_explicit_graph_failure_case, runner_args=("unordered", ),
                      source_function=_graph_unordered_write_kernel.fn, marker="tl.store(payload + pid, 1)",
                      error="Write after write race detected")


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Graph PDL requires SM90 or newer")
@pytest.mark.parametrize("missing_wait", [False, True])
def test_explicit_graph_programmatic_edge_requires_wait(missing_wait):
    source = _pdl_conditional_wait_kernel if missing_wait else _graph_pdl_consumer_before_wait_kernel
    _run_failure_case(
        "graph_pdl", runner=_run_explicit_graph_failure_case,
        runner_args=("missing_wait" if missing_wait else "before_wait", ), source_function=source.fn,
        marker="def _pdl_conditional_wait_kernel" if missing_wait else "values = tl.load(payload_ptr + offsets)",
        error="did not call gdc_wait" if missing_wait else "Read after write race detected")


def test_independent_streams_write_after_write():
    _run_failure_case("independent_streams_waw", runner=_run_independent_streams_waw_case,
                      source_function=_store_after_all_blocks_arrive_kernel.fn, marker="tl.store(ptr + offsets, value)",
                      error="Write after write race detected")


def test_release_epoch_overflow_is_reported():
    _run_failure_case("release_epoch_overflow", runner=_run_release_epoch_overflow_case,
                      source_function=_release_loop_kernel.fn, marker="tl.atomic_add(flag_ptr, 1",
                      error="Vector clock overflowed")


def test_relaxed_cas_handoff_read_after_write():
    _run_failure_case("relaxed_cas_handoff", runner=_run_relaxed_cas_handoff_case,
                      source_function=_relaxed_cas_handoff_kernel.fn, marker="tl.store(out_ptr, tl.load(payload_ptr))",
                      error="Read after write race detected")


@pytest.mark.skipif(not is_hopper_or_newer(), reason="PDL requires SM90 or newer")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_programmatic_dependent_launch_requires_wait(shadow_granularity):
    _run_failure_case(
        "pdl_missing_wait",
        shadow_granularity,
        runner=_run_pdl_missing_wait_case,
        source_function=_pdl_conditional_wait_kernel.fn,
        marker="def _pdl_conditional_wait_kernel",
        error="kernel launched with programmatic dependent launch did not call gdc_wait",
    )


@pytest.mark.skipif(not is_hopper_or_newer(), reason="PDL requires SM90 or newer")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_programmatic_dependent_launch_without_wait_reports_race(shadow_granularity):
    _run_failure_case(
        "pdl_without_wait",
        shadow_granularity,
        runner=_run_pdl_without_wait_case,
        source_function=_pdl_consumer_without_wait_kernel.fn,
        marker="value = tl.load(payload_ptr + 1)",
        error="Read after write race detected",
    )


@pytest.mark.skipif(not is_hopper_or_newer(), reason="PDL requires SM90 or newer")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_programmatic_dependent_launch_does_not_inherit_persistent_sm_dependencies(shadow_granularity):
    _run_failure_case(
        "pdl_persistent_state_without_wait",
        shadow_granularity,
        runner=_run_pdl_persistent_state_without_wait_case,
        source_function=_pdl_transitively_acquired_consumer_without_wait_kernel.fn,
        marker="value = tl.load(payload_ptr)",
        error="Read after write race detected",
    )


@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_mixed_scope_release_rmw_accumulation(shadow_granularity):
    _run_failure_case(
        "mixed_scope_release_rmw",
        shadow_granularity,
        runner=_run_mixed_scope_release_rmw_case,
        source_function=_mixed_scope_release_rmw_kernel.fn,
        marker='tl.atomic_add(counter_ptr, 1, sem="release", scope="sys")',
        error="GSan detected atomic release accumulation with mixed scopes, which is not supported.",
    )


@pytest.mark.skipif(not is_hopper_or_newer(), reason="requires Hopper or newer")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_relaxed_cluster_barrier_does_not_synchronize_vector_clocks(shadow_granularity):
    _run_failure_case(
        "relaxed_cluster_barrier",
        shadow_granularity,
        runner=_run_gluon_relaxed_cluster_barrier_case,
        source_function=_gluon_cluster_barrier_kernel.fn,
        marker="value = gl.load(payload_ptr",
        error="Read after write race detected",
    )


@pytest.mark.skipif(not is_hopper_or_newer(), reason="requires Hopper or newer")
@pytest.mark.parametrize("after_arrival", [False, True], ids=["before-arrival", "after-arrival"])
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_mbarrier_wait_does_not_acquire_current_epoch(shadow_granularity, after_arrival):
    _run_failure_case(
        f"mbarrier_current_epoch_{after_arrival}",
        shadow_granularity,
        runner=_run_gluon_mbarrier_current_epoch_case,
        runner_args=(after_arrival, ),
        source_function=_gluon_mbarrier_current_epoch_kernel.fn,
        marker="value = gl.load(payload_ptrs",
        error="Read after write race detected",
    )


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_tcgen05_commit_does_not_publish_vector_clock(shadow_granularity):
    _run_failure_case(
        "tcgen05_commit_no_release",
        shadow_granularity,
        runner=_run_gluon_tcgen05_commit_no_release_case,
        source_function=_gluon_tcgen05_commit_no_release_kernel.fn,
        marker="value = gl.load(payload_ptrs",
        error="Read after write race detected",
    )


@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_mbarrier_multicast_partial_wait_only_acquires_on_leader_ctas(shadow_granularity):
    _run_failure_case(
        "mbarrier_multicast_partial_wait",
        shadow_granularity,
        runner=_run_gluon_mbarrier_multicast_partial_wait_case,
        source_function=_gluon_mbarrier_multicast_partial_wait_kernel.fn,
        marker="value = gl.load(payload_ptrs",
        error="Read after write race detected",
    )


@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_tma_read_after_write(shadow_granularity):
    _run_failure_case("tma_raw", shadow_granularity, runner=_run_tma_raw_case, source_function=_tma_raw_kernel.fn,
                      marker="value = tl.load(ptr + row_idx * stride_0 + col_idx)",
                      error="Read after write race detected")


@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_host_tma_write_after_read(shadow_granularity):
    _run_failure_case("host_tma_war", shadow_granularity, runner=_run_host_tma_war_case,
                      source_function=_host_tma_war_kernel.fn,
                      marker="tl.store(target_ptr + row_idx * stride_0 + col_idx, 1)",
                      error="Write after read race detected")


@pytest.mark.skipif(not (is_blackwell() or is_hip_cdna5()), reason="Requires Blackwell or gfx1250 gather/scatter")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_host_tma_gather_write_after_read(shadow_granularity):
    _run_failure_case("host_tma_gather_war", shadow_granularity, runner=_run_host_tma_gather_war_case,
                      source_function=_host_tma_gather_war_kernel.fn,
                      marker="tl.store(target_ptr + row_idx * stride_0 + y_offset, 1)",
                      error="Write after read race detected")


@pytest.mark.skipif(not (is_blackwell() or is_hip_cdna5()), reason="Requires Blackwell or gfx1250 gather/scatter")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_host_tma_scatter_write_after_read(shadow_granularity):
    _run_failure_case("host_tma_scatter_war", shadow_granularity, runner=_run_host_tma_scatter_war_case,
                      source_function=_host_tma_scatter_war_kernel.fn,
                      marker="target_desc.scatter(values, x_offsets, y_offset)", error="Write after read race detected")


@pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_capability()[0] < 9, reason="Requires Hopper or newer")
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_host_tma_atomic_on_release_flag_does_not_publish_data(shadow_granularity):
    _run_failure_case("host_tma_atomic_flag_publish", shadow_granularity, runner=_run_host_tma_atomic_flag_publish_case,
                      source_function=_host_tma_atomic_flag_publish_kernel.fn, marker="result = tl.load(payload_ptr)",
                      error="Read after write race detected")


@pytest.mark.parametrize("producer_sem, consumer_sem, scope", CROSS_SM_SEMANTIC_MISMATCH_CASES)
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_cross_sm_semantic_mismatch_read_after_write(shadow_granularity, producer_sem, consumer_sem, scope):
    _run_failure_case(f"cross_sm_semantic_mismatch_{producer_sem}_{consumer_sem}_{scope}", shadow_granularity,
                      runner=_run_cross_sm_atomic_sync_case, runner_args=(producer_sem, consumer_sem, scope),
                      source_function=_cross_sm_atomic_sync_kernel.fn, marker="result = tl.load(payload_ptr)",
                      error="Read after write race detected")


@pytest.mark.parametrize("producer_sem, consumer_sem, scope", CROSS_SM_SEMANTIC_MISMATCH_CASES)
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_atomic_poll_semantic_mismatch_read_after_write(shadow_granularity, producer_sem, consumer_sem, scope):
    _run_failure_case(f"atomic_poll_semantic_mismatch_{producer_sem}_{consumer_sem}_{scope}", shadow_granularity,
                      runner=_run_atomic_poll_cross_sm_sync_case, runner_args=(producer_sem, consumer_sem, scope),
                      source_function=_atomic_poll_cross_sm_sync_kernel.fn, marker="result = tl.load(payload_ptr)",
                      error="Read after write race detected")


@pytest.mark.xfail(is_hip_cdna4(), run=False, reason=_GFX950_ATOMIC_LOAD_SPIN_HANG)
@pytest.mark.parametrize("producer_sem, consumer_sem, scope", CROSS_SM_SEMANTIC_MISMATCH_CASES)
def test_atomic_load_store_semantic_mismatch_read_after_write(producer_sem, consumer_sem, scope):
    _run_failure_case(f"atomic_load_store_semantic_mismatch_{producer_sem}_{consumer_sem}_{scope}",
                      runner=_run_atomic_load_store_cross_sm_sync_case, runner_args=(producer_sem, consumer_sem, scope),
                      source_function=_atomic_load_store_cross_sm_sync_kernel.fn,
                      marker="result = tl.load(payload_ptr)", error="Read after write race detected")


@triton.jit
def _atomic_acquire_expired_snapshot_kernel(flag, scratch, out, KIND: tl.constexpr, RMW: tl.constexpr):
    tl.atomic_store(flag, 1, sem="release", scope="sys")
    for epoch in range(8):
        if RMW:
            tl.atomic_xchg(scratch, epoch, sem="release", scope="sys")
        else:
            tl.atomic_store(scratch, epoch, sem="release", scope="sys")
    if KIND == "poll":
        value = tl.atomic_poll(flag, 1, sem="acquire", scope="sys")
    else:
        value = tl.atomic_load(flag, sem="acquire", scope="sys")
    tl.store(out, value)


def _run_atomic_acquire_expired_snapshot(kind, rmw):
    configure(clock_buffer_size=4)
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool()
    with torch.cuda.use_mem_pool(pool):
        flag = torch.zeros(1, dtype=torch.int32, device="cuda")
        scratch = torch.zeros_like(flag)
        out = torch.empty_like(flag)
        _atomic_acquire_expired_snapshot_kernel[(1, )](flag, scratch, out, kind, rmw, num_warps=4)
        torch.cuda.synchronize()


@pytest.mark.parametrize("kind", ["load", "poll"])
@pytest.mark.parametrize("rmw", [False, True])
def test_atomic_acquire_expired_snapshot(kind, rmw):
    _run_failure_case("atomic_acquire_expired_snapshot", runner=_run_atomic_acquire_expired_snapshot,
                      runner_args=(kind, rmw), source_function=_atomic_acquire_expired_snapshot_kernel.fn,
                      marker=f"value = tl.atomic_{kind}(flag", error="GSan clock buffer token overwritten")


@triton.jit
def _atomic_acquire_reuse_race_kernel(flag, entered, start, scratch, payload, out, KIND: tl.constexpr,
                                      PUBLICATIONS: tl.constexpr):
    if tl.program_id(0) == 0:
        tl.atomic_poll(entered, 1, sem="relaxed", scope="sys")
        tl.atomic_store(flag, 1, sem="release", scope="sys")
        # This write is not released by flag. Importing a recycled snapshot
        # from scratch must not make it appear ordered with the consumer.
        tl.store(payload, 1000)
        # Ensure the payload write exists before the reader starts importing.
        # This relaxed handshake does not release that write to the reader.
        tl.atomic_store(start, 1, sem="relaxed", scope="sys")
        for epoch in range(PUBLICATIONS):
            tl.atomic_store(scratch, epoch, sem="release", scope="sys")
    else:
        tl.atomic_store(entered, 1, sem="relaxed", scope="sys")
        tl.atomic_poll(start, 1, sem="relaxed", scope="sys")
        if KIND == "poll":
            tl.atomic_poll(flag, 1, sem="acquire", scope="sys")
        else:
            value = tl.atomic_load(flag, sem="acquire", scope="sys")
            while value != 1:
                value = tl.atomic_load(flag, sem="acquire", scope="sys")
        tl.store(out, tl.load(payload))


def _run_atomic_acquire_reuse_race(kind, buffer_size, publications):
    configure(clock_buffer_size=buffer_size)
    triton.knobs.compilation.instrumentation_mode = "gsan"
    pool = create_mem_pool()
    with torch.cuda.use_mem_pool(pool):
        cells = [torch.zeros(1, dtype=torch.int32, device="cuda") for _ in range(6)]
        _atomic_acquire_reuse_race_kernel[(2, )](*cells, kind, publications, num_warps=4)
        torch.cuda.synchronize()


@pytest.mark.parametrize("kind", ["load", "poll"])
@pytest.mark.parametrize("buffer_size", [2, 4])
@pytest.mark.parametrize("publications", [8, 64])
def test_atomic_acquire_concurrent_reuse_reports_race(kind, buffer_size, publications):
    result = run_in_process(_run_atomic_acquire_reuse_race, args=(kind, buffer_size, publications))
    assert isinstance(result.exc, RuntimeError), (result.exc, result.driver_stderr_output)
    # Depending on scheduling, the race can be detected by either participant,
    # or the acquire can find that its original snapshot has already expired.
    assert any(message in result.driver_stderr_output for message in (
        "Read after write race detected",
        "Write after read race detected",
        "GSan clock buffer token overwritten",
    )), result.driver_stderr_output


@pytest.mark.parametrize("producer_sem, consumer_sem", RELEASE_ACQUIRE_SYNC_CASES)
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_cross_sm_cta_scope_read_after_write(shadow_granularity, producer_sem, consumer_sem):
    _run_failure_case(f"cross_sm_cta_scope_{producer_sem}_{consumer_sem}", shadow_granularity,
                      runner=_run_cross_sm_atomic_sync_case, runner_args=(producer_sem, consumer_sem, "cta"),
                      source_function=_cross_sm_atomic_sync_kernel.fn,
                      marker="ready = tl.atomic_add(flag_ptr, 0, sem=consumer_sem, scope=scope)",
                      error="Read after write race detected")


@pytest.mark.parametrize("release_sem, relay_sem, scope", TRANSITIVE_RELAY_MISMATCH_CASES)
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_transitive_release_acquire_requires_middle_acquire(shadow_granularity, release_sem, relay_sem, scope):
    _run_failure_case(f"transitive_sync_{release_sem}_{relay_sem}_{scope}", shadow_granularity,
                      runner=_run_transitive_atomic_sync_case, runner_args=(release_sem, relay_sem, scope),
                      source_function=_transitive_atomic_sync_kernel.fn, marker="result = tl.load(payload_ptr)",
                      error="Read after write race detected")


@pytest.mark.parametrize("release_sem, relay_sem", RELEASE_ACQUIRE_SYNC_CASES)
@pytest.mark.gsan_fine_granularity("This race test uses scalar accesses or atomic synchronization")
def test_transitive_cta_scope_read_after_write(shadow_granularity, release_sem, relay_sem):
    _run_failure_case(f"transitive_cta_scope_{release_sem}_{relay_sem}", shadow_granularity,
                      runner=_run_transitive_atomic_sync_case, runner_args=(release_sem, relay_sem, "cta"),
                      source_function=_transitive_atomic_sync_kernel.fn,
                      marker="ready = tl.atomic_add(flag0_ptr, 0, sem=relay_sem, scope=scope)",
                      error="Read after write race detected")


@gluon.jit
def _bulk_load(src, out):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    smem = gl.allocate_shared_memory(gl.int32, [16], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    bar = hopper.mbarrier.allocate_mbarrier()
    hopper.mbarrier.init(bar, count=1)
    hopper.mbarrier.expect(bar, 48)
    hopper.bulk.async_load(smem, src, 12, bar)
    hopper.mbarrier.wait(bar, phase=0)
    offsets = gl.arange(0, 16, layout)
    gl.store(out + offsets, smem.load(layout), offsets < 12)
    hopper.mbarrier.invalidate(bar)


@gluon.jit
def _bulk_raw_kernel(src, out, ready, ACQUIRE: gl.constexpr):
    if gl.program_id(0) == 0:
        gl.store(src + 11, 123)
        hopper.fence_async_global()
        gl.atomic_xchg(ready, 1, sem="release", scope="gpu")
    else:
        while gl.atomic_add(ready, 0, sem="acquire" if ACQUIRE else "relaxed", scope="gpu") == 0:
            pass
        hopper.fence_async_global()
        _bulk_load(src, out)


@run_with_gsan
def _run_bulk_case(write_after_read=False, acquire=False):
    src = torch.zeros(12, device="cuda", dtype=torch.int32)
    out = torch.empty_like(src)
    ready = torch.zeros(1, device="cuda", dtype=torch.int32)
    if write_after_read:
        _bulk_war_kernel[(2, )](src, out, ready)
    else:
        _bulk_raw_kernel[(2, )](src, out, ready, acquire)
    torch.cuda.synchronize()
    if not write_after_read:
        torch.testing.assert_close(src, out)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_bulk_async_load_read_after_write():
    _run_failure_case("bulk_raw", runner=_run_bulk_case, source_function=_bulk_load.fn, marker="hopper.bulk.async_load",
                      error="Read after write race detected")


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_bulk_async_load_acquire_orders_source():
    result = run_in_process(_run_bulk_case, (False, True))
    assert result.exc is None
    assert result.driver_stderr_output == ""


@gluon.jit
def _bulk_war_kernel(src, out, ready):
    if gl.program_id(0) == 0:
        _bulk_load(src, out)
        gl.atomic_xchg(ready, 1, sem="relaxed")
    else:
        while gl.atomic_add(ready, 0, sem="relaxed") == 0:
            pass
        gl.store(src + 11, 123)


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_bulk_async_load_write_after_read():
    _run_failure_case("bulk_war", runner=_run_bulk_case, runner_args=(True, ), source_function=_bulk_war_kernel.fn,
                      marker="gl.store(src + 11", error="Write after read race detected")


@gluon.jit
def _bulk_store_after_read(payload, scratch, ready, ACQUIRE: gl.constexpr):
    if gl.program_id(0) == 0:
        gl.store(scratch, gl.load(payload + 11))
        gl.atomic_xchg(ready, 1, sem="release")
    else:
        while gl.atomic_add(ready, 0, sem="acquire" if ACQUIRE else "relaxed") == 0:
            pass
        hopper.fence_async_global()
        layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        smem = gl.allocate_shared_memory(gl.int32, [16], gl.SwizzledSharedLayout(1, 1, 1, [0]),
                                         gl.full((16, ), 17, gl.int32, layout))
        hopper.bulk.async_store(payload, smem, 12)
        hopper.bulk.store_wait(0, read_only=False, deps=[smem])


@run_with_gsan
def _run_bulk_store_after_read(acquire=False):
    payload = torch.zeros(12, device="cuda", dtype=torch.int32)
    scratch = torch.empty(1, device="cuda", dtype=torch.int32)
    ready = torch.zeros(1, device="cuda", dtype=torch.int32)
    _bulk_store_after_read[(2, )](payload, scratch, ready, acquire)
    torch.cuda.synchronize()
    torch.testing.assert_close(payload, torch.full_like(payload, 17))


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_bulk_async_store_write_after_read():
    _run_failure_case("bulk_store_war", runner=_run_bulk_store_after_read, source_function=_bulk_store_after_read.fn,
                      marker="hopper.bulk.async_store", error="Write after read race detected")


@pytest.mark.skipif(not is_hopper_or_newer(), reason="Requires Hopper or newer")
def test_bulk_async_store_acquire_orders_destination():
    result = run_in_process(_run_bulk_store_after_read, (True, ))
    assert result.exc is None
    assert result.driver_stderr_output == ""


@gluon.jit
def _ws_handoff_default(payload, flag, ack, output, ORDERED: gl.constexpr, ITERATIONS: gl.constexpr,
                        WORKER_WARPS: gl.constexpr):
    pass


@gluon.jit(noinline=True)
def _ws_handoff_worker(payload, flag, ack, output, ORDERED: gl.constexpr, ITERATIONS: gl.constexpr,
                       WORKER_WARPS: gl.constexpr):
    offsets = gl.arange(0, 128, layout=gl.BlockedLayout([1], [32], [WORKER_WARPS], [0]))
    for iteration in range(ITERATIONS):
        if gl.program_id(0) == 0:
            if iteration > 0:
                while gl.atomic_add(ack, 0, sem="acquire") != iteration:
                    pass
            gl.store(payload + offsets, offsets + 100 * iteration, offsets < 123)
            gl.atomic_xchg(flag, iteration + 1, sem="release" if ORDERED else "relaxed")
        else:
            while gl.atomic_add(flag, 0, sem="acquire") != iteration + 1:
                pass
            values = gl.load(payload + offsets, offsets < 123, other=0)
            gl.store(output + iteration * 128 + offsets, values, offsets < 123)
            gl.atomic_xchg(ack, iteration + 1, sem="release")


@gluon.jit
def _ws_handoff_kernel(payload, flag, ack, output, ORDERED: gl.constexpr, ITERATIONS: gl.constexpr,
                       WORKER_WARPS: gl.constexpr):
    gl.warp_specialize([
        (_ws_handoff_default, (payload, flag, ack, output, ORDERED, ITERATIONS, WORKER_WARPS)),
        (_ws_handoff_worker, (payload, flag, ack, output, ORDERED, ITERATIONS, WORKER_WARPS)),
    ], [WORKER_WARPS], [24])


@run_with_gsan
def _run_ws_handoff(ordered, iterations, worker_warps=4):
    payload = torch.zeros(128, dtype=torch.int32, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    ack = torch.zeros_like(flag)
    output = torch.zeros(iterations * 128, dtype=torch.int32, device="cuda")
    _ws_handoff_kernel[(2, )](payload, flag, ack, output, ordered, iterations, worker_warps, num_warps=4)
    torch.cuda.synchronize()
    expected = torch.cat([
        torch.cat((torch.arange(123, dtype=torch.int32, device="cuda") + 100 * i,
                   torch.zeros(5, dtype=torch.int32, device="cuda"))) for i in range(iterations)
    ])
    torch.testing.assert_close(output, expected)


@pytest.mark.skipif(not (is_cuda() or is_hip_cdna5()), reason="requires CUDA or MI450 warp specialization")
@pytest.mark.parametrize("worker_warps", [1, 2, 4])
def test_gsan_warp_specialize_noinline_scalar_handoff(monkeypatch, worker_warps):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    result = run_in_process(_run_ws_handoff, args=(True, 4, worker_warps), allow_abort=True)
    assert result.exc is None, result.driver_stderr_output


@pytest.mark.skipif(not (is_cuda() or is_hip_cdna5()), reason="requires CUDA or MI450 warp specialization")
def test_gsan_warp_specialize_noinline_missing_release(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "60")
    _run_failure_case("nondefault noinline region missing release", runner=_run_ws_handoff,
                      source_function=_ws_handoff_worker.fn, marker="values = gl.load",
                      error="Read after write race detected", runner_args=(False, 1))

"""
Sparse MMA throughput on GB300
==============================

One block per SM reuses the same operands on chip. Each iteration adds K/2
to every FP32 output. Timing includes setup, one final wait, and the output
store. This measures Tensor Core throughput with no streaming input traffic.

Run with ``python python/examples/gluon/07-sparse-mma.py``.
"""

import statistics

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.language.nvidia.hopper import mbarrier


@gluon.jit
def _unit_scales(rows: gl.constexpr):
    scales = bw.allocate_tensor_memory(gl.float8e4nv, [rows, 4], bw.TensorMemoryScalesLayout())
    scales.store(gl.full((rows, 4), 1., gl.float8e4nv, layout=scales.get_reg_layout()))
    return scales


@gluon.jit
def sparse_mma(out, iterations, A_TYPE: gl.constexpr, B_TYPE: gl.constexpr, K: gl.constexpr):
    M: gl.constexpr = 128
    N: gl.constexpr = 256
    NVFP4: gl.constexpr = A_TYPE == gl.uint8
    PACK: gl.constexpr = 2 if NVFP4 else 1
    A_K: gl.constexpr = K // 2 // PACK
    B_K: gl.constexpr = K // PACK
    WORDS: gl.constexpr = 1 if K == 32 else 2
    # Each byte 0x22 holds two E2M1 ones. Selector 0x4 keeps positions 0 and 1.
    ONE: gl.constexpr = 0x22 if NVFP4 else 1
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    # Keep A in tensor memory so the repeated MMAs only read B from shared memory.
    a = bw.allocate_tensor_memory(A_TYPE, [M, A_K], bw.TensorMemoryLayout([M, A_K], 1))
    a.store(gl.full((M, A_K), ONE, A_TYPE, layout=a.get_reg_layout()))
    b_layout: gl.constexpr = gl.NVMMASharedLayout(64, B_TYPE.primitive_bitwidth, transposed=True)
    b = gl.allocate_shared_memory(B_TYPE, [B_K, N], b_layout, gl.full((B_K, N), ONE, B_TYPE, layout=layout))
    metadata = bw.allocate_tensor_memory(gl.int32, [M, WORDS], bw.TensorMemoryLayout([M, WORDS], 1))
    metadata.store(gl.full((M, WORDS), 0x44444444, gl.int32, layout=metadata.get_reg_layout()))
    acc = bw.allocate_tensor_memory(gl.float32, [M, N], bw.TensorMemoryLayout([M, N], 1))
    if NVFP4:
        sa = _unit_scales(M)
        sb = _unit_scales(N)

    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    bw.fence_async_shared()
    for i in range(iterations):
        if NVFP4:
            bw.tcgen05_sparse_mma_scaled(a, b, acc, sa, sb, "e2m1", "e2m1", metadata, use_acc=i != 0)
        else:
            bw.tcgen05_sparse_mma(a, b, acc, metadata, use_acc=i != 0)

    # All inputs stay live and unchanged until the whole chain completes.
    bw.tcgen05_commit(bar)
    if NVFP4:
        mbarrier.wait(bar, phase=0, deps=[a, b, metadata, sa, sb])
    else:
        mbarrier.wait(bar, phase=0, deps=[a, b, metadata])
    mbarrier.invalidate(bar)
    m = gl.program_id(0) * M + gl.arange(0, M, layout=gl.SliceLayout(1, layout))
    n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))
    gl.store(out + m[:, None] * N + n[None, :], gl.convert_layout(acc.load(), layout))


def benchmark(a_type, b_type, k, peak):
    blocks = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    iterations = 8192
    out = torch.empty((blocks, 128, 256), device="cuda")

    def run():
        return sparse_mma[(blocks, )](out, iterations, a_type, b_type, k)

    compiled = run()
    assert "tcgen05.mma.sp." in compiled.asm["ptx"]
    torch.testing.assert_close(out, torch.full_like(out, iterations * (k // 2)), atol=0, rtol=0)
    for _ in range(10):
        run()
    samples = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(50)]
    for start, end in samples:
        start.record()
        run()
        end.record()
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in samples]
    # NVIDIA counts the skipped zeros and counts a multiply-add as two FLOPs.
    flops = blocks * iterations * 2 * 128 * 256 * k
    ms = statistics.median(times)
    pflops = flops / ms / 1e12
    names = {gl.uint8: "NVFP4", gl.float16: "FP16", gl.bfloat16: "BF16", gl.float8e4nv: "E4M3", gl.float8e5: "E5M2"}
    print(f"{names[a_type]:>5} x {names[b_type]:<5}  {ms:.4f} ms  {pflops:.3f} PFLOP/s  {100 * pflops / peak:.1f}%"
          f"  (min–max {min(times):.4f}–{max(times):.4f} ms)")


if __name__ == "__main__":
    if "GB300" not in torch.cuda.get_device_name():
        raise RuntimeError("The peak throughput figures in this example are for GB300.")
    # NVIDIA GB300 NVL72 sparse PFLOP/s divided by 72 GPUs.
    # https://www.nvidia.com/en-us/data-center/gb300-nvl72/
    benchmark(gl.float16, gl.float16, 32, 5)
    benchmark(gl.bfloat16, gl.bfloat16, 32, 5)
    for a in (gl.float8e4nv, gl.float8e5):
        for b in (gl.float8e4nv, gl.float8e5):
            benchmark(a, b, 64, 10)
    benchmark(gl.uint8, gl.uint8, 128, 20)

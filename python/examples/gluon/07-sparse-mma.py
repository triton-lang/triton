"""Repeated sparse MMA on Blackwell. Each block writes one 128 x 256 FP32 tile."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.language.nvidia.hopper import mbarrier


@gluon.jit
def sparse_mma(out, iterations, A_TYPE: gl.constexpr, B_TYPE: gl.constexpr):
    M: gl.constexpr = 128
    N: gl.constexpr = 256
    NVFP4: gl.constexpr = A_TYPE == gl.uint8
    # A stores half of B's K extent. FP8 and packed NVFP4 use the same byte shapes.
    IS_16BIT: gl.constexpr = A_TYPE.primitive_bitwidth == 16
    B_K: gl.constexpr = 32 if IS_16BIT else 64
    A_K: gl.constexpr = B_K // 2
    WORDS: gl.constexpr = 1 if IS_16BIT else 2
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
        sa = bw.allocate_tensor_memory(gl.float8e4nv, [M, 4], bw.TensorMemoryScalesLayout())
        sb = bw.allocate_tensor_memory(gl.float8e4nv, [N, 4], bw.TensorMemoryScalesLayout())
        sa.store(gl.full((M, 4), 1., gl.float8e4nv, layout=sa.get_reg_layout()))
        sb.store(gl.full((N, 4), 1., gl.float8e4nv, layout=sb.get_reg_layout()))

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
    deps = (a, b, metadata, sa, sb) if NVFP4 else (a, b, metadata)
    mbarrier.wait(bar, phase=0, deps=deps)
    mbarrier.invalidate(bar)
    m = gl.program_id(0) * M + gl.arange(0, M, layout=gl.SliceLayout(1, layout))
    n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))
    gl.store(out + m[:, None] * N + n[None, :], gl.convert_layout(acc.load(), layout))

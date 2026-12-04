"""Repeated sparse MMA on Blackwell. Each block writes one 128 x 256 FP32 tile."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.language.nvidia.hopper import mbarrier


@gluon.jit
def sparse_mma(out, iterations, A_TYPE: gl.constexpr, B_TYPE: gl.constexpr, MX: gl.constexpr = False):
    M: gl.constexpr = 128
    N: gl.constexpr = 256
    A_FP4: gl.constexpr = A_TYPE == gl.uint8
    B_FP4: gl.constexpr = B_TYPE == gl.uint8
    NVFP4: gl.constexpr = A_FP4 and B_FP4
    SCALED: gl.constexpr = NVFP4 or MX
    K: gl.constexpr = 128 if NVFP4 else (32 if A_TYPE.primitive_bitwidth == 16 else 64)
    WORDS: gl.constexpr = 1 if K == 32 else 2
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    # Mixed FP4 in TMEM stores each E2M1 value in bits [5:2] of its own byte.
    A_K: gl.constexpr = K // 4 if NVFP4 else K // 2
    A_ONE: gl.constexpr = (0x22 if NVFP4 else 0x08) if A_FP4 else 1
    a = bw.allocate_tensor_memory(A_TYPE, [M, A_K], bw.TensorMemoryLayout([M, A_K], 1))
    a.store(gl.full((M, A_K), A_ONE, A_TYPE, layout=a.get_reg_layout()))
    if MX and A_FP4:
        a = a.reinterpret(A_TYPE, [M, K // 4], bw.TensorMemoryLayout([M, K // 4], 1, fp4_padded=True))
    B_K: gl.constexpr = K // 2 if B_FP4 else K
    PAD_B: gl.constexpr = MX and B_FP4
    b_layout: gl.constexpr = gl.NVMMASharedLayout(64, B_TYPE.primitive_bitwidth, transposed=True, fp4_padded=PAD_B)
    b = gl.allocate_shared_memory(B_TYPE, [B_K, N], b_layout,
                                  gl.full((B_K, N), 0x22 if B_FP4 else 1, B_TYPE, layout=layout))
    metadata = bw.allocate_tensor_memory(gl.int32, [M, WORDS], bw.TensorMemoryLayout([M, WORDS], 1))
    metadata.store(gl.full((M, WORDS), 0x44444444, gl.int32, layout=metadata.get_reg_layout()))
    acc = bw.allocate_tensor_memory(gl.float32, [M, N], bw.TensorMemoryLayout([M, N], 1))
    acc.store(gl.full((M, N), 0, gl.float32, layout=acc.get_reg_layout()))
    if SCALED:
        A_FMT: gl.constexpr = "e2m1" if A_FP4 else ("e4m3" if A_TYPE == gl.float8e4nv else "e5m2")
        B_FMT: gl.constexpr = "e2m1" if B_FP4 else ("e4m3" if B_TYPE == gl.float8e4nv else "e5m2")
        COLS: gl.constexpr = 4 if NVFP4 else 1
        SCALE: gl.constexpr = gl.float8e4nv if NVFP4 else gl.uint8
        ONE: gl.constexpr = 1 if NVFP4 else 127
        sa = bw.allocate_tensor_memory(SCALE, [M, COLS], bw.TensorMemoryScalesLayout())
        sb = bw.allocate_tensor_memory(SCALE, [N, COLS], bw.TensorMemoryScalesLayout())
        sa.store(gl.full((M, COLS), ONE, SCALE, layout=sa.get_reg_layout()))
        sb.store(gl.full((N, COLS), ONE, SCALE, layout=sb.get_reg_layout()))

    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    bw.fence_async_shared()
    for _ in range(iterations):
        if SCALED:
            bw.tcgen05_sparse_mma_scaled(a, b, acc, sa, sb, A_FMT, B_FMT, metadata)
        else:
            bw.tcgen05_sparse_mma(a, b, acc, metadata)

    # All inputs stay live and unchanged until the whole chain completes.
    bw.tcgen05_commit(bar)
    deps = (a, b, metadata, sa, sb) if SCALED else (a, b, metadata)
    mbarrier.wait(bar, phase=0, deps=deps)
    mbarrier.invalidate(bar)
    m = gl.program_id(0) * M + gl.arange(0, M, layout=gl.SliceLayout(1, layout))
    n = gl.arange(0, N, layout=gl.SliceLayout(0, layout))
    gl.store(out + m[:, None] * N + n[None, :], gl.convert_layout(acc.load(), layout))

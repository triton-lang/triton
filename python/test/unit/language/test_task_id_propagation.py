import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_hip
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import mangle_type
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _cumsum_dot_warp_specialized_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    sa0,
    sa1,
    sb0,
    sb1,
    sc0,
    sc1,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_WS: tl.constexpr,
    SCAN_AXIS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK, num_stages=2, warp_specialize=USE_WS):
        offs_k = k + tl.arange(0, BK)
        a = tl.load(
            a_ptr + offs_m[:, None] * sa0 + offs_k[None, :] * sa1,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_k[:, None] * sb0 + offs_n[None, :] * sb1,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        a = tl.cumsum(a.to(tl.float32), axis=SCAN_AXIS).to(tl.float16)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
    tl.store(
        c_ptr + offs_m[:, None] * sc0 + offs_n[None, :] * sc1,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


# Hopper warp specialization needs TMA descriptor loads for producer commits.
@triton.jit
def _cumsum_dot_tma_warp_specialized_kernel(
    a_desc,
    b_desc,
    c_ptr,
    M,
    N,
    K,
    sc0,
    sc1,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SCAN_AXIS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    off_m = pid_m * BM
    off_n = pid_n * BN
    offs_m = off_m + tl.arange(0, BM)
    offs_n = off_n + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_tiles = tl.cdiv(K, BK)
    for k_tile in tl.range(k_tiles, num_stages=2, warp_specialize=True):
        off_k = k_tile * BK
        a = a_desc.load((off_m, off_k))
        b = b_desc.load((off_n, off_k)).T
        a = tl.cumsum(a.to(tl.float32), axis=SCAN_AXIS).to(tl.float16)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
    tl.store(
        c_ptr + offs_m[:, None] * sc0 + offs_n[None, :] * sc1,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@pytest.mark.parametrize("target_arch, use_ws", [(86, True), (90, False), (90, True)])
@pytest.mark.skipif(
    is_hip(), reason="warp specialization is not supported on hip devices"
)
@pytest.mark.disable_warmup(
    reason="compiles explicit targets without launching a kernel"
)
def test_task_id_propagation_through_scan_compile_only(target_arch, use_ws):
    signature = {
        "a_ptr": "*fp16",
        "b_ptr": "*fp16",
        "c_ptr": "*fp32",
        "M": "i32",
        "N": "i32",
        "K": "i32",
        "sa0": "i32",
        "sa1": "i32",
        "sb0": "i32",
        "sb1": "i32",
        "sc0": "i32",
        "sc1": "i32",
    }
    constexprs = {"BM": 32, "BN": 16, "BK": 32, "USE_WS": use_ws, "SCAN_AXIS": 1}
    source = ASTSource(
        fn=_cumsum_dot_warp_specialized_kernel,
        signature=signature,
        constexprs=constexprs,
    )
    triton.compile(
        source,
        target=GPUTarget("cuda", target_arch, 32),
        options={"num_warps": 4, "num_stages": 2},
    )


@pytest.mark.skipif(
    is_hip(), reason="warp specialization is not supported on hip devices"
)
@pytest.mark.disable_warmup(
    reason="compiles an explicit SM90 ASTSource without launching a kernel"
)
def test_ws_data_partition_falls_back_when_scan_axis_is_first_candidate():
    M, N, K = 128, 256, 64
    BM, BN, BK = 128, 128, 64
    host_a = torch.empty((M, K), dtype=torch.float16, device="cpu")
    host_b = torch.empty((N, K), dtype=torch.float16, device="cpu")
    a_desc = TensorDescriptor.from_tensor(host_a, [BM, BK])
    b_desc = TensorDescriptor.from_tensor(host_b, [BN, BK])

    # ASTSource takes argument type strings, so derive the descriptor types with
    # the same specialization helper used by the JIT binder.
    signature = {
        "a_desc": mangle_type(a_desc),
        "b_desc": mangle_type(b_desc),
        "c_ptr": "*fp32",
        "M": "i32",
        "N": "i32",
        "K": "i32",
        "sc0": "i32",
        "sc1": "i32",
    }
    constexprs = {
        "BM": BM,
        "BN": BN,
        "BK": BK,
        "SCAN_AXIS": 0,
    }
    source = ASTSource(
        fn=_cumsum_dot_tma_warp_specialized_kernel,
        signature=signature,
        constexprs=constexprs,
    )
    triton.compile(
        source,
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": 4, "num_stages": 2},
    )

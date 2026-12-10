"""Measure FPSan kernel latency and cold compilation time on Blackwell.

Run in separate processes with TRITON_INSTRUMENTATION_MODE unset and set to
fpsan, using the same inputs and device for each compiler build. Compare output
SHA-256 values *within* a mode across builds. FpSan deliberately changes the
meaning of floating point operations. By default all 21 cases run. Use
--cases to select a subset. The --rep argument targets milliseconds
of graph replay, as in triton.testing.do_bench_cudagraph. Use --flush-l2
to time individual launches with Proton and clear L2 before each launch.
The reported time excludes the cache flush.

For cold JIT times, use --compile-only with a new empty TRITON_CACHE_DIR
per process. A separate specialization warms the driver and LLVM. total_us
is Triton's compiler listener interval, including PTXAS but excluding input
setup, kernel execution, output validation, and process startup.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import statistics
import sys
import traceback

import torch
import triton
import triton.language as tl


@triton.jit
def row_kernel(X, W, Y, N: tl.constexpr, KIND: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, N)
    i = row * N + col
    x = tl.load(X + i).to(tl.float32)
    if KIND == "softmax":
        z = tl.exp(x - tl.max(x, 0))
        y = z / tl.sum(z, 0)
    elif KIND == "rmsnorm":
        inv = tl.rsqrt(tl.sum(x * x, 0) / N + 1e-5)
        y = x * inv * tl.load(W + col).to(tl.float32)
    elif KIND == "swiglu":
        y = (x * tl.sigmoid(x)) * tl.load(W + i).to(tl.float32)
    elif KIND == "sum":
        y = tl.sum(x, 0)
    if KIND == "sum":
        tl.store(Y + row, y)
    else:
        tl.store(Y + i, y)


@triton.jit
def gemm(A, B, C, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0., tl.float32)
    for j in range(0, K, BK):
        a = tl.load(A + m[:, None] * K + j + k[None, :])
        b = tl.load(B + n[None, :] * K + j + k[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc)


@triton.jit
def mxgemm(A, B, SA, SB, C, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           FMT: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    PACK: tl.constexpr = 2 if FMT == "e2m1" else 1
    k = tl.arange(0, BK // PACK)
    s = tl.arange(0, BK // 32)
    acc = tl.full((BM, BN), 0., tl.float32)
    for j in range(0, K, BK):
        a = tl.load(A + m[:, None] * (K // PACK) + j // PACK + k[None, :])
        b = tl.load(B + n[None, :] * (K // PACK) + j // PACK + k[:, None])
        sa = tl.load(SA + m[:, None] * (K // 32) + j // 32 + s[None, :])
        sb = tl.load(SB + n[:, None] * (K // 32) + j // 32 + s[None, :])
        acc = tl.dot_scaled(a, sa, FMT, b, sb, FMT, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc)


def rand(shape, dtype):
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, device="cuda", dtype=dtype)
    return torch.randn(shape, device="cuda", dtype=torch.float32).to(dtype)


def row(kind, m=4096, n=4096):
    dtype = torch.float32 if kind in ("softmax", "sum") else torch.bfloat16
    x = rand((m, n), dtype)
    w = rand((m, n) if kind == "swiglu" else (n, ), dtype)
    y = torch.empty((m, ) if kind == "sum" else (m, n), device="cuda", dtype=dtype)
    return lambda: row_kernel[(m, )](x, w, y, n, kind, num_warps=4), [y]


def mm(dtype, bm, bn, bk, m=2048, n=2048, k=1024, stages=1):
    a, b = rand((m, k), dtype), rand((n, k), dtype)
    c = torch.empty((m, n), device="cuda", dtype=torch.float32)
    return lambda: gemm[(m // bm, n // bn)](a, b, c, n, k, bm, bn, bk, num_warps=4, num_stages=stages), [c]


def mx(fmt, m=2048, n=2048, k=1024):
    bm, bn, bk = 128, 128, 128
    pack = 2 if fmt == "e2m1" else 1
    a, b, sa, sb = [rand(s, torch.uint8) for s in [(m, k // pack), (n, k // pack), (m, k // 32), (n, k // 32)]]
    c = torch.empty((m, n), device="cuda", dtype=torch.float32)
    return lambda: mxgemm[(m // bm, n // bn)](a, b, sa, sb, c, n, k, bm, bn, bk, fmt, num_warps=4, num_stages=1), [c]


def attention(causal):
    from triton.tools.tensor_descriptor import TensorDescriptor
    source = os.environ.get("TRITON_SRC") or pathlib.Path(__file__).resolve().parents[3]
    path = pathlib.Path(source) / "python/tutorials/06-fused-attention.py"
    spec = importlib.util.spec_from_file_location("fpsan_attn_tutorial", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    z, h, t, d, bm, bn = 2, 8, 1024, 64, 128, 64
    q, k, v = [rand((z * h * t, d), torch.float16) for _ in range(3)]
    o = torch.empty_like(q)
    lse = torch.empty((z, h, t), device="cuda", dtype=torch.float32)
    qd, kd, vd, od = [TensorDescriptor.from_tensor(x, [b, d]) for x, b in [(q, bm), (k, bn), (v, bn), (o, bm)]]
    grid = (t // bm, z * h, 1)
    stage = 3 if causal else 1

    def run():
        return mod._attn_fwd.fn[grid](0.125, lse, z, h, qd, kd, vd, od, t, d, bm, bn, False, stage, False, False,
                                      num_warps=4, num_stages=1)

    return run, [o, lse]


CASES = {
    "sum": lambda: row("sum"),
    "softmax": lambda: row("softmax"),
    "rmsnorm": lambda: row("rmsnorm"),
    "swiglu": lambda: row("swiglu"),
    "bf16_k16": lambda: mm(torch.bfloat16, 128, 128, 16),
    "bf16_64x64": lambda: mm(torch.bfloat16, 64, 64, 64),
    "bf16_128x128": lambda: mm(torch.bfloat16, 128, 128, 64),
    "fp16_rect": lambda: mm(torch.float16, 128, 64, 64, 1024, 4096, 1024),
    "fp8": lambda: mm(torch.float8_e4m3fn, 128, 128, 128),
    "mxfp8": lambda: mx("e4m3"),
    "mxfp4": lambda: mx("e2m1"),
    "attention": lambda: attention(False),
    "causal_attention": lambda: attention(True),
    "sum_short": lambda: row("sum", 8192, 1024),
    "softmax_short": lambda: row("softmax", 8192, 1024),
    "rmsnorm_wide": lambda: row("rmsnorm", 2048, 8192),
    "swiglu_short": lambda: row("swiglu", 8192, 1024),
    "bf16_pipe": lambda: mm(torch.bfloat16, 128, 128, 64, 4096, 2048, 2048, stages=3),
    "bf16_tall": lambda: mm(torch.bfloat16, 64, 128, 32, 8192, 512, 2048, stages=1),
    "fp16_pipe": lambda: mm(torch.float16, 64, 128, 64, 2048, 4096, 1024, stages=3),
    "fp8_pipe": lambda: mm(torch.float8_e4m3fn, 128, 128, 128, 4096, 2048, 1024, stages=3),
}


def digest(outputs):
    h = hashlib.sha256()
    for x in outputs:
        h.update(x.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--out", help="Append JSON lines to this file in addition to stdout")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dump")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--flush-l2", action="store_true", help="Use Proton to time kernels with L2 flushed.")
    mode.add_argument(
        "--compile-only", action="store_true",
        help="Record compiler stage times on cache misses instead of timing GPU execution. Use a fresh cache.")
    p.add_argument("--rep", type=int, default=12)
    args = p.parse_args()
    triton.set_allocator(lambda size, align, stream: torch.empty(size, device="cuda", dtype=torch.uint8))
    compile_events = []
    if args.compile_only:
        # Warm up lazy imports, driver initialization and LLVM on a distinct
        # specialization. Only the compiler's own wall-clock interval is timed.
        warmup, _ = row("sum", 128, 64)
        warmup()
        torch.cuda.synchronize()

        def listener(*, times, cache_hit, **kwargs):
            compile_events.append(
                dict(cache_hit=cache_hit, total_us=times.total, ir_initialization_us=times.ir_initialization,
                     stages_us=dict(times.lowering_stages), store_results_us=times.store_results))

    failed = False
    for name in args.cases:
        result = dict(name=name, mode=triton.knobs.compilation.instrumentation_mode,
                      homomorphic_casts=triton.knobs.compilation.fpsan_homomorphic_casts, seed=args.seed,
                      gpu=torch.cuda.get_device_name(), version=triton.__version__)
        try:
            torch.manual_seed(args.seed)
            run, outs = CASES[name]()
            if args.compile_only:
                compile_events.clear()
                with triton.knobs.compilation.scope():
                    triton.knobs.compilation.listener = listener
                    kernel = run()
            else:
                kernel = run()
            d = digest(outs)
            if args.dump:
                dest = pathlib.Path(args.dump)
                dest.mkdir(parents=True, exist_ok=True)
                for key in ["ttgir", "ptx", "llir", "cubin"]:
                    data = kernel.asm[key]
                    (dest / f"{name}.{key}").write_bytes(data if isinstance(data, bytes) else data.encode())
            if args.compile_only:
                if len(compile_events) != 1 or compile_events[0]["cache_hit"]:
                    raise RuntimeError(f"expected one cache miss, got {compile_events}")
                result.update(compile_events[0])
            else:
                bench = triton.testing.do_bench_cudagraph_proton if args.flush_l2 else triton.testing.do_bench_cudagraph
                ts = [1000 * x for x in bench(run, rep=args.rep, return_mode="all")]
                if digest(outs) != d:
                    raise RuntimeError("unstable output")
                result.update(us=statistics.median(ts), samples_us=ts, flush_l2=args.flush_l2)
            result.update(sha256=d, registers=kernel.n_regs, spills=kernel.n_spills, shared=kernel.metadata.shared,
                          global_scratch=kernel.metadata.global_scratch_size,
                          profile_scratch=kernel.metadata.profile_scratch_size)
        except Exception as e:
            failed = True
            traceback.print_exc()
            result["error"] = str(e)[:600]
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

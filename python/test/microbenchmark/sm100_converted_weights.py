"""Compare the 128x256x128 converted-weight matmul on a B200 across two Triton builds."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import os
import statistics
import subprocess
import sys
import tempfile

import triton
import triton.language as tl


@triton.jit
def matmul(a, b, out, k, n):
    row = tl.program_id(0) * 128
    col = tl.program_id(1) * 256
    acc = tl.full((128, 256), 0, tl.float32)
    for i in tl.range(k // 128, warp_specialize=True):
        lhs = a.load([row, i * 128])
        rhs = b.load([i * 128, col])
        acc = tl.dot(lhs, rhs.to(tl.bfloat16), acc)
    rows = row + tl.arange(0, 128)
    cols = col + tl.arange(0, 256)
    tl.store(out + rows[:, None] * n + cols[None, :], acc.to(tl.bfloat16))


def worker(expected_mmas):
    import torch
    from triton import testing
    from triton.tools.tensor_descriptor import TensorDescriptor

    if "B200" not in torch.cuda.get_device_name():
        raise RuntimeError("This benchmark requires a B200")

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    triton.set_allocator(lambda size, alignment, stream: torch.empty(size, device="cuda", dtype=torch.uint8))
    m, n, k = 16384, 4096, 4096
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((k, n), device="cuda").to(torch.float8_e4m3fn)
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    lhs = TensorDescriptor.from_tensor(a, [128, 128])
    rhs = TensorDescriptor.from_tensor(b, [128, 256])

    def launch():
        return matmul[(m // 128, n // 256)](lhs, rhs, out, k, n, num_warps=4, num_ctas=1, num_stages=2)

    ir = launch().asm["ttgir"]
    mmas = [line for line in ir.splitlines() if "ttng.tc_gen5_mma " in line]
    if len(mmas) != expected_mmas or ir.count("ttng.async_tma_copy_global_to_local ") != 2:
        raise RuntimeError(f"Expected two TMA loads and {expected_mmas} MMA(s) with {sys.executable}")
    if expected_mmas == 2 and not all("!ttg.memdesc<128x64xbf16" in line and "#smem" in line.split(">")[0]
                                      for line in mmas):
        raise RuntimeError("Expected both MMAs to read shared-memory activation halves")
    torch.testing.assert_close(out.float(), a.float() @ b.float(), atol=0.03, rtol=0.006)
    for _ in range(5):
        launch()
    torch.cuda.synchronize()
    print("ready", flush=True)
    for method in sys.stdin:
        bench = {"event": testing.do_bench, "graph": testing.do_bench_cudagraph}[method.strip()]
        samples = bench(launch, rep=40, return_mode="all")
        print(statistics.mean(samples) * 1000, flush=True)


def compare(baseline, candidate):
    with ExitStack() as stack:
        workers = []
        for python, expected in ((baseline, 1), (candidate, 2)):
            cache = stack.enter_context(tempfile.TemporaryDirectory())
            process = stack.enter_context(
                subprocess.Popen([python, "-u", str(Path(__file__).resolve()), "--worker",
                                  str(expected)], env=dict(os.environ, TRITON_CACHE_DIR=cache), stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, text=True))
            stack.callback(process.terminate)
            if process.stdout.readline().strip() != "ready":
                raise RuntimeError(f"Code generation or correctness check failed with {python}")
            workers.append(process)

        print("method block baseline_us candidate_us time_saved", flush=True)
        for method in ("event", "graph"):
            for block in (1, 2):
                times = [[], []]
                for i in range(10):
                    for index in (i % 2, 1 - i % 2):
                        proc = workers[index]
                        proc.stdin.write(method + "\n")
                        proc.stdin.flush()
                        times[index].append(float(proc.stdout.readline()))
                before, after = map(statistics.median, times)
                print(f"{method} {block} {before:.2f} {after:.2f} {100 * (1 - after / before):+.2f}%", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(int(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--baseline-python", required=True, help="Python with the parent Triton build and PyTorch")
        parser.add_argument("--candidate-python", required=True,
                            help="Python with the patched Triton build and PyTorch")
        args = parser.parse_args()
        compare(args.baseline_python, args.candidate_python)

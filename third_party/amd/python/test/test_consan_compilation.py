"""Compile-only checks of the ConSan gating around warp pipelines and pingpong.

Each test compiles a kernel without a GPU and checks which passes the AMD
backend adds and which warnings it issues.
"""

import warnings

import pytest
import triton
import triton.language as tl
from triton import knobs
from triton.backends.amd import compiler
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.amd import warp_pipeline_stage
from triton.runtime.driver import DriverConfig

NO_WARP_PIPELINING = "This kernel is compiled without warp pipelining"
PINGPONG_DISABLED = "ConSan disables automatic block pingpong scheduling"
CONSAN_DISABLED = "ConSan is disabled for this kernel because block pingpong"


@pytest.fixture(autouse=True)
def compilation_environment(monkeypatch, tmp_path):

    def driver_access(_):
        pytest.fail("Compile-only tests must not access the GPU driver")

    monkeypatch.setattr(DriverConfig, "active", property(driver_access))
    with knobs.cache.scope(), knobs.runtime.scope(), knobs.compilation.scope(), knobs.amd.scope():
        knobs.cache.dir = str(tmp_path / "cache")
        knobs.runtime.override_arch = None
        knobs.amd.use_async_copy = None
        knobs.amd.use_block_pingpong = None
        yield


@pytest.fixture
def pass_calls(monkeypatch):
    # Record the arguments of each observed pass, and still add the pass.
    calls = {}

    def observe(namespace, name):
        original = getattr(namespace, name)
        calls[name] = []

        def add(pm, *args):
            calls[name].append(args)
            return original(pm, *args)

        monkeypatch.setattr(namespace, name, add)

    for name in ("add_warp_pipeline", "add_pipeline", "add_block_pingpong"):
        observe(compiler.amd.passes.ttgpuir, name)
    for name in ("add_prepare_consan_captures", "add_concurrency_sanitizer"):
        observe(compiler.passes.ttgpuir, name)
    return calls


def _compile(source, arch, **options):
    warp_size = 32 if arch == "gfx1250" else 64
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        triton.compile(source, target=GPUTarget("hip", arch, warp_size),
                       options={"instrumentation_mode": "consan", **options})
    return [str(w.message) for w in caught]


def _check_warning(messages, warning):
    assert len(messages) == (warning is not None), messages
    if warning is not None:
        assert warning in messages[0], messages


def _consan_passes_added(pass_calls):
    added = bool(pass_calls["add_concurrency_sanitizer"])
    assert bool(pass_calls["add_prepare_consan_captures"]) == added
    return added


@gluon.jit
def _staged_copy(src, dst, count, WARP_SIZE: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [WARP_SIZE], [4], [0])
    shared = gl.allocate_shared_memory(gl.float32, [256], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    offsets = gl.arange(0, 256, layout=layout)
    for i in range(count):
        with warp_pipeline_stage("load", priority=1):
            shared.store(gl.load(src + i * 256 + offsets))
        with warp_pipeline_stage("store", priority=0):
            gl.store(dst + i * 256 + offsets, shared.load(layout))


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
@pytest.mark.parametrize("consan", [False, True])
def test_consan_warp_pipeline_gating(arch, consan, pass_calls):
    # Under ConSan, the warp pipeliner is not added, and ConSan runs.
    warp_size = 32 if arch == "gfx1250" else 64
    source = GluonASTSource(_staged_copy, {"src": "*fp32", "dst": "*fp32", "count": "i32"},
                            constexprs={"WARP_SIZE": warp_size})
    messages = _compile(source, arch, instrumentation_mode="consan" if consan else "")
    _check_warning(messages, NO_WARP_PIPELINING if consan else None)
    assert bool(pass_calls["add_warp_pipeline"]) == (not consan)
    assert _consan_passes_added(pass_calls) == consan


@triton.jit
def _matmul(a, b, c, count, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    m = tl.arange(0, BLOCK_M)
    n = tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for i in range(count):
        lhs = tl.load(a + m[:, None] * BLOCK_K + k[None, :] + i * BLOCK_M * BLOCK_K)
        rhs = tl.load(b + k[:, None] * BLOCK_N + n[None, :] + i * BLOCK_K * BLOCK_N)
        acc += tl.dot(lhs, rhs)
    tl.store(c + m[:, None] * BLOCK_N + n[None, :], acc)


@pytest.mark.parametrize(
    "arch,pingpong,num_stages,num_warps,warning,pingpong_expected,consan_expected",
    [
        # Default setting: ConSan disables pingpong, and warns if the
        # pingpong pass would otherwise be added.
        ("gfx950", None, 3, 4, PINGPONG_DISABLED, False, True),
        ("gfx950", None, 1, 4, None, False, True),
        # An explicit setting is kept.
        ("gfx950", True, 3, 4, None, True, True),
        ("gfx950", False, 3, 4, None, False, True),
        # Explicit pingpong that phase-shifts the warps (eight warps and a
        # large tile) disables ConSan for the kernel.
        ("gfx950", True, 3, 8, CONSAN_DISABLED, True, False),
        # Pingpong is off by default on gfx1250.
        ("gfx1250", None, 3, 4, None, False, True),
        ("gfx1250", True, 3, 4, None, True, True),
    ],
)
def test_consan_pingpong_gating(arch, pingpong, num_stages, num_warps, warning, pingpong_expected, consan_expected,
                                pass_calls):
    knobs.amd.use_block_pingpong = pingpong
    block_m, block_n, block_k = (128, 128, 64) if num_warps == 8 else (32, 32, 32)
    source = ASTSource(_matmul, {"a": "*fp16", "b": "*fp16", "c": "*fp32", "count": "i32"},
                       constexprs={"BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K":
                                   block_k}, attrs={(index, ): [["tt.divisibility", 16]]
                                                    for index in range(3)})
    messages = _compile(source, arch, num_stages=num_stages, num_warps=num_warps)
    _check_warning(messages, warning)
    # The pipeliner prepares the pingpong schedule. The pingpong pass is added
    # only for more than one stage.
    assert [args[1] for args in pass_calls["add_pipeline"]] == [pingpong_expected]
    assert bool(pass_calls["add_block_pingpong"]) == (pingpong_expected and num_stages > 1)
    assert _consan_passes_added(pass_calls) == consan_expected

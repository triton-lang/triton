import triton
import triton.language as tl

import os
import pathlib
import hashlib
import pytest
from triton._internal_testing import is_cuda
from triton._instrumentation import instrument, is_enabled, register_instrumentation, unregister_instrumentation


def test_instrumentation_mode():
    options = {"instrumentation_mode": "gsan,consan"}

    assert is_enabled(options, "consan")
    assert not is_enabled(options, "proton")


def test_dynamic_instrumentation_and_dialect_loading():
    calls = []

    assert not instrument("context", point="load-dialects", backend="test")
    register_instrumentation(point="load-dialects", backend="test", callback=lambda context: calls.append(
        ("dialects", context)))
    register_instrumentation(point="ttgpuir-to-llvmir", backend="test", callback=lambda _pm: calls.append("passes"))
    try:
        assert instrument("context", point="load-dialects", backend="test")
        assert instrument("pm", point="ttgpuir-to-llvmir", backend="test", context="module-context")
        assert calls == [("dialects", "context"), ("dialects", "module-context"), "passes"]
    finally:
        unregister_instrumentation(point="load-dialects", backend="test")
        unregister_instrumentation(point="ttgpuir-to-llvmir", backend="test")

    assert not instrument("context", point="load-dialects", backend="test")


@pytest.mark.skipif(not is_cuda(), reason="requires CUDA")
@pytest.mark.parametrize("before_scratch", [False, True])
def test_pipeline_launcher(before_scratch, fresh_knobs, fresh_triton_cache):
    from concurrent.futures import ThreadPoolExecutor

    import torch

    @triton.jit
    def kernel(out, values):
        tl.store(out, values[0] + values[1])

    builds = []
    extra = iter([(10, ), (20, ), (30, ), ()])

    class Plugin:

        def __call__(self, backend=None, stages=None, *args):
            if stages is None:
                key = f"extra-value-{before_scratch}"
                return key, key
            assemble = stages["cubin"]

            def cubin(ptx, metadata):
                builds.append(metadata["name"])
                metadata["before_scratch"] = before_scratch
                # Read values[1] from a new parameter, leaving its original slot unused.
                header, params = ptx.split(f'.entry {metadata["name"]}(')
                params, body = params.split(")", 1)
                params = params.split(",")
                value = params[2]
                params[2] = ".param .u32 unused"
                params.insert(3 if before_scratch else len(params), value)
                return assemble(f'{header}.entry {metadata["name"]}({",".join(params)}){body}', metadata)

            stages["cubin"] = cubin

        def wrap_launcher(self, base):

            class Launcher(base):

                def __init__(self, src, metadata):
                    super().__init__(src, metadata, extra_signature=("i32", ), before_scratch=metadata.before_scratch)

                def __call__(self, *args):
                    super().__call__(*args, extra_args=next(extra))

            return Launcher

    out = torch.empty((), dtype=torch.int32, device="cuda")
    args = (out, (2, 3))
    with ThreadPoolExecutor(1) as pool, triton.AsyncCompileMode(pool):
        plain = kernel.warmup(*args, grid=(1, )).result()
        fresh_knobs.runtime.add_stages_inspection_hook = Plugin()
        warm = kernel.warmup(*args, grid=(1, )).result()
        assert warm.hash != plain.hash
    cached = triton.compile(warm.src, target=warm.metadata.target)
    assert len(builds) == 1
    fresh_knobs.runtime.add_stages_inspection_hook = None
    for compiled, expected in [(warm, 12), (cached, 22), (warm, 32)]:
        compiled[(1, 1, 1)](*args)
        assert out.item() == expected
    with pytest.raises(ValueError, match="expected 1, got 0"):
        warm[(1, 1, 1)](*args)
    kernel[(1, )](*args)
    assert out.item() == 5


@pytest.mark.skipif(not is_cuda(), reason="only currently tested on CUDA")
def test_inspection(monkeypatch, fresh_knobs, tmp_path: pathlib.Path):
    stage_name = 'make_ttgir'
    curr_repro_path = tmp_path / ("repro_prefix." + stage_name + ".repro.mlir")
    repro_path = tmp_path / "repro_prefix"

    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    monkeypatch.setenv("TRITON_REPRODUCER_PATH", str(repro_path))

    inspect_stages_hook_called = False
    make_ttgir_wrapper_called = False

    def get_key():
        return pathlib.Path(__file__).read_text()

    def get_hash():
        return hashlib.sha256(get_key().encode('utf-8')).hexdigest()

    def inspect_stages_hook(self=None, stages=None, options=None, language=None, capability=None):
        if all(arg is None for arg in (stages, options, language, capability)):
            return get_key(), get_hash()
        nonlocal inspect_stages_hook_called
        inspect_stages_hook_called = True

        def make_ttgir_wrapper(src, metadata, options, capability):
            nonlocal make_ttgir_wrapper_called
            make_ttgir_wrapper_called = True
            return self.make_ttgir(src, metadata, options, capability)

        stages["ttgir"] = lambda src, metadata: make_ttgir_wrapper(src, metadata, options, capability)

    @triton.jit
    def k1():
        return

    @triton.jit
    def k2():
        return

    # Run once to get the clean/golden repro dump
    k1[(1, )]()
    assert not inspect_stages_hook_called and not make_ttgir_wrapper_called
    assert os.path.exists(curr_repro_path)
    golden_repro = curr_repro_path.read_text()
    curr_repro_path.unlink()

    # Setup hook and call again, check if hooks got called
    fresh_knobs.runtime.add_stages_inspection_hook = inspect_stages_hook
    k2[(1, )]()
    assert inspect_stages_hook_called and make_ttgir_wrapper_called
    assert os.path.exists(curr_repro_path)
    hook_repro = curr_repro_path.read_text()

    # Check that repros match
    assert golden_repro.replace('k1', 'dummy') == hook_repro.replace('k2', 'dummy')

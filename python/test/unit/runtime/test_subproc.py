import multiprocessing
import os
import shutil
import time

import pytest
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton._internal_testing import run_in_process, use_process_pool

target = triton.runtime.driver.active.get_current_target()
start_method = 'fork' if 'fork' in multiprocessing.get_all_start_methods() else 'spawn'


def write_process_id_to_stderr(fail=False):
    assert "TRITON_PROCESS_POOL_TEST" not in os.environ
    os.environ["TRITON_PROCESS_POOL_TEST"] = "modified"
    if fail:
        raise RuntimeError("expected process failure")
    os.write(2, str(os.getpid()).encode())


def raise_large_process_error():
    raise RuntimeError("x" * 1_048_576)


def test_run_in_process_handles_large_exceptions(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "30")
    result = run_in_process(raise_large_process_error)
    assert isinstance(result.exc, RuntimeError)
    assert len(str(result.exc)) == 1_048_576


def test_run_in_process_terminates_stalled_children(monkeypatch):
    monkeypatch.setenv("TRITON_TEST_PROCESS_TIMEOUT", "0.05")
    with pytest.raises(TimeoutError, match="test subprocess sleep exceeded"):
        run_in_process(time.sleep, args=(60, ))


def write_to_stderr_and_exit(message):
    # Exit without returning a result, as a child that a device assert aborts does.
    os.write(2, message.encode())
    os._exit(3)


@pytest.mark.parametrize("allow_abort", [False, True])
def test_replenishing_process_pool_replaces_a_worker_that_exits(allow_abort):
    with use_process_pool(__name__):
        if allow_abort:
            run_in_process(write_to_stderr_and_exit, args=("message from the child", ), allow_abort=True)
        else:
            with pytest.raises(RuntimeError, match="exited with code 3 without returning a result"):
                run_in_process(write_to_stderr_and_exit, args=("message from the child", ))
        # Runs in the spare process.
        after = run_in_process(write_process_id_to_stderr)
    assert after.exc is None


def test_replenishing_process_pool_reuses_clean_processes() -> None:
    with use_process_pool(__name__):
        first = run_in_process(write_process_id_to_stderr)
        second = run_in_process(write_process_id_to_stderr)
        failed = run_in_process(write_process_id_to_stderr, args=(True, ))
        replacement = run_in_process(write_process_id_to_stderr)
    assert first.exc is None
    assert second.exc is None
    assert first.driver_stderr_output == second.driver_stderr_output
    assert isinstance(failed.exc, RuntimeError)
    assert replacement.exc is None
    assert replacement.driver_stderr_output != first.driver_stderr_output


def compile_fn():

    @triton.jit
    def kernel_sub(a, b, o, N: tl.constexpr):
        idx = tl.arange(0, N)
        tl.store(o + idx, tl.load(a + idx) - tl.load(b + idx) * 777)

    src = ASTSource(
        fn=kernel_sub,
        constexprs={'N': 32},
        signature={'a': "*fp32", 'b': "*fp32", 'o': "*fp32", 'N': 'constexpr'},
    )
    triton.compile(src=src, target=target)


def test_compile_in_subproc() -> None:
    mp_ctx = multiprocessing.get_context(start_method)
    proc = mp_ctx.Process(target=compile_fn)
    proc.start()
    proc.join()
    assert proc.exitcode == 0


def compile_fn_dot():

    @triton.jit
    def kernel_dot(Z):
        offs = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
        z = tl.load(Z + offs)
        z = tl.dot(z, z)
        tl.store(Z + offs, z)

    src = ASTSource(fn=kernel_dot, signature={'Z': "*fp32"})
    triton.compile(src=src, target=target)


def test_compile_in_forked_subproc(fresh_triton_cache) -> None:
    mp_ctx = multiprocessing.get_context(start_method)
    proc = mp_ctx.Process(target=compile_fn_dot)
    proc.start()
    proc.join()
    assert proc.exitcode == 0


def compile_empty_kernel_with_gc():

    @triton.jit
    def empty_kernel():
        pass

    import gc
    gc.collect()
    src = ASTSource(fn=empty_kernel, signature={})
    triton.compile(src=src, target=target)


def test_compile_in_forked_subproc_with_forced_gc(fresh_triton_cache) -> None:
    '''
    Tests that compilation artifacts can safely live in forked process.

    Scenario being tested here ("p" stands for parent process, "c" is child process):
    1. p compiles a kernel 1, and produces compilation artifacts.
    2. p forks the process to create c.
    3. c deletes compilation artifacts inherited from p, compiles kernel 2, and terminates.
    3. p wait for c and join it.

    This is a regression test that ensures thread pool in MLIRContext is released
    safely after compilation.
    '''
    import gc
    old_gc_state = gc.isenabled()
    # disable GC to manage resources manually in the manner described in comment above
    gc.disable()

    # stage 1.p
    compile_empty_kernel_with_gc()

    # stage 2.p
    shutil.rmtree(fresh_triton_cache)
    mp_ctx = multiprocessing.get_context(start_method)
    proc = mp_ctx.Process(target=compile_empty_kernel_with_gc)

    # stage 3.c
    proc.start()
    # stage 3.p
    proc.join()

    # restore gc state
    if old_gc_state:
        gc.enable()
    assert proc.exitcode == 0

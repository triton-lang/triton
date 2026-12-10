"""Kernels and helpers shared by the GSan test files."""

from __future__ import annotations

import functools
import inspect
import os
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental.gluon import language as gl

from triton._internal_testing import is_hip, run_in_process
from triton.experimental.gsan import create_mem_pool
from triton.experimental.gsan._testing import shadow_granularity as get_shadow_granularity, shadow_cell_address
from triton.experimental.gsan._testing_utils import shadow_cell_from_address

# AMD GSan reports trap and abort the process; skip the large core dump. Set
# session-wide because HSA may initialize while a forkserver child imports tests.
if is_hip():
    os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")

THREADS_PER_WARP = gl.constexpr(32)
# Pointer-based direct global-to-LDS copies on AMD.
amd_global_load_to_shared = gl.amd.cdna5.async_copy.global_to_shared


def _assert_buffer_ops(compiled, *ops) -> None:
    ttgir = compiled.asm["ttgir"]
    for op in ops:
        assert f"amdg.{op} " in ttgir, f"expected amdg.{op} in TTGIR:\n{ttgir}"


def _assert_no_gsan_runtime_output(capfd) -> None:
    captured = capfd.readouterr()
    assert "GSanLibrary.cu" not in captured.out + captured.err


@triton.jit
def _write_blocks_kernel(ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    tl.store(ptr + offsets, 1, mask=mask)


def _shadow_cells_for_tensor(tensor: torch.Tensor):
    assert tensor.ndim >= 1
    if tensor.ndim > 1:
        return [_shadow_cells_for_tensor(tensor[i]) for i in range(tensor.shape[0])]

    device_idx = tensor.device.index
    row = []
    for i in range(tensor.shape[0]):
        real_ptr = tensor[i].data_ptr()
        granularity = get_shadow_granularity(real_ptr)
        row.append(
            tuple((shadow_cell_address(real_ptr + byte_offset),
                   shadow_cell_from_address(real_ptr + byte_offset, device_index=device_idx))
                  for byte_offset in range(0, tensor.element_size(), granularity)))
    return row


def _assert_shadow_mask(before, after, changed_mask: torch.Tensor, *, access_kind: str) -> None:
    assert access_kind in {"read", "write"}
    assert len(before) == changed_mask.shape[0]
    assert len(before[0]) == changed_mask.shape[1]

    # Logical elements can share a coarse shadow cell. A change to any of them
    # updates the cell seen through all of those elements, including masked ones.
    changed_cells = {
        address
        for row_idx, col_idx in changed_mask.nonzero().tolist()
        for address, _ in before[row_idx][col_idx]
    }
    for row_idx in range(changed_mask.shape[0]):
        for col_idx in range(changed_mask.shape[1]):
            for (address, before_cell), (after_address, after_cell) in zip(before[row_idx][col_idx],
                                                                           after[row_idx][col_idx]):
                assert address == after_address
                if address in changed_cells:
                    assert after_cell != before_cell
                    if access_kind == "read":
                        assert after_cell.write_clock == before_cell.write_clock
                    else:
                        assert after_cell.write_clock != before_cell.write_clock
                        assert after_cell.write_clock.epoch != 0
                else:
                    assert after_cell == before_cell


# Default TRITON_TEST_PROCESS_TIMEOUT on HIP for runs expected to complete and
# for failure cases. A hang (e.g. a lock-progress bug) must fail the test
# rather than block the session.
HIP_CLEAN_RUN_TIMEOUT_S = "60"
HIP_FAILURE_RUN_TIMEOUT_S = "300"


def run_clean(fn, *args, env=None, hip_timeout_s=HIP_CLEAN_RUN_TIMEOUT_S, **kwargs):
    """Runs ``fn(*args, **kwargs)`` in a subprocess and asserts it completes without an exception.

    On HIP, a GSan report aborts the process, which becomes the exception, and the run times out
    after ``hip_timeout_s`` unless TRITON_TEST_PROCESS_TIMEOUT is set. Returns the ProcessResult.
    """
    if is_hip():
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("TRITON_TEST_PROCESS_TIMEOUT", os.environ.get("TRITON_TEST_PROCESS_TIMEOUT", hip_timeout_s))
            result = run_in_process(fn, args, kwargs, env=env, allow_abort=True)
    else:
        result = run_in_process(fn, args, kwargs, env=env)
    assert result.exc is None, f"{result.exc!r}\ndriver stderr:\n{result.driver_stderr_output}"
    return result


def run_with_gsan(fn):

    @functools.wraps(fn)
    def wrapped(*args, **kwargs) -> None:
        triton.knobs.compilation.instrumentation_mode = "gsan"
        pool = create_mem_pool(shadow_granularity=kwargs.pop("shadow_granularity", 4))
        with torch.cuda.use_mem_pool(pool):
            fn(*args, **kwargs)

    return wrapped


def _expected_file_line(source_function, marker: str) -> str:
    source_lines, starting_line = inspect.getsourcelines(source_function)
    for line_offset, line in enumerate(source_lines):
        if marker in line:
            return f"{Path(inspect.getsourcefile(source_function)).name}:{starting_line + line_offset}"
    raise AssertionError(f"Could not find marker {marker!r} for function {source_function!r}")


def _run_failure_case(case: str, shadow_granularity: int | None = None, *, runner, source_function, marker: str,
                      error: str, runner_args=(), runner_kwargs=None) -> None:
    if torch.cuda.device_count() < 1:
        pytest.skip("requires at least 1 CUDA device")

    if shadow_granularity is not None:
        runner_kwargs = {**(runner_kwargs or {}), "shadow_granularity": shadow_granularity}
    if runner_kwargs is None:
        runner_kwargs = {}

    if is_hip():
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("TRITON_TEST_PROCESS_TIMEOUT",
                      os.environ.get("TRITON_TEST_PROCESS_TIMEOUT", HIP_FAILURE_RUN_TIMEOUT_S))
            result = run_in_process(runner, runner_args, runner_kwargs, allow_abort=True)
    else:
        result = run_in_process(runner, runner_args, runner_kwargs)
    print(result.driver_stderr_output)
    assert isinstance(result.exc, RuntimeError), (f"case={case} completed without the expected GSan failure\n"
                                                  f"exc={result.exc!r}\n"
                                                  f"driver stderr:\n{result.driver_stderr_output}")
    if is_hip():
        # HIP_SKIP_ABORT_ON_GPU_ERROR can surface a trap as launch failure or
        # hipErrorIllegalAddress. Require the sanitizer's exact diagnostic and
        # source location for the latter, so an unrelated memory fault cannot
        # stand in for the expected GSan report.
        aborted = getattr(result.exc, "exitcode", 0) < 0
        diagnostic = f"GSan device assertion failed: '{error}' at "
        reported_illegal_address = "hipErrorIllegalAddress" in str(result.exc) and any(
            line.startswith(diagnostic) and line.endswith(_expected_file_line(source_function, marker))
            for line in result.driver_stderr_output.splitlines())
        assert aborted or "launch failure" in str(
            result.exc) or reported_illegal_address, (f"case={case} did not fail with a device trap: {result.exc!r}")
    assert "GSanLibrary.cu" not in result.driver_stderr_output
    if not triton.knobs.compilation.disable_line_info:
        assert Path(inspect.getsourcefile(source_function)).name in result.driver_stderr_output
        assert _expected_file_line(source_function, marker) in result.driver_stderr_output
    assert error in result.driver_stderr_output

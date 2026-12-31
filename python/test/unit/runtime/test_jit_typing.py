from pathlib import Path
import shutil
import subprocess

import pytest


def test_jit_wrapper_typevars_are_covariant() -> None:
    try:
        from triton.experimental.gluon._runtime import GluonJITFunction
        from triton.runtime.interpreter import InterpretedFunction
        from triton.runtime.jit import ConstexprFunction, JITFunction, KernelInterface
    except ImportError as exc:
        if "libtriton" in str(exc):
            pytest.skip("Requires built triton._C.libtriton extension")
        raise

    for cls in (KernelInterface, JITFunction, ConstexprFunction, GluonJITFunction, InterpretedFunction):
        params = getattr(cls, "__parameters__")
        assert len(params) == 1, f"Expected 1 type parameter on {cls.__name__}, got {params!r}"
        assert params[0].__covariant__ is True, f"{cls.__name__} type parameter must be covariant"


def test_ty_allows_jit_and_constexpr_calls(tmp_path: Path) -> None:
    ty_bin = shutil.which("ty")
    if ty_bin is None:
        pytest.skip("ty type checker is not installed")
    assert ty_bin is not None

    repro = tmp_path / "repro.py"
    repro.write_text(
        """\
from typing import Callable

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.runtime.interpreter import InterpretedFunction


@triton.jit
def add(a, b):
    return a + b


@triton.constexpr_function
def double(x: int) -> int:
    return x * 2


@triton.aggregate
class Pair:
    x: tl.tensor

    @triton.jit
    def scaled(self, factor):
        return self.x * factor


@triton.jit
def kernel(x_ptr):
    x = tl.load(x_ptr)
    n = double(4)
    m = triton.cdiv(16, n)
    p = Pair(x)
    tl.store(x_ptr, add(x, p.scaled(m)))


@gluon.jit
def g_add(a, b):
    return a + b


@gluon.jit
def g_kernel(x_ptr):
    x = gl.load(x_ptr)
    gl.store(x_ptr, g_add(x, x))


def check_covariance(
    k: triton.KernelInterface[Callable[[int], int]],
    j: triton.JITFunction[Callable[[int], int]],
    c: triton.runtime.jit.ConstexprFunction[Callable[[int], int]],
    g: gluon.GluonJITFunction[Callable[[int], int]],
    i: InterpretedFunction[Callable[[int], int]],
) -> None:
    _k: triton.KernelInterface[Callable[[int], object]] = k
    _j: triton.JITFunction[Callable[[int], object]] = j
    _c: triton.runtime.jit.ConstexprFunction[Callable[[int], object]] = c
    _g: gluon.GluonJITFunction[Callable[[int], object]] = g
    _i: InterpretedFunction[Callable[[int], object]] = i
    _ = (_k, _j, _c, _g, _i)
""",
        encoding="utf-8",
    )

    python_root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [ty_bin, "check", "--extra-search-path", str(python_root),
         str(repro)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"ty check failed:\n{result.stdout}\n{result.stderr}"

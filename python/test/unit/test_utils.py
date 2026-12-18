from types import SimpleNamespace

import pytest

import triton
from triton._utils import is_power_of_two, validate_block_shape
from triton.runtime import driver
from triton.testing import Benchmark, get_dram_gbps, perf_report


@pytest.mark.parametrize("y", [1, 32])
def test_cdiv_symbolic_numerator(y):

    class Expr:

        def __init__(self, evaluate):
            self.evaluate = evaluate

        def __add__(self, other):
            return Expr(lambda x: self.evaluate(x) + other)

        def __floordiv__(self, other):
            return Expr(lambda x: self.evaluate(x) // other)

    result = triton.cdiv(Expr(lambda x: x), y)
    assert isinstance(result, Expr)
    for x in [0, 1, 31, 32, 33, 64, 65]:
        assert result.evaluate(x) == -(-x // y)


@pytest.mark.parametrize("x", [-33, -1, 0, 1, 31, 32, 33, 2**100, 2**100 + 1])
@pytest.mark.parametrize("y", [1, 2, 32, 2**64])
def test_cdiv_integers(x, y):
    assert triton.cdiv(x, y) == -(-x // y)


def test_cdiv_zero_divisor():
    with pytest.raises(ZeroDivisionError):
        triton.cdiv(1, 0)


def test_is_power_of_two():
    assert is_power_of_two(1)
    assert is_power_of_two(2)
    assert is_power_of_two(8)
    assert is_power_of_two(1024)
    # 0 is not a power of two; x & (x - 1) == 0 alone wrongly accepts it.
    assert not is_power_of_two(0)
    assert not is_power_of_two(3)
    assert not is_power_of_two(6)
    assert not is_power_of_two(-4)


def test_validate_block_shape_rejects_zero():
    # validate_block_shape promises every element is a power of 2, but a 0
    # element used to slip through because is_power_of_two(0) returned True.
    with pytest.raises(ValueError, match="must be a power of 2"):
        validate_block_shape([0])
    with pytest.raises(ValueError, match="must be a power of 2"):
        validate_block_shape([8, 0])


def test_validate_block_shape_accepts_powers_of_two():
    assert validate_block_shape([8, 16]) == 128


@pytest.mark.parametrize(
    "backend, arch, properties, expected",
    [
        ("hip", "gfx1100", {"mem_clock_rate": 1124000, "mem_bus_width": 384}, 863.232),
        ("hip", "gfx1101", {"mem_clock_rate": 1218750, "mem_bus_width": 256}, 624.0),
        ("hip", "gfx1102", {"mem_clock_rate": 1125000, "mem_bus_width": 128}, 288.0),
        ("hip", "gfx1151", {"mem_clock_rate": 1000000, "mem_bus_width": 256}, 256.0),
        ("hip", "gfx1151", {"mem_clock_rate": 1000000, "mem_bus_width": 128}, 128.0),
        ("hip", "gfx1200", {"mem_clock_rate": 1258000, "mem_bus_width": 128}, 322.048),
        ("hip", "gfx1201", {"mem_clock_rate": 1250000, "mem_bus_width": 256}, 640.0),
        ("cuda", 90, {"mem_clock_rate": 1000000, "mem_bus_width": 256}, 64.0),
    ],
)
def test_get_dram_gbps_memory_data_rate(monkeypatch, backend, arch, properties, expected):
    utils = SimpleNamespace(get_device_properties=lambda _device: properties)
    target = SimpleNamespace(backend=backend, arch=arch)
    active = SimpleNamespace(utils=utils, get_current_target=lambda: target)
    monkeypatch.setattr(driver, "_active", active)
    assert get_dram_gbps(0) == expected


def test_perf_report_creates_save_path(tmp_path):
    save_path = tmp_path / "new" / "results"
    config = Benchmark(x_names=["size"], x_vals=[1], line_arg="provider", line_vals=["test"], line_names=["test"],
                       ylabel="value", plot_name="report", args={})

    @perf_report(config)
    def benchmark(size, provider):
        return 1.0

    benchmark.run(save_path=str(save_path))
    assert (save_path / "report.png").exists()
    assert (save_path / "report.csv").exists()
    assert (save_path / "results.html").exists()


def test_perf_report_saves_displayed_plot(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import numpy as np

    config = Benchmark(x_names=["size"], x_vals=[1, 2], line_arg="provider", line_vals=["test"], line_names=["test"],
                       ylabel="value", plot_name="report", args={})

    @perf_report(config)
    def benchmark(size, provider):
        return float(size)

    def show():
        # A blocking show unregisters the figure when the window is closed.
        fig = plt.gcf()
        fig.savefig(tmp_path / "displayed.png")
        plt.close(fig)

    monkeypatch.setattr(plt, "show", show)
    benchmark.run(show_plots=True, save_path=str(tmp_path))
    np.testing.assert_array_equal(plt.imread(tmp_path / "report.png"), plt.imread(tmp_path / "displayed.png"))


@pytest.mark.parametrize("providers", [["a"], ["a", "b"]])
@pytest.mark.parametrize("x_names", [["size"], ["size", "stride"]])
def test_perf_report_provider_diff(providers, x_names):
    config = Benchmark(x_names=x_names, x_vals=[1024], line_arg="provider", line_vals=providers, line_names=providers,
                       ylabel="value", plot_name="", args={})

    @perf_report(config)
    def benchmark(provider, **kwargs):
        return {"a": 3.0, "b": 8.0}[provider]

    df = benchmark.run(return_df=True, diff_col=True)
    if len(providers) == 2:
        assert df["Diff"].tolist() == [5.0]
    else:
        assert "Diff" not in df

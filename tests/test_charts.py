from pathlib import Path

import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from scheduling.load_balancer import analyze
from tests.sample_data import make_results, stats_from_simulation
from visualization import charts

UNEVEN = [0.4] * 10 + [0.05] * 30
REAL_CSV = Path(__file__).resolve().parent.parent / "kmeans_results_scikit.csv"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def results():
    return make_results()


@pytest.fixture
def load_reports():
    return [analyze(stats_from_simulation(UNEVEN, 4, s), strategy=s) for s in ("static", "dynamic", "lpt")]


def assert_draws(fig):
    """The chart is a Figure with something on it, and it renders to a real PNG."""
    assert isinstance(fig, Figure)
    assert fig.axes
    png = charts.figure_to_png(fig, dpi=60)
    assert png.startswith(PNG_MAGIC) and len(png) > 1000


# ----------------------------------------------------------------------------
# Every chart, both themes
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_chart_draws(results, load_reports, theme):
    stats = stats_from_simulation(UNEVEN, 4, "static")
    memory = pd.DataFrame({"mode": ["sequential", "multiprocessing"], "workers": [1, 4],
                           "memory_mb": [200.0, 640.0]})
    for fig in (
        charts.execution_time_comparison(results, theme=theme),
        charts.speedup_chart(results, theme=theme),
        charts.efficiency_chart(results, theme=theme),
        charts.scalability_chart(results, theme=theme),
        charts.worker_utilization_chart(stats, theme=theme),
        charts.memory_chart(memory, theme=theme),
        charts.task_distribution_chart(stats, theme=theme),
        charts.load_balance_comparison_chart(load_reports, theme=theme),
    ):
        assert_draws(fig)
    assert to_hex(charts.speedup_chart(results, theme="dark").get_facecolor()) == "#191919"
    assert to_hex(charts.speedup_chart(results, theme="light").get_facecolor()) == "#ffffff"


@pytest.mark.skipif(not REAL_CSV.exists(), reason="kmeans_results_scikit.csv is not in the repo")
def test_the_real_kmeans_results_file_draws_every_results_chart():
    df = pd.read_csv(REAL_CSV)
    figures = charts.standard_charts(df)
    assert {"execution_time", "speedup", "efficiency", "scalability"} <= set(figures)
    for fig in figures.values():
        assert_draws(fig)


def test_unknown_theme_is_rejected(results):
    with pytest.raises(ValueError):
        charts.speedup_chart(results, theme="neon")


# ----------------------------------------------------------------------------
# Speedup and efficiency numbers
# ----------------------------------------------------------------------------
def test_speedup_and_efficiency_are_computed_from_the_sequential_rows(results):
    out = charts.add_speedup_efficiency(results)
    row = out[(out["n"] == 100_000) & (out["k"] == 5) & (out["mode"] == "multiprocessing") & (out["workers"] == 4)]
    sequential = out[(out["n"] == 100_000) & (out["k"] == 5) & (out["mode"] == "sequential")]["time"].iloc[0]
    expected = sequential / row["time"].iloc[0]
    assert row["speedup"].iloc[0] == pytest.approx(expected)
    assert row["efficiency"].iloc[0] == pytest.approx(expected / 4 * 100)
    seq_rows = out[out["mode"] == "sequential"]
    assert seq_rows["speedup"].tolist() == pytest.approx([1.0] * len(seq_rows))
    assert seq_rows["efficiency"].tolist() == pytest.approx([100.0] * len(seq_rows))
    assert "speedup" not in results.columns  # the input is not modified


def test_existing_speedup_columns_are_kept(results):
    with_columns = results.assign(speedup=2.0, efficiency=50.0)
    out = charts.add_speedup_efficiency(with_columns)
    assert (out["speedup"] == 2.0).all() and (out["efficiency"] == 50.0).all()


def test_speedup_needs_a_sequential_baseline(results):
    parallel_only = results[results["mode"] != "sequential"]
    with pytest.raises(ValueError, match="sequential"):
        charts.add_speedup_efficiency(parallel_only)
    with pytest.raises(ValueError):
        charts.speedup_chart(parallel_only)


def test_speedup_chart_uses_the_largest_dataset_by_default(results):
    subtitle = charts.speedup_chart(results).axes[0].get_title(loc="left")
    assert "n = 100k" in subtitle
    assert "mean over k = 3, 5" in subtitle
    picked = charts.speedup_chart(results, where={"n": 10_000, "k": 3}).axes[0].get_title(loc="left")
    assert "n = 10k" in picked and "k = 3" in picked and "mean over" not in picked


# ----------------------------------------------------------------------------
# Input checks
# ----------------------------------------------------------------------------
def test_missing_columns_and_bad_filters_raise_value_error(results):
    with pytest.raises(ValueError, match="missing"):
        charts.execution_time_comparison(results.drop(columns="time"))
    with pytest.raises(ValueError, match="no such column"):
        charts.speedup_chart(results, where={"colour": "red"})
    with pytest.raises(ValueError, match="No rows match"):
        charts.speedup_chart(results, where={"n": 7})


def test_scalability_needs_two_dataset_sizes(results):
    with pytest.raises(ValueError, match="two different dataset sizes"):
        charts.scalability_chart(results, where={"n": 10_000})


def test_chart_without_an_n_column_still_draws(results):
    no_n = results[results["n"] == 100_000].drop(columns="n")
    assert_draws(charts.execution_time_comparison(no_n))
    assert_draws(charts.speedup_chart(no_n))


def test_log_axis_switches_on_for_a_wide_range_of_times(results):
    wide = results.copy()
    wide.loc[wide["n"] == 100_000, "time"] *= 1000
    assert charts.execution_time_comparison(wide).axes[0].get_yscale() == "log"
    assert charts.execution_time_comparison(results).axes[0].get_yscale() == "linear"
    assert charts.execution_time_comparison(results, log_y=True).axes[0].get_yscale() == "log"


# ----------------------------------------------------------------------------
# Colors: the entity keeps its color
# ----------------------------------------------------------------------------
def test_each_mode_has_one_fixed_color():
    T = charts.THEMES["light"]
    full = charts._mode_colors(T, ["sequential", "multiprocessing", "dask"])
    assert full == {"sequential": T["series"][0], "multiprocessing": T["series"][1], "dask": T["series"][2]}
    # filtering a series out must not repaint the others
    assert charts._mode_colors(T, ["dask"]) == {"dask": T["series"][2]}
    assert charts._mode_colors(T, ["multiprocessing", "dask"])["dask"] == full["dask"]
    # an unknown mode takes the next free slot, it never reuses one
    assert charts._mode_colors(T, ["sequential", "gpu"])["gpu"] == T["series"][3]


def test_fewer_workers_get_a_lighter_shade_of_the_same_hue():
    T = charts.THEMES["light"]
    colors = charts._config_colors(T, [("multiprocessing", 2), ("multiprocessing", 4), ("sequential", 1)])
    assert colors[("multiprocessing", 4)] == T["series"][1]       # most workers: the full hue
    assert colors[("multiprocessing", 2)] != T["series"][1]       # fewer workers: lighter
    assert colors[("sequential", 1)] == T["series"][0]


# ----------------------------------------------------------------------------
# Worker / task charts accept the different kinds of input
# ----------------------------------------------------------------------------
def test_worker_utilization_accepts_a_report_stats_or_a_plain_dict(load_reports):
    stats = stats_from_simulation(UNEVEN, 4, "static")
    for source in (load_reports[0], stats, {"a": 1.0, "b": 3.0}):
        assert_draws(charts.worker_utilization_chart(source))
    plain = charts.worker_utilization_chart({"a": 1.0, "b": 3.0})
    assert plain.axes[0].get_ylabel() == "Busy time (s)"
    assert "Imbalance ratio 1.50" in plain.axes[0].get_title(loc="left")
    with_wall = charts.worker_utilization_chart({"a": 1.0, "b": 3.0}, wall_time=4.0)
    assert "%" in with_wall.axes[0].get_ylabel()


def test_an_idle_worker_gets_its_own_empty_bar():
    stats = stats_from_simulation([1.0, 1.0, 1.0], 4, "dynamic")  # 3 tasks, 4 workers
    fig = charts.worker_utilization_chart(stats)
    assert len(fig.axes[0].patches) == 4
    assert sorted(p.get_height() for p in fig.axes[0].patches)[0] == 0.0


def test_task_distribution_accepts_stats_or_a_task_list():
    stats = stats_from_simulation(UNEVEN, 4, "dynamic")
    assert_draws(charts.task_distribution_chart(stats))
    assert_draws(charts.task_distribution_chart(stats["tasks"]))
    assert len(charts.task_distribution_chart(stats).axes) == 2
    with pytest.raises(ValueError):
        charts.task_distribution_chart({"tasks": []})


def test_memory_chart_has_two_forms():
    peaks = pd.DataFrame({"mode": ["sequential", "dask"], "memory_mb": [200.0, 500.0]})
    assert_draws(charts.memory_chart(peaks))
    timeline = pd.DataFrame({"time": [0, 1, 2, 0, 1, 2], "mode": ["sequential"] * 3 + ["dask"] * 3,
                             "memory_mb": [200, 205, 210, 400, 450, 500]})
    assert_draws(charts.memory_chart(timeline))
    assert_draws(charts.memory_chart(timeline.drop(columns="mode")))
    with pytest.raises(ValueError):
        charts.memory_chart(pd.DataFrame({"mode": ["dask"]}))


def test_load_balance_chart_accepts_reports_or_rows(load_reports):
    rows = [{"strategy": r.strategy, "wall_time": r.wall_time, "imbalance_ratio": r.imbalance_ratio}
            for r in load_reports]
    assert_draws(charts.load_balance_comparison_chart(load_reports))
    assert_draws(charts.load_balance_comparison_chart(rows))
    assert_draws(charts.load_balance_comparison_chart(rows[:1]))
    with pytest.raises(ValueError):
        charts.load_balance_comparison_chart([])


# ----------------------------------------------------------------------------
# standard_charts and saving
# ----------------------------------------------------------------------------
def test_standard_charts_skips_what_the_data_cannot_support(results):
    assert set(charts.standard_charts(results)) == {"execution_time", "speedup", "efficiency", "scalability"}
    one_size = results[results["n"] == 100_000]
    assert "scalability" not in charts.standard_charts(one_size)
    no_baseline = results[results["mode"] != "sequential"]
    assert set(charts.standard_charts(no_baseline)) == {"execution_time", "scalability"}
    with_memory = results.assign(memory_mb=100.0)
    assert "memory" in charts.standard_charts(with_memory)


def test_save_figure_writes_png_and_svg(tmp_path, results):
    fig = charts.speedup_chart(results)
    png = charts.save_figure(fig, tmp_path / "out" / "speedup.png", dpi=60)
    svg = charts.save_figure(fig, tmp_path / "out" / "speedup.svg")
    assert png.read_bytes().startswith(PNG_MAGIC)
    assert b"<svg" in svg.read_bytes()


def test_human_sizes():
    assert [charts._human(v) for v in (500, 10_000, 100_000, 1_500_000, 2_000_000_000)] == [
        "500", "10k", "100k", "1.5M", "2B"]

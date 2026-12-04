"""
Charts for the Results and Visualization Engine (Screen 5 and Screen 6).

Every function takes plain data (a pandas DataFrame of experiment results, or an
engine's `last_stats`) and returns a `matplotlib.figure.Figure`. Nothing here
imports Qt or pyplot, so the same function is used by

  * the GUI:      FigureCanvasQTAgg(fig)  (from matplotlib.backends.backend_qtagg)
  * the PDF/CSV:  visualization/reports.py
  * a quick look: save_figure(fig, "speedup.png")

Results DataFrame
-----------------
One row per experiment run. Required columns: mode ("sequential" |
"multiprocessing" | "dask"), workers, time (seconds). Optional columns: n (dataset
size), k, chunk_size, speedup, efficiency, memory_mb, ... This is the layout of
kmeans_results_scikit.csv. If `speedup` / `efficiency` are missing they are
computed from the sequential rows (add_speedup_efficiency).

When a chart needs one scenario (speedup, efficiency) and the DataFrame holds
several, it uses the largest `n` by default; pass `where={"n": 100_000, "k": 5}`
to pick another one. Columns that are not shown on an axis (for example `k`)
are averaged, and the subtitle of the chart says so.

The seven charts of the brief
-----------------------------
  execution_time_comparison   Execution Time Comparison
  speedup_chart               Speedup            (T_sequential / T_parallel)
  efficiency_chart            Efficiency         (speedup / workers * 100)
  scalability_chart           Scalability        (time vs dataset size)
  worker_utilization_chart    Worker Utilization
  memory_chart                Memory Consumption
  task_distribution_chart     Task Distribution

and one for the load-balancing study: load_balance_comparison_chart.

Look
----
Colors follow the validated data-viz palette: one fixed hue per execution mode
(Sequential = blue, Multi-Core = orange, Dask = aqua) in every chart, so a reader
learns the color once. Different worker counts of the same mode are lighter /
darker shades of that hue. Pass theme="dark" for a dark GUI. Every chart with two
or more series has a legend, and the same numbers are available as tables in the
PDF report, so no value depends on color alone.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator

from scheduling.load_balancer import IMBALANCE_THRESHOLD, worker_busy_times

# ----------------------------------------------------------------------------
# Palette (validated: see the data-viz skill's palette.md)
# ----------------------------------------------------------------------------
THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600",
                   "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05",
                   "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    },
}

MODE_ORDER = ("sequential", "multiprocessing", "dask")
MODE_LABELS = {
    "sequential": "Sequential",
    "multiprocessing": "Multi-Core",
    "dask": "Dask Distributed",
}
STRATEGY_LABELS = {"static": "Static", "dynamic": "Dynamic", "lpt": "LPT"}

SINGLE_SIZE = (8.0, 4.8)
DOUBLE_SIZE = (10.0, 4.6)


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def _require(df: pd.DataFrame, *columns: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"The results table is missing column(s): {', '.join(missing)}.")


def _filter(df: pd.DataFrame, where: Mapping[str, Any] | None) -> pd.DataFrame:
    for key, value in (where or {}).items():
        if key not in df.columns:
            raise ValueError(f"Cannot filter on {key!r}: there is no such column.")
        df = df[df[key] == value]
    if df.empty:
        raise ValueError(f"No rows match where={dict(where or {})}.")
    return df


def add_speedup_efficiency(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with `speedup` and `efficiency` columns.

    speedup    = T_sequential / T_parallel   (sequential time of the same n, k, chunk_size)
    efficiency = speedup / workers * 100
    Columns that already exist are kept as they are.
    """
    out = df.copy()
    if "speedup" not in out.columns:
        _require(out, "mode", "workers", "time")
        sequential = out[out["mode"] == "sequential"]
        if sequential.empty:
            raise ValueError("Speedup needs 'sequential' rows as the baseline (T_sequential).")
        scenario = [c for c in ("n", "k", "chunk_size", "scenario") if c in out.columns]
        if scenario:
            base = (sequential.groupby(scenario, as_index=False)["time"].mean()
                    .rename(columns={"time": "_t_sequential"}))
            out = out.merge(base, on=scenario, how="left")
        else:
            out["_t_sequential"] = sequential["time"].mean()
        out["speedup"] = out["_t_sequential"] / out["time"]
        out = out.drop(columns="_t_sequential")
    if "efficiency" not in out.columns:
        _require(out, "workers")
        out["efficiency"] = out["speedup"] / out["workers"] * 100.0
    return out


def _human(value: float) -> str:
    """10000 -> '10k', 1_000_000 -> '1M'."""
    v = float(value)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= limit:
            return f"{v / limit:g}{suffix}"
    return f"{v:g}"


def _scope_text(d: pd.DataFrame, where: Mapping[str, Any] | None) -> str:
    """Subtitle that says which scenario a chart shows and what was averaged."""
    parts: list[str] = []
    where = dict(where or {})
    if "n" in where:
        parts.append(f"n = {_human(where['n'])}")
    for key, value in where.items():
        if key != "n":
            parts.append(f"{key} = {value:g}" if isinstance(value, (int, float, np.number)) else f"{key} = {value}")
    for column in ("k", "chunk_size"):
        if column in d.columns and column not in where and d[column].nunique() > 1:
            values = ", ".join(_human(v) for v in sorted(d[column].unique()))
            parts.append(f"mean over {column} = {values}")
    return " · ".join(parts)


# ----------------------------------------------------------------------------
# Color helpers
# ----------------------------------------------------------------------------
def _theme(name: str) -> dict[str, Any]:
    if name not in THEMES:
        raise ValueError(f"Unknown theme {name!r}. Choose one of: {', '.join(THEMES)}.")
    return THEMES[name]


def _blend(color: str, other: str, amount: float) -> str:
    """Mix `color` toward `other` (0 = color, 1 = other)."""
    a = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    b = np.array([int(other[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    mixed = np.rint(a * (1 - amount) + b * amount).astype(int)
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def _mode_colors(T: dict[str, Any], modes: Sequence[str]) -> dict[str, str]:
    """One fixed hue per mode. Unknown modes take the next free slots, never a cycled one."""
    colors: dict[str, str] = {}
    extra = 0
    for mode in modes:
        if mode in MODE_ORDER:
            slot = MODE_ORDER.index(mode)
        else:
            slot = len(MODE_ORDER) + extra
            extra += 1
        colors[mode] = T["series"][slot] if slot < len(T["series"]) else T["ink2"]
    return colors


def _config_sort_key(config: tuple[str, int]) -> tuple:
    mode, workers = config
    index = MODE_ORDER.index(mode) if mode in MODE_ORDER else len(MODE_ORDER)
    return (index, "" if mode in MODE_ORDER else str(mode), workers)


def _config_colors(T: dict[str, Any], configs: Sequence[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """Hue = mode; fewer workers = lighter shade of that hue."""
    modes = []
    for mode, _ in configs:
        if mode not in modes:
            modes.append(mode)
    hue = _mode_colors(T, modes)
    colors: dict[tuple[str, int], str] = {}
    for mode in modes:
        variants = sorted((c for c in configs if c[0] == mode), key=_config_sort_key)
        for i, config in enumerate(variants):
            lighter = 0.4 * (len(variants) - 1 - i) / (len(variants) - 1) if len(variants) > 1 else 0.0
            colors[config] = _blend(hue[mode], T["surface"], lighter)
    return colors


def _config_label(mode: str, workers: int, sep: str = " · ") -> str:
    if mode == "sequential":
        return "Sequential"
    unit = "worker" if workers == 1 else "workers"
    return f"{MODE_LABELS.get(mode, mode)}{sep}{workers} {unit}"


def _configs_of(g: pd.DataFrame) -> list[tuple[str, int]]:
    pairs = {(str(m), int(w)) for m, w in zip(g["mode"], g["workers"])}
    return sorted(pairs, key=_config_sort_key)


# ----------------------------------------------------------------------------
# Figure helpers
# ----------------------------------------------------------------------------
def _new_figure(theme: str, title: str, panels: int = 1, size: tuple[float, float] | None = None):
    T = _theme(theme)
    fig = Figure(figsize=size or (SINGLE_SIZE if panels == 1 else DOUBLE_SIZE),
                 facecolor=T["surface"], layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=T["ink"])
    axes = list(fig.subplots(1, panels, squeeze=False)[0])
    for ax in axes:
        _style_axes(ax, T)
    return fig, axes, T


def _style_axes(ax, T: dict[str, Any], grid: str = "y") -> None:
    ax.set_facecolor(T["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(T["axis"])
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(axis="both", color=T["axis"], labelcolor=T["ink2"], labelsize=9, length=3)
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid, color=T["grid"], linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def _labels(ax, T, xlabel: str | None = None, ylabel: str | None = None) -> None:
    if xlabel:
        ax.set_xlabel(xlabel, color=T["ink2"], fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=T["ink2"], fontsize=9.5)


def _subtitle(ax, T, text: str) -> None:
    if text:
        ax.set_title(text, loc="left", fontsize=9, color=T["ink2"], pad=8)


def _legend(fig, ax, T) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if len(labels) >= 2:
        fig.legend(handles, labels, loc="outside lower center", ncols=min(len(labels), 3),
                   frameon=False, labelcolor=T["ink2"], fontsize=9)


def _annotate(ax, T, x: float, y: float, text: str) -> None:
    ax.annotate(text, (x, y), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=9, fontweight="bold", color=T["ink"])


def _plain_number(value: float, _pos=None) -> str:
    return f"{value:g}"


def _ordered_workers(keys: Sequence[Any]) -> list[Any]:
    real = [k for k in keys if not str(k).startswith("idle-")]
    idle = [k for k in keys if str(k).startswith("idle-")]
    try:
        real = sorted(real)
    except TypeError:
        real = sorted(real, key=str)
    return real + idle


# ----------------------------------------------------------------------------
# 1. Execution Time Comparison
# ----------------------------------------------------------------------------
def execution_time_comparison(df: pd.DataFrame, where: Mapping[str, Any] | None = None,
                              theme: str = "light", log_y: bool | None = None) -> Figure:
    """Grouped bars: execution time of every mode/worker setup, per dataset size.

    log_y=None switches to a log axis automatically when the times differ by more
    than 50x (10k vs 1M points), so the small runs stay readable.
    """
    _require(df, "mode", "workers", "time")
    d = _filter(df, where)
    has_n = "n" in d.columns
    d = d.assign(_group=d["n"] if has_n else 0)
    g = d.groupby(["mode", "workers", "_group"], as_index=False)["time"].mean()

    configs = _configs_of(g)
    groups = sorted(g["_group"].unique())
    if log_y is None:
        positive = g["time"][g["time"] > 0]
        log_y = bool(len(positive)) and positive.max() / positive.min() > 50

    fig, (ax,), T = _new_figure(theme, "Execution Time Comparison")
    colors = _config_colors(T, configs)
    width = 0.8 / len(configs)
    base = np.arange(len(groups))
    for i, config in enumerate(configs):
        mode, workers = config
        heights = []
        for group in groups:
            row = g[(g["mode"] == mode) & (g["workers"] == workers) & (g["_group"] == group)]
            heights.append(float(row["time"].iloc[0]) if len(row) else np.nan)
        ax.bar(base + (i - (len(configs) - 1) / 2) * width, heights, width,
               color=colors[config], edgecolor=T["surface"], linewidth=1.5,
               label=_config_label(mode, workers))

    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(bottom=g["time"][g["time"] > 0].min() * 0.6)
        ax.yaxis.set_major_formatter(FuncFormatter(_plain_number))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(base, [_human(v) if has_n else "all runs" for v in groups])
    _labels(ax, T, "Dataset size (points)" if has_n else None,
            "Mean execution time (s, log scale)" if log_y else "Mean execution time (s)")
    _subtitle(ax, T, _scope_text(d, where))
    _legend(fig, ax, T)
    return fig


# ----------------------------------------------------------------------------
# 2 + 3. Speedup and Efficiency
# ----------------------------------------------------------------------------
def _scaling_chart(df, where, theme, *, metric, title, ylabel, ideal, ideal_label, fmt,
                   baseline: float | None = None, baseline_label: str = "") -> Figure:
    d = add_speedup_efficiency(df)
    d = d[d["mode"] != "sequential"].dropna(subset=[metric])
    if d.empty:
        raise ValueError("This chart needs at least one non-sequential run with a sequential baseline.")
    where = dict(where or {})
    if "n" in d.columns and "n" not in where:
        where["n"] = d["n"].max()
    d = _filter(d, where)
    g = d.groupby(["mode", "workers"], as_index=False)[metric].mean()

    workers = sorted(int(w) for w in g["workers"].unique())
    modes = [m for m in MODE_ORDER if m in set(g["mode"])] + sorted(set(g["mode"]) - set(MODE_ORDER))

    fig, (ax,), T = _new_figure(theme, title)
    colors = _mode_colors(T, modes)

    lo, hi = (workers[0], workers[-1]) if workers[0] != workers[-1] else (workers[0] - 0.5, workers[0] + 0.5)
    ax.plot([lo, hi], [ideal(lo), ideal(hi)], color=T["ink2"], linewidth=1.2,
            linestyle=(0, (4, 3)), label=ideal_label)
    if baseline is not None:  # a solid reference: below this line the run is slower than sequential
        ax.axhline(baseline, color=T["axis"], linewidth=1.4, zorder=1)
        ax.text(lo - 0.35, baseline, baseline_label, color=T["ink2"], fontsize=9,
                ha="left", va="bottom")
    for mode in modes:
        sub = g[g["mode"] == mode].sort_values("workers")
        ax.plot(sub["workers"], sub[metric], color=colors[mode], linewidth=2.0, marker="o",
                markersize=7, markeredgecolor=T["surface"], markeredgewidth=1.5,
                label=MODE_LABELS.get(mode, mode))

    best = g.loc[g[metric].idxmax()]
    _annotate(ax, T, float(best["workers"]), float(best[metric]), fmt(float(best[metric])))

    top = max(float(g[metric].max()), ideal(hi)) * 1.12
    ax.set_ylim(0, top)
    ax.set_xticks(workers)
    ax.set_xlim(lo - 0.4, hi + 0.4)
    ax.xaxis.set_minor_locator(NullLocator())
    _labels(ax, T, "Number of workers", ylabel)
    _subtitle(ax, T, _scope_text(d, where))
    _legend(fig, ax, T)
    return fig


def speedup_chart(df: pd.DataFrame, where: Mapping[str, Any] | None = None,
                  theme: str = "light") -> Figure:
    """Speedup = T_sequential / T_parallel against the number of workers.

    The dashed line is the ideal (linear) speedup: with 4 workers, 4x."""
    return _scaling_chart(df, where, theme, metric="speedup", title="Speedup",
                          ylabel="Speedup (x faster than sequential)",
                          ideal=lambda w: float(w), ideal_label="Ideal (linear)",
                          fmt=lambda v: f"{v:.2f}×",
                          baseline=1.0, baseline_label="sequential = 1×")


def efficiency_chart(df: pd.DataFrame, where: Mapping[str, Any] | None = None,
                     theme: str = "light") -> Figure:
    """Parallel efficiency = speedup / workers * 100. 100% means every worker is fully used."""
    return _scaling_chart(df, where, theme, metric="efficiency", title="Parallel Efficiency",
                          ylabel="Efficiency (%)",
                          ideal=lambda w: 100.0, ideal_label="Ideal (100%)",
                          fmt=lambda v: f"{v:.0f}%")


# ----------------------------------------------------------------------------
# 4. Scalability
# ----------------------------------------------------------------------------
def scalability_chart(df: pd.DataFrame, where: Mapping[str, Any] | None = None,
                      theme: str = "light") -> Figure:
    """Execution time against dataset size (log-log), one line per mode/worker setup.

    A line that rises slower than the sequential one is a setup that scales."""
    _require(df, "mode", "workers", "time", "n")
    d = _filter(df, where)
    sizes = sorted(d["n"].unique())
    if len(sizes) < 2:
        raise ValueError("Scalability needs at least two different dataset sizes (column n).")
    g = d.groupby(["mode", "workers", "n"], as_index=False)["time"].mean()
    configs = _configs_of(g)

    fig, (ax,), T = _new_figure(theme, "Scalability")
    colors = _config_colors(T, configs)
    for config in configs:
        mode, workers = config
        sub = g[(g["mode"] == mode) & (g["workers"] == workers)].sort_values("n")
        ax.plot(sub["n"], sub["time"], color=colors[config], linewidth=2.0, marker="o",
                markersize=7, markeredgecolor=T["surface"], markeredgewidth=1.5,
                label=_config_label(mode, workers))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: _human(v)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(_plain_number))
    ax.yaxis.set_minor_formatter(NullFormatter())
    _labels(ax, T, "Dataset size (points, log scale)", "Mean execution time (s, log scale)")
    _subtitle(ax, T, _scope_text(d, where))
    _legend(fig, ax, T)
    return fig


# ----------------------------------------------------------------------------
# 5. Worker Utilization
# ----------------------------------------------------------------------------
def _busy_and_wall(source: Any, wall_time: float | None) -> tuple[dict[Any, float], float | None]:
    """Accepts a LoadReport, an engine's last_stats, or a {worker: busy seconds} dict."""
    if hasattr(source, "busy"):
        return dict(source.busy), wall_time or getattr(source, "wall_time", None)
    if isinstance(source, Mapping) and "tasks" in source:
        return worker_busy_times(source), wall_time or source.get("wall_time")
    if isinstance(source, Mapping):
        return {k: float(v) for k, v in source.items()}, wall_time
    raise TypeError("Expected a LoadReport, an engine's last_stats dict, or a {worker: seconds} dict.")


def worker_utilization_chart(source: Any, wall_time: float | None = None, theme: str = "light",
                             title: str = "Worker Utilization") -> Figure:
    """How busy every worker was in one run.

    `source` is a LoadReport, `engine.last_stats`, or {worker: busy seconds}. With the
    wall time known the bars show % of the run spent computing; otherwise seconds.
    A worker that received no task shows as an empty bar: that is idle capacity."""
    busy, wall = _busy_and_wall(source, wall_time)
    if not busy:
        raise ValueError("No worker data to draw.")
    keys = _ordered_workers(list(busy))
    use_percent = bool(wall) and wall > 0
    values = [busy[k] / wall * 100.0 if use_percent else busy[k] for k in keys]
    unit = "%" if use_percent else " s"
    ratio = (max(busy.values()) / (sum(busy.values()) / len(busy))) if sum(busy.values()) > 0 else 1.0

    fig, (ax,), T = _new_figure(theme, title)
    ax.bar(range(len(keys)), values, 0.6, color=T["series"][0], edgecolor=T["surface"], linewidth=1.5)
    mean = float(np.mean(values))
    ax.axhline(mean, color=T["ink2"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(len(keys) - 0.5, mean, f" mean {mean:.1f}{unit}", color=T["ink2"], fontsize=9,
            va="bottom", ha="right")
    top = int(np.argmax(values))
    _annotate(ax, T, top, values[top], f"{values[top]:.1f}{unit}")

    ax.set_xticks(range(len(keys)), [f"Worker {i + 1}" for i in range(len(keys))])
    ax.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1)
    _labels(ax, T, None, "Share of the run spent computing (%)" if use_percent else "Busy time (s)")
    verdict = "balanced" if ratio <= IMBALANCE_THRESHOLD else "imbalanced"
    _subtitle(ax, T, f"Imbalance ratio {ratio:.2f} (max / mean) · {verdict}")
    return fig


# ----------------------------------------------------------------------------
# 6. Memory Consumption
# ----------------------------------------------------------------------------
def memory_chart(df: pd.DataFrame, theme: str = "light") -> Figure:
    """Memory use, from the Monitoring engine's samples.

    * columns time (s), memory_mb [, mode]  -> a line per mode over time
    * columns mode, memory_mb [, workers]   -> the peak memory of every setup (bars)
    """
    _require(df, "memory_mb")
    fig, (ax,), T = _new_figure(theme, "Memory Consumption")

    if "time" in df.columns:
        modes = ([m for m in MODE_ORDER if m in set(df["mode"])] + sorted(set(df["mode"]) - set(MODE_ORDER))
                 if "mode" in df.columns else [None])
        colors = _mode_colors(T, [m for m in modes if m is not None])
        for mode in modes:
            sub = (df if mode is None else df[df["mode"] == mode]).sort_values("time")
            ax.plot(sub["time"], sub["memory_mb"], linewidth=2.0,
                    color=colors.get(mode, T["series"][0]),
                    label=MODE_LABELS.get(mode, mode) if mode is not None else None)
        _labels(ax, T, "Time since start (s)", "Memory in use (MB)")
        ax.set_ylim(bottom=0)
        _subtitle(ax, T, "sampled while the experiment ran")
        _legend(fig, ax, T)
        return fig

    _require(df, "mode")
    keys = ["mode"] + (["workers"] if "workers" in df.columns else [])
    peak = df.groupby(keys, as_index=False)["memory_mb"].max()
    if "workers" not in peak.columns:
        peak["workers"] = 1
    configs = _configs_of(peak)
    colors = _config_colors(T, configs)
    values = []
    for mode, workers in configs:
        row = peak[(peak["mode"] == mode) & (peak["workers"] == workers)]
        values.append(float(row["memory_mb"].iloc[0]))
    ax.bar(range(len(configs)), values, 0.6, color=[colors[c] for c in configs],
           edgecolor=T["surface"], linewidth=1.5)
    top = int(np.argmax(values))
    _annotate(ax, T, top, values[top], f"{values[top]:.0f} MB")
    ax.set_xticks(range(len(configs)),
                  [_config_label(m, w, "\n") if "workers" in df.columns else MODE_LABELS.get(m, m)
                   for m, w in configs])
    ax.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1)
    _labels(ax, T, None, "Peak memory (MB)")
    return fig


# ----------------------------------------------------------------------------
# 7. Task Distribution
# ----------------------------------------------------------------------------
def task_distribution_chart(stats: Mapping[str, Any] | Sequence[Mapping[str, Any]],
                            theme: str = "light", title: str = "Task Distribution") -> Figure:
    """How the tasks of one run were spread over the workers.

    `stats` is `engine.last_stats` (or just its "tasks" list). Left: tasks per
    worker. Right: how long the tasks took; a wide spread is what makes dynamic
    scheduling and load balancing worthwhile."""
    from scheduling.load_balancer import tasks_per_worker

    if isinstance(stats, Mapping):
        records = list(stats.get("tasks", []))
        wrapped = dict(stats)
    else:
        records = list(stats)
        wrapped = {"tasks": records}
    if not records:
        raise ValueError("No tasks to draw.")
    counts = tasks_per_worker(wrapped)
    keys = _ordered_workers(list(counts))
    seconds = [float(r.get("seconds", 0.0)) for r in records if r.get("worker") is not None]

    fig, (left, right), T = _new_figure(theme, title, panels=2)
    left.bar(range(len(keys)), [counts[k] for k in keys], 0.6, color=T["series"][0],
             edgecolor=T["surface"], linewidth=1.5)
    left.set_xticks(range(len(keys)), [f"Worker {i + 1}" for i in range(len(keys))])
    _labels(left, T, None, "Tasks run")
    left.set_title("Tasks per worker", loc="left", fontsize=10, color=T["ink"], pad=8)

    bins = int(min(20, max(5, round(np.sqrt(max(len(seconds), 1))))))
    right.hist(seconds, bins=bins, color=T["series"][0], edgecolor=T["surface"], linewidth=1.5)
    _labels(right, T, "Task time (s)", "Tasks")
    right.set_title("How long tasks took", loc="left", fontsize=10, color=T["ink"], pad=8)
    return fig


# ----------------------------------------------------------------------------
# Load balancing: before / after
# ----------------------------------------------------------------------------
def _field(row: Any, key: str) -> Any:
    return getattr(row, key) if hasattr(row, key) else row[key]


def load_balance_comparison_chart(reports: Sequence[Any], theme: str = "light") -> Figure:
    """Strategies side by side: total time (left) and imbalance ratio (right).

    `reports` is the list returned by scheduling.load_balancer.compare_strategies
    (or dicts with strategy / wall_time / imbalance_ratio). The first one is the
    "before" case and is drawn in gray; the others are the improvements."""
    rows = [(str(_field(r, "strategy")), float(_field(r, "wall_time")),
             float(_field(r, "imbalance_ratio"))) for r in reports]
    if not rows:
        raise ValueError("No load-balancing reports to draw.")

    fig, (left, right), T = _new_figure(theme, "Load Balancing: Before and After", panels=2)
    before_color = _blend(T["ink2"], T["surface"], 0.35)
    colors = [before_color if i == 0 and len(rows) > 1 else T["series"][0] for i in range(len(rows))]
    names = [STRATEGY_LABELS.get(s, s) + ("\n(before)" if i == 0 and len(rows) > 1 else "")
             for i, (s, _w, _r) in enumerate(rows)]

    for ax, index, ylabel, text in (
        (left, 1, "Execution time (s)", lambda v: f"{v:.2f} s"),
        (right, 2, "Imbalance ratio (max / mean)", lambda v: f"{v:.2f}"),
    ):
        values = [row[index] for row in rows]
        ax.bar(range(len(rows)), values, 0.55, color=colors, edgecolor=T["surface"],
               linewidth=1.5, zorder=2)
        if len(rows) <= 4:
            for i, value in enumerate(values):
                _annotate(ax, T, i, value, text(value))
        ax.set_xticks(range(len(rows)), names)
        ax.set_ylim(0, max(values) * 1.2 if max(values) > 0 else 1)
        _labels(ax, T, None, ylabel)
    right.axhline(1.0, color=T["ink2"], linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    left.set_title("Total execution time", loc="left", fontsize=10, color=T["ink"], pad=8)
    right.set_title("Workload imbalance (dashed line = 1.0, perfect)", loc="left", fontsize=10,
                    color=T["ink"], pad=8)
    return fig


# ----------------------------------------------------------------------------
# Convenience: everything at once, and saving
# ----------------------------------------------------------------------------
def standard_charts(df: pd.DataFrame, theme: str = "light",
                    where: Mapping[str, Any] | None = None) -> dict[str, Figure]:
    """Every chart that the results table has enough data for, keyed by name.

    Charts whose prerequisite is missing (no sequential baseline for speedup, a
    single dataset size for scalability, no memory column, ...) are left out."""
    figures: dict[str, Figure] = {}
    builders = (
        ("execution_time", lambda: execution_time_comparison(df, where, theme)),
        ("speedup", lambda: speedup_chart(df, where, theme)),
        ("efficiency", lambda: efficiency_chart(df, where, theme)),
        ("scalability", lambda: scalability_chart(df, where, theme)),
        ("memory", lambda: memory_chart(df, theme)),
    )
    for name, build in builders:
        try:
            figures[name] = build()
        except ValueError:
            continue
    return figures


def figure_to_png(fig: Figure, dpi: int = 150) -> bytes:
    """The figure as PNG bytes (used to embed charts in the PDF report)."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    return buffer.getvalue()


def save_figure(fig: Figure, path: str | Path, dpi: int = 150) -> Path:
    """Save a chart as PNG / SVG / PDF (chosen by the file extension)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    return path

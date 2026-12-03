"""
Load balancing (Section 4.2 of the project brief).

The brief asks for four things, and each one has a function here:

  1. Measure the execution time of every worker      -> worker_busy_times()
  2. Decide whether there is a workload imbalance    -> analyze()  (LoadReport)
  3. Apply a load-balancing strategy                 -> balanced_map()
  4. Compare before and after                        -> compare_strategies(), improvement()

Everything works on the `last_stats` dict that every engine fills after map()
(see execution/base.py), so it is the same code for Sequential, Multiprocessing
and Dask. This module does NOT import Dask.

Quick use
---------
    from core.factory import make_engine
    from scheduling.load_balancer import analyze, balanced_map, compare_strategies

    with make_engine("multiprocessing", workers=4, scheduling="static") as engine:
        engine.map(task_fn, chunks)
        report = analyze(engine.last_stats)          # is it imbalanced?
        print(report.describe())

        # run again with a strategy (restores engine.scheduling afterwards)
        results = balanced_map(engine, task_fn, chunks, strategy="lpt")

        # or run every strategy and compare them (the "before / after" table)
        reports = compare_strategies(engine, task_fn, chunks)

Strategies
----------
  "static"   tasks are cut into one fixed block per worker before running
             (the "before" case).
  "dynamic"  a free worker takes the next task.
  "lpt"      dynamic + the longest tasks are submitted first (Longest Processing
             Time first). This is the classic way to shrink the finishing-time
             gap between workers when the task durations are uneven.

How the imbalance is measured
-----------------------------
  imbalance_ratio     = max(busy) / mean(busy)      1.0 = perfect, 2.0 = the
                        slowest worker works twice as long as the average one.
  balance_efficiency  = mean(busy) / max(busy)      1.0 = perfect (this is
                        1 / imbalance_ratio, shown as a percentage in the GUI).
  cv                  = std(busy) / mean(busy)      0 = perfect.
  A run is flagged as imbalanced when imbalance_ratio > IMBALANCE_THRESHOLD.

`busy` of a worker is the sum of the in-task times of the tasks it ran. Workers
that received no task at all count as busy = 0 (they were idle the whole time).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from execution.base import TaskError

#: A run with max/mean busy time above this value is reported as imbalanced.
IMBALANCE_THRESHOLD = 1.25

STRATEGIES = ("static", "dynamic", "lpt")


# ----------------------------------------------------------------------------
# 1. Measuring
# ----------------------------------------------------------------------------
def worker_busy_times(stats: Mapping[str, Any]) -> dict[Any, float]:
    """Seconds of task work done by every worker in one map() call.

    Keys are the worker ids found in `stats["tasks"]` (a pid for the
    multiprocessing engine, an address for Dask). Workers that never got a task
    are added as "idle-1", "idle-2", ... with 0 seconds, so a worker that sat
    idle the whole run shows up as the imbalance it is.
    """
    busy: dict[Any, float] = {}
    for record in stats.get("tasks", []):
        worker = record.get("worker")
        if worker is None:  # a failed Dask task has no worker
            continue
        busy[worker] = busy.get(worker, 0.0) + float(record.get("seconds", 0.0))

    expected = int(stats.get("workers") or len(busy))
    number = 0
    while len(busy) < expected:
        number += 1
        busy[f"idle-{number}"] = 0.0
    return busy


def tasks_per_worker(stats: Mapping[str, Any]) -> dict[Any, int]:
    """Number of tasks every worker ran (idle workers appear with 0)."""
    counts: dict[Any, int] = {}
    for record in stats.get("tasks", []):
        worker = record.get("worker")
        if worker is None:
            continue
        counts[worker] = counts.get(worker, 0) + 1

    expected = int(stats.get("workers") or len(counts))
    number = 0
    while len(counts) < expected:
        number += 1
        counts[f"idle-{number}"] = 0
    return counts


def imbalance_ratio(busy_values: Sequence[float]) -> float:
    """max / mean of the busy times. 1.0 means perfectly balanced."""
    values = [float(v) for v in busy_values]
    if not values:
        return 1.0
    mean = sum(values) / len(values)
    if mean <= 0:
        return 1.0
    return max(values) / mean


def coefficient_of_variation(busy_values: Sequence[float]) -> float:
    """std / mean of the busy times (population std). 0 means perfectly balanced."""
    values = np.asarray(list(busy_values), dtype=float)
    if values.size == 0 or values.mean() <= 0:
        return 0.0
    return float(values.std() / values.mean())


# ----------------------------------------------------------------------------
# 2. Detecting
# ----------------------------------------------------------------------------
@dataclass
class LoadReport:
    """Everything the GUI and the charts need to know about one run's balance."""

    n_workers: int
    wall_time: float
    busy: dict[Any, float]
    tasks: dict[Any, int]
    imbalance_ratio: float
    cv: float
    balance_efficiency: float          # mean busy / max busy, 0..1
    mean_utilization: float | None     # mean busy / wall time, 0..1 (None if wall time unknown)
    slowest_worker: Any
    fastest_worker: Any
    threshold: float
    imbalanced: bool
    tasks_failed: int = 0
    strategy: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def describe(self) -> str:
        """One readable paragraph, ready to show in the GUI."""
        parts = [
            f"{self.n_workers} worker(s)",
            f"wall time {self.wall_time:.3f} s",
            f"imbalance ratio {self.imbalance_ratio:.2f} (max/mean)",
            f"balance efficiency {self.balance_efficiency * 100:.0f}%",
        ]
        if self.mean_utilization is not None:
            parts.append(f"mean utilization {self.mean_utilization * 100:.0f}%")
        if self.strategy:
            parts.insert(0, f"[{self.strategy}]")
        verdict = "IMBALANCED" if self.imbalanced else "balanced"
        return " | ".join(parts) + f" -> {verdict}. " + recommendation(self)


def analyze(
    stats: Mapping[str, Any],
    threshold: float = IMBALANCE_THRESHOLD,
    strategy: str | None = None,
) -> LoadReport:
    """Measure the balance of one finished map() call (engine.last_stats)."""
    busy = worker_busy_times(stats)
    counts = tasks_per_worker(stats)
    values = list(busy.values())

    ratio = imbalance_ratio(values)
    wall = float(stats.get("wall_time", 0.0) or 0.0)
    mean_busy = (sum(values) / len(values)) if values else 0.0
    utilization = (mean_busy / wall) if wall > 0 and values else None

    slowest = max(busy, key=busy.get) if busy else None
    fastest = min(busy, key=busy.get) if busy else None

    notes: list[str] = []
    idle = [w for w, c in counts.items() if c == 0]
    if idle:
        notes.append(f"{len(idle)} worker(s) received no task.")

    return LoadReport(
        n_workers=len(values),
        wall_time=wall,
        busy=busy,
        tasks=counts,
        imbalance_ratio=ratio,
        cv=coefficient_of_variation(values),
        balance_efficiency=(1.0 / ratio) if ratio > 0 else 1.0,
        mean_utilization=utilization,
        slowest_worker=slowest,
        fastest_worker=fastest,
        threshold=threshold,
        imbalanced=len(values) > 1 and ratio > threshold,
        tasks_failed=int(stats.get("tasks_failed", 0) or 0),
        strategy=strategy or stats.get("strategy"),
        notes=notes,
    )


def recommendation(report: LoadReport) -> str:
    """A short sentence about what to do next (shown next to the report)."""
    extra = (" " + " ".join(report.notes)) if report.notes else ""
    if report.n_workers <= 1:
        return "Only one worker: nothing to balance." + extra
    if not report.imbalanced:
        return (
            f"Workload is balanced (ratio {report.imbalance_ratio:.2f} <= "
            f"{report.threshold:.2f})." + extra
        )
    if report.strategy == "static":
        return (
            "Static blocks give some workers more work than others. "
            "Switch to dynamic scheduling or LPT ordering." + extra
        )
    if report.strategy == "dynamic":
        return (
            "Still imbalanced: a few tasks are much longer than the rest. "
            "Submit the longest tasks first (LPT) or use smaller chunks." + extra
        )
    if report.strategy == "lpt":
        return (
            "Still imbalanced after LPT: single tasks are too large to split "
            "evenly. Use a smaller chunk size so no task dominates." + extra
        )
    return (
        "Try dynamic scheduling, LPT ordering, or a smaller chunk size." + extra
    )


# ----------------------------------------------------------------------------
# 3. Strategies
# ----------------------------------------------------------------------------
def lpt_order(costs: Sequence[float]) -> list[int]:
    """Task indices from the most expensive to the cheapest (stable on ties)."""
    return sorted(range(len(costs)), key=lambda i: (-float(costs[i]), i))


def estimate_costs(
    chunks: Sequence[Any],
    costs: Sequence[float] | Callable[[Any], float] | None = None,
    previous_stats: Mapping[str, Any] | None = None,
) -> list[float]:
    """Relative cost of every chunk, used to order tasks for LPT.

    Priority:
      1. `costs`: a list with one number per chunk, or a function chunk -> number;
      2. `previous_stats`: the measured per-task seconds of an earlier run over
         the same chunks (same number of tasks);
      3. the size of each chunk (len), or 1.0 for chunks without a length.
    """
    n = len(chunks)
    if costs is not None:
        if callable(costs):
            return [float(costs(chunk)) for chunk in chunks]
        values = [float(c) for c in costs]
        if len(values) != n:
            raise ValueError(f"costs has {len(values)} values but there are {n} chunks.")
        return values

    if previous_stats:
        by_index = {
            rec["index"]: float(rec.get("seconds", 0.0))
            for rec in previous_stats.get("tasks", [])
            if "index" in rec
        }
        if len(by_index) == n and set(by_index) == set(range(n)):
            return [by_index[i] for i in range(n)]

    try:
        return [float(len(chunk)) for chunk in chunks]
    except TypeError:
        return [1.0] * n


def _restore_stats(engine: Any, order: Sequence[int], strategy: str) -> None:
    """Make engine.last_stats talk about the ORIGINAL chunk positions again."""
    stats = getattr(engine, "last_stats", None)
    if not stats:
        return
    tasks = [dict(rec, index=order[rec["index"]]) if "index" in rec else dict(rec)
             for rec in stats.get("tasks", [])]
    tasks.sort(key=lambda rec: rec.get("index", 0))
    stats["tasks"] = tasks
    stats["strategy"] = strategy


def balanced_map(
    engine: Any,
    fn: Callable[..., Any],
    chunks: Sequence[Any],
    *,
    strategy: str = "lpt",
    costs: Sequence[float] | Callable[[Any], float] | None = None,
    **shared: Any,
) -> list[Any]:
    """engine.map(fn, chunks, **shared) with a load-balancing strategy.

    The result is identical to a plain engine.map(): same values, same order as
    `chunks`. Only the way tasks are handed to workers changes. Afterwards
    engine.last_stats refers to the original chunk positions and has a
    "strategy" key, and engine.scheduling is back to what it was before.

    `strategy` and `costs` are keyword-only; do not use those names as `shared`
    arguments of the task function.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose one of: {', '.join(STRATEGIES)}.")

    chunks = list(chunks)
    n = len(chunks)
    order = list(range(n))
    if strategy == "lpt":
        order = lpt_order(estimate_costs(chunks, costs, getattr(engine, "last_stats", None)))

    scheduling_before = getattr(engine, "scheduling", None)
    has_scheduling = hasattr(engine, "scheduling")
    try:
        if has_scheduling:
            engine.scheduling = "static" if strategy == "static" else "dynamic"
        try:
            ordered_results = engine.map(fn, [chunks[i] for i in order], **shared)
        except TaskError as err:
            _restore_stats(engine, order, strategy)
            partial: list[Any] = [None] * n
            for position, value in enumerate(err.partial_results):
                partial[order[position]] = value
            failures = sorted((order[i], message) for i, message in err.failures)
            raise TaskError(failures, partial) from None
    finally:
        if has_scheduling:
            engine.scheduling = scheduling_before

    results: list[Any] = [None] * n
    for position, value in enumerate(ordered_results):
        results[order[position]] = value
    _restore_stats(engine, order, strategy)
    return results


# ----------------------------------------------------------------------------
# 4. Comparing (before / after)
# ----------------------------------------------------------------------------
def compare_strategies(
    engine: Any,
    fn: Callable[..., Any],
    chunks: Sequence[Any],
    *,
    strategies: Sequence[str] = STRATEGIES,
    costs: Sequence[float] | Callable[[Any], float] | None = None,
    warmup: bool = True,
    threshold: float = IMBALANCE_THRESHOLD,
    **shared: Any,
) -> list[LoadReport]:
    """Run the same work once per strategy and return one LoadReport for each.

    The first report is normally "static" = the "before" picture; the others are
    the "after". `warmup=True` first runs a few tasks so the process pool / Dask
    cluster is already started and its start-up time is not charged to the first
    strategy. When `costs` is None, "lpt" uses the task times measured by the
    run just before it.
    """
    chunks = list(chunks)
    if warmup and chunks:
        size = max(1, int(getattr(engine, "workers", 1) or 1))
        balanced_map(engine, fn, chunks[:size], strategy="dynamic", **shared)

    reports: list[LoadReport] = []
    for strategy in strategies:
        balanced_map(engine, fn, chunks, strategy=strategy, costs=costs, **shared)
        reports.append(analyze(engine.last_stats, threshold=threshold, strategy=strategy))
    return reports


def improvement(before: LoadReport, after: LoadReport) -> dict[str, float]:
    """How much `after` improved on `before` (positive numbers are better)."""
    def pct(old: float, new: float) -> float:
        return 0.0 if old <= 0 else (old - new) / old * 100.0

    return {
        "wall_time_before": before.wall_time,
        "wall_time_after": after.wall_time,
        "time_saved_pct": pct(before.wall_time, after.wall_time),
        "speedup_vs_before": (before.wall_time / after.wall_time) if after.wall_time > 0 else math.inf,
        "imbalance_before": before.imbalance_ratio,
        "imbalance_after": after.imbalance_ratio,
        "imbalance_reduction_pct": pct(before.imbalance_ratio, after.imbalance_ratio),
    }


def comparison_table(reports: Sequence[LoadReport]):
    """The reports as a pandas DataFrame (one row per strategy)."""
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "strategy": r.strategy,
                "workers": r.n_workers,
                "wall_time": r.wall_time,
                "imbalance_ratio": r.imbalance_ratio,
                "balance_efficiency": r.balance_efficiency,
                "cv": r.cv,
                "mean_utilization": r.mean_utilization,
                "imbalanced": r.imbalanced,
            }
            for r in reports
        ]
    )


# ----------------------------------------------------------------------------
# Simulation: the same strategies on paper, no processes needed
# ----------------------------------------------------------------------------
def simulate(durations: Sequence[float], workers: int, strategy: str = "dynamic") -> dict[str, Any]:
    """Predict how a strategy spreads known task durations over `workers`.

    Deterministic and instant, so it is used for tests, for explaining the
    strategies, and for "what would happen" charts without running anything.

      static   contiguous blocks of tasks, one block per worker (like the engines)
      dynamic  tasks in the given order; each goes to the worker that frees up first
      lpt      the same, with the longest tasks first

    Returns {"makespan", "busy" (list per worker), "assignment" (worker per task)}.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose one of: {', '.join(STRATEGIES)}.")
    if int(workers) != workers or workers < 1:
        raise ValueError("workers must be a positive integer.")

    durations = [float(d) for d in durations]
    n = len(durations)
    busy = [0.0] * workers
    assignment = [0] * n

    if strategy == "static":
        for worker, block in enumerate(np.array_split(np.arange(n), workers)):
            for i in block:
                busy[worker] += durations[int(i)]
                assignment[int(i)] = worker
    else:
        order = lpt_order(durations) if strategy == "lpt" else list(range(n))
        free_at = [(0.0, w) for w in range(workers)]
        heapq.heapify(free_at)
        for i in order:
            time_free, worker = heapq.heappop(free_at)
            busy[worker] += durations[i]
            assignment[i] = worker
            heapq.heappush(free_at, (time_free + durations[i], worker))

    return {"makespan": max(busy) if busy else 0.0, "busy": busy, "assignment": assignment}


# ----------------------------------------------------------------------------
# Demo: python -m scheduling.load_balancer
# ----------------------------------------------------------------------------
def sleep_task(duration: float) -> float:
    """Demo task: sleeps `duration` seconds (a stand-in for an uneven workload)."""
    import time

    time.sleep(duration)
    return duration


if __name__ == "__main__":  # required on Windows (multiprocessing uses spawn)
    from execution.multiprocessing_engine import MultiprocessingEngine

    # Uneven tasks: the first 10 are heavy, the other 30 are light.
    work = [0.4] * 10 + [0.05] * 30
    print(f"{len(work)} tasks, total work {sum(work):.2f} s, 4 workers")
    print("Predicted makespan:",
          {s: round(simulate(work, 4, s)["makespan"], 2) for s in STRATEGIES})

    with MultiprocessingEngine(workers=4) as engine:
        reports = compare_strategies(engine, sleep_task, work)

    for report in reports:
        print(report.describe())
    print(comparison_table(reports).to_string(index=False))
    gain = improvement(reports[0], reports[-1])
    print(f"static -> {reports[-1].strategy}: {gain['time_saved_pct']:.0f}% less time, "
          f"imbalance {gain['imbalance_before']:.2f} -> {gain['imbalance_after']:.2f}")

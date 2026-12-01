"""
One place that turns a mode name into an engine.

    from core.factory import make_engine

    with make_engine("dask", workers=4, scheduling="static") as engine:
        partials = engine.map(task_fn, chunks, centers=centers)

Algorithms and the GUI call make_engine(...) and never import a concrete engine,
so the same algorithm code runs in all three modes.
"""

from __future__ import annotations

from typing import Any

from execution.base import Engine

MODES = ("sequential", "multiprocessing", "dask")
SCHEDULING = ("dynamic", "static")


def make_engine(
    mode: str,
    workers: int | None = None,
    scheduling: str = "dynamic",
    **options: Any,
) -> Engine:
    """Create the engine for `mode`.

    mode        "sequential" | "multiprocessing" | "dask" (case does not matter)
    workers     number of workers. Ignored by "sequential" (always 1).
                Default: CPU count for multiprocessing, 4 for dask.
    scheduling  "dynamic" (a free worker takes the next task) or "static"
                (tasks are split into one block per worker before running).
                Ignored by "sequential".
    options     extra engine options, e.g. threads_per_worker=1 for dask.

    The engine is returned ready to use. Close it with `with` or engine.close().
    """
    key = str(mode).strip().lower()
    if key not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Choose one of: {', '.join(MODES)}.")
    if scheduling not in SCHEDULING:
        raise ValueError(f"Unknown scheduling {scheduling!r}. Choose one of: {', '.join(SCHEDULING)}.")
    if workers is not None and (int(workers) != workers or workers < 1):
        raise ValueError("workers must be a positive integer.")

    if key == "sequential":
        from execution.sequential import SequentialEngine
        return SequentialEngine()

    if key == "multiprocessing":
        from execution.multiprocessing_engine import MultiprocessingEngine
        return MultiprocessingEngine(workers=workers, scheduling=scheduling)

    # Imported here so code that only uses the other two modes does not pay for importing Dask.
    from execution.dask_engine import DaskEngine
    return DaskEngine(workers=workers if workers is not None else 4,
                      scheduling=scheduling, **options)

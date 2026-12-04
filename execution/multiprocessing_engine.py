"""
Mode 2: Multi-Core Processing with Python multiprocessing.

    with MultiprocessingEngine(workers=4) as engine:
        partials = engine.map(task_fn, chunks, centers=centers)
        print(engine.last_stats["wall_time"])

Design notes:
  * The process pool is created on the first map() call and REUSED by the next
    calls (K-Means calls map() once per iteration; starting processes each time
    would hide the real cost of the algorithm).
  * "spawn" is used on every OS, so behaviour is the same on Windows, macOS and
    Linux. Code that creates this engine must be under
    `if __name__ == "__main__":`.
  * `shared` keyword arguments are pickled and sent with every task. Keep them
    small (K-Means centers, Monte Carlo mu/sigma). Large data should be part of
    the chunks, not of `shared`.
  * scheduling="dynamic" (default): a worker takes the next task as soon as it
    is free (good when tasks have different durations).
    scheduling="static": the tasks are cut into one contiguous block per worker
    before running (worker 1 gets the first block, worker 2 the next, ...).
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from functools import partial
from typing import Any, Callable, Sequence

from execution.base import Engine, TaskError

_SCHEDULING = ("dynamic", "static")


def _run_task(fn: Callable[..., Any], shared: dict[str, Any], item: tuple[int, Any]):
    """Runs inside a worker process. Never raises: failures are returned so one
    bad task cannot hide the timings of the others."""
    index, chunk = item
    start = time.perf_counter()
    try:
        result = fn(chunk, **shared)
        ok, error = True, None
    except Exception as exc:  # noqa: BLE001  (we report every kind of task failure)
        result, ok, error = None, False, f"{type(exc).__name__}: {exc}"
    return index, result, ok, error, time.perf_counter() - start, os.getpid()


class MultiprocessingEngine(Engine):
    mode = "multiprocessing"

    def __init__(self, workers: int | None = None, scheduling: str = "dynamic") -> None:
        super().__init__()
        if scheduling not in _SCHEDULING:
            raise ValueError(f"scheduling must be one of {_SCHEDULING}.")
        if workers is None:
            workers = os.cpu_count() or 1
        if int(workers) != workers or workers < 1:
            raise ValueError("workers must be a positive integer.")
        self.workers = int(workers)
        self.scheduling = scheduling
        self._pool: mp.pool.Pool | None = None

    # ------------------------------------------------------------------
    def map(self, fn: Callable[..., Any], chunks: Sequence[Any], **shared: Any) -> list[Any]:
        items = list(enumerate(chunks))
        n = len(items)
        results: list[Any] = [None] * n
        records: list[dict[str, Any]] = [{}] * n
        failures: list[tuple[int, str]] = []

        start = time.perf_counter()
        self._report_progress(0, 0, n)
        finished = 0
        if n:
            pool = self._get_pool()
            task = partial(_run_task, fn, shared)
            chunksize = 1 if self.scheduling == "dynamic" else math.ceil(n / self.workers)
            # imap_unordered gives each result as soon as its task ends (live progress);
            # results are placed by index, so the final order is still the chunk order.
            for index, result, ok, error, seconds, pid in pool.imap_unordered(task, items, chunksize):
                results[index] = result
                records[index] = {"index": index, "worker": pid, "seconds": seconds, "ok": ok}
                if not ok:
                    failures.append((index, error))
                finished += 1
                self._report_progress(finished - len(failures), len(failures), n)
            failures.sort()  # lowest task index first, as before
        wall = time.perf_counter() - start

        self.last_stats = {
            "wall_time": wall,
            "workers": self.workers,
            "tasks_total": n,
            "tasks_done": n - len(failures),
            "tasks_failed": len(failures),
            "tasks": records,
        }
        if failures:
            raise TaskError(failures, results)
        return results

    # ------------------------------------------------------------------
    def _get_pool(self) -> "mp.pool.Pool":
        if self._pool is None:
            self._pool = mp.get_context("spawn").Pool(processes=self.workers)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None
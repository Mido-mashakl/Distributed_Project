"""
Mode 1: Sequential Processing (one process, one task after the other).

This is the baseline every other mode is compared with, so it runs the SAME
task function on the SAME chunks as the parallel modes. It only differs in how
the tasks are executed.

    with SequentialEngine() as engine:
        partials = engine.map(task_fn, chunks, centers=centers)
        print(engine.last_stats["wall_time"])

Behaviour matches MultiprocessingEngine:
  * results keep the order of the chunks;
  * a failing task does not stop the others; after all tasks ran, a TaskError
    is raised with the failures and the partial results;
  * last_stats has the same keys, so Monitoring and the GUI treat all modes alike.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Sequence

from execution.base import Engine, TaskError


class SequentialEngine(Engine):
    mode = "sequential"

    def __init__(self, workers: int = 1, **_ignored: Any) -> None:
        # `workers` and any other option (scheduling, ...) are accepted and ignored,
        # so make_engine(mode, workers, ...) can build every engine the same way.
        super().__init__()
        self.workers = 1

    def map(self, fn: Callable[..., Any], chunks: Sequence[Any], **shared: Any) -> list[Any]:
        n = len(chunks)
        results: list[Any] = [None] * n
        records: list[dict[str, Any]] = []
        failures: list[tuple[int, str]] = []
        pid = os.getpid()

        start = time.perf_counter()
        self._report_progress(0, 0, n)
        for index, chunk in enumerate(chunks):
            t0 = time.perf_counter()
            try:
                results[index] = fn(chunk, **shared)
                ok = True
            except Exception as exc:  # noqa: BLE001  (report every kind of task failure)
                ok = False
                failures.append((index, f"{type(exc).__name__}: {exc}"))
            records.append(
                {"index": index, "worker": pid, "seconds": time.perf_counter() - t0, "ok": ok}
            )
            self._report_progress(index + 1 - len(failures), len(failures), n)
        wall = time.perf_counter() - start

        self.last_stats = {
            "wall_time": wall,
            "workers": 1,
            "tasks_total": n,
            "tasks_done": n - len(failures),
            "tasks_failed": len(failures),
            "tasks": records,
        }
        if failures:
            raise TaskError(failures, results)
        return results
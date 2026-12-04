"""
The shared contract for the three execution modes.

An algorithm never knows which mode runs it. It only calls:

    engine.map(task_fn, chunks, **shared) -> list of results (same order as chunks)

Rules for `task_fn`:
  * a plain function defined at the top level of a module (no lambda, no nested
    function), because Multiprocessing and Dask must pickle it;
  * signature  task_fn(chunk, **shared) -> partial result;
  * it must not depend on global state.

After every map() call an engine fills `last_stats` (see below) so the
Monitoring code can read task times and failures without touching the algorithm.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence


class TaskError(RuntimeError):
    """Raised by map() when one or more tasks failed.

    `failures` is a list of (task_index, error_text). Results of the tasks that
    did succeed are still available in `partial_results` (None for failed ones).
    """

    def __init__(self, failures: list[tuple[int, str]], partial_results: list[Any]):
        self.failures = failures
        self.partial_results = partial_results
        first_index, first_error = failures[0]
        super().__init__(
            f"{len(failures)} task(s) failed. First: task {first_index}: {first_error}"
        )


class Engine(ABC):
    """Base class of SequentialEngine, MultiprocessingEngine and DaskEngine."""

    #: "sequential" | "multiprocessing" | "dask"
    mode: str = "base"

    def __init__(self) -> None:
        # Filled by every map() call:
        # {
        #   "wall_time":    seconds for the whole map() call,
        #   "workers":      number of workers used,
        #   "tasks_total":  int,
        #   "tasks_done":   int,
        #   "tasks_failed": int,
        #   "tasks": [ {"index", "worker", "seconds", "ok"} ... ]   one per task
        # }
        self.last_stats: dict[str, Any] = {}
                # Optional: callback(done, failed, total), called while map() is running.
        self.progress_callback: Callable[[int, int, int], None] | None = None

    @abstractmethod
    def map(self, fn: Callable[..., Any], chunks: Sequence[Any], **shared: Any) -> list[Any]:
        """Run fn(chunk, **shared) for every chunk. Results keep the chunk order."""

    def close(self) -> None:
        """Release processes / connections. Safe to call more than once."""
        
    def _report_progress(self, done: int, failed: int, total: int) -> None:
        """Tell the GUI how many tasks are finished. Never breaks the computation."""
        callback = self.progress_callback
        if callback is None:
            return
        try:
            callback(done, failed, total)
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

import time
import random
from typing import Any, Callable, Sequence


class MockEngine:
    """Mock engine conforming to execution.base.Engine contract."""

    def __init__(self, mode: str = "sequential", workers: int = 4, scheduling: str = "dynamic"):
        self.mode = mode
        self.workers = 1 if mode == "sequential" else workers
        self.scheduling = scheduling
        self.last_stats: dict[str, Any] = {}

    def map(self, fn: Callable, chunks: Sequence, **shared) -> list[Any]:
        start = time.perf_counter()
        tasks_stats = []
        results = []

        for idx, chunk in enumerate(chunks):
            t0 = time.perf_counter()
            time.sleep(0.05)  # Simulate work
            res = fn(chunk, **shared)
            elapsed = time.perf_counter() - t0
            results.append(res)
            tasks_stats.append({
                "index": idx,
                "worker": f"mock-worker-{idx % self.workers}",
                "seconds": elapsed,
                "ok": True,
            })

        self.last_stats = {
            "wall_time": time.perf_counter() - start,
            "workers": self.workers,
            "tasks_total": len(chunks),
            "tasks_done": len(chunks),
            "tasks_failed": 0,
            "tasks": tasks_stats,
        }
        return results

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
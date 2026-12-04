"""One object for Screen 4 (Execution Monitoring).

The GUI runs the computation in a background thread (QThread) and polls
snapshot() from a QTimer, e.g. every 500 ms:

    monitor = RunMonitor(interval=0.5)
    monitor.start(total_tasks=len(chunks), workers=engine.workers)
    ...                                   # computation runs in the QThread
    timer.timeout.connect(lambda: update_screen(monitor.snapshot()))
    ...
    final = monitor.stop()

Progress comes from whoever runs the tasks calling monitor.report(done, failed).
"""
from __future__ import annotations

import threading
import time
from typing import Any

from monitoring.system_monitor import SystemMonitor


class RunMonitor:
    """CPU/RAM sampling + elapsed time + task counters in one thread-safe snapshot."""

    def __init__(self, interval: float = 0.5) -> None:
        self._system = SystemMonitor(interval=interval)
        self._lock = threading.Lock()
        self._t_start: float | None = None
        self._t_end: float | None = None
        self._total = 0
        self._done = 0
        self._failed = 0
        self._workers = 0

    def start(self, total_tasks: int = 0, workers: int = 1) -> None:
        with self._lock:
            self._t_start = time.perf_counter()
            self._t_end = None
            self._total = max(0, int(total_tasks))
            self._done = 0
            self._failed = 0
            self._workers = max(0, int(workers))
        self._system.clear()
        self._system.start()

    def report(self, done: int, failed: int = 0, total: int | None = None) -> None:
        """Call whenever task counts change. `done` and `failed` are running totals."""
        with self._lock:
            self._done = int(done)
            self._failed = int(failed)
            if total is not None:
                self._total = int(total)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._t_start is not None and self._t_end is None:
                self._t_end = time.perf_counter()
        self._system.stop()
        return self.snapshot()

    def history(self) -> list[dict[str, Any]]:
        """All CPU/RAM samples so far (for live charts)."""
        return self._system.get_snapshots()

    def snapshot(self) -> dict[str, Any]:
        samples = self._system.get_snapshots()
        last = samples[-1] if samples else {}
        ram_values = [s["ram_used_mb"] for s in samples if s.get("ram_used_mb") is not None]

        with self._lock:
            running = self._t_start is not None and self._t_end is None
            if self._t_start is None:
                elapsed = 0.0
            else:
                elapsed = (self._t_end if self._t_end is not None else time.perf_counter()) - self._t_start
            finished = self._done + self._failed
            progress = min(100.0, 100.0 * finished / self._total) if self._total > 0 else 0.0
            return {
                "running": running,
                "elapsed_s": elapsed,
                "cpu_percent": last.get("cpu_percent"),
                "ram_percent": last.get("ram_percent"),
                "ram_used_mb": last.get("ram_used_mb"),
                "peak_ram_mb": max(ram_values) if ram_values else None,
                "active_workers": self._workers if running else 0,
                "completed_tasks": self._done,
                "failed_tasks": self._failed,
                "total_tasks": self._total,
                "progress_percent": progress,
            }
from __future__ import annotations

import threading
import time
from typing import Any

try:
    import psutil  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    psutil = None


def get_system_snapshot() -> dict[str, Any]:
    """Return a single CPU and RAM usage snapshot."""
    timestamp = time.time()
    if psutil is None:
        return {
            "timestamp": timestamp,
            "cpu_percent": None,
            "ram_percent": None,
            "ram_used_mb": None,
        }

    vm = psutil.virtual_memory()
    return {
        "timestamp": timestamp,
        "cpu_percent": float(psutil.cpu_percent(interval=None)),
        "ram_percent": float(vm.percent),
        "ram_used_mb": round(vm.used / (1024 * 1024), 2),
    }


class SystemMonitor:
    """Lightweight background collector for CPU and RAM snapshots."""

    def __init__(self, interval: float = 1.0) -> None:
        if interval <= 0:
            raise ValueError("interval must be greater than 0.")
        self.interval = float(interval)
        self._samples: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop_event.is_set():
            snap = get_system_snapshot()
            with self._lock:
                self._samples.append(snap)
            self._stop_event.wait(self.interval)

    def start(self) -> None:
        """Start background sampling if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        """Stop background sampling and return collected snapshots."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(self.interval * 2, 1.0))
            self._thread = None
        return self.get_snapshots()

    def get_snapshots(self) -> list[dict[str, Any]]:
        """Return a copy of collected snapshots."""
        with self._lock:
            return list(self._samples)

    def clear(self) -> None:
        """Clear stored snapshots."""
        with self._lock:
            self._samples.clear()
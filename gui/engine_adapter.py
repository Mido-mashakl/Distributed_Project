from dataclasses import dataclass, field
import time
import random
from typing import Any, Callable

import psutil


@dataclass
class ExperimentConfig:
    algorithm: str = "kmeans"          # "kmeans" | "graph" | "monte_carlo"
    mode: str = "sequential"           # "sequential" | "multiprocessing" | "dask"
    dataset_size: int = 10_000
    chunk_size: int = 1_000
    workers: int = 4
    scheduling: str = "dynamic"        # "static" | "dynamic"
    repetitions: int = 1
    seed: int = 42
    params: dict[str, Any] = field(default_factory=dict)  # e.g., {"k": 5}
    simulate_failure: bool = False


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    wall_time: float
    speedup: float
    efficiency: float
    memory_mb: float
    tasks_total: int
    tasks_done: int
    tasks_failed: int
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)


class EngineAdapter:
    """Single integration layer between the PySide6 GUI and backend engines/algorithms."""

    def __init__(self, use_mock: bool = True):
        self.use_mock = use_mock
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run_experiment(
        self,
        config: ExperimentConfig,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> ExperimentResult:
        self._cancel_requested = False

        if self.use_mock:
            return self._run_mock_experiment(config, on_progress, on_event)

        # TODO: Plug in real MultiprocessingEngine, DaskEngine, and algorithm wrappers here
        raise NotImplementedError("Real backend integration not enabled yet.")

    def _run_mock_experiment(
        self,
        config: ExperimentConfig,
        on_progress: Callable[[dict[str, Any]], None] | None,
        on_event: Callable[[dict[str, Any]], None] | None,
    ) -> ExperimentResult:
        start = time.perf_counter()
        total_steps = 20
        events: list[dict[str, Any]] = []
        failed_tasks = 0

        for step in range(1, total_steps + 1):
            if self._cancel_requested:
                break

            time.sleep(0.15)
            elapsed = time.perf_counter() - start

            # Simulate worker failure & recovery (matches scheduling/failure_monitor.py format)
            if config.simulate_failure and config.mode == "dask" and step == 10:
                failed_tasks += 1
                lost_event = {
                    "time": round(elapsed, 2),
                    "type": "worker_lost",
                    "worker": "tcp://127.0.0.1:50002",
                    "active_workers": max(1, config.workers - 1),
                }
                events.append(lost_event)
                if on_event:
                    on_event(lost_event)

            if on_progress:
                on_progress({
                    "progress": int((step / total_steps) * 100),
                    "mode": config.mode,
                    "active_workers": config.workers,
                    "tasks_done": step,
                    "tasks_total": total_steps,
                    "tasks_failed": failed_tasks,
                    "cpu_percent": psutil.cpu_percent(interval=None),
                    "ram_percent": psutil.virtual_memory().percent,
                    "elapsed": elapsed,
                })

        wall_time = time.perf_counter() - start
        mock_speedup = 1.0 if config.mode == "sequential" else round(random.uniform(1.8, config.workers * 0.85), 2)
        mock_efficiency = round((mock_speedup / max(1, config.workers)) * 100, 2)

        return ExperimentResult(
            config=config,
            wall_time=round(wall_time, 3),
            speedup=mock_speedup,
            efficiency=mock_efficiency,
            memory_mb=round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
            tasks_total=total_steps,
            tasks_done=total_steps - failed_tasks,
            tasks_failed=failed_tasks,
            metrics={"status": "cancelled" if self._cancel_requested else "completed"},
            events=events,
        )
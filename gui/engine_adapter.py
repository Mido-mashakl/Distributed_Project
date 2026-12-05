from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any, Callable

import numpy as np
import psutil

from algorithms import monte_carlo
from algorithms.kmeans import assign_chunk, load_dataset
from core.factory import make_engine
from data.generators import generate_kmeans
from execution.base import TaskError
from monitoring.performance_metrics import efficiency as calc_efficiency
from monitoring.performance_metrics import speedup as calc_speedup
from scheduling.failure_monitor import FailureMonitor


@dataclass
class ExperimentConfig:
    algorithm: str = "kmeans"          # "kmeans" | "monte_carlo"
    mode: str = "sequential"           # "sequential" | "multiprocessing" | "dask"
    dataset_size: int = 10_000
    chunk_size: int = 1_000
    workers: int = 4
    scheduling: str = "dynamic"        # "static" | "dynamic"
    repetitions: int = 1
    seed: int = 42
    params: dict[str, Any] = field(default_factory=dict)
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
    """Real integration layer connecting PySide6 GUI to team's backend."""

    def __init__(self, use_mock: bool = False):
        self.use_mock = use_mock
        self._cancel_requested = False
        # Stores sequential baseline wall_time per (algorithm, dataset_size)
        self._seq_baselines: dict[tuple[str, int], float] = {}

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run_experiment(
        self,
        config: ExperimentConfig,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> ExperimentResult:
        self._cancel_requested = False

        if config.algorithm == "kmeans":
            return self._run_kmeans(config, on_progress, on_event)
        if config.algorithm == "monte_carlo":
            return self._run_monte_carlo(config, on_progress, on_event)

        raise ValueError(f"Unsupported algorithm: {config.algorithm}")

    def _compute_speedup_efficiency(
        self, config: ExperimentConfig, wall_time: float
    ) -> tuple[float, float]:
        key = (config.algorithm, config.dataset_size)
        if config.mode == "sequential":
            self._seq_baselines[key] = wall_time
            return 1.0, 100.0

        t_seq = self._seq_baselines.get(key)
        if t_seq and wall_time > 0:
            sp = round(calc_speedup(t_seq, wall_time), 2)
            eff = round(calc_efficiency(sp, max(1, config.workers)), 1)
            return sp, eff

        return 1.0, 0.0

    def _run_kmeans(
        self,
        config: ExperimentConfig,
        on_progress: Callable[[dict[str, Any]], None] | None,
        on_event: Callable[[dict[str, Any]], None] | None,
    ) -> ExperimentResult:
        k = int(config.params.get("k", 5))
        dims = int(config.params.get("dims", 2))
        max_iter = int(config.params.get("max_iter", 100))
        tol = 1e-6

        dataset_path = config.params.get("dataset_path")
        if dataset_path:
            X = load_dataset(dataset_path)
            config.dataset_size = int(len(X))
        else:
            X = generate_kmeans(n=config.dataset_size, k=k, dims=dims, seed=config.seed)

        if k > len(X):
            raise ValueError(f"Clusters K ({k}) cannot exceed dataset rows ({len(X)}).")

        chunks = [X[i : i + config.chunk_size] for i in range(0, len(X), config.chunk_size)]
        init_centers = X[np.random.default_rng(config.seed).choice(len(X), k, replace=False)]

        events: list[dict[str, Any]] = []
        run_times: list[float] = []
        last_inertia = 0.0
        last_iters = 0
        converged = False
        total_tasks_done = 0
        total_tasks_failed = 0
        total_tasks_count = len(chunks)

        with make_engine(config.mode, workers=config.workers, scheduling=config.scheduling) as eng:
            fm: FailureMonitor | None = None
            killer_timer: threading.Timer | None = None

            if config.mode == "dask":
                eng.start()

                def _handle_event(ev: dict) -> None:
                    events.append(ev)
                    if on_event:
                        on_event(ev)

                fm = FailureMonitor(eng.client, interval=0.2, on_event=_handle_event).start()

                if config.simulate_failure and eng.workers > 1:
                    def _kill_one_worker() -> None:
                        try:
                            pids = eng.client.run(os.getpid)
                            if len(pids) > 1:
                                first_pid = next(iter(pids.values()))
                                psutil.Process(first_pid).kill()
                        except Exception:
                            pass

                    killer_timer = threading.Timer(1.2, _kill_one_worker)
                    killer_timer.daemon = True
                    killer_timer.start()

            try:
                # Warm-up (matches algorithms/kmeans.py)
                eng.map(assign_chunk, chunks[:1], centers=init_centers + 1.0)

                for rep in range(config.repetitions):
                    if self._cancel_requested:
                        break

                    centers = init_centers.copy()
                    rep_start = time.perf_counter()

                    for it in range(1, max_iter + 1):
                        if self._cancel_requested:
                            break

                        map_kwargs: dict[str, Any] = {"centers": centers}
                        if config.mode == "dask" and config.simulate_failure:
                            map_kwargs["retries"] = 2

                        parts = eng.map(assign_chunk, chunks, **map_kwargs)
                        sums = sum(p[0] for p in parts)
                        counts = sum(p[1] for p in parts)
                        last_inertia = float(sum(p[2] for p in parts))

                        new_centers = centers.copy()
                        nz = counts > 0
                        new_centers[nz] = sums[nz] / counts[nz][:, None]
                        shift = float(np.linalg.norm(new_centers - centers, axis=1).max())
                        centers = new_centers
                        last_iters = it

                        stats = eng.last_stats
                        total_tasks_count = stats.get("tasks_total", len(chunks))
                        total_tasks_done = stats.get("tasks_done", len(chunks))
                        total_tasks_failed = stats.get("tasks_failed", 0)

                        if on_progress:
                            pct = min(99, int((it / max_iter) * 100))
                            on_progress({
                                "progress": pct,
                                "mode": config.mode,
                                "active_workers": eng.workers,
                                "tasks_done": total_tasks_done,
                                "tasks_total": total_tasks_count,
                                "tasks_failed": total_tasks_failed,
                                "cpu_percent": psutil.cpu_percent(interval=None),
                                "ram_percent": psutil.virtual_memory().percent,
                                "elapsed": time.perf_counter() - rep_start,
                            })

                        if shift < tol:
                            converged = True
                            break

                    run_times.append(time.perf_counter() - rep_start)
            finally:
                if killer_timer:
                    killer_timer.cancel()
                if fm:
                    fm.stop()

        wall_time = round(float(np.mean(run_times)) if run_times else 0.0, 3)
        sp, eff = self._compute_speedup_efficiency(config, wall_time)

        if on_progress:
            on_progress({
                "progress": 100,
                "mode": config.mode,
                "active_workers": config.workers,
                "tasks_done": total_tasks_done,
                "tasks_total": total_tasks_count,
                "tasks_failed": total_tasks_failed,
                "cpu_percent": psutil.cpu_percent(interval=None),
                "ram_percent": psutil.virtual_memory().percent,
                "elapsed": wall_time,
            })

        return ExperimentResult(
            config=config,
            wall_time=wall_time,
            speedup=sp,
            efficiency=eff,
            memory_mb=round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
            tasks_total=total_tasks_count,
            tasks_done=total_tasks_done,
            tasks_failed=total_tasks_failed,
            metrics={
                "status": "cancelled" if self._cancel_requested else "completed",
                "inertia": round(last_inertia, 2),
                "iterations": last_iters,
                "converged": converged,
            },
            events=events,
        )

    def _run_monte_carlo(
        self,
        config: ExperimentConfig,
        on_progress: Callable[[dict[str, Any]], None] | None,
        on_event: Callable[[dict[str, Any]], None] | None,
    ) -> ExperimentResult:
        mc_config = {
            "n_simulations": config.dataset_size,
            "chunk_size": config.chunk_size,
            "seed": config.seed,
            "workers": config.workers,
            "scheduling": config.scheduling,
            "portfolio_source": "synthetic",
            "initial_capital": float(config.params.get("initial_capital", 100_000.0)),
            "years": float(config.params.get("years", 1.0)),
            "n_assets": int(config.params.get("n_assets", 3)),
            "confidence_level": float(config.params.get("confidence_level", 0.95)),
        }

        stop_poll = threading.Event()
        start_ts = time.perf_counter()

        def _poll_system() -> None:
            step = 10
            while not stop_poll.is_set():
                if on_progress:
                    on_progress({
                        "progress": min(95, step),
                        "mode": config.mode,
                        "active_workers": config.workers,
                        "tasks_done": 0,
                        "tasks_total": max(1, config.dataset_size // config.chunk_size),
                        "tasks_failed": 0,
                        "cpu_percent": psutil.cpu_percent(interval=None),
                        "ram_percent": psutil.virtual_memory().percent,
                        "elapsed": time.perf_counter() - start_ts,
                    })
                step = min(95, step + 5)
                stop_poll.wait(0.3)

        poller = threading.Thread(target=_poll_system, daemon=True)
        poller.start()

        run_times: list[float] = []
        last_res: dict[str, Any] = {}
        try:
            for _ in range(config.repetitions):
                if self._cancel_requested:
                    break
                last_res = monte_carlo.run(config.mode, mc_config)
                run_times.append(float(last_res["metrics"]["total_time"]))
        finally:
            stop_poll.set()
            poller.join(timeout=1.0)

        wall_time = round(float(np.mean(run_times)) if run_times else 0.0, 3)
        sp, eff = self._compute_speedup_efficiency(config, wall_time)
        m = last_res.get("metrics", {})
        r = last_res.get("results", {})

        tasks_total = int(m.get("tasks_total", 0))
        tasks_done = int(m.get("tasks_done", 0))
        tasks_failed = int(m.get("tasks_failed", 0))

        if on_progress:
            on_progress({
                "progress": 100,
                "mode": config.mode,
                "active_workers": config.workers,
                "tasks_done": tasks_done,
                "tasks_total": tasks_total,
                "tasks_failed": tasks_failed,
                "cpu_percent": psutil.cpu_percent(interval=None),
                "ram_percent": psutil.virtual_memory().percent,
                "elapsed": wall_time,
            })

        return ExperimentResult(
            config=config,
            wall_time=wall_time,
            speedup=sp,
            efficiency=eff,
            memory_mb=round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
            tasks_total=tasks_total,
            tasks_done=tasks_done,
            tasks_failed=tasks_failed,
            metrics={
                "status": "cancelled" if self._cancel_requested else "completed",
                **r,
            },
            events=[],
        )
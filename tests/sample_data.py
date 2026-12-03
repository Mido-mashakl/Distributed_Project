"""Small deterministic data builders shared by the load-balancing, chart and report tests."""

import pandas as pd

from scheduling.load_balancer import simulate


def make_results(sizes=(10_000, 100_000), ks=(3, 5)) -> pd.DataFrame:
    """A results table shaped like kmeans_results_scikit.csv, without speedup/efficiency columns."""
    rows = []
    for n in sizes:
        for k in ks:
            base = n * 1e-5 * k  # sequential time in seconds
            rows.append(dict(n=n, k=k, mode="sequential", workers=1, chunk_size=10_000,
                             iterations=10, time=base))
            for workers in (2, 4):
                rows.append(dict(n=n, k=k, mode="multiprocessing", workers=workers, chunk_size=10_000,
                                 iterations=10, time=base / (workers * 0.7) + 0.01))
                rows.append(dict(n=n, k=k, mode="dask", workers=workers, chunk_size=10_000,
                                 iterations=10, time=base / (workers * 0.5) + 0.3))
    return pd.DataFrame(rows)


def stats_from_simulation(durations, workers, strategy, wall_factor=1.0) -> dict:
    """An engine-style `last_stats` dict built from the load-balancing simulation."""
    sim = simulate(durations, workers, strategy)
    return {
        "wall_time": sim["makespan"] * wall_factor,
        "workers": workers,
        "tasks_total": len(durations),
        "tasks_done": len(durations),
        "tasks_failed": 0,
        "tasks": [
            {"index": i, "worker": 1000 + sim["assignment"][i], "seconds": float(d), "ok": True}
            for i, d in enumerate(durations)
        ],
    }

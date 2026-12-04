"""Chunk-size study on Monte Carlo (chunk_size = simulations per task).

Run from the project root:
    python -m experiments.monte_carlo_chunk_experiment --n-simulations 100000 --workers 2
    python -m experiments.monte_carlo_chunk_experiment --n-simulations 1000000 --workers 4 --repeats 3
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from algorithms.monte_carlo import run
from monitoring.performance_metrics import efficiency, load_imbalance, speedup, worker_utilization
from monitoring.system_monitor import SystemMonitor



def timed_run(mode: str, cfg: dict) -> tuple[dict, float]:
    """Run once while sampling system RAM. Returns (metrics, peak RAM in MB)."""
    monitor = SystemMonitor(interval=0.1)
    monitor.start()
    try:
        out = run(mode, cfg)
    finally:
        samples = monitor.stop()
    used = [s["ram_used_mb"] for s in samples if s["ram_used_mb"] is not None]
    return out["metrics"], (max(used) if used else 0.0)


def mean(values: list[float]) -> float:
    return statistics.fmean(values)


def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-simulations", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--modes", default="multiprocessing,dask")
    ap.add_argument("--chunk-sizes", default="100,1000,10000,50000")
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()

    chunk_sizes = [int(x) for x in args.chunk_sizes.split(",")]
    base_cfg = {"n_simulations": args.n_simulations, "workers": args.workers}

    # Sequential baseline (fixed chunk size 10,000)
    seq_times = []
    for _ in range(args.repeats):
        m, _mem = timed_run("sequential", {**base_cfg, "chunk_size": 10_000})
        seq_times.append(m["total_time"])
    t_seq = mean(seq_times)
    print(f"Sequential baseline: {t_seq:.4f}s", flush=True)

    rows = []
    for mode in args.modes.split(","):
        print(f"\n== {mode} ({args.workers} workers) ==", flush=True)
        for size in chunk_sizes:
            runs = [timed_run(mode, {**base_cfg, "chunk_size": size}) for _ in range(args.repeats)]
            metrics = [m for m, _ in runs]
            totals = [m["total_time"] for m in metrics]
            t_par = mean(totals)
            sp = speedup(t_seq, t_par)

            row = {
                "mode": mode,
                "workers": args.workers,
                "n_simulations": args.n_simulations,
                "chunk_size": size,
                "n_chunks": metrics[0]["n_chunks"],
                "repeats": args.repeats,
                "total_time_mean": round(t_par, 4),
                "total_time_std": round(std(totals), 4),
                "compute_time": round(mean([m["compute_time"] for m in metrics]), 4),
                "overhead": round(mean([m["overhead_estimate"] for m in metrics]), 4),
                "speedup": round(sp, 3),
                "efficiency": round(efficiency(sp, args.workers), 1),
                "worker_utilization": round(mean([worker_utilization(m["worker_stats"], m["workers"], m["compute_time"]) for m in metrics]), 1),
                "load_imbalance": round(mean([load_imbalance(m["worker_stats"], m["workers"]) for m in metrics]), 3),
                "peak_memory_mb": round(max(mem for _, mem in runs), 1),
                "tasks_failed": sum(m["tasks_failed"] for m in metrics),
            }
            rows.append(row)
            print(
                f"size={size:>6} | chunks={row['n_chunks']:>6} | time={row['total_time_mean']:>9} "
                f"(±{row['total_time_std']}) | speedup={row['speedup']} | util={row['worker_utilization']}%",
                flush=True,
            )

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"mc_chunk_size_{args.n_simulations}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
"""Chunk-size study on one K-Means assignment step.

Run from the project root:
    python -m experiments.chunk_size_experiment --n-points 100000
    python -m experiments.chunk_size_experiment --n-points 1000000 --workers 4
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np

from core.factory import make_engine
from monitoring.chunk_optimizer import evaluate_chunk_sizes, format_chunk_report, make_chunks
from monitoring.performance_metrics import speedup

CHUNK_SIZES = [100, 1_000, 10_000, 50_000]


def assign_chunk(chunk, centers):
    """Task: assign points to nearest center, return partial sums and counts."""
    pts = np.asarray(chunk, dtype=float)
    dists = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = dists.argmin(axis=1)
    k = centers.shape[0]
    sums = np.zeros_like(centers)
    counts = np.zeros(k, dtype=int)
    for j in range(k):
        mask = labels == j
        counts[j] = int(mask.sum())
        if counts[j]:
            sums[j] = pts[mask].sum(axis=0)
    return sums, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-points", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--modes", default="multiprocessing,dask")
    ap.add_argument("--chunk-sizes", default="100,1000,10000,50000")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    chunk_sizes = [int(x) for x in args.chunk_sizes.split(",")]

    rng = np.random.default_rng(args.seed)
    points = rng.normal(size=(args.n_points, 2))
    centers = points[rng.choice(args.n_points, args.k, replace=False)]

    # Sequential baseline (one reasonable chunk size)
    with make_engine("sequential") as eng:
        base = evaluate_chunk_sizes(eng, assign_chunk, points, [10_000], centers=centers)
    t_seq = base["best_execution_time"]
    print(f"Sequential baseline: {t_seq:.4f}s")

    rows = []
    for mode in args.modes.split(","):
        with make_engine(mode, workers=args.workers) as eng:
            eng.map(assign_chunk, make_chunks(points, 10_000)[:2], centers=centers)
            out = evaluate_chunk_sizes(
                eng, assign_chunk, points, chunk_sizes,
                t_seq=t_seq, measure_memory=True, centers=centers,
            )
        print(f"\n== {mode} ({args.workers} workers) ==")
        print(format_chunk_report(out))
        for r in out["results"]:
            s = r["summary"]
            rows.append({
                "mode": mode,
                "workers": args.workers,
                "n_points": args.n_points,
                "chunk_size": r["chunk_size"],
                "num_chunks": r["num_chunks"],
                "execution_time": round(s["execution_time"], 4),
                "overhead": round(s["overhead"], 4),
                "speedup": None if s["speedup"] is None else round(s["speedup"], 3),
                "efficiency": None if s["efficiency"] is None else round(s["efficiency"], 1),
                "peak_memory_mb": s["peak_memory_mb"],
                "failed_tasks": s["failed_tasks"],
            })

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"chunk_size_{args.n_points}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
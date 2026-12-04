"""Chunk-size study on one K-Means assignment step.

Run from the project root:
    python -m experiments.chunk_size_experiment --n-points 100000
    python -m experiments.chunk_size_experiment --n-points 1000000 --workers 4 --repeats 3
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
    ap.add_argument("--repeats", type=int, default=3,
                    help="how many times each setting is run (results are averaged)")
    args = ap.parse_args()

    chunk_sizes = [int(x) for x in args.chunk_sizes.split(",")]
    repeats = max(1, args.repeats)

    rng = np.random.default_rng(args.seed)
    points = rng.normal(size=(args.n_points, 2))
    centers = points[rng.choice(args.n_points, args.k, replace=False)]

    # Sequential baseline: average over the repeats
    seq_times = []
    with make_engine("sequential") as eng:
        for _ in range(repeats):
            base = evaluate_chunk_sizes(eng, assign_chunk, points, [10_000], centers=centers)
            seq_times.append(base["best_execution_time"])
    t_seq = sum(seq_times) / len(seq_times)
    print(f"Sequential baseline: {t_seq:.4f}s (average of {repeats} runs)")

    rows = []
    for mode in args.modes.split(","):
        with make_engine(mode, workers=args.workers) as eng:
            # warm-up (not measured)
            eng.map(assign_chunk, make_chunks(points, 10_000)[:2], centers=centers)

            runs = []
            for _ in range(repeats):
                runs.append(
                    evaluate_chunk_sizes(
                        eng, assign_chunk, points, chunk_sizes,
                        t_seq=t_seq, measure_memory=True, centers=centers,
                    )
                )

        print(f"\n== {mode} ({args.workers} workers, last of {repeats} runs) ==")
        print(format_chunk_report(runs[-1]))

        # average each chunk size over all the repeats
        for i, first in enumerate(runs[0]["results"]):
            summaries = [run["results"][i]["summary"] for run in runs]
            avg_time = sum(s["execution_time"] for s in summaries) / repeats
            avg_over = sum(s["overhead"] for s in summaries) / repeats
            sp = speedup(t_seq, avg_time) if avg_time > 0 else None
            eff = None if sp is None else sp / args.workers * 100
            rows.append({
                "mode": mode,
                "workers": args.workers,
                "n_points": args.n_points,
                "chunk_size": first["chunk_size"],
                "num_chunks": first["num_chunks"],
                "repeats": repeats,
                "execution_time": round(avg_time, 4),
                "overhead": round(avg_over, 4),
                "speedup": None if sp is None else round(sp, 3),
                "efficiency": None if eff is None else round(eff, 1),
                "peak_memory_mb": max(s["peak_memory_mb"] for s in summaries),
                "failed_tasks": sum(s["failed_tasks"] for s in summaries),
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
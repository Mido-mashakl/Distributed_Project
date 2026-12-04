import gzip
import time
import numpy as np
import pandas as pd
from core.factory import make_engine
from data.generators import generate_kmeans, DEFAULT_SEED


def assign_chunk(chunk, centers):
    k = len(centers)
    d = np.empty((len(chunk), k))
    for j in range(k):
        d[:, j] = ((chunk - centers[j]) ** 2).sum(axis=1)
    labels = d.argmin(axis=1)
    sums = np.zeros_like(centers)
    counts = np.bincount(labels, minlength=k)
    for j in range(k):
        if counts[j]:
            sums[j] = chunk[labels == j].sum(axis=0)
    return sums, counts, d[np.arange(len(chunk)), labels].sum()


def load_dataset(path):
    """CSV / .csv.gz -> standardized numeric array. Separator auto-detected (; or ,), '?' = missing,
    non-numeric columns (Date, Time...) dropped, incomplete rows dropped."""
    path = str(path)
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        sep = ";" if ";" in f.readline() else ","
    df = pd.read_csv(path, sep=sep, na_values="?")
    X = df.select_dtypes("number").dropna().to_numpy(dtype=np.float64)
    if X.shape[1] == 0 or len(X) == 0:
        raise ValueError("The dataset has no complete numeric rows.")
    std = X.std(axis=0)
    std[std == 0] = 1.0  # constant column: avoid dividing by zero
    return (X - X.mean(axis=0)) / std


def run(mode, config):
    """K-Means in any mode. Only "k" is required.

    Data (first match wins):
      "points"   ready numpy array (n, dims), used as is
      "dataset"  path to a CSV / .csv.gz (see load_dataset)
      otherwise  synthetic blobs from generate_kmeans (dims, seed)
    Other keys: n (subsample size), workers, scheduling, chunk_size, max_iter, tol, seed
    """
    k = config["k"]
    seed = config.get("seed", DEFAULT_SEED)
    n = config.get("n")
    chunk_size = config.get("chunk_size", 10_000)
    max_iter = config.get("max_iter", 100)
    tol = config.get("tol", 1e-6)

    if config.get("points") is not None:
        X = np.asarray(config["points"], dtype=np.float64)
    elif config.get("dataset"):
        X = load_dataset(config["dataset"])
    else:
        X = generate_kmeans(n=n or 100_000, k=k, dims=config.get("dims", 2), seed=seed)

    if n is not None and n < len(X) and config.get("points") is None:
        X = X[np.random.default_rng(seed).choice(len(X), n, replace=False)]
    if not 1 <= k <= len(X):
        raise ValueError(f"k must be between 1 and the number of points ({len(X)}).")

    init = X[np.random.default_rng(seed).choice(len(X), k, replace=False)]
    chunks = [X[i:i + chunk_size] for i in range(0, len(X), chunk_size)]

    with make_engine(mode, workers=config.get("workers"), scheduling=config.get("scheduling", "dynamic")) as engine:
        engine.map(assign_chunk, chunks[:1], centers=init + 1.0)  # warm-up (different values, see note)
        centers = init.copy()
        iter_times, tasks_failed = [], 0
        t0 = time.perf_counter()
        for it in range(1, max_iter + 1):
            partials = engine.map(assign_chunk, chunks, centers=centers)
            iter_times.append(engine.last_stats["wall_time"])
            tasks_failed += engine.last_stats["tasks_failed"]
            sums = sum(p[0] for p in partials)
            counts = sum(p[1] for p in partials)
            inertia = sum(p[2] for p in partials)
            new = centers.copy()
            nz = counts > 0  # an empty cluster keeps its old center
            new[nz] = sums[nz] / counts[nz][:, None]
            shift = np.linalg.norm(new - centers, axis=1).max()
            centers = new
            if shift < tol:
                break
        total_time = time.perf_counter() - t0
        workers = engine.workers

    return {
        "output": {"centers": centers, "inertia": inertia, "iterations": it, "converged": bool(shift < tol)},
        "metrics": {"mode": mode, "workers": workers, "total_time": total_time, "iter_times": iter_times,
                    "tasks_per_iter": len(chunks), "tasks_failed": tasks_failed,
                    "n_points": len(X), "dims": X.shape[1], "chunk_size": chunk_size},
    }


if __name__ == "__main__":  # required on Windows
    import itertools
    from sklearn.cluster import KMeans  # validation only

    sizes = [10_000, 100_000, 1_000_000]
    ks = [3, 5, 10]
    chunk_sizes = [10_000]  # chunk-size experiment: [100, 1_000, 10_000, 50_000] with sizes=[100_000], ks=[5]
    workers_list = [2, 4]
    reps = 3
    seed = DEFAULT_SEED
    rows = []

    full = load_dataset("data/datasets/household_power_consumption.csv.gz")  # loaded once

    for n, k, chunk_size in itertools.product(sizes, ks, chunk_sizes):
        X = full[np.random.default_rng(seed).choice(len(full), n, replace=False)]
        init = X[np.random.default_rng(seed).choice(n, k, replace=False)]
        km = KMeans(n_clusters=k, init=init, n_init=1, max_iter=300, tol=1e-10, algorithm="lloyd").fit(X)

        for mode, w in [("sequential", 1)] + [(m, w) for m in ("multiprocessing", "dask") for w in workers_list]:
            runs = [run(mode, {"points": X, "k": k, "workers": w, "chunk_size": chunk_size, "seed": seed})
                    for _ in range(reps)]
            t = float(np.mean([r["metrics"]["total_time"] for r in runs]))
            it, inertia = runs[0]["output"]["iterations"], runs[0]["output"]["inertia"]
            if mode == "sequential":
                seq_time = t
            rows.append(dict(n=n, k=k, mode=mode, workers=w, chunk_size=chunk_size,
                             tasks_per_iter=runs[0]["metrics"]["tasks_per_iter"], time=t, ms_per_iter=t / it * 1000,
                             iterations=it, inertia=inertia, speedup=seq_time / t,
                             efficiency=seq_time / t / w * 100,
                             sklearn_inertia=km.inertia_,
                             inertia_diff_pct=abs(inertia - km.inertia_) / km.inertia_ * 100))
            print(rows[-1])
            pd.DataFrame(rows).to_csv("kmeans_results_scikit.csv", index=False)  # saved after every row
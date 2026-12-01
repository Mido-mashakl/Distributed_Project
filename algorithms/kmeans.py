import time
import itertools
import multiprocessing as mp
import numpy as np
import pandas as pd
from dask.distributed import Client, LocalCluster
from sklearn.cluster import KMeans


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


def init_worker(chunks):
    global _chunks
    _chunks = chunks


def assign_idx(i, centers):
    return assign_chunk(_chunks[i], centers)


if __name__ == "__main__":
    sizes = [10_000, 100_000, 1_000_000]
    ks = [3, 5, 10]
    chunk_sizes = [10_000]  # chunk-size experiment: [100, 1_000, 10_000, 50_000] with sizes=[100_000], ks=[5]
    workers_list = [2, 4]
    reps = 3
    max_iter, tol, seed = 100, 1e-6, 42
    rows = []

    for n, k, chunk_size in itertools.product(sizes, ks, chunk_sizes):
        rng = np.random.default_rng(seed)
        blobs = rng.uniform(-20, 20, size=(k, 2))
        X = blobs[rng.integers(0, k, n)] + rng.normal(0, 1, size=(n, 2))
        init = X[np.random.default_rng(seed).choice(n, k, replace=False)]
        chunks = [X[i:i + chunk_size] for i in range(0, n, chunk_size)]
        km = KMeans(n_clusters=k, init=init, n_init=1, max_iter=300, tol=1e-10, algorithm="lloyd").fit(X)

        configs = [("sequential", 1)] + [(m, w) for m in ("multiprocessing", "dask") for w in workers_list]
        for mode, w in configs:
            if mode == "multiprocessing":
                pool = mp.get_context("spawn").Pool(w, initializer=init_worker, initargs=(chunks,))  # chunks sent once
                pool.starmap(assign_idx, [(0, init)] * w)  # warm-up
            if mode == "dask":
                cluster = LocalCluster(n_workers=w, threads_per_worker=1)
                client = Client(cluster)
                chunk_refs = client.scatter(chunks)  # chunks sent to workers once

            times = []
            for _ in range(reps):
                centers = init.copy()
                t0 = time.perf_counter()
                for it in range(1, max_iter + 1):
                    if mode == "sequential":
                        partials = [assign_chunk(c, centers) for c in chunks]
                    elif mode == "multiprocessing":
                        partials = pool.starmap(assign_idx, [(i, centers) for i in range(len(chunks))])
                    else:
                        partials = client.gather(client.map(assign_chunk, chunk_refs, centers=centers))
                    sums = sum(p[0] for p in partials)
                    counts = sum(p[1] for p in partials)
                    inertia = sum(p[2] for p in partials)
                    new = centers.copy()
                    nz = counts > 0
                    new[nz] = sums[nz] / counts[nz][:, None]
                    shift = np.linalg.norm(new - centers, axis=1).max()
                    centers = new
                    if shift < tol:
                        break
                times.append(time.perf_counter() - t0)

            if mode == "multiprocessing":
                pool.terminate()
                pool.join()
            if mode == "dask":
                client.close()
                cluster.close()

            t = float(np.mean(times))
            if mode == "sequential":
                seq_time = t
            rows.append(dict(n=n, k=k, mode=mode, workers=w, chunk_size=chunk_size,
                             tasks_per_iter=len(chunks), time=t, ms_per_iter=t / it * 1000,
                             iterations=it, inertia=inertia, speedup=seq_time / t,
                             efficiency=seq_time / t / w * 100,
                             sklearn_inertia=km.inertia_,
                             inertia_diff_pct=abs(inertia - km.inertia_) / km.inertia_ * 100))
            print(rows[-1])
            pd.DataFrame(rows).to_csv("kmeans_results_scikit.csv", index=False)  # saved after every row
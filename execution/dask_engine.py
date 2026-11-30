import time

import numpy as np
from dask.distributed import Client, LocalCluster


class DaskEngine:
    """Runs a function over many chunks on Dask workers."""

    def __init__(self, n_workers=4, threads_per_worker=1):
        self.n_workers = n_workers
        self.threads_per_worker = threads_per_worker
        self.cluster = None
        self.client = None

    # ---------- lifecycle ----------
    def start(self):
        if self.client is None:
            self.cluster = LocalCluster(
                n_workers=self.n_workers,
                threads_per_worker=self.threads_per_worker,
            )
            self.client = Client(self.cluster)
        return self

    def stop(self):
        if self.client is not None:
            self.client.close()
            self.cluster.close()
            self.client = None
            self.cluster = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    @property
    def dashboard_link(self):
        return self.client.dashboard_link if self.client else None

    # ---------- main API ----------
    def map(self, fn, chunks, retries=0, **shared):
        """
        Run fn(chunk, **shared) for every chunk on the workers.
        Large shared objects (e.g. K-Means centers) are scattered once
        to all workers instead of being re-sent with every task.
        Returns the results in the same order as chunks.
        """
        if self.client is None:
            raise RuntimeError("Engine not started. Use start() or a with-block.")

        scattered = {
            name: self.client.scatter(value, broadcast=True)
            for name, value in shared.items()
        }
        futures = [
            self.client.submit(fn, chunk, retries=retries, pure=False, **scattered)
            for chunk in chunks
        ]
        return self.client.gather(futures)


# ---------- quick test ----------
def partial_sum(chunk, scale):
    return float((chunk * scale).sum())


if __name__ == "__main__":  # required on Windows
    data = np.random.rand(5_000_000)
    chunks = np.array_split(data, 40)
    expected = float((data * 2.0).sum())

    for n in (2, 4):
        with DaskEngine(n_workers=n) as engine:
            print(f"Workers={n} | Dashboard: {engine.dashboard_link}")
            t0 = time.perf_counter()
            results = engine.map(partial_sum, chunks, scale=2.0)
            elapsed = time.perf_counter() - t0
            total = sum(results)
            print(f"  tasks={len(results)} time={elapsed:.2f}s "
                  f"correct={np.isclose(total, expected)}")
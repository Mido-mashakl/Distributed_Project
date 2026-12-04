import time

import numpy as np
from dask.distributed import Client, LocalCluster, get_worker

from execution.base import Engine, TaskError


def _timed_task(fn, chunk, **shared):
    """Runs on a Dask worker: calls fn and also reports how long it took and
    which worker ran it. Exceptions are NOT caught here, so Dask `retries` work."""
    t0 = time.perf_counter()
    result = fn(chunk, **shared)
    return result, time.perf_counter() - t0, get_worker().address


class DaskEngine(Engine):
    """Runs a function over many chunks on Dask workers (Mode 3).

    Follows the same contract as SequentialEngine and MultiprocessingEngine:
    map() returns results in chunk order, fills `last_stats`, and raises
    TaskError when tasks fail. The cluster starts on the first map() (or with
    start() / a with-block) and stops with close() / stop().
    """

    mode = "dask"

    def __init__(self, n_workers=4, threads_per_worker=1, workers=None,
                 scheduling="dynamic", **_ignored):
        super().__init__()
        # `workers` is the name make_engine() uses; `n_workers` is kept so older code works.
        self.n_workers = workers if workers is not None else n_workers
        self.workers = self.n_workers
        self.threads_per_worker = threads_per_worker
        if scheduling not in ("dynamic", "static"):
            raise ValueError("scheduling must be 'dynamic' or 'static'.")
        self.scheduling = scheduling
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

    def close(self):
        self.stop()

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

        scheduling="dynamic": a worker takes a new task as soon as it is free.
        scheduling="static":  tasks are split into one contiguous block per worker
                              before running, and each block is pinned to its worker.
        """
        self.start()  # no-op when already running
        chunks = list(chunks)
        n = len(chunks)
        results = [None] * n
        records = [{}] * n
        failures = []

        scattered = {
            name: self.client.scatter(value, broadcast=True, hash=False)
            for name, value in shared.items()
        }

        pinned = [None] * n
        if self.scheduling == "static" and n:
            addresses = list(self.client.nthreads().keys())
            for address, block in zip(addresses, np.array_split(np.arange(n), len(addresses))):
                for i in block:
                    pinned[i] = address

        start = time.perf_counter()
        futures = []
        for chunk, address in zip(chunks, pinned):
            extra = {} if address is None else {"workers": [address], "allow_other_workers": False}
            futures.append(
                self.client.submit(_timed_task, fn, chunk, retries=retries, pure=False,
                                   **extra, **scattered)
            )
            
        self._report_progress(0, 0, n)    

        for index, future in enumerate(futures):
            try:
                result, seconds, address = future.result()
                results[index] = result
                records[index] = {"index": index, "worker": address, "seconds": seconds, "ok": True}
            except Exception as exc:  # noqa: BLE001  (report every kind of task failure)
                failures.append((index, f"{type(exc).__name__}: {exc}"))
                records[index] = {"index": index, "worker": None, "seconds": 0.0, "ok": False}
            self._report_progress(index + 1 - len(failures), len(failures), n)
                            
        wall = time.perf_counter() - start

        self.last_stats = {
            "wall_time": wall,
            "workers": self.n_workers,
            "tasks_total": n,
            "tasks_done": n - len(failures),
            "tasks_failed": len(failures),
            "tasks": records,
        }
        if failures:
            raise TaskError(failures, results)
        return results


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

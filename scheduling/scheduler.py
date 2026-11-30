import time

import numpy as np
from dask.distributed import get_worker

from execution.dask_engine import DaskEngine


def timed_task(duration):
    """Simulated task: sleeps `duration` seconds, reports which worker ran it."""
    t0 = time.perf_counter()
    time.sleep(duration)
    return get_worker().address, time.perf_counter() - t0


def run_static(engine, fn, items):
    """Static: split tasks into fixed blocks BEFORE execution, one block per worker."""
    client = engine.client
    workers = list(client.nthreads().keys())
    blocks = np.array_split(np.arange(len(items)), len(workers))
    futures = [None] * len(items)
    for worker, block in zip(workers, blocks):
        for i in block:
            futures[i] = client.submit(
                fn, items[i], workers=[worker], allow_other_workers=False, pure=False
            )
    return client.gather(futures)


def run_dynamic(engine, fn, items):
    """Dynamic: submit everything; a worker takes a new task when it becomes free."""
    client = engine.client
    futures = [client.submit(fn, item, pure=False) for item in items]
    return client.gather(futures)


def busy_per_worker(results):
    busy = {}
    for addr, elapsed in results:
        busy[addr] = busy.get(addr, 0.0) + elapsed
    return busy


if __name__ == "__main__":  # required on Windows
    # Uneven tasks: the first 10 are heavy, the other 30 are light
    durations = [0.4] * 10 + [0.05] * 30

    with DaskEngine(n_workers=4) as engine:
        run_dynamic(engine, timed_task, [0.0] * 8)  # warm-up

        for name, runner in (("Static", run_static), ("Dynamic", run_dynamic)):
            t0 = time.perf_counter()
            results = runner(engine, timed_task, durations)
            total = time.perf_counter() - t0
            print(f"{name}: total={total:.2f}s")
            for k, (addr, busy) in enumerate(sorted(busy_per_worker(results).items())):
                print(f"   worker {k}: busy={busy:.2f}s")
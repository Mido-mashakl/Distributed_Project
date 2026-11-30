import os
import threading
import time

import numpy as np
import psutil

from execution.dask_engine import DaskEngine, partial_sum


def _slow_square(i):
    time.sleep(0.5)
    return i * i


def test_map_matches_sequential():
    data = np.random.rand(100_000)
    chunks = np.array_split(data, 10)

    with DaskEngine(n_workers=2) as engine:
        results = engine.map(partial_sum, chunks, scale=2.0)

    assert len(results) == 10
    assert np.isclose(sum(results), float((data * 2.0).sum()))


def test_survives_worker_failure():
    with DaskEngine(n_workers=3) as engine:
        client = engine.client
        victim_pid = list(client.run(os.getpid).values())[0]

        futures = [client.submit(_slow_square, i, pure=False) for i in range(20)]

        def killer():
            time.sleep(1)
            psutil.Process(victim_pid).kill()

        threading.Thread(target=killer, daemon=True).start()
        results = client.gather(futures)

    assert results == [i * i for i in range(20)]
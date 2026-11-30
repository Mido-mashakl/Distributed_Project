import os
import threading
import time

import psutil

from execution.dask_engine import DaskEngine


def slow_task(i):
    time.sleep(0.5)
    return i * i


if __name__ == "__main__":  # required on Windows
    with DaskEngine(n_workers=4) as engine:
        client = engine.client

        # 1) learn each worker's process id BEFORE starting the work
        pids = client.run(os.getpid)  # {worker_address: pid}
        victim_addr, victim_pid = list(pids.items())[0]
        print(f"Workers before: {len(client.nthreads())}")

        # 2) submit 40 tasks
        futures = [client.submit(slow_task, i, pure=False) for i in range(40)]

        # 3) after 2 seconds, kill one worker process while tasks are running
        def killer():
            time.sleep(2)
            print(f"[FAILURE] killing worker {victim_addr} (pid={victim_pid})")
            psutil.Process(victim_pid).kill()

        threading.Thread(target=killer, daemon=True).start()

        # 4) collect the results
        t0 = time.perf_counter()
        results = client.gather(futures)
        elapsed = time.perf_counter() - t0

        print(f"Finished in {elapsed:.2f}s")
        print(f"All results correct: {results == [i * i for i in range(40)]}")
        time.sleep(3)  # give Dask time to restart the killed worker
        print(f"Workers after: {len(client.nthreads())}")
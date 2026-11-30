import os
import threading
import time

import psutil

from execution.dask_engine import DaskEngine


class FailureMonitor:
    """Watches the cluster and records worker failure / recovery events.
    on_event(event_dict) is an optional callback (the GUI can use it)."""

    def __init__(self, client, interval=0.2, on_event=None):
        self.client = client
        self.interval = interval
        self.on_event = on_event
        self.events = []
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None

    def start(self):
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _emit(self, kind, worker, active):
        event = {
            "time": round(time.perf_counter() - self._t0, 2),
            "type": kind,  # "worker_lost" or "worker_joined"
            "worker": worker,
            "active_workers": active,
        }
        self.events.append(event)
        if self.on_event:
            self.on_event(event)

    def _loop(self):
        known = set(self.client.nthreads().keys())
        while not self._stop.is_set():
            try:
                current = set(self.client.nthreads().keys())
            except Exception:
                break  # client closed
            for addr in known - current:
                self._emit("worker_lost", addr, len(current))
            for addr in current - known:
                self._emit("worker_joined", addr, len(current))
            known = current
            time.sleep(self.interval)


def slow_task(i):
    time.sleep(0.5)
    return i * i


if __name__ == "__main__":  # required on Windows
    with DaskEngine(n_workers=4) as engine:
        client = engine.client
        monitor = FailureMonitor(client, on_event=lambda e: print("EVENT:", e)).start()

        pids = client.run(os.getpid)
        victim_addr, victim_pid = list(pids.items())[0]

        futures = [client.submit(slow_task, i, pure=False) for i in range(40)]

        def killer():
            time.sleep(2)
            psutil.Process(victim_pid).kill()

        threading.Thread(target=killer, daemon=True).start()

        results = client.gather(futures)
        time.sleep(3)  # wait for the restarted worker to rejoin
        monitor.stop()

        print("All results correct:", results == [i * i for i in range(40)])
        print(f"Total events recorded: {len(monitor.events)}")
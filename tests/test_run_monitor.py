import time

from monitoring.run_monitor import RunMonitor

KEYS = {
    "running", "elapsed_s", "cpu_percent", "ram_percent", "ram_used_mb", "peak_ram_mb",
    "active_workers", "completed_tasks", "failed_tasks", "total_tasks", "progress_percent",
}


def test_snapshot_before_start():
    snap = RunMonitor().snapshot()
    assert KEYS <= snap.keys()
    assert snap["running"] is False
    assert snap["progress_percent"] == 0.0


def test_progress_workers_and_stop():
    m = RunMonitor(interval=0.1)
    m.start(total_tasks=10, workers=4)
    m.report(done=4, failed=1)
    time.sleep(0.25)
    snap = m.snapshot()
    assert snap["running"] is True
    assert snap["active_workers"] == 4
    assert snap["progress_percent"] == 50.0

    final = m.stop()
    assert final["running"] is False
    assert final["active_workers"] == 0
    assert final["elapsed_s"] > 0
    time.sleep(0.1)
    assert m.snapshot()["elapsed_s"] == final["elapsed_s"]  # frozen after stop


def test_progress_capped_at_100():
    m = RunMonitor(interval=0.1)
    m.start(total_tasks=2, workers=1)
    m.report(done=5)
    assert m.snapshot()["progress_percent"] == 100.0
    m.stop()
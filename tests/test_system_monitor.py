import time

import pytest

from monitoring.system_monitor import SystemMonitor, get_system_snapshot


def test_snapshot_keys():
    snap = get_system_snapshot()
    assert {"timestamp", "cpu_percent", "ram_percent", "ram_used_mb"} <= snap.keys()


def test_invalid_interval():
    with pytest.raises(ValueError):
        SystemMonitor(interval=0)


def test_monitor_collects_and_stops():
    monitor = SystemMonitor(interval=0.1)
    monitor.start()
    time.sleep(0.35)
    samples = monitor.stop()
    assert len(samples) >= 2
    count = len(monitor.get_snapshots())
    time.sleep(0.25)
    assert len(monitor.get_snapshots()) == count  # stopped, no new samples


def test_clear():
    monitor = SystemMonitor(interval=0.1)
    monitor.start()
    time.sleep(0.15)
    monitor.stop()
    monitor.clear()
    assert monitor.get_snapshots() == []
import pytest
from monitoring.performance_metrics import speedup, efficiency, worker_utilization, load_imbalance


def test_speedup():
    assert speedup(100, 25) == 4.0


def test_speedup_zero_time():
    with pytest.raises(ValueError):
        speedup(100, 0)


def test_efficiency():
    assert efficiency(4.0, 4) == 100.0
    assert efficiency(2.0, 4) == 50.0
    
    
def test_worker_utilization():
    stats = [{"busy_time": 1.0}, {"busy_time": 1.0}]
    assert worker_utilization(stats, workers=2, compute_time=2.0) == 50.0


def test_worker_utilization_zero_compute_time():
    assert worker_utilization([], workers=2, compute_time=0) == 0.0


def test_load_imbalance_balanced():
    assert load_imbalance([{"busy_time": 1.0}, {"busy_time": 1.0}], workers=2) == 1.0


def test_load_imbalance_counts_idle_worker():
    # one of 2 workers did everything: max = 2, mean = 1
    assert load_imbalance([{"busy_time": 2.0}], workers=2) == 2.0


def test_invalid_workers():
    with pytest.raises(ValueError):
        worker_utilization([], 0, 1.0)
    with pytest.raises(ValueError):
        load_imbalance([], 0)
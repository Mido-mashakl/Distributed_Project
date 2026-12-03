import pytest
from monitoring.performance_metrics import speedup, efficiency


def test_speedup():
    assert speedup(100, 25) == 4.0


def test_speedup_zero_time():
    with pytest.raises(ValueError):
        speedup(100, 0)


def test_efficiency():
    assert efficiency(4.0, 4) == 100.0
    assert efficiency(2.0, 4) == 50.0
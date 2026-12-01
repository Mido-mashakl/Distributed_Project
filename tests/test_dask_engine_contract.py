"""DaskEngine must follow the same contract as the other two engines."""

import pytest

from execution.base import Engine, TaskError
from execution.dask_engine import DaskEngine
from execution.sequential import SequentialEngine
from tests.helpers import fail_on_three, square_sum

CHUNKS = [list(range(i, i + 50)) for i in range(0, 400, 50)]


@pytest.fixture(scope="module")
def engine():
    with DaskEngine(n_workers=2) as e:
        yield e


def test_is_an_engine():
    assert issubclass(DaskEngine, Engine)
    assert DaskEngine.mode == "dask"


def test_same_result_and_order_as_sequential(engine):
    with SequentialEngine() as seq:
        expected = seq.map(square_sum, CHUNKS, scale=2)
    assert engine.map(square_sum, CHUNKS, scale=2) == expected


def test_stats_have_the_same_keys_as_sequential(engine):
    engine.map(square_sum, CHUNKS)
    with SequentialEngine() as seq:
        seq.map(square_sum, CHUNKS)
        assert engine.last_stats.keys() == seq.last_stats.keys()
        assert engine.last_stats["tasks"][0].keys() == seq.last_stats["tasks"][0].keys()
    s = engine.last_stats
    assert s["workers"] == 2
    assert s["tasks_total"] == s["tasks_done"] == len(CHUNKS)
    assert [t["index"] for t in s["tasks"]] == list(range(len(CHUNKS)))
    assert all(t["ok"] and t["seconds"] >= 0 and t["worker"] for t in s["tasks"])


def test_failed_task_is_reported_and_engine_stays_usable(engine):
    with pytest.raises(TaskError) as info:
        engine.map(fail_on_three, [0, 1, 2, 3, 4])
    err = info.value
    assert [i for i, _ in err.failures] == [3]
    assert "ValueError" in err.failures[0][1]
    assert err.partial_results == [0, 1, 2, None, 4]
    assert engine.last_stats["tasks_failed"] == 1
    assert engine.map(square_sum, CHUNKS[:2]) == [square_sum(c) for c in CHUNKS[:2]]


def test_empty_input(engine):
    assert engine.map(square_sum, []) == []
    assert engine.last_stats["tasks_total"] == 0


def test_starts_automatically_and_close_stops_it():
    e = DaskEngine(workers=2)
    assert e.client is None
    assert e.map(square_sum, CHUNKS[:2]) == [square_sum(c) for c in CHUNKS[:2]]
    assert e.client is not None
    e.close()
    assert e.client is None
    e.close()  # safe twice


def test_static_scheduling_pins_each_block_to_one_worker():
    with DaskEngine(workers=2, scheduling="static") as e:
        e.map(square_sum, CHUNKS)  # 8 tasks, 2 workers -> blocks [0..3] and [4..7]
        workers = [t["worker"] for t in e.last_stats["tasks"]]
    assert len(set(workers[:4])) == 1
    assert len(set(workers[4:])) == 1
    assert workers[0] != workers[4]


def test_bad_scheduling():
    with pytest.raises(ValueError):
        DaskEngine(workers=2, scheduling="random")

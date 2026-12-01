import pytest

from execution.base import TaskError
from execution.multiprocessing_engine import MultiprocessingEngine
from execution.sequential import SequentialEngine
from tests.helpers import fail_on_three, square_sum

CHUNKS = [list(range(i, i + 50)) for i in range(0, 400, 50)]


def test_same_result_and_order_as_a_plain_loop():
    with SequentialEngine() as engine:
        assert engine.map(square_sum, CHUNKS) == [square_sum(c) for c in CHUNKS]


def test_shared_arguments_reach_the_task():
    with SequentialEngine() as engine:
        out = engine.map(square_sum, CHUNKS, scale=3)
    assert out == [square_sum(c, scale=3) for c in CHUNKS]


def test_same_result_as_multiprocessing_engine():
    with SequentialEngine() as seq, MultiprocessingEngine(workers=2) as mp_engine:
        assert seq.map(square_sum, CHUNKS, scale=2) == mp_engine.map(square_sum, CHUNKS, scale=2)


def test_stats_have_the_same_keys_as_multiprocessing_engine():
    with SequentialEngine() as seq, MultiprocessingEngine(workers=2) as mp_engine:
        seq.map(square_sum, CHUNKS)
        mp_engine.map(square_sum, CHUNKS)
        assert seq.last_stats.keys() == mp_engine.last_stats.keys()
        assert seq.last_stats["tasks"][0].keys() == mp_engine.last_stats["tasks"][0].keys()


def test_stats_values():
    with SequentialEngine() as engine:
        engine.map(square_sum, CHUNKS)
        s = engine.last_stats
    assert s["workers"] == 1
    assert s["tasks_total"] == s["tasks_done"] == len(CHUNKS)
    assert s["tasks_failed"] == 0
    assert s["wall_time"] >= sum(t["seconds"] for t in s["tasks"]) - 1e-6
    assert [t["index"] for t in s["tasks"]] == list(range(len(CHUNKS)))


def test_failed_task_is_reported_and_others_still_run():
    with SequentialEngine() as engine:
        with pytest.raises(TaskError) as info:
            engine.map(fail_on_three, [0, 1, 2, 3, 4])
        err = info.value
        assert [i for i, _ in err.failures] == [3]
        assert "ValueError" in err.failures[0][1]
        assert err.partial_results == [0, 1, 2, None, 4]
        assert engine.last_stats["tasks_failed"] == 1
        assert engine.last_stats["tasks_done"] == 4


def test_empty_input():
    with SequentialEngine() as engine:
        assert engine.map(square_sum, []) == []
        assert engine.last_stats["tasks_total"] == 0


def test_extra_options_are_ignored_so_make_engine_can_build_every_mode():
    engine = SequentialEngine(workers=8, scheduling="static")
    assert engine.workers == 1
    assert engine.map(square_sum, CHUNKS[:2]) == [square_sum(c) for c in CHUNKS[:2]]

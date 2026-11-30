import pytest

from execution.base import TaskError
from execution.multiprocessing_engine import MultiprocessingEngine
from tests.helpers import fail_on_three, slow_if_first, square_sum

CHUNKS = [list(range(i, i + 50)) for i in range(0, 400, 50)]


def test_same_result_and_order_as_a_plain_loop():
    expected = [square_sum(c) for c in CHUNKS]
    with MultiprocessingEngine(workers=2) as engine:
        assert engine.map(square_sum, CHUNKS) == expected


def test_shared_arguments_reach_the_task():
    with MultiprocessingEngine(workers=2) as engine:
        out = engine.map(square_sum, CHUNKS, scale=3)
    assert out == [square_sum(c, scale=3) for c in CHUNKS]


@pytest.mark.parametrize("scheduling", ["dynamic", "static"])
def test_both_scheduling_modes_give_the_same_result(scheduling):
    expected = [square_sum(c) for c in CHUNKS]
    with MultiprocessingEngine(workers=2, scheduling=scheduling) as engine:
        assert engine.map(square_sum, CHUNKS) == expected


def test_stats_are_filled():
    with MultiprocessingEngine(workers=2) as engine:
        engine.map(square_sum, CHUNKS)
        s = engine.last_stats
    assert s["tasks_total"] == s["tasks_done"] == len(CHUNKS)
    assert s["tasks_failed"] == 0
    assert s["workers"] == 2
    assert s["wall_time"] > 0
    assert [t["index"] for t in s["tasks"]] == list(range(len(CHUNKS)))
    assert all(t["ok"] and t["seconds"] >= 0 for t in s["tasks"])


def test_pool_is_reused_between_calls():
    with MultiprocessingEngine(workers=2) as engine:
        engine.map(square_sum, CHUNKS)
        first = engine._pool
        engine.map(square_sum, CHUNKS)
        assert engine._pool is first


def test_failed_task_is_reported_and_others_still_run():
    with MultiprocessingEngine(workers=2) as engine:
        with pytest.raises(TaskError) as info:
            engine.map(fail_on_three, [0, 1, 2, 3, 4])
        err = info.value
        assert [i for i, _ in err.failures] == [3]
        assert "ValueError" in err.failures[0][1]
        assert err.partial_results == [0, 1, 2, None, 4]
        assert engine.last_stats["tasks_failed"] == 1
        assert engine.last_stats["tasks_done"] == 4
        # the engine is still usable after a task failure
        assert engine.map(square_sum, CHUNKS[:2]) == [square_sum(c) for c in CHUNKS[:2]]


def test_dynamic_is_not_slower_than_static_when_one_task_is_slow():
    """Task 0 is slow. Static gives worker 1 the whole first block, dynamic lets
    the other worker take the remaining tasks, so dynamic should finish first."""
    chunks = list(range(8))
    with MultiprocessingEngine(workers=2, scheduling="static") as engine:
        engine.map(slow_if_first, chunks)
        static_time = engine.last_stats["wall_time"]
    with MultiprocessingEngine(workers=2, scheduling="dynamic") as engine:
        engine.map(slow_if_first, chunks)
        dynamic_time = engine.last_stats["wall_time"]
    assert dynamic_time <= static_time + 0.05


def test_empty_input():
    with MultiprocessingEngine(workers=2) as engine:
        assert engine.map(square_sum, []) == []
        assert engine.last_stats["tasks_total"] == 0


def test_close_is_safe_twice():
    engine = MultiprocessingEngine(workers=1)
    engine.map(square_sum, CHUNKS[:1])
    engine.close()
    engine.close()


def test_bad_arguments():
    with pytest.raises(ValueError):
        MultiprocessingEngine(workers=0)
    with pytest.raises(ValueError):
        MultiprocessingEngine(workers=2, scheduling="random")

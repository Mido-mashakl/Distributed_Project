import numpy as np
import pytest

from execution.dask_engine import DaskEngine
from execution.sequential import SequentialEngine
from tests.helpers import square_sum


def column_sum(chunk, scale=1.0):
    return float(chunk.sum() * scale)


def big_chunks(n=4):
    rng = np.random.default_rng(0)
    return [rng.normal(size=(50_000, 3)) for _ in range(n)]  # 1.2 MB each


@pytest.fixture(scope="module")
def engine():
    with DaskEngine(workers=2) as e:
        yield e


def test_big_numpy_chunks_are_sent_once_and_reused(engine):
    chunks = big_chunks()
    expected = SequentialEngine().map(column_sum, chunks, scale=2.0)
    first = engine.map(column_sum, chunks, scale=2.0)
    cached = engine._chunk_cache
    assert cached is not None and all(a is b for a, b in zip(cached[1], chunks))
    second = engine.map(column_sum, chunks, scale=3.0)  # same objects, new shared value
    assert engine._chunk_cache is cached                  # not scattered again
    assert first == pytest.approx(expected)
    assert second == pytest.approx([v * 1.5 for v in expected])
    assert engine.last_stats["tasks_done"] == len(chunks)


def test_a_different_chunk_list_replaces_the_cache(engine):
    a, b = big_chunks(), big_chunks()
    engine.map(column_sum, a)
    key_a = engine._chunk_cache[0]
    out = engine.map(column_sum, b)
    assert engine._chunk_cache[0] != key_a
    assert out == pytest.approx([float(c.sum()) for c in b])


def test_small_or_non_numpy_chunks_are_not_cached(engine):
    engine.map(column_sum, big_chunks())
    assert engine._chunk_cache is not None
    small = [np.ones(100) for _ in range(4)]
    assert engine.map(column_sum, small) == [100.0] * 4
    assert engine._chunk_cache is None
    engine.map(column_sum, big_chunks())
    assert engine.map(square_sum, [list(range(5)), list(range(6))]) == [square_sum(list(range(5))), square_sum(list(range(6)))]
    assert engine._chunk_cache is None


def test_cache_is_dropped_on_stop_and_the_engine_still_works_after_restart():
    engine = DaskEngine(workers=2)
    chunks = big_chunks(2)
    engine.map(column_sum, chunks)
    assert engine._chunk_cache is not None
    engine.stop()
    assert engine._chunk_cache is None
    assert engine.map(column_sum, chunks) == pytest.approx([float(c.sum()) for c in chunks])
    engine.close()


def test_static_scheduling_works_with_cached_chunks():
    with DaskEngine(workers=2, scheduling="static") as e:
        chunks = big_chunks()
        for _ in range(2):
            assert e.map(column_sum, chunks) == pytest.approx([float(c.sum()) for c in chunks])


def boom_on_marked(chunk):
    if chunk[0, 0] == 999.0:
        raise ValueError("boom")
    return 1


def test_a_failing_task_with_cached_chunks_is_still_reported():
    from execution.base import TaskError
    chunks = big_chunks(3)
    chunks[1][0, 0] = 999.0
    with DaskEngine(workers=2) as e:
        with pytest.raises(TaskError) as info:
            e.map(boom_on_marked, chunks)
        assert [i for i, _ in info.value.failures] == [1]
        assert info.value.partial_results == [1, None, 1]

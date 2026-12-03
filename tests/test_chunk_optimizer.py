import pytest

from execution.base import Engine
from monitoring.chunk_optimizer import (
    evaluate_chunk_sizes,
    format_chunk_report,
    make_chunks,
    rank_chunk_results,
)


class DummyEngine(Engine):
    mode = "dummy"

    def map(self, fn, chunks, **shared):
        self.last_stats = {
            "wall_time": len(chunks) * 0.05 + 0.1,
            "workers": 2,
            "tasks_done": len(chunks),
            "tasks_failed": 0,
            "tasks": [{"seconds": 0.02} for _ in chunks],
        }
        return [fn(c, **shared) for c in chunks]


def sum_chunk(chunk, **shared):
    return sum(chunk)


def test_make_chunks_splits_correctly():
    chunks = make_chunks(list(range(10)), 3)
    assert chunks == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]


def test_make_chunks_invalid_size():
    with pytest.raises(ValueError):
        make_chunks([1, 2, 3], 0)


def test_evaluate_picks_fewest_chunks_for_dummy():
    out = evaluate_chunk_sizes(DummyEngine(), sum_chunk, list(range(100)), [10, 25, 50])
    assert out["best_chunk_size"] == 50
    assert [r["num_chunks"] for r in out["results"]] == [10, 4, 2]


def test_evaluate_empty_sizes():
    with pytest.raises(ValueError):
        evaluate_chunk_sizes(DummyEngine(), sum_chunk, [1, 2], [])


def test_evaluate_with_memory_records_peak():
    out = evaluate_chunk_sizes(
        DummyEngine(), sum_chunk, list(range(100)), [50], measure_memory=True
    )
    assert out["results"][0]["summary"]["peak_memory_mb"] > 0


def test_rank_orders_by_time_and_puts_bad_rows_last():
    rows = [
        {"chunk_size": 1, "summary": {"execution_time": 3.0}},
        {"chunk_size": 2, "summary": None},
        {"chunk_size": 3, "summary": {"execution_time": 1.0}},
    ]
    assert [r["chunk_size"] for r in rank_chunk_results(rows)] == [3, 1, 2]


def test_format_report_marks_best():
    out = evaluate_chunk_sizes(DummyEngine(), sum_chunk, list(range(100)), [10, 50])
    report = format_chunk_report(out)
    assert "<- best" in report
    assert "Best chunk_size: 50" in report
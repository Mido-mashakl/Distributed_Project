import pytest

from execution.base import Engine, TaskError
from execution.multiprocessing_engine import MultiprocessingEngine
from execution.sequential import SequentialEngine
from scheduling import load_balancer as lb
from tests.helpers import square_sum
from tests.sample_data import stats_from_simulation

UNEVEN = [0.4] * 10 + [0.05] * 30  # 10 heavy tasks first, then 30 light ones


def total_len(chunk, offset=0):
    return len(chunk) + offset


class RecordingEngine(Engine):
    """A fake engine that records how it was called, so no processes are needed."""

    mode = "fake"

    def __init__(self, scheduling="static", workers=2, fail_position=None):
        super().__init__()
        self.scheduling = scheduling
        self.workers = workers
        self.fail_position = fail_position
        self.calls = 0
        self.seen_chunks = None
        self.seen_scheduling = None

    def map(self, fn, chunks, **shared):
        self.calls += 1
        self.seen_chunks = list(chunks)
        self.seen_scheduling = self.scheduling
        results = [fn(c, **shared) for c in chunks]
        self.last_stats = {
            "wall_time": 1.0, "workers": self.workers, "tasks_total": len(chunks),
            "tasks_done": len(chunks), "tasks_failed": 0,
            "tasks": [{"index": i, "worker": i % self.workers, "seconds": float(len(c)), "ok": True}
                      for i, c in enumerate(chunks)],
        }
        if self.fail_position is not None:
            partial = list(results)
            partial[self.fail_position] = None
            raise TaskError([(self.fail_position, "ValueError: boom")], partial)
        return results


# ----------------------------------------------------------------------------
# Measuring and detecting
# ----------------------------------------------------------------------------
def test_busy_times_are_summed_per_worker():
    stats = {"workers": 2, "tasks": [
        {"index": 0, "worker": "a", "seconds": 1.0},
        {"index": 1, "worker": "b", "seconds": 0.5},
        {"index": 2, "worker": "a", "seconds": 2.0},
    ]}
    assert lb.worker_busy_times(stats) == {"a": 3.0, "b": 0.5}
    assert lb.tasks_per_worker(stats) == {"a": 2, "b": 1}


def test_a_worker_without_tasks_counts_as_idle():
    stats = {"workers": 3, "tasks": [
        {"index": 0, "worker": "a", "seconds": 1.0},
        {"index": 1, "worker": "b", "seconds": 1.0},
    ]}
    busy = lb.worker_busy_times(stats)
    assert len(busy) == 3
    assert sorted(busy.values()) == [0.0, 1.0, 1.0]
    assert sorted(lb.tasks_per_worker(stats).values()) == [0, 1, 1]
    assert "1 worker(s) received no task." in lb.analyze(stats).notes


def test_failed_tasks_without_a_worker_are_skipped():
    stats = {"workers": 1, "tasks": [
        {"index": 0, "worker": "a", "seconds": 1.0},
        {"index": 1, "worker": None, "seconds": 0.0, "ok": False},
    ]}
    assert lb.worker_busy_times(stats) == {"a": 1.0}


def test_imbalance_ratio_and_cv():
    assert lb.imbalance_ratio([1, 1, 1, 1]) == pytest.approx(1.0)
    assert lb.imbalance_ratio([4, 0, 0, 0]) == pytest.approx(4.0)
    assert lb.imbalance_ratio([]) == 1.0
    assert lb.imbalance_ratio([0, 0]) == 1.0
    assert lb.coefficient_of_variation([2, 2, 2]) == pytest.approx(0.0)
    assert lb.coefficient_of_variation([4, 0, 0, 0]) > 1.0
    assert lb.coefficient_of_variation([]) == 0.0


def test_analyze_flags_an_imbalanced_run():
    report = lb.analyze(stats_from_simulation(UNEVEN, 4, "static"), strategy="static")
    assert report.imbalanced
    assert report.imbalance_ratio == pytest.approx(4.0 / (5.5 / 4))
    assert report.balance_efficiency == pytest.approx(1 / report.imbalance_ratio)
    assert report.n_workers == 4
    assert report.slowest_worker != report.fastest_worker
    assert report.strategy == "static"
    assert "IMBALANCED" in report.describe()


def test_analyze_accepts_a_balanced_run():
    report = lb.analyze(stats_from_simulation(UNEVEN, 4, "dynamic", wall_factor=1.1), strategy="dynamic")
    assert not report.imbalanced
    assert report.imbalance_ratio < lb.IMBALANCE_THRESHOLD
    assert 0.8 < report.mean_utilization < 1.0  # busy time / (slightly longer) wall time
    assert "balanced" in report.describe()


def test_analyze_one_worker_is_never_imbalanced():
    report = lb.analyze({"workers": 1, "wall_time": 2.0,
                         "tasks": [{"index": 0, "worker": 1, "seconds": 2.0}]})
    assert not report.imbalanced
    assert "nothing to balance" in lb.recommendation(report)


def test_analyze_empty_stats():
    report = lb.analyze({})
    assert report.n_workers == 0
    assert not report.imbalanced
    assert report.mean_utilization is None


def test_recommendation_depends_on_the_strategy():
    base = stats_from_simulation(UNEVEN, 4, "static")
    assert "dynamic" in lb.recommendation(lb.analyze(base, strategy="static"))
    assert "longest tasks first" in lb.recommendation(lb.analyze(base, strategy="dynamic"))
    assert "smaller chunk" in lb.recommendation(lb.analyze(base, strategy="lpt"))
    assert "balanced" in lb.recommendation(
        lb.analyze(stats_from_simulation(UNEVEN, 4, "lpt"), strategy="lpt"))


# ----------------------------------------------------------------------------
# Simulation and ordering
# ----------------------------------------------------------------------------
def test_lpt_order_is_longest_first_and_stable():
    assert lb.lpt_order([1, 5, 3, 5]) == [1, 3, 2, 0]
    assert lb.lpt_order([]) == []


def test_simulation_static_is_much_worse_than_dynamic_on_uneven_work():
    static = lb.simulate(UNEVEN, 4, "static")
    dynamic = lb.simulate(UNEVEN, 4, "dynamic")
    lpt = lb.simulate(UNEVEN, 4, "lpt")
    assert static["makespan"] == pytest.approx(4.0)  # worker 1 gets all 10 heavy tasks
    assert dynamic["makespan"] < static["makespan"] / 2
    assert lpt["makespan"] <= dynamic["makespan"] + 1e-9
    for sim in (static, dynamic, lpt):
        assert sum(sim["busy"]) == pytest.approx(sum(UNEVEN))
        assert len(sim["assignment"]) == len(UNEVEN)


def test_lpt_beats_dynamic_when_the_big_task_comes_last():
    durations = [1, 1, 1, 1, 4]
    assert lb.simulate(durations, 2, "dynamic")["makespan"] == pytest.approx(6.0)
    assert lb.simulate(durations, 2, "lpt")["makespan"] == pytest.approx(4.0)


def test_static_simulation_uses_contiguous_blocks():
    assignment = lb.simulate([1] * 8, 4, "static")["assignment"]
    assert assignment == [0, 0, 1, 1, 2, 2, 3, 3]


def test_simulation_rejects_bad_arguments():
    with pytest.raises(ValueError):
        lb.simulate([1], 2, "random")
    with pytest.raises(ValueError):
        lb.simulate([1], 0, "static")


def test_simulation_with_no_tasks():
    assert lb.simulate([], 3, "lpt")["makespan"] == 0.0


def test_estimate_costs_sources():
    chunks = [[0], [0, 0, 0], [0, 0]]
    assert lb.estimate_costs(chunks) == [1.0, 3.0, 2.0]                       # chunk length
    assert lb.estimate_costs(chunks, costs=[5, 1, 2]) == [5.0, 1.0, 2.0]      # explicit list
    assert lb.estimate_costs(chunks, costs=lambda c: sum(c) + 7) == [7.0, 7.0, 7.0]
    assert lb.estimate_costs([0.1, 0.2]) == [1.0, 1.0]                        # no length: all equal
    previous = {"tasks": [{"index": 0, "seconds": 9.0}, {"index": 1, "seconds": 1.0},
                          {"index": 2, "seconds": 4.0}]}
    assert lb.estimate_costs(chunks, previous_stats=previous) == [9.0, 1.0, 4.0]
    # measured times of a run with a different number of tasks are not used
    assert lb.estimate_costs(chunks, previous_stats={"tasks": [{"index": 0, "seconds": 9.0}]}) == [1.0, 3.0, 2.0]
    with pytest.raises(ValueError):
        lb.estimate_costs(chunks, costs=[1, 2])


# ----------------------------------------------------------------------------
# balanced_map
# ----------------------------------------------------------------------------
CHUNKS = [[0] * 1, [0] * 5, [0] * 3, [0] * 4]


def test_lpt_submits_longest_first_but_returns_results_in_original_order():
    engine = RecordingEngine(scheduling="static")
    results = lb.balanced_map(engine, total_len, CHUNKS, strategy="lpt", offset=100)
    assert [len(c) for c in engine.seen_chunks] == [5, 4, 3, 1]
    assert results == [101, 105, 103, 104]
    assert engine.seen_scheduling == "dynamic"
    assert engine.scheduling == "static"  # restored


def test_stats_refer_to_the_original_positions_after_lpt():
    engine = RecordingEngine()
    lb.balanced_map(engine, total_len, CHUNKS, strategy="lpt")
    tasks = engine.last_stats["tasks"]
    assert [t["index"] for t in tasks] == [0, 1, 2, 3]
    assert [t["seconds"] for t in tasks] == [1.0, 5.0, 3.0, 4.0]  # seconds of chunk 0, 1, 2, 3
    assert engine.last_stats["strategy"] == "lpt"


def test_static_and_dynamic_keep_the_original_order():
    for strategy, expected_scheduling in (("static", "static"), ("dynamic", "dynamic")):
        engine = RecordingEngine(scheduling="dynamic" if strategy == "static" else "static")
        results = lb.balanced_map(engine, total_len, CHUNKS, strategy=strategy)
        assert engine.seen_chunks == CHUNKS
        assert engine.seen_scheduling == expected_scheduling
        assert results == [1, 5, 3, 4]


def test_explicit_costs_decide_the_lpt_order():
    engine = RecordingEngine()
    lb.balanced_map(engine, total_len, CHUNKS, strategy="lpt", costs=[10, 1, 2, 3])
    assert [len(c) for c in engine.seen_chunks] == [1, 4, 3, 5]


def test_lpt_learns_from_the_previous_run():
    engine = RecordingEngine()
    lb.balanced_map(engine, total_len, CHUNKS, strategy="static")   # records per-task seconds
    engine.last_stats["tasks"][0]["seconds"] = 99.0                 # chunk 0 turned out to be slow
    lb.balanced_map(engine, total_len, CHUNKS, strategy="lpt")
    assert len(engine.seen_chunks[0]) == 1                          # so it is submitted first


def test_task_failures_are_reported_with_original_indices():
    engine = RecordingEngine(scheduling="static", fail_position=0)  # first SUBMITTED task fails
    with pytest.raises(TaskError) as info:
        lb.balanced_map(engine, total_len, CHUNKS, strategy="lpt")
    error = info.value
    assert error.failures == [(1, "ValueError: boom")]              # chunk 1 was submitted first
    assert error.partial_results == [1, None, 3, 4]
    assert engine.scheduling == "static"                            # restored even on failure


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        lb.balanced_map(RecordingEngine(), total_len, CHUNKS, strategy="random")


def test_empty_input():
    assert lb.balanced_map(RecordingEngine(), total_len, [], strategy="lpt") == []


def test_engines_without_a_scheduling_option_still_work():
    with SequentialEngine() as engine:
        assert not hasattr(engine, "scheduling")
        out = lb.balanced_map(engine, total_len, CHUNKS, strategy="lpt", offset=1)
        assert not hasattr(engine, "scheduling")
    assert out == [2, 6, 4, 5]


def test_real_multiprocessing_engine_gives_the_same_result_with_every_strategy():
    chunks = [list(range(n)) for n in (3, 40, 10, 25)]
    expected = [square_sum(c, scale=2) for c in chunks]
    with MultiprocessingEngine(workers=2, scheduling="static") as engine:
        for strategy in lb.STRATEGIES:
            assert lb.balanced_map(engine, square_sum, chunks, strategy=strategy, scale=2) == expected
            assert engine.last_stats["strategy"] == strategy
        assert engine.scheduling == "static"


# ----------------------------------------------------------------------------
# compare_strategies / improvement / table
# ----------------------------------------------------------------------------
def test_compare_strategies_returns_one_report_per_strategy():
    engine = RecordingEngine()
    reports = lb.compare_strategies(engine, total_len, CHUNKS)
    assert [r.strategy for r in reports] == list(lb.STRATEGIES)
    assert engine.calls == 1 + 3  # one warm-up, then one run per strategy


def test_compare_strategies_without_warmup_and_with_a_subset():
    engine = RecordingEngine()
    reports = lb.compare_strategies(engine, total_len, CHUNKS, strategies=("static", "lpt"), warmup=False)
    assert [r.strategy for r in reports] == ["static", "lpt"]
    assert engine.calls == 2


def test_compare_strategies_on_a_real_engine():
    chunks = [list(range(n)) for n in (3, 40, 10, 25, 8, 30)]
    with MultiprocessingEngine(workers=2) as engine:
        reports = lb.compare_strategies(engine, square_sum, chunks)
    assert [r.strategy for r in reports] == list(lb.STRATEGIES)
    for report in reports:
        assert report.n_workers == 2
        assert report.wall_time > 0
        assert report.imbalance_ratio >= 1.0
        assert sum(report.tasks.values()) == len(chunks)


def test_improvement_between_two_reports():
    before = lb.analyze(stats_from_simulation(UNEVEN, 4, "static"), strategy="static")
    after = lb.analyze(stats_from_simulation(UNEVEN, 4, "lpt"), strategy="lpt")
    gain = lb.improvement(before, after)
    assert gain["time_saved_pct"] > 50
    assert gain["imbalance_after"] < gain["imbalance_before"]
    assert gain["imbalance_reduction_pct"] > 50
    assert gain["speedup_vs_before"] > 2
    same = lb.improvement(before, before)
    assert same["time_saved_pct"] == pytest.approx(0.0)


def test_comparison_table_has_one_row_per_report():
    reports = [lb.analyze(stats_from_simulation(UNEVEN, 4, s), strategy=s) for s in lb.STRATEGIES]
    table = lb.comparison_table(reports)
    assert list(table["strategy"]) == list(lb.STRATEGIES)
    assert {"wall_time", "imbalance_ratio", "balance_efficiency", "imbalanced"} <= set(table.columns)
    assert bool(table.loc[0, "imbalanced"]) and not bool(table.loc[2, "imbalanced"])

import pandas as pd
import pytest

from scheduling.load_balancer import analyze
from tests.sample_data import make_results, stats_from_simulation
from visualization import reports
from visualization.charts import add_speedup_efficiency, execution_time_comparison, speedup_chart

UNEVEN = [0.4] * 10 + [0.05] * 30


@pytest.fixture
def results():
    return make_results()


@pytest.fixture
def load_reports():
    return [analyze(stats_from_simulation(UNEVEN, 4, s), strategy=s) for s in ("static", "dynamic", "lpt")]


def assert_pdf(path):
    data = path.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 2000
    assert b"%%EOF" in data[-1024:]


# ----------------------------------------------------------------------------
# CSV
# ----------------------------------------------------------------------------
def test_csv_round_trip_and_parent_folder_is_created(tmp_path, results):
    path = reports.export_csv(results, tmp_path / "deep" / "folder" / "results.csv")
    back = pd.read_csv(path)
    assert list(back.columns) == list(results.columns)
    assert len(back) == len(results)
    assert back["time"].tolist() == pytest.approx(results["time"].tolist())


def test_csv_accepts_a_list_of_dicts_and_a_csv_path(tmp_path):
    rows = [{"mode": "sequential", "workers": 1, "time": 1.5}]
    first = reports.export_csv(rows, tmp_path / "a.csv")
    second = reports.export_csv(first, tmp_path / "b.csv")  # a path is read, then written again
    assert pd.read_csv(second).to_dict("records") == rows


# ----------------------------------------------------------------------------
# Summary and findings
# ----------------------------------------------------------------------------
def test_summary_has_one_row_per_configuration_in_a_fixed_order(results):
    summary = reports.summarize(results)
    assert list(zip(summary["mode"], summary["workers"])) == [
        ("sequential", 1), ("multiprocessing", 2), ("multiprocessing", 4), ("dask", 2), ("dask", 4)]
    assert (summary["runs"] == 4).all()  # 2 sizes x 2 values of k
    seq = results[results["mode"] == "sequential"]["time"].mean()
    assert summary.loc[0, "mean_time"] == pytest.approx(seq)
    assert summary.loc[0, "mean_speedup"] == pytest.approx(1.0)
    assert {"mean_speedup", "mean_efficiency"} <= set(summary.columns)


def test_summary_needs_mode_workers_and_time():
    with pytest.raises(ValueError):
        reports.summarize(pd.DataFrame({"mode": ["dask"], "workers": [2]}))


def test_key_findings_report_the_best_speedup_and_the_slow_runs(results):
    lines = reports.key_findings(results)
    assert lines[0] == f"{len(results)} runs were analysed."
    best = next(line for line in lines if line.startswith("Best speedup"))
    assert "Multi-Core with 4 workers" in best
    assert "n = 100,000" in best
    with_metrics = add_speedup_efficiency(results)
    parallel = with_metrics[with_metrics["mode"] != "sequential"]
    expected_slow = int((parallel["speedup"] < 1).sum())
    assert 0 < expected_slow < len(parallel)  # the sample data has both fast and slow parallel runs
    slower = next(line for line in lines if "slower than sequential" in line)
    assert slower.startswith(f"{expected_slow} of {len(parallel)} parallel runs")
    assert any(line.startswith("Mean parallel efficiency") for line in lines)


def test_key_findings_without_a_baseline_only_count_the_runs(results):
    parallel_only = results[results["mode"] != "sequential"]
    assert reports.key_findings(parallel_only) == [f"{len(parallel_only)} runs were analysed."]


# ----------------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------------
def test_pdf_with_results_only(tmp_path, results):
    assert_pdf(reports.export_pdf(results, tmp_path / "plain.pdf"))


def test_pdf_with_figures_notes_and_load_balancing(tmp_path, results, load_reports):
    path = reports.export_pdf(
        results, tmp_path / "full" / "report.pdf", title="My experiment",
        figures=[("Execution times", execution_time_comparison(results)),
                 ("Speedup", speedup_chart(results))],
        load_reports=load_reports, notes=["K-Means, seed 42 & 2 workers <test>."])
    assert_pdf(path)
    assert path.stat().st_size > reports.export_pdf(results, tmp_path / "plain.pdf").stat().st_size


def test_pdf_with_a_single_load_report(tmp_path, results, load_reports):
    assert_pdf(reports.export_pdf(results, tmp_path / "one.pdf", load_reports=load_reports[:1]))


def test_pdf_for_results_without_a_sequential_baseline(tmp_path, results):
    assert_pdf(reports.export_pdf(results[results["mode"] != "sequential"], tmp_path / "nobase.pdf"))


def test_pdf_for_a_minimal_table(tmp_path):
    minimal = pd.DataFrame({"mode": ["sequential", "dask"], "workers": [1, 2], "time": [2.0, 1.2]})
    assert_pdf(reports.export_pdf(minimal, tmp_path / "minimal.pdf"))


def test_pdf_for_an_unknown_table_layout(tmp_path):
    assert_pdf(reports.export_pdf(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), tmp_path / "odd.pdf"))


def test_long_tables_are_cut_and_still_build(tmp_path, results):
    many = pd.concat([results] * 6, ignore_index=True)  # 96 rows
    assert_pdf(reports.export_pdf(many, tmp_path / "long.pdf", max_rows=20))


def test_build_report_draws_the_charts_itself(tmp_path, results, load_reports):
    path = reports.build_report(results, tmp_path / "report.pdf", load_reports=load_reports,
                                notes=["Setup note."], where={"n": 100_000})
    assert_pdf(path)
    # charts + tables make it clearly bigger than the tables-only report
    assert path.stat().st_size > 3 * reports.export_pdf(results, tmp_path / "t.pdf").stat().st_size


def test_build_report_accepts_a_csv_path(tmp_path, results):
    csv = reports.export_csv(results, tmp_path / "results.csv")
    assert_pdf(reports.build_report(csv, tmp_path / "from_csv.pdf"))

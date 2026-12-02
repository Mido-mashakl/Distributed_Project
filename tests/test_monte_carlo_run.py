import numpy as np
import pytest

from algorithms.monte_carlo import DEFAULT_CONFIG, build_config, run
from core.factory import MODES

SMALL = {"n_simulations": 20_000, "chunk_size": 5_000, "workers": 2}


def test_run_returns_results_and_metrics():
    out = run("sequential", SMALL)
    assert set(out) == {"results", "metrics"}
    r, m = out["results"], out["metrics"]
    assert {"average_return", "probability_of_loss", "var_95",
            "worst_1_percent_average_return", "n_simulations"} <= set(r)
    assert r["n_simulations"] == 20_000
    assert 0 <= r["probability_of_loss"] <= 1
    assert r["var_95"] > 0
    assert m["mode"] == "sequential" and m["workers"] == 1
    assert m["n_chunks"] == m["tasks_total"] == m["tasks_done"] == 4
    assert m["tasks_failed"] == 0
    assert len(m["task_times"]) == 4
    assert m["total_time"] == pytest.approx(m["compute_time"] + m["combine_time"])


def test_average_return_matches_the_theory():
    """E[return] = sum(w_i * exp(mu_i * T)) - 1 for this model."""
    cfg = {**DEFAULT_CONFIG, "n_simulations": 200_000, "chunk_size": 50_000}
    expected = sum(w * np.exp(mu * cfg["years"])
                   for w, mu in zip(cfg["weights"], cfg["expected_returns"])) - 1
    got = run("sequential", {"n_simulations": 200_000, "chunk_size": 50_000})
    assert got["results"]["average_return"] == pytest.approx(expected, abs=0.003)


def test_all_three_modes_give_identical_results():
    outs = {mode: run(mode, SMALL) for mode in MODES}
    base = outs["sequential"]["results"]
    for mode in ("multiprocessing", "dask"):
        assert outs[mode]["results"] == base, mode
        assert outs[mode]["metrics"]["workers"] == 2
        assert outs[mode]["metrics"]["tasks_done"] == 4


def test_result_does_not_depend_on_chunk_assignment_or_workers():
    a = run("multiprocessing", {**SMALL, "workers": 1})["results"]
    b = run("multiprocessing", {**SMALL, "workers": 3, "scheduling": "static"})["results"]
    assert a == b


def test_same_seed_same_result_and_different_seed_differs():
    a = run("sequential", {**SMALL, "seed": 1})["results"]
    b = run("sequential", {**SMALL, "seed": 1})["results"]
    c = run("sequential", {**SMALL, "seed": 2})["results"]
    assert a == b
    assert a != c


def test_worker_stats_add_up():
    m = run("multiprocessing", SMALL)["metrics"]
    assert sum(w["tasks"] for w in m["worker_stats"]) == m["n_chunks"]
    assert sum(w["busy_time"] for w in m["worker_stats"]) == pytest.approx(sum(m["task_times"]))
    assert m["startup_time"] > 0          # the pool was started before the timed run
    assert m["overhead_estimate"] >= 0


def test_startup_is_measured_for_every_mode_and_kept_out_of_total_time():
    for mode in ("multiprocessing", "dask"):
        m = run(mode, SMALL)["metrics"]
        assert m["startup_time"] > 0.05, mode      # a pool / cluster really started
        assert m["total_time"] == pytest.approx(m["compute_time"] + m["combine_time"])


def test_warmup_can_be_turned_off():
    out = run("multiprocessing", {**SMALL, "warmup": False})
    assert out["results"] == run("sequential", SMALL)["results"]


def test_return_values_flag():
    assert "final_values" not in run("sequential", SMALL)
    out = run("sequential", {**SMALL, "return_values": True})
    assert out["final_values"].shape == (20_000,)


def test_custom_risk_settings_change_the_result_keys():
    r = run("sequential", {**SMALL, "confidence_level": 0.99, "worst_fraction": 0.05})["results"]
    assert "var_99" in r and "worst_5_percent_average_return" in r


def test_bad_config_is_rejected():
    with pytest.raises(ValueError, match="Unknown config key"):
        run("sequential", {"n_simulation": 10})            # typo
    with pytest.raises(ValueError, match="n_simulations"):
        build_config({"n_simulations": 0})
    with pytest.raises(ValueError, match="chunk_size"):
        build_config({"chunk_size": -5})
    with pytest.raises(ValueError, match="Unknown mode"):
        run("gpu", SMALL)


def test_a_bad_portfolio_fails_clearly():
    from execution.base import TaskError
    with pytest.raises(TaskError, match="weights must sum to 1"):
        run("sequential", {**SMALL, "weights": [0.5, 0.5, 0.5]})



def test_run_with_synthetic_portfolio():
    config = {
        **SMALL,
        "portfolio_source": "synthetic",
        "n_assets": 5,
        "portfolio_seed": 42,
        "return_values": True,
    }

    out = run("sequential", config)

    assert out["results"]["n_simulations"] == 20_000
    assert out["final_values"].shape == (20_000,)
    assert np.all(np.isfinite(out["final_values"]))


def test_synthetic_portfolio_reproducibility():
    config = {
        **SMALL,
        "portfolio_source": "synthetic",
        "n_assets": 5,
        "portfolio_seed": 100,
        "return_values": True,
    }

    first = run("sequential", config)
    second = run("sequential", config)

    assert first["results"] == second["results"]
    assert np.array_equal(first["final_values"], second["final_values"])


def test_different_portfolio_seeds_change_results():
    config = {
        **SMALL,
        "portfolio_source": "synthetic",
        "return_values": True,
    }

    first = run("sequential", {**config, "portfolio_seed": 42})
    second = run("sequential", {**config, "portfolio_seed": 100})

    assert first["results"] != second["results"]
    assert not np.array_equal(
        first["final_values"],
        second["final_values"],
    )


def test_invalid_portfolio_source_is_rejected():
    with pytest.raises(ValueError, match="portfolio_source"):
        run("sequential", {
            **SMALL,
            "portfolio_source": "unknown",
        })


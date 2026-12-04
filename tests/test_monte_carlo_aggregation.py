
import numpy as np
import pytest
from algorithms.monte_carlo import aggregate_results


def test_aggregate_results_basic_metrics():
    final_portfolio_values = np.array([
        1200, 1100, 1000, 900, 800,
        700, 1300, 950, 1050, 850
    ])

    results = aggregate_results(
        final_portfolio_values=final_portfolio_values,
        initial_capital=1000,
    )

    assert np.isclose(results["average_return"], -0.015)

    assert np.isclose(results["probability_of_loss"], 0.5)

    assert np.isclose(results["var_95"], 0.255)

    assert np.isclose(
        results["worst_1_percent_average_return"],
        -0.30,
    )


def test_aggregate_results_custom_parameters():
    final_portfolio_values = np.array([
        1200, 1100, 1000, 900, 800,
        700, 1300, 950, 1050, 850
    ])

    results = aggregate_results(
        final_portfolio_values=final_portfolio_values,
        initial_capital=1000,
        confidence_level=0.99,
        worst_fraction=0.05,
    )

    assert "var_99" in results

    assert "worst_5_percent_average_return" in results

    assert np.isclose(results["var_99"], 0.291)

    assert np.isclose(
        results["worst_5_percent_average_return"],
        -0.30,
    )




def test_aggregate_results_single_simulation():
    final_portfolio_values = np.array([900.0])

    results = aggregate_results(
        final_portfolio_values=final_portfolio_values,
        initial_capital=1000,
    )

    assert np.isclose(results["average_return"], -0.10)

    assert results["probability_of_loss"] == 1.0

    assert np.isclose(results["var_95"], 0.10)

    assert np.isclose(
        results["worst_1_percent_average_return"],
        -0.10,
    )




def test_aggregate_results_all_positive_returns():
    final_portfolio_values = np.array([
        1100, 1200, 1300
    ])

    results = aggregate_results(
        final_portfolio_values=final_portfolio_values,
        initial_capital=1000,
    )

    assert np.isclose(results["average_return"], 0.20)

    assert results["probability_of_loss"] == 0.0

    assert results["var_95"] < 0




def test_aggregate_results_all_negative_returns():
    final_portfolio_values = np.array([
        900, 800, 700
    ])

    results = aggregate_results(
        final_portfolio_values=final_portfolio_values,
        initial_capital=1000,
    )

    assert np.isclose(results["average_return"], -0.20)

    assert results["probability_of_loss"] == 1.0

    assert results["var_95"] > 0



def test_aggregate_results_empty_array():
    with pytest.raises(ValueError, match="At least one simulation result"):
        aggregate_results(
            final_portfolio_values=np.array([]),
            initial_capital=1000,
        )


def test_aggregate_results_multidimensional_array():
    with pytest.raises(ValueError, match="must be a 1D array"):
        aggregate_results(
            final_portfolio_values=np.array([[1000, 1100], [900, 1200]]),
            initial_capital=1000,
        )


def test_aggregate_results_non_finite_values():
    with pytest.raises(ValueError, match="only finite values"):
        aggregate_results(
            final_portfolio_values=np.array([1000, np.nan, 1200]),
            initial_capital=1000,
        )



def test_aggregate_results_invalid_initial_capital():
    with pytest.raises(ValueError, match="finite and positive"):
        aggregate_results(
            final_portfolio_values=np.array([1000, 1100]),
            initial_capital=0,
        )


def test_aggregate_results_invalid_confidence_level():
    with pytest.raises(ValueError, match="confidence_level"):
        aggregate_results(
            final_portfolio_values=np.array([1000, 1100]),
            initial_capital=1000,
            confidence_level=1.0,
        )


def test_aggregate_results_invalid_worst_fraction():
    with pytest.raises(ValueError, match="worst_fraction"):
        aggregate_results(
            final_portfolio_values=np.array([1000, 1100]),
            initial_capital=1000,
            worst_fraction=0,
        )
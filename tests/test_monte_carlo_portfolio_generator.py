
import numpy as np
import pytest

from data.monte_carlo_portfolio_generator import generate_portfolio


def test_generate_portfolio_output_structure():
    portfolio = generate_portfolio()

    expected_keys = {
        "initial_capital",
        "weights",
        "expected_returns",
        "volatilities",
        "correlation_matrix",
        "years",
    }

    assert set(portfolio.keys()) == expected_keys


def test_generate_portfolio_asset_dimensions():
    n_assets = 5
    portfolio = generate_portfolio(n_assets=n_assets)

    assert len(portfolio["weights"]) == n_assets
    assert len(portfolio["expected_returns"]) == n_assets
    assert len(portfolio["volatilities"]) == n_assets
    assert np.array(portfolio["correlation_matrix"]).shape == (
        n_assets,
        n_assets,
    )


def test_generate_portfolio_weights():
    portfolio = generate_portfolio(n_assets=5)
    weights = np.array(portfolio["weights"])

    assert np.all(weights > 0)
    assert np.isclose(weights.sum(), 1.0)


def test_generate_portfolio_reproducibility():
    portfolio_1 = generate_portfolio(seed=42)
    portfolio_2 = generate_portfolio(seed=42)

    assert portfolio_1 == portfolio_2


def test_generate_portfolio_different_seeds():
    portfolio_1 = generate_portfolio(seed=42)
    portfolio_2 = generate_portfolio(seed=100)

    assert portfolio_1 != portfolio_2


def test_generate_portfolio_parameter_ranges():
    portfolio = generate_portfolio(
        n_assets=5,
        min_expected_return=0.03,
        max_expected_return=0.15,
        min_volatility=0.05,
        max_volatility=0.30,
    )

    expected_returns = np.array(portfolio["expected_returns"])
    volatilities = np.array(portfolio["volatilities"])

    assert np.all(expected_returns >= 0.03)
    assert np.all(expected_returns <= 0.15)

    assert np.all(volatilities >= 0.05)
    assert np.all(volatilities <= 0.30)


def test_generate_portfolio_correlation_properties():
    portfolio = generate_portfolio(n_assets=5)
    correlation = np.array(portfolio["correlation_matrix"])

    assert np.allclose(correlation, correlation.T)
    assert np.allclose(np.diag(correlation), 1.0)
    assert np.all(correlation >= -1.0)
    assert np.all(correlation <= 1.0)


def test_generate_portfolio_correlation_positive_definite():
    portfolio = generate_portfolio(n_assets=5)
    correlation = np.array(portfolio["correlation_matrix"])

    # Cholesky succeeds only for a positive definite matrix.
    cholesky = np.linalg.cholesky(correlation)

    assert cholesky.shape == correlation.shape


@pytest.mark.parametrize("n_assets", [0, 1, 2, -1, 2.5, True])
def test_generate_portfolio_invalid_n_assets(n_assets):
    with pytest.raises(ValueError):
        generate_portfolio(n_assets=n_assets)


@pytest.mark.parametrize("initial_capital", [0, -100, np.inf, np.nan])
def test_generate_portfolio_invalid_initial_capital(initial_capital):
    with pytest.raises(ValueError):
        generate_portfolio(initial_capital=initial_capital)


@pytest.mark.parametrize("years", [0, -1, np.inf, np.nan])
def test_generate_portfolio_invalid_years(years):
    with pytest.raises(ValueError):
        generate_portfolio(years=years)


@pytest.mark.parametrize("seed", [-1, 2.5, True])
def test_generate_portfolio_invalid_seed(seed):
    with pytest.raises(ValueError):
        generate_portfolio(seed=seed)


@pytest.mark.parametrize(
    "min_return, max_return",
    [
        (0.15, 0.03),
        (np.nan, 0.15),
        (0.03, np.inf),
    ],
)
def test_generate_portfolio_invalid_return_range(min_return, max_return):
    with pytest.raises(ValueError):
        generate_portfolio(
            min_expected_return=min_return,
            max_expected_return=max_return,
        )


@pytest.mark.parametrize(
    "min_volatility, max_volatility",
    [
        (-0.01, 0.30),
        (0.30, 0.05),
        (np.nan, 0.30),
        (0.05, np.inf),
    ],
)
def test_generate_portfolio_invalid_volatility_range(
    min_volatility,
    max_volatility,
):
    with pytest.raises(ValueError):
        generate_portfolio(
            min_volatility=min_volatility,
            max_volatility=max_volatility,
        )

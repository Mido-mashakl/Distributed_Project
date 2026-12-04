
from __future__ import annotations

import numpy as np


def generate_portfolio(
    n_assets: int = 3,
    initial_capital: float = 100_000.0,
    years: float = 1.0,
    seed: int = 42,
    min_expected_return: float = 0.03,
    max_expected_return: float = 0.15,
    min_volatility: float = 0.05,
    max_volatility: float = 0.30,
) -> dict:
    """
    Generate a synthetic investment portfolio configuration.

    Returns the parameters required by the Monte Carlo simulation.
    """

    # --------------------------------------------------
    # 1. Validate inputs
    # --------------------------------------------------

    if (
        not isinstance(n_assets, (int, np.integer))
        or isinstance(n_assets, (bool, np.bool_))
        or n_assets < 3
    ):
        raise ValueError("n_assets must be an integer >= 3.")

    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive.")

    if not np.isfinite(years) or years <= 0:
        raise ValueError("years must be finite and positive.")

    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.bool_))
        or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer.")

    if (
        not np.isfinite(min_expected_return)
        or not np.isfinite(max_expected_return)
        or min_expected_return > max_expected_return
    ):
        raise ValueError("Invalid expected return range.")

    if (
        not np.isfinite(min_volatility)
        or not np.isfinite(max_volatility)
        or min_volatility < 0
        or min_volatility > max_volatility
    ):
        raise ValueError("Invalid volatility range.")

    # --------------------------------------------------
    # 2. Create random generator
    # --------------------------------------------------

    rng = np.random.default_rng(seed)

    # --------------------------------------------------
    # 3. Generate portfolio weights
    # --------------------------------------------------

    weights = rng.dirichlet(np.ones(n_assets))

    # --------------------------------------------------
    # 4. Generate expected returns and volatilities
    # --------------------------------------------------

    expected_returns = rng.uniform(
        min_expected_return,
        max_expected_return,
        size=n_assets,
    )

    volatilities = rng.uniform(
        min_volatility,
        max_volatility,
        size=n_assets,
    )

    # --------------------------------------------------
    # 5. Generate a positive definite correlation matrix
    # --------------------------------------------------

    random_matrix = rng.normal(size=(n_assets, n_assets))

    covariance_matrix = (
        random_matrix @ random_matrix.T
        + n_assets * np.eye(n_assets)
    )

    standard_deviations = np.sqrt(np.diag(covariance_matrix))

    correlation_matrix = covariance_matrix / np.outer(
        standard_deviations,
        standard_deviations,
    )

    np.fill_diagonal(correlation_matrix, 1.0)

    # --------------------------------------------------
    # 6. Return portfolio configuration
    # --------------------------------------------------

    return {
        "initial_capital": float(initial_capital),
        "weights": weights.tolist(),
        "expected_returns": expected_returns.tolist(),
        "volatilities": volatilities.tolist(),
        "correlation_matrix": correlation_matrix.tolist(),
        "years": float(years),
    }

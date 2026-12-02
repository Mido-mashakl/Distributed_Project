from __future__ import annotations
import numpy as np
from data.generators import chunk_seeds, split_sizes


def create_chunks(
    n_simulations: int,
    chunk_size: int,
    seed: int = 42,
) -> list[tuple[int, int]]:
    """
    Divide simulations into chunks.

    Each chunk contains:
        (number_of_simulations, independent_seed)
    """
    sizes = split_sizes(n_simulations, chunk_size)

    child_seeds = chunk_seeds(seed, len(sizes))

    chunks = []

    for size, child_seed in zip(sizes, child_seeds):
        chunk_seed = int(child_seed.generate_state(1)[0])

        chunks.append((size, chunk_seed))

    return chunks


def generate_correlated_values(
    random_values: np.ndarray,
    correlation_matrix: np.ndarray,
) -> np.ndarray:
    """
    Transform independent standard normal values
    into correlated standard normal values.
    """
    try:
        cholesky = np.linalg.cholesky(correlation_matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "correlation_matrix must be positive definite."
        ) from exc

    return random_values @ cholesky.T


def simulate_chunk(
    chunk: tuple[int, int],
    initial_capital: float,
    weights: np.ndarray,
    expected_returns: np.ndarray,
    volatilities: np.ndarray,
    correlation_matrix: np.ndarray,
    years: float,
) -> np.ndarray:
    """
    Simulate final portfolio values for one chunk.

    Each task uses its own random seed, so different chunks
    generate independent random scenarios.
    """
    # Validate chunk structure
    if not isinstance(chunk, tuple) or len(chunk) != 2:
        raise ValueError("chunk must be a tuple of (n_simulations, seed).")

    n_simulations, seed = chunk

    # Validate chunk seed
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be a non-negative integer.")

    if seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    n_assets = len(weights)

    # Convert inputs to NumPy arrays
    weights = np.asarray(weights, dtype=float)
    expected_returns = np.asarray(expected_returns, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    correlation_matrix = np.asarray(correlation_matrix, dtype=float)

    # Validate finite numerical inputs
    if not np.all(np.isfinite(weights)):
        raise ValueError("weights must contain only finite values.")

    if not np.all(np.isfinite(expected_returns)):
        raise ValueError("expected_returns must contain only finite values.")

    if not np.all(np.isfinite(volatilities)):
        raise ValueError("volatilities must contain only finite values.")

    if not np.all(np.isfinite(correlation_matrix)):
        raise ValueError("correlation_matrix must contain only finite values.")

    if (
        len(expected_returns) != n_assets
        or len(volatilities) != n_assets
    ):
        raise ValueError(
            "weights, expected_returns, and volatilities "
            "must have the same number of assets."
        )

    if correlation_matrix.shape != (n_assets, n_assets):
        raise ValueError(
            "correlation_matrix must have one row and column per asset."
        )


    # Validate number of simulations
    if not isinstance(n_simulations, (int, np.integer)) or isinstance(n_simulations, (bool, np.bool_)):
        raise ValueError("n_simulations must be a positive integer.")

    if n_simulations < 1:
        raise ValueError("n_simulations must be a positive integer.")

    # Validate initial capital
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive.")

    # Validate investment horizon
    if not np.isfinite(years) or years <= 0:
        raise ValueError("years must be finite and positive.")

    if n_assets < 3:
        raise ValueError("At least three assets are required.")

    if expected_returns.shape != (n_assets,):
        raise ValueError("expected_returns must match the number of assets.")

    if volatilities.shape != (n_assets,):
        raise ValueError("volatilities must match the number of assets.")

    if correlation_matrix.shape != (n_assets, n_assets):
        raise ValueError("correlation_matrix has an invalid shape.")

    # Validate portfolio weights
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must sum to 1.")

    # Validate volatilities
    if np.any(volatilities < 0):
        raise ValueError("volatilities must be non-negative.")

    # Validate correlation matrix
    if not np.allclose(correlation_matrix, correlation_matrix.T):
        raise ValueError("correlation_matrix must be symmetric.")

    if not np.allclose(np.diag(correlation_matrix), 1.0):
        raise ValueError("correlation_matrix diagonal must be equal to 1.")

    if np.any(correlation_matrix < -1) or np.any(correlation_matrix > 1):
        raise ValueError(
            "correlation values must be between -1 and 1."
        )


    # Create random generator
    rng = np.random.default_rng(seed)

    # Generate independent standard normal variables
    random_values = rng.standard_normal((n_simulations, n_assets))

    # Convert them into correlated random variables
    correlated_random_values = generate_correlated_values(
        random_values,
        correlation_matrix,
)
    # Simulate each asset's terminal growth factor
    growth_factors = np.exp(
        (
            expected_returns - 0.5 * volatilities**2
        ) * years
        + volatilities * np.sqrt(years) * correlated_random_values
    )

    # Calculate portfolio's terminal growth
    portfolio_growth = growth_factors @ weights

    # Calculate final portfolio value for every scenario
    final_portfolio_values = initial_capital * portfolio_growth

    return final_portfolio_values




def aggregate_results(
    final_portfolio_values: np.ndarray,
    initial_capital: float,
    confidence_level: float = 0.95,
    worst_fraction: float = 0.01,
) -> dict[str, float]:
    """
    Aggregate simulation results and calculate financial risk metrics.
    """
    # Convert results to NumPy array
    final_portfolio_values = np.asarray(
        final_portfolio_values,
        dtype=float,
    )

    # Validate simulation results
    if final_portfolio_values.ndim != 1:
        raise ValueError("final_portfolio_values must be a 1D array.")

    if len(final_portfolio_values) == 0:
        raise ValueError("At least one simulation result is required.")

    if not np.all(np.isfinite(final_portfolio_values)):
        raise ValueError("Simulation results must contain only finite values.")

    # Validate initial capital
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive.")

    # Validate confidence level
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    # Validate worst-case fraction
    if not np.isfinite(worst_fraction) or not 0 < worst_fraction <= 1:
        raise ValueError("worst_fraction must be between 0 and 1.")

    # Convert final portfolio values into returns
    returns = final_portfolio_values / initial_capital - 1

    # Calculate average return
    average_return = float(np.mean(returns))

    # Calculate probability of financial loss
    probability_of_loss = float(np.mean(returns < 0))

    # Calculate Value at Risk
    losses = -returns
    var = float(np.percentile(losses, confidence_level * 100))

    # Calculate average return of the worst scenarios
    n_worst = max(1, int(np.ceil(len(returns) * worst_fraction)))

    worst_returns = np.partition(returns, n_worst - 1)[:n_worst]

    worst_average_return = float(np.mean(worst_returns))

    
    return {
        "average_return": average_return,
        "probability_of_loss": probability_of_loss,
        f"var_{confidence_level * 100:g}": var,
        f"worst_{worst_fraction * 100:g}_percent_average_return": worst_average_return,
    }






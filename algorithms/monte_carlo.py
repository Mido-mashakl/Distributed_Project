from __future__ import annotations
import time
import numpy as np
from core.factory import make_engine
from data.generators import chunk_seeds, split_sizes
from data.monte_carlo_portfolio_generator import generate_portfolio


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



# ---------------------------------------------------------------------------
# run(mode, config): the entry point used by the GUI, the experiments and the tests
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    # --- experiment ---
    "n_simulations": 1_000_000,
    "chunk_size": 10_000,         # simulations per task
    "seed": 42,
    "workers": 4,                 # ignored by "sequential"
    "scheduling": "dynamic",      # "dynamic" | "static" (ignored by "sequential")
    "warmup": True,               # start the pool/cluster before timing (see run())
    "return_values": False,       # True: also return every final portfolio value

    # --- portfolio source ---
    "portfolio_source": "manual",  # "manual" | "synthetic"

    # --- manual portfolio: stocks, bonds, gold ---
    "initial_capital": 100_000.0,
    "weights": [0.5, 0.3, 0.2],
    "expected_returns": [0.10, 0.04, 0.06],   # per year
    "volatilities": [0.20, 0.07, 0.15],       # per year
    "correlation_matrix": [
        [1.0, 0.2, 0.1],
        [0.2, 1.0, 0.3],
        [0.1, 0.3, 1.0],
    ],
    "years": 1.0,

    # --- synthetic portfolio settings ---
    "n_assets": 3,
    "portfolio_seed": 42,
    "min_expected_return": 0.03,
    "max_expected_return": 0.15,
    "min_volatility": 0.05,
    "max_volatility": 0.30,

    # --- risk statistics ---
    "confidence_level": 0.95,
    "worst_fraction": 0.01,
}


def _warmup(chunk):
    """Tiny task used to start the workers before the timed run."""
    return chunk


def build_config(config: dict | None = None) -> dict:
    """DEFAULT_CONFIG updated with `config`. Unknown keys are an error, so a
    typo such as "n_simulation" is caught instead of silently ignored."""
    config = dict(config or {})
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown config key(s): {sorted(unknown)}.")
    merged = {**DEFAULT_CONFIG, **config}

    # Validate portfolio source
    if merged["portfolio_source"] not in ("manual", "synthetic"):
        raise ValueError(
            "portfolio_source must be either 'manual' or 'synthetic'."
        )

    for key in ("n_simulations", "chunk_size"):
        value = merged[key]
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"{key} must be a positive integer.")
        merged[key] = int(value)
    return merged


def run(mode: str, config: dict | None = None) -> dict:
    """Run the Monte Carlo experiment in one mode.

    mode    "sequential" | "multiprocessing" | "dask"
    config  see DEFAULT_CONFIG. Only the keys you want to change are needed.

    Returns {"results": {...}, "metrics": {...}}

    results  average_return, probability_of_loss, var_95, worst_1_percent_average_return
             (key names follow confidence_level / worst_fraction) and n_simulations.
             Identical in all three modes for the same config, because every
             chunk has its own seed (see create_chunks).

    metrics  mode, workers, scheduling, chunk_size, n_chunks
             startup_time    time to create the engine and, with warmup=True, to start its
                             processes / Dask cluster. Not part of total_time. With
                             warmup=False the pool of multiprocessing starts inside
                             compute_time instead.
             compute_time    time of the engine.map call (the part that is parallel)
             combine_time    time to join the chunks and compute the statistics
             total_time      compute_time + combine_time  (what to compare between modes)
             tasks_total / tasks_done / tasks_failed
             task_times      seconds of every task, in chunk order
             worker_stats    [{"worker", "tasks", "busy_time"}] per worker
             overhead_estimate  compute_time minus the ideal parallel time
                             (sum of task times / workers). An estimate of the
                             scheduling + communication cost, never below 0.
    """
    cfg = build_config(config)
    mode_key = str(mode).strip().lower()

    chunks = create_chunks(cfg["n_simulations"], cfg["chunk_size"], cfg["seed"])
    if cfg["portfolio_source"] == "synthetic":
        portfolio = generate_portfolio(
            n_assets=cfg["n_assets"],
            initial_capital=cfg["initial_capital"],
            years=cfg["years"],
            seed=cfg["portfolio_seed"],
            min_expected_return=cfg["min_expected_return"],
            max_expected_return=cfg["max_expected_return"],
            min_volatility=cfg["min_volatility"],
            max_volatility=cfg["max_volatility"],
        )

    else:
        portfolio = {
            "initial_capital": cfg["initial_capital"],
            "weights": cfg["weights"],
            "expected_returns": cfg["expected_returns"],
            "volatilities": cfg["volatilities"],
            "correlation_matrix": cfg["correlation_matrix"],
            "years": cfg["years"],
        }

    # Convert portfolio parameters to NumPy arrays
    portfolio["weights"] = np.asarray(portfolio["weights"], dtype=float)
    portfolio["expected_returns"] = np.asarray(
        portfolio["expected_returns"], dtype=float
    )
    portfolio["volatilities"] = np.asarray(
        portfolio["volatilities"], dtype=float
    )
    portfolio["correlation_matrix"] = np.asarray(
        portfolio["correlation_matrix"], dtype=float
    )


    t_startup = time.perf_counter()
    with make_engine(mode_key, workers=cfg["workers"], scheduling=cfg["scheduling"]) as engine:
        # Starting processes or a Dask cluster takes seconds. Doing it before the
        # timed run keeps that fixed cost out of the comparison between modes.
        if cfg["warmup"]:
            engine.map(_warmup, list(range(max(1, engine.workers))))
        startup_time = time.perf_counter() - t_startup

        partials = engine.map(simulate_chunk, chunks, **portfolio)
        stats = engine.last_stats
        workers_used = engine.workers

    compute_time = stats["wall_time"]

    t0 = time.perf_counter()
    final_values = np.concatenate(partials)
    results = aggregate_results(
        final_values,
        portfolio["initial_capital"],
        confidence_level=cfg["confidence_level"],
        worst_fraction=cfg["worst_fraction"],
    )
    results["n_simulations"] = int(len(final_values))
    combine_time = time.perf_counter() - t0

    task_times = [t["seconds"] for t in stats["tasks"]]
    per_worker: dict[str, dict] = {}
    for t in stats["tasks"]:
        w = per_worker.setdefault(str(t["worker"]), {"worker": str(t["worker"]), "tasks": 0, "busy_time": 0.0})
        w["tasks"] += 1
        w["busy_time"] += t["seconds"]

    ideal_time = sum(task_times) / workers_used
    metrics = {
        "mode": mode_key,
        "workers": workers_used,
        "scheduling": cfg["scheduling"] if mode_key != "sequential" else None,
        "chunk_size": cfg["chunk_size"],
        "n_chunks": len(chunks),
        "startup_time": startup_time,
        "compute_time": compute_time,
        "combine_time": combine_time,
        "total_time": compute_time + combine_time,
        "tasks_total": stats["tasks_total"],
        "tasks_done": stats["tasks_done"],
        "tasks_failed": stats["tasks_failed"],
        "task_times": task_times,
        "worker_stats": list(per_worker.values()),
        "overhead_estimate": max(0.0, compute_time - ideal_time),
    }

    output = {"results": results, "metrics": metrics}
    if cfg["return_values"]:
        output["final_values"] = final_values
    return output

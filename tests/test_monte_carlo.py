from algorithms.monte_carlo import create_chunks, simulate_chunk
import numpy as np
import pytest



def test_create_chunks_number_of_chunks():
    chunks = create_chunks(
        n_simulations=1_000_000,
        chunk_size=100_000,
        seed=42,
    )

    assert len(chunks) == 10


def test_create_chunks_total_simulations():
    n_simulations = 1_050_000

    chunks = create_chunks(
        n_simulations=n_simulations,
        chunk_size=100_000,
        seed=42,
    )

    total_simulations = sum(chunk[0] for chunk in chunks)

    assert total_simulations == n_simulations


def test_create_chunks_respects_chunk_size():
    n_simulations = 1_050_000
    chunk_size = 100_000

    chunks = create_chunks(
        n_simulations=n_simulations,
        chunk_size=chunk_size,
        seed=42,
    )

    chunk_sizes = [chunk[0] for chunk in chunks]

    assert all(size <= chunk_size for size in chunk_sizes)
    assert chunk_sizes[-1] == 50_000
    assert len(chunks) == 11


def test_create_chunks_reproducibility():
    chunks_1 = create_chunks(
        n_simulations=1_000_000,
        chunk_size=100_000,
        seed=42,
    )

    chunks_2 = create_chunks(
        n_simulations=1_000_000,
        chunk_size=100_000,
        seed=42,
    )

    assert chunks_1 == chunks_2



def test_create_chunks_unique_seeds():
    chunks = create_chunks(
        n_simulations=1_000_000,
        chunk_size=100_000,
        seed=42,
    )

    seeds = [chunk[1] for chunk in chunks]

    assert len(seeds) == len(set(seeds))


def test_simulate_chunk_zero_volatility():
    chunk = (100, 42)

    initial_capital = 100_000

    weights = np.array([0.4, 0.35, 0.25])

    expected_returns = np.array([0.0, 0.0, 0.0])

    volatilities = np.array([0.0, 0.0, 0.0])

    correlation_matrix = np.eye(3)

    years = 1.0

    results = simulate_chunk(
        chunk=chunk,
        initial_capital=initial_capital,
        weights=weights,
        expected_returns=expected_returns,
        volatilities=volatilities,
        correlation_matrix=correlation_matrix,
        years=years,
    )

    assert len(results) == 100

    np.testing.assert_allclose(
        results,
        initial_capital,
    )


def test_simulate_chunk_expected_returns_zero_volatility():
    chunk = (100, 42)

    initial_capital = 100_000

    weights = np.array([0.4, 0.35, 0.25])

    expected_returns = np.array([0.10, 0.20, 0.05])

    volatilities = np.array([0.0, 0.0, 0.0])

    correlation_matrix = np.eye(3)

    years = 1.0

    results = simulate_chunk(
        chunk=chunk,
        initial_capital=initial_capital,
        weights=weights,
        expected_returns=expected_returns,
        volatilities=volatilities,
        correlation_matrix=correlation_matrix,
        years=years,
    )

    expected_value = 113_237.71

    assert len(results) == 100

    np.testing.assert_allclose(
        results,
        expected_value,
        rtol=1e-5,
    )


def test_simulate_chunk_with_volatility():
    chunk = (1_000, 42)

    initial_capital = 100_000

    weights = np.array([0.4, 0.35, 0.25])

    expected_returns = np.array([0.10, 0.15, 0.05])

    volatilities = np.array([0.10, 0.20, 0.05])

    correlation_matrix = np.eye(3)

    years = 1.0

    results = simulate_chunk(
        chunk=chunk,
        initial_capital=initial_capital,
        weights=weights,
        expected_returns=expected_returns,
        volatilities=volatilities,
        correlation_matrix=correlation_matrix,
        years=years,
    )

    assert len(results) == 1_000

    assert np.all(np.isfinite(results))

    assert np.std(results) > 0


def test_simulate_chunk_reproducibility():
    chunk = (1_000, 42)

    weights = np.array([0.4, 0.35, 0.25])

    expected_returns = np.array([0.10, 0.15, 0.05])

    volatilities = np.array([0.10, 0.20, 0.05])

    correlation_matrix = np.eye(3)

    results_1 = simulate_chunk(
        chunk=chunk,
        initial_capital=100_000,
        weights=weights,
        expected_returns=expected_returns,
        volatilities=volatilities,
        correlation_matrix=correlation_matrix,
        years=1.0,
    )

    results_2 = simulate_chunk(
        chunk=chunk,
        initial_capital=100_000,
        weights=weights,
        expected_returns=expected_returns,
        volatilities=volatilities,
        correlation_matrix=correlation_matrix,
        years=1.0,
    )

    np.testing.assert_array_equal(results_1, results_2)


def test_simulate_chunk_different_seeds():
    common_inputs = {
        "initial_capital": 100_000,
        "weights": np.array([0.4, 0.35, 0.25]),
        "expected_returns": np.array([0.10, 0.15, 0.05]),
        "volatilities": np.array([0.10, 0.20, 0.05]),
        "correlation_matrix": np.eye(3),
        "years": 1.0,
    }

    results_1 = simulate_chunk(
        chunk=(1_000, 42),
        **common_inputs,
    )

    results_2 = simulate_chunk(
        chunk=(1_000, 123),
        **common_inputs,
    )

    assert not np.array_equal(results_1, results_2)


def test_simulate_chunk_respects_correlation():
    correlation_matrix = np.array([
        [1.0, 0.8, 0.0],
        [0.8, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    chunk = (100_000, 42)

    random_values = simulate_chunk(
        chunk=chunk,
        initial_capital=100_000,
        weights=np.array([1 / 3, 1 / 3, 1 / 3]),
        expected_returns=np.zeros(3),
        volatilities=np.ones(3),
        correlation_matrix=correlation_matrix,
        years=1.0,
    )

    # This test needs access to the correlated asset-level
    # random values, not only the final portfolio values.


def test_generate_correlated_values():
    from algorithms.monte_carlo import generate_correlated_values

    rng = np.random.default_rng(42)

    random_values = rng.standard_normal((100_000, 3))

    correlation_matrix = np.array([
        [1.0, 0.8, 0.0],
        [0.8, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    correlated_values = generate_correlated_values(
        random_values,
        correlation_matrix,
    )

    actual_correlation = np.corrcoef(
        correlated_values,
        rowvar=False,
    )

    assert np.isclose(actual_correlation[0, 1], 0.8, atol=0.01)
    assert np.isclose(actual_correlation[0, 2], 0.0, atol=0.01)
    assert np.isclose(actual_correlation[1, 2], 0.0, atol=0.01)


def test_simulate_chunk_invalid_asset_dimensions():
    with pytest.raises(ValueError, match="same number of assets"):
        simulate_chunk(
            chunk=(100, 42),
            initial_capital=100_000,
            weights=np.array([0.4, 0.35, 0.25]),
            expected_returns=np.array([0.10, 0.15]),
            volatilities=np.array([0.10, 0.20, 0.05]),
            correlation_matrix=np.eye(3),
            years=1.0,
        )


def test_simulate_chunk_weights_must_sum_to_one():
    with pytest.raises(ValueError, match="weights must sum to 1"):
        simulate_chunk(
            chunk=(100, 42),
            initial_capital=100_000,
            weights=np.array([0.4, 0.3, 0.2]),
            expected_returns=np.array([0.10, 0.15, 0.05]),
            volatilities=np.array([0.10, 0.20, 0.05]),
            correlation_matrix=np.eye(3),
            years=1.0,
        )


def test_simulate_chunk_negative_volatility():
    with pytest.raises(
        ValueError,
        match="volatilities must be non-negative",
    ):
        simulate_chunk(
            chunk=(100, 42),
            initial_capital=100_000,
            weights=np.array([0.4, 0.35, 0.25]),
            expected_returns=np.array([0.10, 0.15, 0.05]),
            volatilities=np.array([0.10, -0.20, 0.05]),
            correlation_matrix=np.eye(3),
            years=1.0,
        )


def test_simulate_chunk_non_symmetric_correlation():
    correlation_matrix = np.array([
        [1.0, 0.8, 0.3],
        [0.5, 1.0, 0.2],
        [0.3, 0.2, 1.0],
    ])

    with pytest.raises(
        ValueError,
        match="correlation_matrix must be symmetric",
    ):
        simulate_chunk(
            chunk=(100, 42),
            initial_capital=100_000,
            weights=np.array([0.4, 0.35, 0.25]),
            expected_returns=np.array([0.10, 0.15, 0.05]),
            volatilities=np.array([0.10, 0.20, 0.05]),
            correlation_matrix=correlation_matrix,
            years=1.0,
        )


def test_simulate_chunk_invalid_correlation_values():
    correlation_matrix = np.array([
        [1.0, 1.2, 0.3],
        [1.2, 1.0, 0.2],
        [0.3, 0.2, 1.0],
    ])

    with pytest.raises(
        ValueError,
        match="correlation values must be between -1 and 1",
    ):
        simulate_chunk(
            chunk=(100, 42),
            initial_capital=100_000,
            weights=np.array([0.4, 0.35, 0.25]),
            expected_returns=np.array([0.10, 0.15, 0.05]),
            volatilities=np.array([0.10, 0.20, 0.05]),
            correlation_matrix=correlation_matrix,
            years=1.0,
        )



def test_simulate_chunk_invalid_correlation_diagonal():
    correlation_matrix = np.array([
        [1.0, 0.8, 0.3],
        [0.8, 0.9, 0.2],
        [0.3, 0.2, 1.0],
    ])

    with pytest.raises(
        ValueError,
        match="correlation_matrix diagonal must be equal to 1",
    ):
        simulate_chunk(
            chunk=(100, 42),
            initial_capital=100_000,
            weights=np.array([0.4, 0.35, 0.25]),
            expected_returns=np.array([0.10, 0.15, 0.05]),
            volatilities=np.array([0.10, 0.20, 0.05]),
            correlation_matrix=correlation_matrix,
            years=1.0,
        )


def test_simulate_chunk_non_positive_definite_correlation():
    correlation_matrix = np.array([
        [1.0, 0.9, 0.9],
        [0.9, 1.0, -0.9],
        [0.9, -0.9, 1.0],
    ])

    with pytest.raises(
        ValueError,
        match="correlation_matrix must be positive definite",
    ):
        simulate_chunk(
            chunk=(100, 42),
            initial_capital=100_000,
            weights=np.array([0.4, 0.35, 0.25]),
            expected_returns=np.array([0.10, 0.15, 0.05]),
            volatilities=np.array([0.10, 0.20, 0.05]),
            correlation_matrix=correlation_matrix,
            years=1.0,
        )
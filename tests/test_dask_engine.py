import numpy as np

from execution.dask_engine import DaskEngine, partial_sum


def test_map_matches_sequential():
    data = np.random.rand(100_000)
    chunks = np.array_split(data, 10)

    with DaskEngine(n_workers=2) as engine:
        results = engine.map(partial_sum, chunks, scale=2.0)

    assert len(results) == 10
    assert np.isclose(sum(results), float((data * 2.0).sum()))
import numpy as np
import pytest

from data.generators import (
    chunk_seeds,
    generate_graph,
    generate_kmeans,
    load_edge_list_csv,
    load_points_csv,
    save_edge_list_csv,
    save_points_csv,
    split_sizes,
)


# ---- K-Means ----

def test_kmeans_shape_and_same_seed_same_data():
    a = generate_kmeans(1_000, k=4, dims=3, seed=7)
    b = generate_kmeans(1_000, k=4, dims=3, seed=7)
    assert a.shape == (1_000, 3)
    assert np.array_equal(a, b)


def test_kmeans_different_seed_different_data():
    a = generate_kmeans(500, k=3, seed=1)
    b = generate_kmeans(500, k=3, seed=2)
    assert not np.array_equal(a, b)


def test_kmeans_labels():
    pts, labels = generate_kmeans(300, k=5, seed=1, return_labels=True)
    assert len(labels) == len(pts) == 300
    assert set(labels) <= set(range(5))


def test_points_csv_roundtrip(tmp_path):
    pts = generate_kmeans(50, k=2, dims=2, seed=3)
    p = tmp_path / "points.csv"
    save_points_csv(p, pts)
    assert np.allclose(load_points_csv(p), pts, atol=1e-6)


def test_points_csv_rejects_bad_file(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("x,y\n1,2\n3,abc\n")
    with pytest.raises(ValueError):
        load_points_csv(p)


# ---- Graph ----

def _assert_simple(g, directed):
    e = g.edges
    assert (e[:, 0] != e[:, 1]).all(), "self loop"
    key = e if directed else np.sort(e, axis=1)
    assert len({tuple(r) for r in key.tolist()}) == len(e), "duplicate edge"
    assert e.min() >= 0 and e.max() < g.n_nodes


@pytest.mark.parametrize("directed", [False, True])
def test_random_graph_exact_edges(directed):
    g = generate_graph(200, edges=1_000, seed=5, directed=directed)
    assert len(g.edges) == 1_000
    _assert_simple(g, directed)


def test_random_graph_density():
    g = generate_graph(100, density=0.1, seed=5)
    assert len(g.edges) == round(0.1 * 100 * 99 / 2)


def test_graph_same_seed_same_graph():
    a = generate_graph(300, edges=900, seed=9)
    b = generate_graph(300, edges=900, seed=9)
    assert np.array_equal(a.edges, b.edges)


def test_graph_argument_errors():
    with pytest.raises(ValueError):
        generate_graph(10)                                # neither edges nor density
    with pytest.raises(ValueError):
        generate_graph(10, edges=5, density=0.5)          # both
    with pytest.raises(ValueError):
        generate_graph(10, edges=1_000)                   # more than possible


def test_scale_free_graph():
    g = generate_graph(500, kind="scale_free", attach=3, seed=1)
    _assert_simple(g, directed=False)
    degree = np.bincount(g.edges.ravel(), minlength=g.n_nodes)
    assert degree.max() > 4 * degree.mean(), "should have hub nodes"


def test_weights():
    g = generate_graph(50, edges=100, seed=1, weighted=True)
    assert g.weights is not None and len(g.weights) == 100
    assert g.weights.min() >= 1 and g.weights.max() <= 10


def test_edge_list_csv_roundtrip(tmp_path):
    g = generate_graph(60, edges=150, seed=2, weighted=True)
    p = tmp_path / "g.csv"
    save_edge_list_csv(p, g)
    back = load_edge_list_csv(p)
    assert np.array_equal(back.edges, g.edges)
    assert np.allclose(back.weights, g.weights)


def test_edge_list_csv_rejects_bad_file(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("source,target\n1,2\nx,3\n")
    with pytest.raises(ValueError):
        load_edge_list_csv(p)


# ---- Monte Carlo helpers ----

def test_chunk_seeds_are_reproducible_and_independent():
    a = [np.random.default_rng(s).random() for s in chunk_seeds(42, 4)]
    b = [np.random.default_rng(s).random() for s in chunk_seeds(42, 4)]
    assert a == b
    assert len(set(a)) == 4


def test_split_sizes():
    assert split_sizes(25, 10) == [10, 10, 5]
    assert split_sizes(20, 10) == [10, 10]
    assert sum(split_sizes(1_000_003, 10_000)) == 1_000_003

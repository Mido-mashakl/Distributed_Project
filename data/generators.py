"""
Shared data generators and loaders for the three problems.

Rules for the whole team:
  * The same (parameters, seed) always gives the same data, on any machine.
  * Official experiments use seed = DEFAULT_SEED, so everyone compares the same data.
  * Never commit generated files. Generate them again from the seed.
  * Monte Carlo has no dataset. It only needs `chunk_seeds` (bottom of this file).

Usage:
    from data.generators import generate_kmeans, generate_graph
    points = generate_kmeans(n=10_000, k=5, dims=2, seed=42)
    g = generate_graph(nodes=1_000, edges=5_000, seed=42)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

DEFAULT_SEED = 42


# --------------------------------------------------------------------------
# Problem 1: K-Means
# --------------------------------------------------------------------------

def generate_kmeans(
    n: int,
    k: int,
    dims: int = 2,
    seed: int = DEFAULT_SEED,
    spread: float = 1.0,
    box: float = 20.0,
    return_labels: bool = False,
):
    """Gaussian blobs.

    n       number of points
    k       number of true clusters (blobs)
    dims    number of dimensions (2 is easy to plot, 10 is heavier to compute)
    spread  standard deviation of each blob (bigger = clusters overlap more)
    box     blob centers are drawn uniformly from [-box, box] in each dimension

    Returns a float64 array of shape (n, dims). With return_labels=True it
    returns (points, true_labels) where true_labels are the blob ids.
    """
    _check_positive(n=n, k=k, dims=dims)
    rng = np.random.default_rng(seed)

    centers = rng.uniform(-box, box, size=(k, dims))
    labels = rng.integers(0, k, size=n)
    points = centers[labels] + rng.normal(0.0, spread, size=(n, dims))

    if return_labels:
        return points, labels
    return points


def load_points_csv(path: str | Path) -> np.ndarray:
    """Load an uploaded CSV of numeric points (one row per point).

    A header row is skipped automatically. Raises ValueError with a clear
    message if the file is empty, has non numeric cells, or has rows of
    different lengths, so the GUI can show it to the user.
    """
    rows: list[list[float]] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for line_no, row in enumerate(csv.reader(f), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            try:
                rows.append([float(cell) for cell in row])
            except ValueError:
                if line_no == 1:  # header row
                    continue
                raise ValueError(f"Line {line_no}: all values must be numbers.") from None

    if not rows:
        raise ValueError("The file has no numeric rows.")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError("All rows must have the same number of columns.")

    points = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("The file contains NaN or infinite values.")
    return points


def save_points_csv(path: str | Path, points: np.ndarray) -> None:
    np.savetxt(path, points, delimiter=",", fmt="%.8g")


# --------------------------------------------------------------------------
# Problem 2: Graph
# --------------------------------------------------------------------------

class GraphData(NamedTuple):
    n_nodes: int
    edges: np.ndarray            # int64, shape (m, 2): source, target
    weights: np.ndarray | None   # float64, shape (m,), or None if unweighted
    directed: bool


def generate_graph(
    nodes: int,
    edges: int | None = None,
    density: float | None = None,
    seed: int = DEFAULT_SEED,
    kind: str = "random",
    directed: bool = False,
    weighted: bool = False,
    attach: int = 3,
) -> GraphData:
    """Generate a graph as an edge list (no self loops, no duplicate edges).

    kind="random"      Erdos-Renyi style: edges are placed uniformly at random.
                       Give either `edges` (exact count) or `density` (0..1,
                       fraction of all possible edges).
    kind="scale_free"  Barabasi-Albert style: a few nodes get many links, like
                       a social network. Each new node attaches to `attach`
                       existing nodes, so edges ~= nodes * attach.
                       (Python loop: fine up to about 200,000 nodes.)

    weighted=True adds integer weights in [1, 10] (for Shortest Path).
    """
    _check_positive(nodes=nodes)
    if nodes < 2:
        raise ValueError("nodes must be at least 2.")
    rng = np.random.default_rng(seed)

    if kind == "random":
        max_edges = nodes * (nodes - 1) // (1 if directed else 2)
        if (edges is None) == (density is None):
            raise ValueError("Give exactly one of `edges` or `density`.")
        if edges is None:
            if not 0 < density <= 1:
                raise ValueError("density must be in (0, 1].")
            edges = max(1, int(round(density * max_edges)))
        if not 1 <= edges <= max_edges:
            raise ValueError(f"edges must be between 1 and {max_edges} for {nodes} nodes.")
        edge_array = _random_edges(nodes, edges, directed, rng)
    elif kind == "scale_free":
        # when directed, each edge points from the new node to an existing one
        edge_array = _scale_free_edges(nodes, attach, rng)
    else:
        raise ValueError("kind must be 'random' or 'scale_free'.")

    weights = None
    if weighted:
        weights = rng.integers(1, 11, size=len(edge_array)).astype(np.float64)

    return GraphData(nodes, edge_array, weights, directed)


def _random_edges(n: int, m: int, directed: bool, rng: np.random.Generator) -> np.ndarray:
    """Exactly m distinct edges, no self loops, without building all n*n pairs."""
    chosen = np.empty(0, dtype=np.int64)
    while len(chosen) < m:
        need = m - len(chosen)
        draw = max(need * 2, 1024)
        u = rng.integers(0, n, size=draw)
        v = rng.integers(0, n, size=draw)
        keep = u != v
        u, v = u[keep], v[keep]
        if not directed:
            u, v = np.minimum(u, v), np.maximum(u, v)
        codes = u * n + v
        chosen = np.unique(np.concatenate([chosen, codes]))
    # np.unique sorts, so shuffle before cutting to m to avoid bias to small ids
    rng.shuffle(chosen)
    chosen = np.sort(chosen[:m])
    return np.column_stack((chosen // n, chosen % n)).astype(np.int64)


def _scale_free_edges(n: int, attach: int, rng: np.random.Generator) -> np.ndarray:
    attach = max(1, min(attach, n - 1))
    # start with a small fully connected core of attach+1 nodes
    core = attach + 1
    src: list[int] = []
    dst: list[int] = []
    for i in range(core):
        for j in range(i + 1, core):
            src.append(i)
            dst.append(j)

    # every node appears in `pool` once per edge it has, so picking from the
    # pool picks nodes in proportion to their degree
    pool = np.empty(2 * (len(src) + (n - core) * attach), dtype=np.int64)
    size = 0
    for a, b in zip(src, dst):
        pool[size], pool[size + 1] = a, b
        size += 2

    for new in range(core, n):
        targets: set[int] = set()
        while len(targets) < attach:
            targets.add(int(pool[rng.integers(0, size)]))
        for t in targets:
            src.append(new)
            dst.append(t)
            pool[size], pool[size + 1] = new, t
            size += 2

    return np.column_stack((src, dst)).astype(np.int64)


def save_edge_list_csv(path: str | Path, graph: GraphData) -> None:
    """Write source,target[,weight] with a header row."""
    header = ["source", "target"] + (["weight"] if graph.weights is not None else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, (a, b) in enumerate(graph.edges):
            row = [int(a), int(b)]
            if graph.weights is not None:
                row.append(float(graph.weights[i]))
            w.writerow(row)


def load_edge_list_csv(path: str | Path, directed: bool = False) -> GraphData:
    """Load an uploaded edge list: source,target[,weight]. Node ids must be
    non negative integers. Raises ValueError with a clear message otherwise."""
    src: list[int] = []
    dst: list[int] = []
    wts: list[float] = []
    has_weight = None

    with open(path, newline="", encoding="utf-8-sig") as f:
        for line_no, row in enumerate(csv.reader(f), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            try:
                a, b = int(row[0]), int(row[1])
                w = float(row[2]) if len(row) >= 3 and row[2].strip() else None
            except (ValueError, IndexError):
                if line_no == 1:  # header row
                    continue
                raise ValueError(
                    f"Line {line_no}: expected 'source,target[,weight]' with integer node ids."
                ) from None
            if a < 0 or b < 0:
                raise ValueError(f"Line {line_no}: node ids must be non negative.")
            if has_weight is None:
                has_weight = w is not None
            elif has_weight != (w is not None):
                raise ValueError(f"Line {line_no}: weight is missing or unexpected.")
            src.append(a)
            dst.append(b)
            if w is not None:
                wts.append(w)

    if not src:
        raise ValueError("The file has no edges.")

    edges = np.column_stack((src, dst)).astype(np.int64)
    weights = np.asarray(wts, dtype=np.float64) if has_weight else None
    return GraphData(int(edges.max()) + 1, edges, weights, directed)


# --------------------------------------------------------------------------
# Problem 3: Monte Carlo (no dataset, only seeds)
# --------------------------------------------------------------------------

def chunk_seeds(seed: int, n_chunks: int) -> list[np.random.SeedSequence]:
    """One independent seed per CHUNK (not per worker).

    Use it like:  rng = np.random.default_rng(chunk_seeds(42, n_chunks)[i])
    Because the seed belongs to the chunk, the final result is identical in
    Sequential, Multiprocessing and Dask, whatever the number of workers.
    """
    _check_positive(n_chunks=n_chunks)
    return np.random.SeedSequence(seed).spawn(n_chunks)


def split_sizes(total: int, chunk_size: int) -> list[int]:
    """Sizes of the chunks for `total` items, e.g. 25 items, chunk 10 -> [10, 10, 5]."""
    _check_positive(total=total, chunk_size=chunk_size)
    full, rest = divmod(total, chunk_size)
    return [chunk_size] * full + ([rest] if rest else [])


# --------------------------------------------------------------------------

def _check_positive(**values: int) -> None:
    for name, value in values.items():
        if int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

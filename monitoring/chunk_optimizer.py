from __future__ import annotations

from typing import Any, Callable, Sequence

from monitoring.system_monitor import SystemMonitor
from execution.base import Engine
from monitoring.performance_metrics import summarize_engine_stats



def make_chunks(items: Sequence[Any], chunk_size: int) -> list[Any]:
    """Split items into chunks of chunk_size (numpy arrays stay as cheap slices)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if hasattr(items, "shape"):  # numpy array
        return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    return [list(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


def evaluate_chunk_sizes(
    engine: Engine,
    task_fn: Callable[..., Any],
    items: Sequence[Any],
    chunk_sizes: Sequence[int],
    t_seq: float | None = None,
    peak_memory_mb: float = 0.0,
    measure_memory: bool = False,
    **shared: Any,
) -> dict[str, Any]:
    """Benchmark chunk sizes. With measure_memory=True the peak system RAM
    during each map() call is recorded per chunk size."""
    if not chunk_sizes:
        raise ValueError("chunk_sizes must not be empty.")

    results: list[dict[str, Any]] = []

    for size in chunk_sizes:
        chunks = make_chunks(items, size)
        peak = peak_memory_mb

        if measure_memory:
            monitor = SystemMonitor(interval=0.1)
            monitor.start()
            try:
                engine.map(task_fn, chunks, **shared)
            finally:
                samples = monitor.stop()
            used = [s["ram_used_mb"] for s in samples if s["ram_used_mb"] is not None]
            peak = max(used) if used else peak_memory_mb
        else:
            engine.map(task_fn, chunks, **shared)

        summary = summarize_engine_stats(engine.last_stats, t_seq=t_seq, peak_memory_mb=peak)
        results.append({"chunk_size": size, "num_chunks": len(chunks), "summary": summary})

    best = min(results, key=lambda r: float(r["summary"]["execution_time"]))
    return {
        "best_chunk_size": best["chunk_size"],
        "best_execution_time": best["summary"]["execution_time"],
        "results": results,
    }
    
def rank_chunk_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank chunk size results based on execution time.

    Args:
        results (list[dict[str, Any]]): List of result dictionaries containing chunk size and summary.

    Returns:
        list[dict[str, Any]]: Ranked list of results sorted by execution time.
    """
    if not results:
        return []

    def _exec_time_key(row: dict[str, Any]) -> tuple[int, float]:
        summary = row.get("summary")
        if not isinstance(summary, dict):
            # Send malformed or missing summary entries to the end.
            return (1, float("inf"))

        exec_time = summary.get("execution_time")
        if exec_time is None:
            return (1, float("inf"))

        return (0, float(exec_time))

    return sorted(results, key=_exec_time_key)



def format_chunk_report(evaluation: dict[str, Any]) -> str:
    """Return a simple text summary of chunk benchmark results."""
    results = evaluation.get("results") or []
    best_size = evaluation.get("best_chunk_size")
    best_time = evaluation.get("best_execution_time")

    lines = [f"Best chunk_size: {best_size} (time={best_time})"]
    for row in results:
        size = row.get("chunk_size")
        summary = row.get("summary") or {}
        exec_time = summary.get("execution_time")
        mark = " <- best" if size == best_size else ""
        lines.append(f"size={size}: time={round(exec_time, 4)}{mark}")

    return "\n".join(lines)
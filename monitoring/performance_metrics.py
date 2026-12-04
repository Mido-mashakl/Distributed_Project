from __future__ import annotations


def speedup(t_seq: float, t_par: float) -> float:
    """
    Calculate the speedup factor between two time measurements.

    Args:
        t_seq (float): The sequential time measurement.
        t_par (float): The parallel time measurement.

    Returns:
        float: The speedup factor, calculated as t_seq / t_par.
    """
    if t_par <= 0:
        raise ValueError("t_par must be greater than zero to avoid division by zero.")
    
    return t_seq / t_par


def efficiency(speedup_value: float, workers: int) -> float:
    """
    Calculate the efficiency of a parallel computation.

    Args:
        speedup_value (float): The speedup factor.
        workers (int): The number of workers used in the parallel computation.

    Returns:
        float: The efficiency, calculated as speedup_value / workers * 100.
    """
    if workers <= 0:
        raise ValueError("Number of workers must be greater than zero to avoid division by zero.")
    
    return speedup_value / workers * 100


def communication_overhead(t_total: float, t_compute: float) -> float:
    """
    Calculate the communication overhead in a parallel computation.

    Args:
        t_total (float): The total time taken for the parallel computation.
        t_compute (float): The time taken for the computation part of the parallel process.

    Returns:
        float: The communication overhead, calculated as t_total - t_compute.
    """
    if t_total < 0 or t_compute < 0:
        raise ValueError("Time measurements must be non-negative.")
    
    return max(0.0, t_total - t_compute)


def summarize_run(execution_time: float, speedup_val: float | None = None, efficiency_val: float | None = None,
                  overhead: float = 0.0, peak_memory_mb: float = 0.0, completed_tasks: int = 0, failed_tasks: int = 0) -> dict[str, float | int | None]:
    """Summarize the performance metrics of a run.

    Args:
        execution_time (float): The total execution time.
        speedup_val (float | None): The speedup factor.
        efficiency_val (float | None): The efficiency.
        overhead (float): The communication overhead.
        peak_memory_mb (float): The peak memory usage in MB.
        completed_tasks (int): The number of completed tasks.
        failed_tasks (int): The number of failed tasks.

    Returns:
        dict[str, float | int | None]: A dictionary containing the summarized metrics.
    """
    if any(
        val < 0
        for val in (
            execution_time,
            overhead,
            peak_memory_mb,
            completed_tasks,
            failed_tasks,
        )
    ):
        raise ValueError("Metric values must be non-negative.")

    return {
        "execution_time": execution_time,
        "speedup": speedup_val,
        "efficiency": efficiency_val,
        "overhead": overhead,
        "peak_memory_mb": peak_memory_mb,
        "completed_tasks": completed_tasks,
        "failed_tasks": failed_tasks
    }
    
    
def summarize_engine_stats(stats: dict[str, object],t_seq: float | None = None,peak_memory_mb: float = 0.0,) -> dict[str, float | int | None]:
    """Summarize the performance metrics from engine stats.

    Args:
        stats (dict[str, object]): The engine stats dictionary.
        t_seq (float | None): The sequential time for speedup calculation.
        peak_memory_mb (float): The peak memory usage in MB.

    Returns:
        dict[str, float | int | None]: A dictionary containing the summarized metrics.
    """
    if not isinstance(stats, dict):
        raise ValueError("Stats must be a dictionary.")

    wall_time = float(stats.get("wall_time", 0.0))
    workers = max(1, int(stats.get("workers", 1)))
    tasks_done = int(stats.get("tasks_done", 0))
    tasks_failed = int(stats.get("tasks_failed", 0))

    tasks = stats.get("tasks", [])
    total_task_time = 0.0
    if isinstance(tasks, list):
        total_task_time = sum(
            float(t.get("seconds", 0.0)) for t in tasks if isinstance(t, dict)
        )

    t_compute = min(wall_time, total_task_time / workers) if total_task_time > 0 else wall_time
    overhead = communication_overhead(wall_time, t_compute)

    speedup_val = speedup(t_seq, wall_time) if t_seq is not None else None
    efficiency_val = efficiency(speedup_val, workers) if speedup_val is not None else None

    return summarize_run(
        execution_time=wall_time,
        speedup_val=speedup_val,
        efficiency_val=efficiency_val,
        overhead=overhead,
        peak_memory_mb=peak_memory_mb,
        completed_tasks=tasks_done,
        failed_tasks=tasks_failed,
    )
    
    
def worker_utilization(worker_stats: list[dict], workers: int, compute_time: float) -> float:
    """Percent of available worker-time spent computing: busy / (workers * compute_time) * 100."""
    if workers <= 0:
        raise ValueError("workers must be greater than zero.")
    if compute_time <= 0:
        return 0.0
    busy = sum(float(w.get("busy_time", 0.0)) for w in worker_stats)
    return busy / (workers * compute_time) * 100


def load_imbalance(worker_stats: list[dict], workers: int) -> float:
        """max busy time / mean busy time over all workers. 1.0 means perfectly balanced."""
        if workers <= 0:
            raise ValueError("workers must be greater than zero.")
        busy = [float(w.get("busy_time", 0.0)) for w in worker_stats]
        busy += [0.0] * max(0, workers - len(busy))  # workers that got no task
        mean = sum(busy) / len(busy)
        return max(busy) / mean if mean > 0 else 1.0
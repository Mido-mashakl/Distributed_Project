from execution.base import Engine
from monitoring import evaluate_chunk_sizes, format_chunk_report


class DummyEngine(Engine):
    mode = "dummy"

    def map(self, fn, chunks, **shared):
        self.last_stats = {
            "wall_time": len(chunks) * 0.05 + 0.1,
            "workers": 2,
            "tasks_done": len(chunks),
            "tasks_failed": 0,
            "tasks": [{"seconds": 0.02} for _ in chunks],
        }
        return [fn(c, **shared) for c in chunks]


def sum_chunk(chunk, **shared):
    return sum(chunk)


if __name__ == "__main__":
    out = evaluate_chunk_sizes(DummyEngine(), sum_chunk, list(range(100)), [10, 25, 50])
    print(format_chunk_report(out))
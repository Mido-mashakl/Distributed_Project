"""Top-level task functions for engine tests (they must be picklable)."""

import time


def square_sum(chunk, scale=1):
    return sum(x * x for x in chunk) * scale


def fail_on_three(chunk):
    if chunk == 3:
        raise ValueError("boom")
    return chunk


def slow_if_first(chunk):
    time.sleep(0.4 if chunk == 0 else 0.01)
    return chunk

from execution.base import Engine
from execution.dask_engine import DaskEngine


class Dummy(Engine):
    mode = "dummy"

    def map(self, fn, chunks, **shared):
        for i in range(len(chunks)):
            self._report_progress(i + 1, 0, len(chunks))
        return [fn(c) for c in chunks]


def _double(x):
    return x * 2


def test_progress_callback_called():
    eng = Dummy()
    calls = []
    eng.progress_callback = lambda d, f, t: calls.append((d, f, t))
    eng.map(len, [[1], [2]])
    assert calls == [(1, 0, 2), (2, 0, 2)]


def test_broken_callback_does_not_break_map():
    eng = Dummy()

    def boom(*args):
        raise RuntimeError("x")

    eng.progress_callback = boom
    assert eng.map(len, [[1]]) == [1]


def test_dask_reports_progress():
    calls = []
    with DaskEngine(n_workers=2) as eng:
        eng.progress_callback = lambda d, f, t: calls.append((d, f, t))
        assert eng.map(_double, [1, 2, 3]) == [2, 4, 6]
    assert calls[0] == (0, 0, 3)
    assert calls[-1] == (3, 0, 3)
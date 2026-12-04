import pytest

from core.factory import MODES, make_engine
from execution.base import Engine
from execution.dask_engine import DaskEngine
from execution.multiprocessing_engine import MultiprocessingEngine
from execution.sequential import SequentialEngine
from tests.helpers import square_sum

CHUNKS = [list(range(i, i + 50)) for i in range(0, 400, 50)]


def test_builds_the_right_engine_for_each_mode():
    assert isinstance(make_engine("sequential"), SequentialEngine)
    mp_engine = make_engine("multiprocessing", workers=2)
    assert isinstance(mp_engine, MultiprocessingEngine)
    mp_engine.close()
    dask_engine = make_engine("dask", workers=2)
    assert isinstance(dask_engine, DaskEngine)  # not started yet: nothing to close


def test_every_engine_is_an_engine_with_the_right_mode_name():
    for mode in MODES:
        engine = make_engine(mode, workers=2)
        assert isinstance(engine, Engine)
        assert engine.mode == mode
        engine.close()


def test_mode_name_is_case_insensitive():
    assert isinstance(make_engine("  Sequential "), SequentialEngine)


def test_workers_and_scheduling_reach_the_engine():
    mp_engine = make_engine("multiprocessing", workers=3, scheduling="static")
    assert (mp_engine.workers, mp_engine.scheduling) == (3, "static")
    dask_engine = make_engine("dask", workers=3, scheduling="static")
    assert (dask_engine.workers, dask_engine.scheduling) == (3, "static")
    assert make_engine("sequential", workers=8).workers == 1


def test_dask_default_workers():
    assert make_engine("dask").workers == 4


def test_errors():
    with pytest.raises(ValueError, match="Unknown mode"):
        make_engine("gpu")
    with pytest.raises(ValueError, match="scheduling"):
        make_engine("sequential", scheduling="random")
    with pytest.raises(ValueError, match="workers"):
        make_engine("multiprocessing", workers=0)


def test_all_three_modes_give_the_same_result_through_the_factory():
    expected = [square_sum(c, scale=2) for c in CHUNKS]
    for mode in MODES:
        with make_engine(mode, workers=2) as engine:
            assert engine.map(square_sum, CHUNKS, scale=2) == expected, mode

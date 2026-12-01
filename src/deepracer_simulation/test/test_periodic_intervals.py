"""Regression tests for the periodic image-dump / trajectory-logging intervals.

`_periodic` is loaded from deepracer_env.py without importing the module (which
needs ROS 2 and Gazebo), so these tests run anywhere:
    python -m pytest src/deepracer_simulation/test/test_periodic_intervals.py
"""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / 'deepracer_simulation' / 'deepracer_env.py'


def _load_periodic():
    tree = ast.parse(SRC.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_periodic')
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SRC), 'exec'), ns)
    return ns['_periodic']


_periodic = _load_periodic()


def _writes_trajectory(episode, every):
    """Condition used in DeepRacerEnv.reset() for trajectory CSV writes."""
    return _periodic(episode, every) or (every > 0 and episode == 1)


@pytest.mark.parametrize('every', [0, -1])
def test_non_positive_interval_disables(every):
    assert not any(_periodic(n, every) for n in range(0, 2000))
    assert not any(_writes_trajectory(n, every) for n in range(1, 200))


@pytest.mark.parametrize('every', [1, 2, 5, 20, 500])
def test_positive_intervals_match_previous_behaviour(every):
    for n in range(0, 3000):
        assert _periodic(n, every) == (n % every == 0)          # image dump
    for ep in range(1, 300):
        old = (ep % every == 0) or ep == 1                        # trajectory CSV
        assert _writes_trajectory(ep, every) == old


def test_interval_one_fires_every_time():
    assert all(_periodic(n, 1) for n in range(1, 100))
    assert all(_writes_trajectory(ep, 1) for ep in range(1, 100))

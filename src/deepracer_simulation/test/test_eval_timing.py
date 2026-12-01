"""Regression tests for the evaluation time base (no Gazebo required).

Run with: python -m pytest src/deepracer_simulation/test/test_eval_timing.py
"""
import math
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'deepracer_simulation'))

from eval_common import EpisodeTracker, agent_step_seconds  # noqa: E402


@pytest.mark.parametrize('step_duration, action_repeat, expected', [
    (0.05, 1, 0.05),   # PPO baseline configuration
    (0.05, 2, 0.10),   # DreamerV3 configuration
    (0.025, 1, 0.025),
    (0.05, 4, 0.20),
])
def test_agent_step_seconds(step_duration, action_repeat, expected):
    cfg = SimpleNamespace(step_duration=step_duration, action_repeat=action_repeat)
    assert math.isclose(agent_step_seconds(cfg), expected)


def _run_lap(dt, steps_per_lap, laps):
    """Drive a synthetic circular track: `steps_per_lap` agent steps per lap."""
    n_wp = 100
    tracker = EpisodeTracker(dt, n_wp, spawn_idx=0, target_laps=laps)
    for i in range(1, steps_per_lap * laps + 1):
        completed = i // steps_per_lap
        wp = (i * n_wp // steps_per_lap) % n_wp
        tracker.update((math.cos(i), math.sin(i)), 1.0, 0.0, 1.0, completed, wp)
    return tracker.finalize('completed', None, wall_time_s=0.0)


@pytest.mark.parametrize('action_repeat', [1, 2, 3])
def test_lap_and_total_time_scale_with_action_repeat(action_repeat):
    cfg = SimpleNamespace(step_duration=0.05, action_repeat=action_repeat)
    m = _run_lap(agent_step_seconds(cfg), steps_per_lap=200, laps=2)
    # 200 agent steps per lap = 200 * action_repeat sub-steps of 0.05 s.
    assert math.isclose(m['best_lap_s'], 200 * 0.05 * action_repeat)
    assert m['lap_times_s'] == pytest.approx([10.0 * action_repeat] * 2)
    assert math.isclose(m['total_time_s'], 400 * 0.05 * action_repeat)
    assert m['total_inner_steps'] == 400          # counts agent steps
    assert m['completed'] and m['normalized_progress'] == 2.0


def test_historical_convention_is_half_for_dreamer():
    """Outputs before the fix used step_duration alone (action_repeat ignored)."""
    dreamer = SimpleNamespace(step_duration=0.05, action_repeat=2)
    old = _run_lap(dreamer.step_duration, steps_per_lap=360, laps=1)
    new = _run_lap(agent_step_seconds(dreamer), steps_per_lap=360, laps=1)
    assert math.isclose(new['best_lap_s'], 2 * old['best_lap_s'])
    # Non-time metrics are unaffected by the time base.
    for key in ('distance_m', 'mean_speed_ms', 'normalized_progress', 'total_inner_steps'):
        assert new[key] == old[key]


def test_env_config_defaults_match_dreamer_time_base():
    deepracer_env = pytest.importorskip('deepracer_env')  # needs rclpy (ROS 2 sourced)
    cfg = deepracer_env.EnvConfig()
    assert math.isclose(agent_step_seconds(cfg), cfg.step_duration * cfg.action_repeat)
    assert math.isclose(agent_step_seconds(cfg), 0.10)

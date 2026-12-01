#!/usr/bin/env python3
"""
Shared evaluation contract for the final PPO-vs-Dreamer benchmark.

Both eval_ppo.py and eval_dreamer.py import from here, so every CSV row has
exactly the same schema and every metric is computed identically, even though
the agents drive under different (training-faithful) env pipelines.

Design split (see EVAL_README.md):
  - Each agent drives under its own training config (steering mode, throttle
    scale, obs size, frame-stack, step semantics, reward mode, ...).
  - Success is measured uniformly here: same waypoints.npy per map, same
    physical off-track boundary (thickness/2, identical in both reward
    modes), same LapTracker (target_laps; 1 in the final benchmark), same
    stuck/timeout rules and the same progress metric. Outcome = completed
    target_laps vs DNF with normalized progress.

A single `EpisodeTracker` is fed one update per agent step (position,
velocity, the env-space action, laps-completed, nearest-waypoint index).
It produces a metrics dict; `write_episode_csv` serialises a list of them.
"""

from __future__ import annotations

import csv
import math
import os
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np


# CSV schema: the single source of truth for both evaluators and the
# aggregator. Fixed lap columns lap1_s..lap{MAX_LAP_COLS}_s keep the header
# stable regardless of target_laps (extra laps beyond the target are still
# recorded).
MAX_LAP_COLS = 4  # target is 1; spare columns so an extra lap never overflows

# "config" = the contestant (e.g. ppo_baseline, dreamer_complete).
# "agent"  = which trained instance of that config produced the row — the
#            seed/run id (e.g. seed42, seed123). The final benchmark trains
#            TWO agents per config and means them; both share one `config`.
BASE_COLS = [
    "config", "agent", "agent_type", "world", "tier", "episode_idx",
    "completed", "laps_completed", "normalized_progress",
    "total_time_s", "best_lap_s",
]
LAP_COLS = [f"lap{i+1}_s" for i in range(MAX_LAP_COLS)]
TAIL_COLS = [
    "distance_m",
    "mean_speed_ms", "max_speed_ms", "std_speed_ms",
    "mean_throttle", "mean_abs_steering", "std_steering", "mean_steering_change",
    "termination_reason", "crash_type",
    "total_inner_steps", "wall_time_s",
]
CSV_COLUMNS = BASE_COLS + LAP_COLS + TAIL_COLS


# Outcome / termination vocabulary (uniform across both agents).
#   completed     : reached target_laps (LapTracker)        -> success
#   off_track     : left the physical track (dist > w/2)     -> DNF
#   wrong_direction: faced >~72 deg off track dir (legacy_ppo) -> DNF (PPO only)
#   stuck         : negligible displacement over a window    -> DNF
#   timeout       : hit the per-episode step / wall cap       -> DNF
# Anything else recorded verbatim for diagnostics.
SUCCESS_REASON = "completed"


def agent_step_seconds(env_config) -> float:
    """Nominal simulated time of one agent step: step_duration * action_repeat.

    The env executes `action_repeat` sub-steps of `step_duration` seconds for
    every agent action, while EpisodeTracker receives one update per agent
    step, so its time base must be this product. Evaluator outputs produced
    before this was used (eval_dreamer.py passed step_duration alone) report
    DreamerV3 times (action_repeat = 2) at half the nominal value; the thesis
    reports the corrected times. If the env stops its sub-step loop early on
    the terminal step (lap completion, timeout, crash), the last agent step
    is counted in full, so times can exceed the executed sub-steps by at most
    (action_repeat - 1) * step_duration.
    """
    return float(env_config.step_duration) * int(env_config.action_repeat)


class EpisodeTracker:
    """Accumulates per-step state for ONE episode and emits a metrics dict.

    Usage (both evaluators):
        t = EpisodeTracker(step_duration, n_waypoints, spawn_idx, target_laps)
        # per step:
        t.update(pos_xy, speed, steering_env, throttle_env, laps_completed,
                 closest_idx)
        # at episode end:
        m = t.finalize(termination_reason, crash_type, wall_time_s)
    """

    def __init__(self, step_duration: float, n_waypoints: int,
                 spawn_idx: int, target_laps: int):
        self.dt = float(step_duration)
        self.n_wp = int(n_waypoints)
        self.spawn_idx = int(spawn_idx)
        self.target_laps = int(target_laps)

        self.steps = 0
        self.distance = 0.0
        self.prev_pos: Optional[np.ndarray] = None

        self.speeds: list[float] = []
        self.throttles: list[float] = []
        self.steerings: list[float] = []
        self._prev_steer: Optional[float] = None
        self._steer_changes: list[float] = []

        self.laps_completed = 0
        self.lap_step_marks: list[int] = []     # inner step at each lap boundary
        # Forward arc progress within the current lap, accumulated wrap-aware so it
        # covers the whole lap.
        self._last_rel = 0                       # last nearest-wp index rel. to spawn
        self._progress = 0                       # accumulated forward wp steps (0..n_wp)
        # Max plausible forward jump per update; larger deltas are off-track
        # kd-tree mis-association or backward wrap, and are rejected.
        self._fwd_window = max(2, self.n_wp // 20)

    def update(self, pos_xy, speed: float, steering_env: float,
               throttle_env: float, laps_completed: int, closest_idx: int):
        self.steps += 1

        pos = np.asarray(pos_xy, dtype=np.float64)[:2]
        if self.prev_pos is not None:
            self.distance += float(np.linalg.norm(pos - self.prev_pos))
        self.prev_pos = pos

        self.speeds.append(float(speed))
        self.throttles.append(float(throttle_env))
        s = float(steering_env)
        self.steerings.append(s)
        if self._prev_steer is not None:
            self._steer_changes.append(abs(s - self._prev_steer))
        self._prev_steer = s

        # Lap-boundary marks (laps_completed comes from the shared LapTracker).
        while laps_completed > self.laps_completed:
            self.lap_step_marks.append(self.steps)
            self.laps_completed += 1

        # Forward progress within the current lap (relative to spawn waypoint),
        # used for the normalized_progress metric that ranks DNF episodes.
        # Accumulate the forward arc wrap-aware: a small modular delta is real
        # forward motion; a large one is a backward step or an off-track
        # kd-tree jump to a physically-near but far-in-sequence waypoint
        # (common on circuits that loop near themselves) -> rejected.
        if self.n_wp > 0:
            rel = (int(closest_idx) - self.spawn_idx) % self.n_wp
            delta = (rel - self._last_rel) % self.n_wp
            if delta <= self._fwd_window:
                self._progress = min(self._progress + delta, self.n_wp)
            self._last_rel = rel

    def note_final(self, laps_completed: int):
        """Record final lap completions WITHOUT a position update.

        Needed on the terminal step of an SB3 VecEnv episode, where the env has
        already auto-reset (teleported to spawn) — reading its position would
        inject a spurious backward jump into distance and fake progress. Uses
        the tracker's own step counter for the lap mark.
        """
        while laps_completed > self.laps_completed:
            self.lap_step_marks.append(self.steps)
            self.laps_completed += 1

    def finalize(self, termination_reason: str, crash_type: Optional[str],
                 wall_time_s: float) -> dict:
        lap_times = []
        prev = 0
        for mark in self.lap_step_marks:
            lap_times.append((mark - prev) * self.dt)
            prev = mark
        best_lap = min(lap_times) if lap_times else float("nan")

        completed = self.laps_completed >= self.target_laps
        # For a completed run, progress is exactly the target — the partial
        # fraction into a (nonexistent) next lap is meaningless and would make
        # completers show e.g. 4.0 for a 3-lap race. DNFs keep laps + fraction
        # so they order correctly for ranking.
        if completed:
            normalized_progress = float(self.target_laps)
        else:
            frac_this_lap = min(self._progress / self.n_wp, 0.999) if self.n_wp else 0.0
            normalized_progress = self.laps_completed + frac_this_lap

        return {
            "completed": completed,
            "laps_completed": self.laps_completed,
            "normalized_progress": normalized_progress,
            "total_time_s": self.steps * self.dt,
            "best_lap_s": best_lap,
            "lap_times_s": lap_times,
            "distance_m": self.distance,
            "mean_speed_ms": float(np.mean(self.speeds)) if self.speeds else 0.0,
            "max_speed_ms": float(np.max(self.speeds)) if self.speeds else 0.0,
            "std_speed_ms": float(np.std(self.speeds)) if self.speeds else 0.0,
            "mean_throttle": float(np.mean(self.throttles)) if self.throttles else 0.0,
            "mean_abs_steering": float(np.mean(np.abs(self.steerings))) if self.steerings else 0.0,
            "std_steering": float(np.std(self.steerings)) if self.steerings else 0.0,
            "mean_steering_change": float(np.mean(self._steer_changes)) if self._steer_changes else 0.0,
            "termination_reason": termination_reason,
            "crash_type": crash_type,
            "total_inner_steps": int(self.steps),
            "wall_time_s": float(wall_time_s),
        }


class StuckDetector:
    """Uniform displacement-based stuck check (reward-mode independent)."""

    def __init__(self, window: int, min_displacement: float):
        self.window = int(window)
        self.min_disp = float(min_displacement)
        self._buf: deque = deque(maxlen=self.window)

    def update(self, pos_xy) -> bool:
        self._buf.append(np.asarray(pos_xy, dtype=np.float64)[:2])
        if len(self._buf) < self.window:
            return False
        ref = self._buf[0]
        disp = max(float(np.linalg.norm(p - ref)) for p in self._buf)
        return disp < self.min_disp


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return round(v, 4)
    if isinstance(v, bool):
        return int(v)
    return v


def _row_from_metrics(config, agent, agent_type, world, tier, episode_idx, r):
    """Build one CSV row (list, in CSV_COLUMNS order) from a finalize() dict.
    Single source of truth so PPO and Dreamer rows are byte-identical."""
    laps = list(r.get("lap_times_s", []))
    lap_cells = (laps + [None] * MAX_LAP_COLS)[:MAX_LAP_COLS]
    row = {
        "config": config,
        "agent": agent, "agent_type": agent_type, "world": world,
        "tier": tier, "episode_idx": episode_idx,
        "completed": _fmt(r["completed"]),
        "laps_completed": r["laps_completed"],
        "normalized_progress": _fmt(r["normalized_progress"]),
        "total_time_s": _fmt(r["total_time_s"]),
        "best_lap_s": _fmt(r["best_lap_s"]),
        "distance_m": _fmt(r["distance_m"]),
        "mean_speed_ms": _fmt(r["mean_speed_ms"]),
        "max_speed_ms": _fmt(r["max_speed_ms"]),
        "std_speed_ms": _fmt(r["std_speed_ms"]),
        "mean_throttle": _fmt(r["mean_throttle"]),
        "mean_abs_steering": _fmt(r["mean_abs_steering"]),
        "std_steering": _fmt(r["std_steering"]),
        "mean_steering_change": _fmt(r["mean_steering_change"]),
        "termination_reason": r["termination_reason"],
        "crash_type": r["crash_type"] or "",
        "total_inner_steps": r["total_inner_steps"],
        "wall_time_s": _fmt(r["wall_time_s"]),
    }
    for j, cell in enumerate(lap_cells):
        row[f"lap{j+1}_s"] = _fmt(cell)
    return [row[c] for c in CSV_COLUMNS]


class CsvEpisodeWriter:
    """Incremental, crash-safe per-episode CSV writer (one row per episode,
    flushed immediately so an overnight kill keeps completed episodes)."""

    def __init__(self, out_path, config, agent, agent_type, world, tier):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.agent, self.agent_type = agent, agent_type
        self.world, self.tier = world, tier
        self._n = 0
        self._f = open(self.out_path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(CSV_COLUMNS)
        self._f.flush()

    def append(self, metrics: dict):
        self._w.writerow(_row_from_metrics(
            self.config, self.agent, self.agent_type, self.world, self.tier,
            self._n, metrics))
        self._f.flush()
        os.fsync(self._f.fileno())
        self._n += 1

    @property
    def count(self):
        return self._n

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass


def write_episode_csv(out_path, config, agent, agent_type, world, tier,
                      results: list):
    """Batch writer (used by eval_ppo, in-process). Same schema as the
    incremental writer."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for i, r in enumerate(results):
            w.writerow(_row_from_metrics(config, agent, agent_type, world,
                                         tier, i, r))


# Per-episode trajectory capture (for 2D overlay plots). One CSV per episode
# under <traj_root>/<world>/episode_NN.csv, plus a copy of the world's mesh
# (.dae), top-down render (.png) and centerline (waypoints.npy) in the same
# folder, so a plotter has the map shape and every run side by side.
TRAJ_COLS = [
    "step", "t_s", "x", "y", "yaw_rad",
    "speed_ms", "steering", "throttle", "laps_completed", "closest_wp",
]


class TrajectoryWriter:
    """Records the (x, y, ...) path of every episode for ONE (agent, world).

    Usage:
        tw = TrajectoryWriter(traj_root, world, pkg_dir=pkg)  # copies map assets
        tw.start()                                            # per episode
        tw.log(step, t_s, x, y, yaw, speed, steer, thr, laps, closest_wp)
        tw.end(episode_idx)                                   # writes episode_NN.csv
    """

    def __init__(self, traj_root, world, pkg_dir=None):
        self.world = world
        self.dir = Path(traj_root) / world
        self.dir.mkdir(parents=True, exist_ok=True)
        self._buf: list = []
        self._next = 0
        if pkg_dir is not None:
            self._copy_assets(Path(pkg_dir), world)

    def _copy_assets(self, pkg: Path, world: str):
        import shutil
        srcs = [
            pkg / "meshes" / world / f"{world}.dae",   # 3D track mesh
            pkg / "meshes" / world / f"{world}.png",   # top-down render (if any)
            pkg / "models" / world / "waypoints.npy",  # centerline
        ]
        for src in srcs:
            try:
                dst = self.dir / src.name
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)
            except Exception:
                pass  # asset copy is best-effort; never break an eval over it

    def start(self):
        self._buf = []

    def log(self, step, t_s, x, y, yaw, speed, steering, throttle,
            laps_completed, closest_wp):
        self._buf.append((step, t_s, x, y, yaw, speed, steering, throttle,
                          laps_completed, closest_wp))

    def end(self, episode_idx=None):
        idx = self._next if episode_idx is None else int(episode_idx)
        path = self.dir / f"episode_{idx:02d}.csv"
        try:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(TRAJ_COLS)
                for row in self._buf:
                    w.writerow([_fmt(v) for v in row])
        except Exception:
            pass
        self._buf = []
        self._next = idx + 1
        return path


def tier_of(world: str) -> str:
    """Map a world name to its benchmark tier (for grouped analysis)."""
    if world.startswith("eval_easy"):
        return "proc_easy"
    if world.startswith("eval_med"):
        return "proc_med"
    if world.startswith("eval_hard"):
        return "proc_hard"
    if world.startswith("f1_"):
        return "f1"
    return "other"

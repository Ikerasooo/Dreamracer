#!/usr/bin/env python3
"""
Post-training checkpoint selection for lifelong DreamerV3 runs.

Selects the BEST checkpoint WITHIN each training run by evaluating
candidate checkpoints on 3 fixed procedural validation maps using
deterministic frozen-policy inference.

This is NOT the final cross-configuration comparison — it is purely
the within-run selection stage.

All logic (instrumented env, multi-map orchestration, metrics) is
self-contained in this file.

Evaluation regime (fixed for checkpoint selection):
  - deterministic policy (eval_deterministic)
  - fixed spawn (start line)
  - 3 laps per episode
  - NO lap completion bonus (lap_completion_bonus = 0.0)
  - NO random spawn
  - NO domain randomization
  - same max_throttle and episode limit for all evaluations
  - optionally, user-defined maps

Loop structure — run-first:
  for each run:
      for each of 3 maps:
          generate map, build, start Gazebo
          for each candidate checkpoint:
              load weights, evaluate, save raw episodes
          stop Gazebo
      aggregate, rank, save per-run results
  save global summary

Ranking (lexicographic, reward-independent):
  1. success_rate              (maximize)
  2. mean_successful_length    (minimize — faster completion is better)
  3. crash_rate                (minimize)
  4. mean_speed                (maximize)
  5. mean_incomplete_progress  (maximize — for failed episodes)
  6. smoothness_score          (maximize — less steering oscillation)

Outputs (under DEFAULT_SAVE_ROOT/<save-dir>/):
  manifest_validation_maps.json
  global_summary.json / .csv
  <run_name>/
      metrics_per_checkpoint.json / .csv
      selected_checkpoint.json
      ranking.txt
      raw_episodes/<cand>/<map_XX.jsonl>

Usage:
  python checkpoint_selection.py \\
      --runs-root <runs_dir>/lifelong_18runs \\
      --save-dir checkpoint_selection_18_runs

  python checkpoint_selection.py \\
      --run-dirs <runs_dir>/run_A <runs_dir>/run_B \\
      --save-dir checkpoint_selection_debug --episodes-per-map 3

  python checkpoint_selection.py \\
      --runs-root <runs_dir>/lifelong_18runs \\
      --save-dir checkpoint_selection_18_runs --resume
"""

from __future__ import annotations

import argparse
import csv
import datetime
import functools
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# JAX memory management
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")

import jax  # noqa: E402

# Dreamer paths
from workspace_paths import DREAMER_ROOT as _DREAMER_ROOT, PKG_SRC_DIR, REPO_ROOT, RUNS_ROOT  # noqa: E402
DREAMER_ROOT = str(_DREAMER_ROOT)
if os.path.exists(DREAMER_ROOT):
    sys.path.append(DREAMER_ROOT)

import dreamerv3  # noqa: E402
import dreamerv3.agent  # noqa: E402
import embodied  # noqa: E402
import embodied.envs.from_gym  # noqa: E402
import elements  # noqa: E402
import ruamel.yaml as yaml  # noqa: E402

from deepracer_env import DeepRacerEnv, EnvConfig  # noqa: E402
from utils import (  # noqa: E402
    extract_waypoints,
    DomainRandomizerConfig,
    LapTrackerConfig,
    RewardConfig,
)
from process_utils import terminate_group, warn_if_simulators_running  # noqa: E402

# Workspace paths
WS_DIR = REPO_ROOT
SRC_PKG = PKG_SRC_DIR
TRACK_GENERATOR = SRC_PKG / "deepracer_simulation" / "create_procedural_world.py"

# Defaults
DEFAULT_SAVE_ROOT = RUNS_ROOT
DEFAULT_GAZEBO_WAIT = 18  # seconds
EVAL_CHUNK = 16           # env steps per driver call
MAX_EVAL_RETRIES = 1      # retry once on unhealthy evaluation

# Deterministic fallback seeds per style
# Tried in order; the first seed whose generated track fits the arena
# directly (without internal random fallback) is used.
FALLBACK_SEEDS: Dict[str, List[int]] = {
    "fast":      [538, 7003, 7005, 7007, 7009, 7011, 7013, 7015],
    "mixed":     [7101, 7103, 7105, 7107, 7109, 7111, 7113, 7115],
    "technical": [7201, 7203, 7205, 7207, 7209, 7211, 7213, 7215],
}
VALIDATION_STYLES = ["fast", "mixed", "technical"]


# Logging
def ts() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str, level: str = "INFO") -> None:
    print(f"[{ts()}] [{level}] {msg}", flush=True)


# Safe env wrapper (as in train_dreamer.py)
class SafeDeepRacerEnv(DeepRacerEnv):
    """Thin wrapper: does NOT call rclpy.shutdown() on close."""

    def __init__(self, *args, **kwargs):
        self.node = None
        self.spin_thread = None
        super().__init__(*args, **kwargs)

    def close(self):
        try:
            if hasattr(self, "node") and self.node:
                self.node.destroy_node()
        except Exception:
            pass


# Instrumented wrapper: collects per-episode metrics in the env subprocess
class InstrumentedDeepRacerEnv(SafeDeepRacerEnv):
    """
    Wraps SafeDeepRacerEnv to write rich episode-level summaries to a JSONL
    file from inside the Driver subprocess.

    Captured metrics:
      - termination_reason, crash, success indicators
      - laps_completed, lap_progress, waypoints_visited, total_waypoints
      - mean/max forward speed (2-D planar norm of odometry velocity)
      - episode length (policy steps and env steps)
      - reward (secondary; saved but not used for ranking)
      - track_length
      - smoothness: mean |Δsteering|, steering_std, mean |Δthrottle|
      - camera health: frame_counter, first_frame_ok
    """

    def __init__(self, *args, results_file: Optional[str] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._results_file = results_file
        self._reset_accumulators()

    def _reset_accumulators(self):
        self._ep_reward = 0.0
        self._ep_policy_steps = 0
        self._ep_speeds: List[float] = []
        self._ep_steerings: List[float] = []
        self._ep_throttles: List[float] = []
        self._first_frame_ok = False

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._reset_accumulators()
        # Camera health: did the reset handshake produce at least one frame?
        self._first_frame_ok = self._frame_counter > 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._ep_reward += reward
        self._ep_policy_steps += 1

        # Track speed (2-D planar from odom)
        speed = float(np.linalg.norm(self.current_velocity[:2]))
        self._ep_speeds.append(speed)

        # Track control inputs for smoothness (denormalized action space)
        self._ep_steerings.append(float(action[0]))
        self._ep_throttles.append(float(action[1]))

        if terminated or truncated:
            self._write_episode(info, terminated)
        return obs, reward, terminated, truncated, info

    def _write_episode(self, info: dict, terminated: bool) -> None:
        """Append one JSON line per finished episode."""
        speeds = self._ep_speeds or [0.0]
        steerings = self._ep_steerings
        throttles = self._ep_throttles

        # Smoothness: change magnitude per step
        steer_diffs = (
            np.abs(np.diff(steerings)) if len(steerings) > 1
            else np.array([0.0])
        )
        throttle_diffs = (
            np.abs(np.diff(throttles)) if len(throttles) > 1
            else np.array([0.0])
        )

        summary = {
            # Episode core
            "policy_steps": self._ep_policy_steps,
            "env_steps": int(self.steps),
            "reward": round(self._ep_reward, 4),
            "crash": bool(terminated),
            "termination_reason": info.get("termination_reason", "unknown"),
            # Lap tracker
            "laps_completed": info.get("laps_completed", 0),
            "lap_progress": round(float(info.get("lap_progress", 0.0)), 6),
            "waypoints_visited": info.get("waypoints_visited", 0),
            "total_waypoints": info.get("total_waypoints", 0),
            # Speed
            "mean_speed": round(float(np.mean(speeds)), 4),
            "max_speed": round(float(np.max(speeds)), 4),
            # Track
            "track_length": round(float(self.track_length), 2),
            # Smoothness
            "mean_abs_steering_change": round(float(np.mean(steer_diffs)), 6),
            "steering_std": round(float(np.std(steerings)), 6) if steerings else 0.0,
            "mean_abs_throttle_change": round(float(np.mean(throttle_diffs)), 6),
            # Camera health
            "frame_counter": int(self._frame_counter),
            "first_frame_ok": self._first_frame_ok,
        }
        if self._results_file:
            try:
                with open(self._results_file, "a") as f:
                    f.write(json.dumps(summary) + "\n")
            except Exception as e:
                print(f"[InstrEnv] JSONL write failed: {e}", flush=True)


# Gazebo / process management
def launch_gazebo(
    gui: bool = False, wait: int = DEFAULT_GAZEBO_WAIT
) -> Optional[subprocess.Popen]:
    """Start Gazebo via ros2 launch.  Returns Popen handle or None."""
    gui_str = "true" if gui else "false"
    log(f"    Launching Gazebo (wait={wait}s, gui={gui_str})")
    proc = subprocess.Popen(
        [
            "ros2", "launch", "deepracer_simulation", "simulation.launch.py",
            "world:=procedural_track", f"gui:={gui_str}",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        cwd=str(WS_DIR),
        preexec_fn=os.setsid,
    )
    time.sleep(wait)
    if proc.poll() is not None:
        log(f"    Gazebo DIED during startup (rc={proc.returncode})", "ERROR")
        terminate_group(proc)   # stop any launch children left in its group
        return None
    log("    Gazebo is running")
    return proc


def stop_gazebo(gz_proc: Optional[subprocess.Popen]) -> None:
    """Stop the Gazebo process group started by launch_gazebo()."""
    terminate_group(gz_proc)


# Track generation & seed validation
def _generate_track(seed: int, style: str) -> bool:
    """Run create_procedural_world.py.  Returns True on success."""
    log(f"    Generating track: seed={seed}  style={style}")
    try:
        result = subprocess.run(
            [sys.executable, str(TRACK_GENERATOR),
             "--seed", str(seed), "--style", style],
            cwd=str(SRC_PKG / "deepracer_simulation"),
            capture_output=True, text=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        log("    Track generation timed out!", "ERROR")
        return False
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        log(f"    Track generation FAILED:\n{detail[-800:]}", "ERROR")
        return False
    return True


def _read_spawn_info() -> Dict[str, str]:
    """Read spawn_info.txt from the source tree."""
    path = SRC_PKG / "models" / "procedural_track" / "spawn_info.txt"
    data: Dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                data[k.strip()] = v.strip()
    return data


def _colcon_build() -> bool:
    """Incremental rebuild (symlink-install)."""
    log("    colcon build (symlink-install) ...")
    result = subprocess.run(
        [
            "colcon", "build", "--packages-select", "deepracer_simulation",
            "--symlink-install",
        ],
        cwd=str(WS_DIR), capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        log(f"    colcon build FAILED:\n{result.stderr[:1500]}", "ERROR")
        return False
    return True


def validate_map_seeds(
    fallback_seeds: Dict[str, List[int]],
) -> Optional[List[Dict]]:
    """
    For each style, try fallback seeds in order.  Accept only seeds
    whose generated track fits the arena directly (actual_seed ==
    requested seed).  Guarantees exactly 1 fast, 1 mixed, 1 technical.

    Returns list of 3 validated map specs, or None on failure.
    """
    log("Validating map seeds for 3 validation maps ...")
    validated: List[Dict] = []

    for style in VALIDATION_STYLES:
        seeds = fallback_seeds.get(style, [])
        found = False

        for seed in seeds:
            if not _generate_track(seed, style):
                log(f"    Seed {seed}/{style}: generation failed", "WARN")
                continue

            info = _read_spawn_info()
            actual_seed = int(info.get("seed", -1))

            if actual_seed != seed:
                # Internal random fallback was used — not deterministic
                log(
                    f"    Seed {seed}/{style}: didn't fit arena directly "
                    f"(actual={actual_seed}), trying next",
                    "WARN",
                )
                continue

            # Read track metadata
            wp_path = SRC_PKG / "models" / "procedural_track" / "waypoints.npy"
            n_wp = int(len(np.load(wp_path))) if wp_path.exists() else None
            track_len = float(info.get("track_length", 0))

            spec = {
                "index": len(validated),
                "style": style,
                "seed": seed,
                "track_length": round(track_len, 2),
                "num_waypoints": n_wp,
            }
            validated.append(spec)
            log(
                f"    OK {style}: seed={seed}  "
                f"length={track_len:.1f}m  waypoints={n_wp}"
            )
            found = True
            break

        if not found:
            log(
                f"FATAL: No valid seed for style '{style}' "
                f"(tried {len(seeds)} seeds)",
                "ERROR",
            )
            return None

    return validated
def validate_explicit_maps(
    map_entries: List[str],
) -> Optional[List[Dict]]:
    """
    Validate explicit evaluation maps passed as STYLE:SEED pairs.

    Example:
        ["technical:5459", "mixed:518"]

    Guarantees that each requested seed fits directly in the arena
    (actual_seed == requested seed), so evaluation remains deterministic.
    """
    if not map_entries:
        log("No explicit maps provided.", "ERROR")
        return None

    allowed_styles = {"fast", "mixed", "technical"}
    validated: List[Dict] = []

    log(f"Validating {len(map_entries)} explicit evaluation map(s) ...")

    for idx, entry in enumerate(map_entries):
        try:
            style_raw, seed_raw = entry.split(":", 1)
            style = style_raw.strip().lower()
            seed = int(seed_raw.strip())
        except Exception:
            log(
                f"Invalid --map-specs entry '{entry}'. Expected STYLE:SEED",
                "ERROR",
            )
            return None

        if style not in allowed_styles:
            log(
                f"Invalid style '{style}' in '{entry}'. "
                f"Allowed: {sorted(allowed_styles)}",
                "ERROR",
            )
            return None

        if not _generate_track(seed, style):
            log(f"    Seed {seed}/{style}: generation failed", "ERROR")
            return None

        info = _read_spawn_info()
        actual_seed = int(info.get("seed", -1))

        if actual_seed != seed:
            log(
                f"    Seed {seed}/{style}: didn't fit arena directly "
                f"(actual={actual_seed})",
                "ERROR",
            )
            return None

        wp_path = SRC_PKG / "models" / "procedural_track" / "waypoints.npy"
        n_wp = int(len(np.load(wp_path))) if wp_path.exists() else None
        track_len = float(info.get("track_length", 0))

        spec = {
            "index": idx,
            "style": style,
            "seed": seed,
            "track_length": round(track_len, 2),
            "num_waypoints": n_wp,
        }
        validated.append(spec)

        log(
            f"    OK map {idx}: style={style} seed={seed}  "
            f"length={track_len:.1f}m  waypoints={n_wp}"
        )

    return validated

def prepare_map_for_gazebo(spec: Dict) -> bool:
    """Generate a specific validation map and colcon build.  Returns True on success."""
    if not _generate_track(spec["seed"], spec["style"]):
        return False
    if not _colcon_build():
        return False
    return True


# Resolve DAE path
def resolve_dae_path() -> Optional[str]:
    """Find the procedural_track .dae mesh."""
    try:
        from ament_index_python.packages import get_package_share_directory
        pkg_share = get_package_share_directory("deepracer_simulation")
        c = os.path.join(
            pkg_share, "meshes", "procedural_track", "procedural_track.dae"
        )
        if os.path.exists(c):
            return c
    except Exception:
        pass
    c = str(SRC_PKG / "meshes" / "procedural_track" / "procedural_track.dae")
    return c if os.path.exists(c) else None


# Discovery
def discover_runs(
    runs_root: Optional[Path], run_dirs: Optional[List[str]]
) -> List[Path]:
    """Discover training run directories containing config.yaml."""
    dirs: List[Path] = []
    if run_dirs:
        for d in run_dirs:
            p = Path(d).expanduser().resolve()
            if p.is_dir():
                dirs.append(p)
            else:
                log(f"Skipping non-existent --run-dirs entry: {d}", "WARN")
    elif runs_root:
        root = Path(runs_root).expanduser().resolve()
        if not root.is_dir():
            log(f"--runs-root is not a directory: {root}", "ERROR")
            return []
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "config.yaml").exists():
                dirs.append(child)
    return dirs


def discover_candidates(run_dir: Path) -> List[Path]:
    """
    Return sorted list of valid candidate checkpoint dirs inside
    ``run_dir/candidates/``.  Valid = contains a ``latest`` file.
    """
    cand_root = run_dir / "candidates"
    if not cand_root.is_dir():
        return []
    return sorted(
        c for c in cand_root.iterdir()
        if c.is_dir() and (c / "latest").exists()
    )


# Environment / agent setup
def wrap_env(env, config):
    """Wrapper chain, identical to train_dreamer.py."""
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.NormalizeAction(env, name)
    env = embodied.wrappers.UnifyDtypes(env)
    env = embodied.wrappers.CheckSpaces(env)
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.ClipAction(env, name)
    return env


def make_eval_env(
    config, index: int, world_name: str, dae_path: str,
    env_config: EnvConfig, results_file: str,
):
    """Build InstrumentedDeepRacerEnv with full wrapper chain.  Runs in subprocess."""
    if world_name == "procedural_track":
        waypoints_npy = None
        try:
            from ament_index_python.packages import get_package_share_directory
            pkg_share = get_package_share_directory("deepracer_simulation")
            c = os.path.join(
                pkg_share, "models", "procedural_track", "waypoints.npy"
            )
            if os.path.exists(c):
                waypoints_npy = c
        except Exception:
            pass
        if not waypoints_npy:
            c = str(PKG_SRC_DIR / "models" / "procedural_track" / "waypoints.npy")
            if os.path.exists(c):
                waypoints_npy = c
        if waypoints_npy and os.path.exists(waypoints_npy):
            raw = np.load(waypoints_npy)
            waypoints = raw[:, :2] if raw.shape[1] > 2 else raw
            thickness = 1.20
            track_length = float(
                np.sum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))
            )
        else:
            waypoints, thickness, track_length = extract_waypoints(dae_path)
    else:
        waypoints, thickness, track_length = extract_waypoints(dae_path)

    env = InstrumentedDeepRacerEnv(
        waypoints=waypoints,
        thickness=thickness,
        track_length=track_length,
        world_name=world_name,
        config=env_config,
        results_file=results_file,
    )
    env = embodied.envs.from_gym.FromGym(env, obs_key="image")
    return wrap_env(env, config)


def make_agent(config, obs_space, act_space):
    """Create the DreamerV3 agent as in train_dreamer.py."""
    act_clean = {k: v for k, v in act_space.items() if k != "reset"}
    obs_clean = {
        k: v for k, v in obs_space.items() if not k.startswith("log/")
    }
    agent_config = elements.Config(
        **config.agent,
        logdir=config.logdir,
        seed=config.seed,
        jax=config.jax,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length,
        replica=config.replica,
        replicas=config.replicas,
    )
    return dreamerv3.agent.Agent(obs_clean, act_clean, agent_config)


def load_dreamer_config(config_path: Path):
    """Load elements.Config from a training run's config.yaml."""
    with open(config_path, "r") as f:
        return elements.Config(yaml.YAML(typ="safe").load(f))


# Checkpoint loading
def load_candidate_weights(
    checkpoint_obj: elements.Checkpoint,
    candidate_dir: Path,
) -> bool:
    """Load agent weights from a candidate directory.  Returns True on success."""
    latest_file = candidate_dir / "latest"
    if not latest_file.exists():
        return False
    latest_folder = latest_file.read_text().strip()
    data_path = candidate_dir / latest_folder
    if not data_path.exists():
        return False
    try:
        checkpoint_obj.load(elements.Path(str(data_path)), keys=["agent"])
        return True
    except Exception as exc:
        log(f"    Checkpoint load failed ({candidate_dir.name}): {exc}", "ERROR")
        return False


# Evaluation
class _EvalCounter:
    """Lightweight callback: counts completed episodes."""
    def __init__(self):
        self.episodes_completed = 0

    def __call__(self, tran, worker):
        if tran["is_last"]:
            self.episodes_completed += 1


def evaluate_on_map(
    agent, config, env_config: EnvConfig, dae_path: str,
    results_file: Path, episodes: int, deterministic: bool,
) -> List[Dict]:
    """
    Evaluate the currently-loaded agent on the current procedural map.

    Creates a Driver (env in subprocess → Gazebo), runs episodes,
    closes Driver, returns parsed episode summaries from the JSONL file.
    """
    policy_mode = "eval_deterministic" if deterministic else "train"

    env_fn = functools.partial(
        make_eval_env,
        config=config,
        world_name="procedural_track",
        dae_path=dae_path,
        env_config=env_config,
        results_file=str(results_file),
    )

    driver = embodied.Driver([lambda: env_fn(index=0)])
    counter = _EvalCounter()
    driver.on_step(counter)
    driver.reset(agent.init_policy)

    max_total_steps = episodes * 5000  # safety ceiling
    steps_run = 0

    try:
        while (
            counter.episodes_completed < episodes
            and steps_run < max_total_steps
        ):
            driver(
                lambda *a: agent.policy(*a, mode=policy_mode),
                steps=EVAL_CHUNK,
            )
            steps_run += EVAL_CHUNK
    finally:
        driver.close()

    return _read_jsonl(results_file)


def _read_jsonl(path: Path) -> List[Dict]:
    """Read JSONL file, tolerating truncated last line."""
    if not path.exists():
        return []
    episodes: List[Dict] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                episodes.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # truncated line from process kill
    return episodes


def _is_healthy(eps: List[Dict], expected: int) -> bool:
    """
    Check evaluation health:
      - got at least expected number of episodes
      - no zero-step or single-step garbage
      - camera produced frames (first_frame_ok)
    """
    if len(eps) < expected:
        return False
    for ep in eps:
        if ep.get("policy_steps", 0) <= 1:
            return False
        if not ep.get("first_frame_ok", True):
            return False
    return True


# Metrics aggregation
def derive_episode_metrics(ep: Dict) -> Dict:
    """Add derived fields to a raw episode summary."""
    laps = ep.get("laps_completed", 0)
    frac = ep.get("lap_progress", 0.0)
    track_len = ep.get("track_length", 1.0)
    ep["normalized_progress"] = round(laps + frac, 4)
    ep["progress_meters"] = round((laps + frac) * track_len, 2)
    ep["success"] = ep.get("termination_reason") == "laps_complete"
    return ep


def aggregate_episodes(episodes: List[Dict]) -> Dict:
    """
    Compute checkpoint-level aggregate metrics from all per-episode data
    across all validation maps.
    """
    if not episodes:
        return _empty_metrics()

    n = len(episodes)
    successes = [e for e in episodes if e.get("success")]
    crashes = [e for e in episodes if e.get("crash")]
    timeouts = [e for e in episodes if e.get("termination_reason") == "timeout"]
    incomplete = [e for e in episodes if not e.get("success")]

    all_lengths = [e.get("policy_steps", 0) for e in episodes]
    norms = [e.get("normalized_progress", 0.0) for e in episodes]
    speeds = [e.get("mean_speed", 0.0) for e in episodes]
    rewards = [e.get("reward", 0.0) for e in episodes]
    progress_m = [e.get("progress_meters", 0.0) for e in episodes]

    # Successful episode lengths (for efficiency ranking)
    succ_lengths = [e.get("policy_steps", 0) for e in successes]
    mean_succ_len = float(np.mean(succ_lengths)) if succ_lengths else 99999.0
    std_succ_len = float(np.std(succ_lengths)) if len(succ_lengths) > 1 else 0.0

    # Incomplete progress (for failed-episode quality)
    inc_prog = [e.get("normalized_progress", 0.0) for e in incomplete]
    mean_inc_prog = float(np.mean(inc_prog)) if inc_prog else 0.0

    # Smoothness
    steer_changes = [e.get("mean_abs_steering_change", 0.0) for e in episodes]
    throttle_changes = [e.get("mean_abs_throttle_change", 0.0) for e in episodes]
    steer_stds = [e.get("steering_std", 0.0) for e in episodes]
    mean_steer_change = float(np.mean(steer_changes))
    smoothness = 1.0 / (1.0 + mean_steer_change)  # ∈ (0, 1], higher = smoother

    return {
        "n_episodes": n,
        "n_successes": len(successes),
        "n_crashes": len(crashes),
        "n_timeouts": len(timeouts),
        "success_rate": round(len(successes) / n, 4),
        "crash_rate": round(len(crashes) / n, 4),
        "timeout_rate": round(len(timeouts) / n, 4),
        # Completion efficiency
        "mean_successful_length": round(mean_succ_len, 1),
        "std_successful_length": round(std_succ_len, 1),
        # Progress
        "mean_normalized_progress": round(float(np.mean(norms)), 4),
        "std_normalized_progress": round(float(np.std(norms)), 4),
        "mean_progress_meters": round(float(np.mean(progress_m)), 2),
        "mean_incomplete_progress": round(mean_inc_prog, 4),
        # Speed
        "mean_speed": round(float(np.mean(speeds)), 4),
        "mean_max_speed": round(
            float(np.mean([e.get("max_speed", 0.0) for e in episodes])), 4
        ),
        # Smoothness
        "mean_steering_change": round(mean_steer_change, 6),
        "mean_throttle_change": round(float(np.mean(throttle_changes)), 6),
        "mean_steering_std": round(float(np.mean(steer_stds)), 6),
        "smoothness_score": round(smoothness, 4),
        # Episode length
        "mean_episode_length": round(float(np.mean(all_lengths)), 1),
        # Reward (saved but NOT used for ranking)
        "mean_reward": round(float(np.mean(rewards)), 2),
        "std_reward": round(float(np.std(rewards)), 2),
    }


def _empty_metrics() -> Dict:
    return {
        "n_episodes": 0,
        "n_successes": 0, "n_crashes": 0, "n_timeouts": 0,
        "success_rate": 0.0, "crash_rate": 1.0, "timeout_rate": 0.0,
        "mean_successful_length": 99999.0, "std_successful_length": 0.0,
        "mean_normalized_progress": 0.0, "std_normalized_progress": 0.0,
        "mean_progress_meters": 0.0, "mean_incomplete_progress": 0.0,
        "mean_speed": 0.0, "mean_max_speed": 0.0,
        "mean_steering_change": 0.0, "mean_throttle_change": 0.0,
        "mean_steering_std": 0.0, "smoothness_score": 0.0,
        "mean_episode_length": 0.0,
        "mean_reward": 0.0, "std_reward": 0.0,
    }


# Ranking
RANK_EXPLANATION = (
    "Ranking order (lexicographic, best first):\n"
    "  1. success_rate              (maximize — completion consistency)\n"
    "  2. mean_successful_length    (minimize — faster completion)\n"
    "  3. crash_rate                (minimize — safety)\n"
    "  4. mean_speed                (maximize — efficiency)\n"
    "  5. mean_incomplete_progress  (maximize — partial-episode quality)\n"
    "  6. smoothness_score          (maximize — less steering oscillation)"
)


def rank_key(m: Dict) -> Tuple:
    """
    Lexicographic sort key for checkpoint ranking.

    All terms are oriented so that HIGHER = BETTER:
      1. success_rate
      2. -mean_successful_length  (negate: lower length = better)
      3. -crash_rate              (negate: lower crash = better)
      4. mean_speed
      5. mean_incomplete_progress
      6. smoothness_score
    """
    return (
        m.get("success_rate", 0.0),
        -m.get("mean_successful_length", 99999.0),
        -m.get("crash_rate", 1.0),
        m.get("mean_speed", 0.0),
        m.get("mean_incomplete_progress", 0.0),
        m.get("smoothness_score", 0.0),
    )


def rank_candidates(
    metrics_by_cand: Dict[str, Dict],
) -> List[Tuple[str, Dict, int]]:
    """Rank candidates best→worst.  Returns (name, metrics, 1-based rank)."""
    items = sorted(
        metrics_by_cand.items(),
        key=lambda kv: rank_key(kv[1]),
        reverse=True,
    )
    return [(name, m, i + 1) for i, (name, m) in enumerate(items)]


def selection_rationale(ranked: List[Tuple[str, Dict, int]]) -> str:
    """Human-readable ranking rationale."""
    if not ranked:
        return "No candidates evaluated."
    w_name, w, _ = ranked[0]
    lines = [RANK_EXPLANATION, "", f"Selected: {w_name}"]
    lines.append(
        f"  success={w['success_rate']:.0%}  "
        f"succ_len={w['mean_successful_length']:.0f}  "
        f"crash={w['crash_rate']:.0%}  "
        f"speed={w['mean_speed']:.3f}  "
        f"inc_prog={w['mean_incomplete_progress']:.3f}  "
        f"smooth={w['smoothness_score']:.3f}"
    )
    if len(ranked) > 1:
        r_name, r, _ = ranked[1]
        lines.append(f"\nRunner-up: {r_name}")
        lines.append(
            f"  success={r['success_rate']:.0%}  "
            f"succ_len={r['mean_successful_length']:.0f}  "
            f"crash={r['crash_rate']:.0%}  "
            f"speed={r['mean_speed']:.3f}  "
            f"inc_prog={r['mean_incomplete_progress']:.3f}  "
            f"smooth={r['smoothness_score']:.3f}"
        )
    return "\n".join(lines)


# Output serialisation
def save_run_results(
    run_out: Path,
    ranked: List[Tuple[str, Dict, int]],
    run_episodes: Dict[str, Dict[int, List[Dict]]],
    warnings: List[str],
    manifest: List[Dict],
    run_dir: Path,
) -> None:
    """Save all per-run result files into the central output directory."""
    run_out.mkdir(parents=True, exist_ok=True)

    # metrics_per_checkpoint.json
    metrics_dict = {name: m for name, m, _ in ranked}
    with open(run_out / "metrics_per_checkpoint.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    # metrics_per_checkpoint.csv
    if ranked:
        fieldnames = ["rank", "candidate"] + list(ranked[0][1].keys())
        with open(run_out / "metrics_per_checkpoint.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for name, metrics, rank in ranked:
                w.writerow({"rank": rank, "candidate": name, **metrics})

    # selected_checkpoint.json
    if ranked:
        wn, wm, _ = ranked[0]
        sel = {
            "selected_candidate": wn,
            "source_run": str(run_dir),
            "selected_path": str(run_dir / "candidates" / wn),
            "metrics": wm,
            "rationale": selection_rationale(ranked),
            "n_candidates": len(ranked),
            "warnings": warnings,
        }
    else:
        sel = {
            "selected_candidate": None,
            "source_run": str(run_dir),
            "selected_path": None,
            "metrics": _empty_metrics(),
            "rationale": "No valid candidates.",
            "n_candidates": 0,
            "warnings": warnings,
        }
    with open(run_out / "selected_checkpoint.json", "w") as f:
        json.dump(sel, f, indent=2)

    # ranking.txt
    with open(run_out / "ranking.txt", "w") as f:
        f.write(f"Checkpoint Selection — {run_dir.name}\n")
        f.write(f"{'=' * 70}\n")
        f.write(f"Timestamp: {ts()}\n")
        f.write(f"Source run: {run_dir}\n")
        f.write(f"Candidates evaluated: {len(ranked)}\n\n")
        f.write(selection_rationale(ranked) + "\n\n")
        f.write("Full ranking:\n")
        for name, m, rank in ranked:
            f.write(
                f"  #{rank} {name:30s}  "
                f"success={m['success_rate']:.0%}  "
                f"succ_len={m['mean_successful_length']:6.0f}  "
                f"crash={m['crash_rate']:.0%}  "
                f"speed={m['mean_speed']:.3f}  "
                f"smooth={m['smoothness_score']:.3f}\n"
            )
        if warnings:
            f.write(f"\nWarnings ({len(warnings)}):\n")
            for w_msg in warnings:
                f.write(f"  - {w_msg}\n")

    # warnings.txt (only if non-empty)
    if warnings:
        with open(run_out / "warnings.txt", "w") as f:
            for w_msg in warnings:
                f.write(f"{w_msg}\n")

    log(f"  Results saved -> {run_out}")


def save_global_summary(out_path: Path, rows: List[Dict]) -> None:
    """Write cross-run summary CSV and JSON."""
    with open(out_path.with_suffix(".json"), "w") as f:
        json.dump(rows, f, indent=2)
    if rows:
        fieldnames = list(rows[0].keys())
        with open(out_path.with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    log(f"Global summary -> {out_path.with_suffix('.json')} / .csv")


# Main orchestration
def main() -> int:  # noqa: C901
    parser = argparse.ArgumentParser(
        description=(
            "Post-training checkpoint selection for lifelong DreamerV3 runs.\n"
            "Evaluates candidates on 3 fixed validation maps, ranks by\n"
            "reward-independent metrics, selects best checkpoint per run."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Input
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument(
        "--runs-root", type=str, default=None,
        help="Root directory containing many training run folders",
    )
    grp.add_argument(
        "--run-dirs", type=str, nargs="+", default=None,
        help="Explicit list of training run directories",
    )

    # Eval parameters
    parser.add_argument(
        "--episodes-per-map", type=int, default=2,
        help="Episodes per (checkpoint, map) pair (default: 2)",
    )
    parser.add_argument(
        "--max-throttle", type=float, default=4.0,
        help="Max throttle — MUST match training (default: 4.0)",
    )
    parser.add_argument(
        "--max-episode-steps", type=int, default=2000,
        help="Max env steps per episode (default: 2000)",
    )
    parser.add_argument(
        "--max-laps", type=int, default=3,
        help="Laps per episode (default: 3)",
    )
    parser.add_argument(
        "--stochastic", action="store_true", default=False,
        help="Use stochastic policy (default: deterministic)",
    )

    # Output
    parser.add_argument(
        "--save-dir", type=str, default=None,
        help="Name for central output dir under the runs root ($DEEPRACER_RUNS_ROOT, default <repo>/runs) "
             "(default: checkpoint_selection_<timestamp>)",
    )

    # Flags
    parser.add_argument(
        "--overwrite", action="store_true", default=False,
        help="Re-evaluate even if results already exist",
    )
    parser.add_argument(
        "--resume", action="store_true", default=False,
        help="Skip already-completed runs and cached (run, cand, map) tuples",
    )
    parser.add_argument(
        "--gui", action="store_true", default=False,
        help="Launch Gazebo with GUI",
    )
    parser.add_argument(
        "--gazebo-wait", type=int, default=DEFAULT_GAZEBO_WAIT,
        help=f"Seconds to wait for Gazebo startup (default: {DEFAULT_GAZEBO_WAIT})",
    )
    parser.add_argument(
        "--map-specs", type=str, nargs="+", default=None,
        help=(
            "Explicit evaluation maps as STYLE:SEED pairs. "
            "Example: --map-specs technical:5459 mixed:518. "
            "If provided, skips the default 3-map fast/mixed/technical "
            "fallback validation flow."
        ),
    )
    # Seed overrides
    parser.add_argument(
        "--seeds-fast", type=int, nargs="+",
        default=FALLBACK_SEEDS["fast"],
        help="Fallback seed list for fast validation map",
    )
    parser.add_argument(
        "--seeds-mixed", type=int, nargs="+",
        default=FALLBACK_SEEDS["mixed"],
        help="Fallback seed list for mixed validation map",
    )
    parser.add_argument(
        "--seeds-technical", type=int, nargs="+",
        default=FALLBACK_SEEDS["technical"],
        help="Fallback seed list for technical validation map",
    )

    args = parser.parse_args()
    gazebo_wait = args.gazebo_wait
    deterministic = not args.stochastic

    # Central output directory
    if args.save_dir:
        save_root = DEFAULT_SAVE_ROOT / args.save_dir
    else:
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_root = DEFAULT_SAVE_ROOT / f"checkpoint_selection_{ts_str}"
    save_root.mkdir(parents=True, exist_ok=True)
    log(f"Output directory: {save_root}")

    # Discover runs
    run_dirs_list = discover_runs(
        Path(args.runs_root) if args.runs_root else None, args.run_dirs,
    )
    if not run_dirs_list:
        log("No run directories found.", "ERROR")
        return 1

    run_candidates: Dict[Path, List[Path]] = {}
    for rd in run_dirs_list:
        cands = discover_candidates(rd)
        if not cands:
            log(f"  {rd.name}: no candidates/ — will skip", "WARN")
        run_candidates[rd] = cands

    active_runs = [rd for rd in run_dirs_list if run_candidates.get(rd)]
    n_total_cands = sum(len(run_candidates[rd]) for rd in active_runs)

    # Signal handler
    interrupted = False

    def on_sigint(signum, frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            log(
                "Ctrl+C — will save partial results after current eval",
                "WARN",
            )
        else:
            log("Second Ctrl+C — hard abort", "WARN")
            sys.exit(1)

    signal.signal(signal.SIGINT, on_sigint)

    # Evaluation EnvConfig (same for all evaluations)
    # lap_completion_bonus=0: no reward shaping during selection
    eval_env_config = EnvConfig(
        max_steps=args.max_episode_steps,
        action_repeat=2,
        random_spawn=False,
        domain_randomization=False,
        lap_based_termination=True,
        domain_rand_config=DomainRandomizerConfig(enabled=False),
        lap_tracker_config=LapTrackerConfig(
            enabled=True,
            max_laps=args.max_laps,
            lap_completion_bonus=0.0,       # NO bonus for clean evaluation
            min_waypoints_for_lap=0.5,
        ),
        reward_config=RewardConfig(),       # default — reward is secondary
        max_throttle=args.max_throttle,
    )

    # Resolve evaluation maps (resume manifest / explicit maps / fallback)
    manifest_path = save_root / "manifest_validation_maps.json"
    if args.resume and manifest_path.exists():
        with open(manifest_path) as f:
            map_specs = json.load(f)
        log(f"Resumed manifest: seeds={[s['seed'] for s in map_specs]}")
    else:
        if args.map_specs:
            map_specs = validate_explicit_maps(args.map_specs)
            if map_specs is None:
                log(
                    "Cannot proceed without valid explicit evaluation maps.",
                    "ERROR",
                )
                return 1
        else:
            fb = {
                "fast": args.seeds_fast,
                "mixed": args.seeds_mixed,
                "technical": args.seeds_technical,
            }
            map_specs = validate_map_seeds(fb)
            if map_specs is None:
                log("Cannot proceed without valid validation maps.", "ERROR")
                return 1

        with open(manifest_path, "w") as f:
            json.dump(map_specs, f, indent=2)
        log(f"Manifest saved -> {manifest_path}")

    # Banner
    log("\n" + "=" * 62)
    log("  CHECKPOINT SELECTION — Run-by-Run Evaluation")
    log("=" * 62)
    log(f"  Output:               {save_root}")
    log(f"  Runs discovered:      {len(run_dirs_list)}")
    log(f"  Runs with candidates: {len(active_runs)}")
    log(f"  Total candidates:     {n_total_cands}")
    log(f"  Evaluation maps:      {len(map_specs)}  "
        f"(seeds: {[s['seed'] for s in map_specs]})")
    log(f"  Episodes per map:     {args.episodes_per_map}")
    log(f"  Max laps:             {args.max_laps}")
    log(f"  Lap bonus:            0.0 (disabled)")
    log(f"  Policy mode:          {'deterministic' if deterministic else 'stochastic'}")
    log(f"  Max throttle:         {args.max_throttle}")
    log(f"  Resume:               {args.resume}")
    log("=" * 62)

    if not active_runs:
        log("No runs with candidates.  Nothing to do.", "ERROR")
        return 1

    # Main evaluation loop: one run at a time
    global_rows: List[Dict] = []
    runs_completed = 0
    gz_proc: Optional[subprocess.Popen] = None

    try:
        warn_if_simulators_running(lambda msg: log(msg, "WARN"))

        for run_idx, rd in enumerate(active_runs):
            if interrupted:
                break

            run_name = rd.name
            candidates = run_candidates[rd]
            run_out = save_root / run_name

            log(f"\n{'━' * 62}")
            log(f"  RUN {run_idx + 1}/{len(active_runs)}: {run_name}")
            log(f"  Candidates: {[c.name for c in candidates]}")
            log(f"  Source: {rd}")
            log(f"{'━' * 62}")

            # Resume: skip fully completed runs
            if args.resume and (run_out / "selected_checkpoint.json").exists():
                log("  ALREADY COMPLETE — skipping (resume mode)")
                try:
                    with open(run_out / "selected_checkpoint.json") as f:
                        sel = json.load(f)
                    global_rows.append({
                        "run": run_name,
                        "source": str(rd),
                        "selected_checkpoint": sel.get("selected_candidate"),
                        "n_candidates": sel.get("n_candidates", 0),
                        **{
                            f"sel_{k}": v
                            for k, v in sel.get("metrics", {}).items()
                        },
                        "warnings": "; ".join(sel.get("warnings", [])),
                    })
                except Exception:
                    pass
                runs_completed += 1
                continue

            # Load run config
            config_path = rd / "config.yaml"
            if not config_path.exists():
                log("  No config.yaml — skipping run", "WARN")
                continue

            try:
                config = load_dreamer_config(config_path)
                config = config.update({"logdir": str(rd)})
            except Exception as exc:
                log(f"  Config load failed: {exc}", "ERROR")
                continue

            agent = None
            checkpoint_obj = None
            warnings: List[str] = []

            # Per-candidate episode data: {cand_name: {map_idx: [eps]}}
            run_episodes: Dict[str, Dict[int, List[Dict]]] = {
                cd.name: {} for cd in candidates
            }

            # Map loop: 3 maps per run
            for map_spec in map_specs:
                if interrupted:
                    break

                map_idx = map_spec["index"]
                map_style = map_spec["style"]
                map_seed = map_spec["seed"]

                log(f"\n  Map {map_idx} ({map_style}, seed={map_seed})")

                # Generate map + build
                if not prepare_map_for_gazebo(map_spec):
                    msg = (
                        f"Map {map_idx} ({map_style}) generation/build failed"
                    )
                    log(f"  {msg}", "ERROR")
                    warnings.append(msg)
                    continue

                # Start Gazebo
                gz_proc = launch_gazebo(gui=args.gui, wait=gazebo_wait)
                if gz_proc is None:
                    msg = f"Gazebo failed for map {map_idx}"
                    warnings.append(msg)
                    continue

                dae_path = resolve_dae_path()
                if not dae_path:
                    msg = f"DAE mesh not found for map {map_idx}"
                    warnings.append(msg)
                    stop_gazebo(gz_proc)
                    gz_proc = None
                    continue

                # Create agent on first Gazebo session
                if agent is None:
                    log("  Creating agent (first map for this run) ...")
                    tmp_fn = functools.partial(
                        make_eval_env,
                        config=config,
                        world_name="procedural_track",
                        dae_path=dae_path,
                        env_config=eval_env_config,
                        results_file="/dev/null",
                    )
                    try:
                        tmp_drv = embodied.Driver(
                            [lambda: tmp_fn(index=0)]
                        )
                        obs_space = tmp_drv.obs_space
                        act_space = tmp_drv.act_space
                        tmp_drv.close()
                    except Exception as exc:
                        log(f"  Space probe failed: {exc}", "ERROR")
                        stop_gazebo(gz_proc)
                        gz_proc = None
                        warnings.append(f"Agent creation failed: {exc}")
                        break  # cannot eval this run

                    agent = make_agent(config, obs_space, act_space)
                    checkpoint_obj = elements.Checkpoint(
                        elements.Path(str(rd / "checkpoint.ckpt"))
                    )
                    checkpoint_obj.agent = agent
                    log("  Agent created")

                # Candidate loop (on the current map)
                for cd in candidates:
                    if interrupted:
                        break

                    cand_name = cd.name
                    raw_dir = run_out / "raw_episodes" / cand_name
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    raw_file = raw_dir / f"map_{map_idx:02d}.jsonl"

                    # Resume check
                    if args.resume and raw_file.exists():
                        existing = _read_jsonl(raw_file)
                        if len(existing) >= args.episodes_per_map:
                            for ep in existing:
                                derive_episode_metrics(ep)
                            run_episodes[cand_name][map_idx] = existing
                            log(
                                f"    {cand_name}: CACHED "
                                f"({len(existing)} eps)"
                            )
                            continue

                    if args.overwrite and raw_file.exists():
                        raw_file.unlink()

                    # Load candidate weights
                    if not load_candidate_weights(checkpoint_obj, cd):
                        warnings.append(
                            f"{cand_name}: weight load failed on map {map_idx}"
                        )
                        log(f"    {cand_name}: LOAD FAILED", "WARN")
                        continue

                    # Evaluate with retry on unhealthy result
                    log(
                        f"    {cand_name}: evaluating "
                        f"{args.episodes_per_map} eps ..."
                    )
                    t0 = time.time()
                    eps: List[Dict] = []

                    for attempt in range(MAX_EVAL_RETRIES + 1):
                        # Clean raw file for fresh attempt
                        if raw_file.exists():
                            raw_file.unlink()

                        try:
                            eps = evaluate_on_map(
                                agent, config, eval_env_config,
                                dae_path, raw_file,
                                args.episodes_per_map, deterministic,
                            )
                        except Exception as exc:
                            log(
                                f"    EVAL ERROR (attempt {attempt}): {exc}",
                                "ERROR",
                            )
                            traceback.print_exc()
                            eps = _read_jsonl(raw_file)

                        if _is_healthy(eps, args.episodes_per_map):
                            break

                        if attempt < MAX_EVAL_RETRIES:
                            log(
                                f"    Unhealthy eval ({len(eps)} eps), "
                                "restarting Gazebo for retry ...",
                                "WARN",
                            )
                            stop_gazebo(gz_proc)
                            gz_proc = launch_gazebo(
                                gui=args.gui, wait=gazebo_wait
                            )
                            if gz_proc is None:
                                log("    Gazebo restart FAILED", "ERROR")
                                warnings.append(
                                    f"{cand_name}/map{map_idx}: "
                                    "Gazebo restart failed"
                                )
                                break
                            dae_path = resolve_dae_path() or dae_path
                            # Reload candidate weights (agent in JAX
                            # memory is fine, but be defensive)
                            load_candidate_weights(checkpoint_obj, cd)

                    elapsed = time.time() - t0

                    for ep in eps:
                        derive_episode_metrics(ep)
                    run_episodes[cand_name][map_idx] = eps

                    if eps:
                        avg_prog = np.mean(
                            [e.get("normalized_progress", 0) for e in eps]
                        )
                        crash_ct = sum(1 for e in eps if e.get("crash"))
                        log(
                            f"      -> {len(eps)} eps  "
                            f"progress={avg_prog:.2f}  "
                            f"crashes={crash_ct}  ({elapsed:.0f}s)"
                        )
                    else:
                        log(
                            f"      -> 0 eps ({elapsed:.0f}s)", "WARN"
                        )
                        warnings.append(
                            f"{cand_name}/map{map_idx}: 0 episodes collected"
                        )

                # Stop Gazebo for this map
                stop_gazebo(gz_proc)
                gz_proc = None

            # Aggregate & rank for this run
            metrics_by_cand: Dict[str, Dict] = {}
            for cand_name, maps_data in run_episodes.items():
                all_eps: List[Dict] = []
                for _midx, eps in maps_data.items():
                    all_eps.extend(eps)
                if not all_eps:
                    warnings.append(f"{cand_name}: no episodes collected")
                    metrics_by_cand[cand_name] = _empty_metrics()
                else:
                    metrics_by_cand[cand_name] = aggregate_episodes(all_eps)

            if not metrics_by_cand:
                warnings.append("No candidate metrics computed")
                continue

            ranked = rank_candidates(metrics_by_cand)

            save_run_results(
                run_out, ranked, run_episodes, warnings, map_specs, rd
            )

            # Console summary
            log(f"\n  {run_name} — RANKING:")
            for name, m, rank in ranked:
                marker = " <-" if rank == 1 else ""
                log(
                    f"    #{rank} {name:25s}  "
                    f"success={m['success_rate']:.0%}  "
                    f"succ_len={m['mean_successful_length']:6.0f}  "
                    f"crash={m['crash_rate']:.0%}  "
                    f"speed={m['mean_speed']:.3f}  "
                    f"smooth={m['smoothness_score']:.3f}{marker}"
                )

            # Global row
            if ranked:
                wn, wm, _ = ranked[0]
                global_rows.append({
                    "run": run_name,
                    "source": str(rd),
                    "selected_checkpoint": wn,
                    "n_candidates": len(ranked),
                    **{f"sel_{k}": v for k, v in wm.items()},
                    "warnings": "; ".join(warnings) if warnings else "",
                })

            runs_completed += 1

    except Exception as exc:
        log(f"Unhandled error in main loop: {exc}", "ERROR")
        traceback.print_exc()

    finally:
        terminate_group(gz_proc)

    # Save global summary
    global_out = save_root / "global_summary"
    if global_rows:
        save_global_summary(global_out, global_rows)

    log(f"\n{'=' * 62}")
    log("  CHECKPOINT SELECTION COMPLETE")
    log(f"  Runs completed: {runs_completed}/{len(active_runs)}")
    log(f"  Output:         {save_root}")
    log(f"  Global summary: {global_out}.json / .csv")
    log(f"{'=' * 62}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
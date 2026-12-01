#!/usr/bin/env python3
"""
Evaluate one PPO candidate on the currently running Gazebo world.

Gazebo must already be running for `--world`, e.g.
  ros2 launch deepracer_simulation simulation.launch.py world:=eval_easy_1 gui:=false camera_rate:=30

The candidate folder must contain an info.yaml with the full training
inference config (steering mode, throttle scale, frame stack, action
rescaling, step semantics, ...). The agent drives exactly as trained;
success is measured uniformly via eval_common (shared with eval_dreamer.py).

Outcome classification (uniform across PPO and DreamerV3):
  - completed : laps_completed >= target_laps (shared LapTracker)
  - off_track / wrong_direction : env crash (physical edge = thickness/2)
  - stuck     : displacement < threshold over a window
  - timeout   : inner-step or wall-clock cap

Usage:
  python eval_ppo.py --candidate candidates/ppo_baseline/seed42 \\
      --world eval_easy_1 --episodes 5 --out-dir results/
"""

import os
import sys
import argparse
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_common import (
    EpisodeTracker, StuckDetector, write_episode_csv, tier_of,
    TrajectoryWriter, agent_step_seconds,
)
from workspace_paths import resolve_run_path


def _read_info_yaml(path: Path) -> dict:
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        out = {}
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
        return out


def _read_spawn_info(pkg: Path, world: str) -> dict:
    candidates = [pkg / "models" / world / "spawn_info.txt"]
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory("deepracer_simulation")
        candidates.insert(0, Path(share) / "models" / world / "spawn_info.txt")
    except Exception:
        pass
    for p in candidates:
        if p.exists():
            out = {}
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                try:
                    out[k.strip()] = float(v.strip())
                except ValueError:
                    out[k.strip()] = v.strip()
            return out
    return {}


def _load_waypoints_for_world(pkg: Path, world: str):
    """As in eval_dreamer.py: prefer waypoints.npy, fall back to the DAE."""
    npy_candidates = []
    try:
        from ament_index_python.packages import get_package_share_directory
        share = Path(get_package_share_directory("deepracer_simulation"))
        npy_candidates.append(share / "models" / world / "waypoints.npy")
    except Exception:
        pass
    npy_candidates.append(pkg / "models" / world / "waypoints.npy")

    for npy in npy_candidates:
        if npy.exists():
            arr = np.load(npy)
            wp = arr[:, :2] if arr.ndim == 2 and arr.shape[1] > 2 else arr
            length = float(np.sum(np.linalg.norm(np.diff(wp, axis=0), axis=1)))
            return wp, 1.20, length

    dae = pkg / "meshes" / world / f"{world}.dae"
    if dae.exists():
        from utils import extract_waypoints
        return extract_waypoints(str(dae))
    raise FileNotFoundError(f"No waypoints found for world '{world}'")


def _as_bool(v, default=False):
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _parse_image_size(s, default=(120, 160)):
    if s is None:
        return default
    parts = str(s).replace(",", " ").split()
    if len(parts) == 1:
        return (int(parts[0]), int(parts[0]))
    return (int(parts[0]), int(parts[1]))


def build_env_from_info(info: dict, world: str, target_laps: int, max_steps: int):
    """Build the env exactly per the candidate's training inference config."""
    from deepracer_env import DeepRacerEnv, EnvConfig
    from utils import DomainRandomizerConfig, LapTrackerConfig, RewardConfig

    pkg = Path(__file__).parent.parent
    waypoints, thickness, length = _load_waypoints_for_world(pkg, world)

    image_h, image_w = _parse_image_size(info.get("image_size"))

    cfg = EnvConfig(
        max_steps=max_steps,
        action_repeat=int(info.get("action_repeat", 1)),
        random_spawn=False,
        domain_randomization=False,
        lap_based_termination=True,
        reward_mode=info.get("reward_mode", "legacy_ppo"),
        domain_rand_config=DomainRandomizerConfig(enabled=False),
        lap_tracker_config=LapTrackerConfig(
            enabled=True, max_laps=target_laps,
            lap_completion_bonus=0.0, min_waypoints_for_lap=0.5,
        ),
        reward_config=RewardConfig(),
        max_throttle=float(info.get("max_throttle", 5.0)),
        min_throttle=float(info.get("min_throttle", 0.0)),
        throttle_scale=float(info.get("throttle_scale", 1.0)),
        steering_mode=info.get("steering_mode", "yaw_rate"),
        max_steering_angle=float(info.get("max_steering_angle", 0.785)),
        image_height=image_h, image_width=image_w,
        image_resize_method=info.get("image_resize_method", "nearest"),
        step_duration=float(info.get("step_duration", 0.05)),
        pause_physics_per_step=_as_bool(info.get("pause_physics_per_step")),
        skip_frame_wait_after_action=_as_bool(info.get("skip_frame_wait")),
        max_realistic_speed_mps=float(info.get("max_realistic_speed_mps", 0.0)),
        ppo_movement_threshold=float(info.get("ppo_movement_threshold", 0.0)),
    )
    raw_env = DeepRacerEnv(
        waypoints=waypoints, thickness=thickness, track_length=length,
        world_name=world, config=cfg,
    )

    # Wrapper chain — must match training so obs preprocessing is identical.
    env = raw_env
    is_vec = False
    if _as_bool(info.get("rescale_action")):
        from gymnasium.wrappers import RescaleAction
        env = RescaleAction(env, min_action=-1.0, max_action=1.0)
    frame_stack = int(info.get("frame_stack", 1))
    if frame_stack > 1:
        from stable_baselines3.common.vec_env import (
            DummyVecEnv, VecFrameStack, VecTransposeImage)
        env = DummyVecEnv([lambda e=env: e])
        env = VecFrameStack(env, n_stack=frame_stack, channels_order="last")
        # SB3's PPO auto-applies VecTransposeImage on image obs during
        # training (channels-last -> channels-first for the CNN). Replicate it
        # so model.predict() receives obs in the policy's (C,H,W) format.
        env = VecTransposeImage(env)
        is_vec = True

    return env, raw_env, is_vec, length


def run_episode(env, raw_env, model, is_vec, target_laps, n_waypoints,
                stuck_window, stuck_displacement, hard_step_cap,
                max_wall_s, deterministic=True,
                traj_writer=None, episode_idx=0) -> dict:
    """One episode. Reads success/metrics from the RAW env (uniform), drives
    through the wrapped env (training-faithful obs/action pipeline)."""
    if is_vec:
        obs = env.reset()
    else:
        obs, _ = env.reset()

    step_dt = agent_step_seconds(raw_env.config)
    spawn_idx = int(raw_env.kd_tree.query(raw_env.model_position[:2])[1])
    tracker = EpisodeTracker(step_dt, n_waypoints, spawn_idx, target_laps)
    stuck = StuckDetector(stuck_window, stuck_displacement)
    if traj_writer is not None:
        traj_writer.start()

    termination_reason = "timeout"
    crash_type = None
    t0 = time.time()

    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        if is_vec:
            obs, _r, dones, infos = env.step(action)
            done = bool(dones[0])
            info = infos[0]
            act = np.asarray(action).reshape(-1)
        else:
            obs, _r, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            act = np.asarray(action).reshape(-1)

        laps = int(info.get("laps_completed", tracker.laps_completed))

        if done:
            # SB3 VecEnv has ALREADY auto-reset (teleported to spawn); reading
            # raw_env position/steps now would corrupt distance/progress.
            # Classify from info and record the final laps via the tracker's
            # own counters only.
            reason = info.get("termination_reason", "")
            if reason in ("laps_complete", "progress_complete"):
                termination_reason = "completed"
            elif info.get("is_terminal", False) or reason == "crash":
                termination_reason = info.get("legacy_reason", "off_track")
                crash_type = termination_reason
            elif reason == "timeout":
                termination_reason = "timeout"
            else:
                termination_reason = reason or "crash"
                crash_type = info.get("legacy_reason")
            tracker.note_final(laps)
            break

        pos = raw_env.model_position[:2].copy()
        speed = float(np.linalg.norm(raw_env.current_velocity[:2]))
        closest_idx = int(raw_env.kd_tree.query(pos)[1])
        thr = act[1] if act.size > 1 else 0.0
        tracker.update(pos, speed, act[0], thr, laps, closest_idx)
        if traj_writer is not None:
            traj_writer.log(tracker.steps, tracker.steps * step_dt,
                            float(pos[0]), float(pos[1]),
                            float(getattr(raw_env, "current_yaw", 0.0)),
                            speed, float(act[0]), float(thr),
                            laps, closest_idx)

        if stuck.update(pos):
            termination_reason = "stuck"
            crash_type = "stuck"
            break
        if raw_env.steps >= hard_step_cap:
            termination_reason = "timeout"
            break
        if time.time() - t0 > max_wall_s:
            termination_reason = "timeout_wall"
            break

    if traj_writer is not None:
        traj_writer.end(episode_idx)
    return tracker.finalize(termination_reason, crash_type, time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--config", default="",
                    help="Contestant/config name (e.g. ppo_baseline). "
                         "Defaults to the candidate dir's PARENT name.")
    ap.add_argument("--run", default="",
                    help="Agent/run id within the config (e.g. seed42). "
                         "Defaults to the candidate dir name.")
    ap.add_argument("--world", required=True)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--traj-dir", default="",
                    help="Root for per-episode trajectory CSVs + map assets. "
                         "Defaults to <out-dir>/trajectories.")
    ap.add_argument("--target-laps", type=int, default=1)
    ap.add_argument("--stuck-window", type=int, default=400)
    ap.add_argument("--stuck-displacement", type=float, default=0.5)
    ap.add_argument("--hard-step-cap", type=int, default=None)
    ap.add_argument("--max-wall-s", type=float, default=600.0,
                    help="Per-episode wall-clock cap (s) — backstop for hangs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true")
    args = ap.parse_args()

    cand_dir = Path(args.candidate).resolve()
    info = _read_info_yaml(cand_dir / "info.yaml")
    if str(info.get("type", "")).lower() != "ppo":
        print(f"[eval_ppo] candidate type is '{info.get('type')}', expected 'ppo'")
        return 1
    config_name = args.config or cand_dir.parent.name
    run_id = args.run or cand_dir.name
    # checkpoint: absolute, relative to the candidate dir, or relative to RUNS_ROOT.
    ck_rel = Path(str(info["checkpoint"]))
    checkpoint = ((cand_dir / ck_rel) if (cand_dir / ck_rel).exists()
                  else resolve_run_path(ck_rel)).resolve()

    pkg = Path(__file__).parent.parent
    spawn = _read_spawn_info(pkg, args.world)
    track_length = float(spawn.get("track_length", 50.0))

    # Hard step cap scaled to cover target_laps even for a slow (~0.6 m/s) agent:
    #   steps = laps * length / speed / step_dt; ~40 steps/m gives margin.
    step_dt = float(info.get("step_duration", 0.05))
    hard_step_cap = args.hard_step_cap or int(
        args.target_laps * track_length * 40 * (0.05 / step_dt)
    )

    print(f"[eval_ppo] config='{config_name}' run='{run_id}' world='{args.world}' "
          f"track={track_length:.0f}m laps={args.target_laps} "
          f"step_cap={hard_step_cap} wall_cap={args.max_wall_s:.0f}s")

    env, raw_env, is_vec, length = build_env_from_info(
        info, args.world, args.target_laps, hard_step_cap)
    n_waypoints = len(raw_env.waypoints)

    from stable_baselines3 import PPO
    print(f"[eval_ppo] loading model: {checkpoint}")
    model = PPO.load(str(checkpoint), env=None, device="auto")

    out_dir = Path(args.out_dir)
    out_path = out_dir / f"{config_name}__{run_id}__{args.world}.csv"
    traj_root = Path(args.traj_dir) if args.traj_dir else (out_dir / "trajectories")
    traj_writer = TrajectoryWriter(traj_root, args.world, pkg_dir=pkg)
    np.random.seed(args.seed)
    results = []
    deterministic = not args.stochastic

    try:
        for ep in range(args.episodes):
            res = run_episode(
                env, raw_env, model, is_vec,
                target_laps=args.target_laps, n_waypoints=n_waypoints,
                stuck_window=args.stuck_window,
                stuck_displacement=args.stuck_displacement,
                hard_step_cap=hard_step_cap, max_wall_s=args.max_wall_s,
                deterministic=deterministic,
                traj_writer=traj_writer, episode_idx=ep,
            )
            results.append(res)
            print(f"  ep {ep+1:2d}/{args.episodes}  "
                  f"laps={res['laps_completed']}/{args.target_laps}  "
                  f"prog={res['normalized_progress']:.2f}  "
                  f"time={res['total_time_s']:6.1f}s  dist={res['distance_m']:6.1f}m  "
                  f"reason={res['termination_reason']:>14s}  ({res['wall_time_s']:.0f}s wall)")
    finally:
        # Leave physics unpaused so the next agent's run on the same Gazebo is not
        # frozen by PPO's per-step pause.
        try:
            if getattr(raw_env, "_has_fast_pause", False):
                raw_env._set_paused_fast(False)
            raw_env._unpause_physics()
        except Exception:
            pass
        try:
            env.close()
        except Exception:
            pass

    write_episode_csv(out_path, config_name, run_id, "ppo", args.world,
                      tier_of(args.world), results)
    n_complete = sum(1 for r in results if r["completed"])
    print(f"[eval_ppo] wrote {out_path}  |  completion {n_complete}/{args.episodes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

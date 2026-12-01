#!/usr/bin/env python3
"""
Inference runner for PPO checkpoints trained with train.py.

The defaults mirror train.py's defaults (the ROS1 reference configuration),
so `python run_model.py --model ...` without further flags loads such a
checkpoint with the correct observation shape, action space, steering
semantics and wrapper chain.

If the checkpoint was trained with non-default flags (--rescale-action,
--frame-stack, --min-throttle, --image-size, --steering-mode, --reward-mode,
...), pass the same flags here. A mismatch silently degrades behaviour or,
for shape mismatches such as frame stacking, raises a load error.
"""

import os
import time
import argparse
import math
from pathlib import Path
import numpy as np

from gymnasium.wrappers import RescaleAction
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from deepracer_env import DeepRacerEnv, EnvConfig
from utils import extract_waypoints, DomainRandomizerConfig, LapTrackerConfig, RewardConfig
from workspace_paths import PKG_SRC_DIR, RUNS_ROOT


def _parse_image_size(s: str):
    parts = s.replace(',', ' ').split()
    if len(parts) == 1:
        v = int(parts[0])
        return (v, v)
    if len(parts) == 2:
        return (int(parts[0]), int(parts[1]))
    raise argparse.ArgumentTypeError(
        f"--image-size expects 'H,W' or 'H W' or 'N' (square), got {s!r}"
    )


def build_env_config(args, reward_mode: str) -> EnvConfig:
    lap_bonus = 0.0 if reward_mode == "legacy_ppo" else 100.0
    image_h, image_w = args.image_size

    return EnvConfig(
        max_steps=args.max_episode_steps,
        action_repeat=args.action_repeat,
        random_spawn=False,
        num_spawn_points=30,
        bidirectional=False,
        domain_randomization=False,
        lap_based_termination=True,
        reward_mode=reward_mode,
        domain_rand_config=DomainRandomizerConfig(enabled=False),
        lap_tracker_config=LapTrackerConfig(
            enabled=True,
            max_laps=args.max_laps,
            lap_completion_bonus=lap_bonus,
            min_waypoints_for_lap=0.5,
        ),
        reward_config=RewardConfig(),
        max_throttle=args.max_throttle,
        min_throttle=args.min_throttle,
        steering_mode=args.steering_mode,
        max_steering_angle=args.max_steering_angle,
        step_duration=args.step_duration,
        throttle_scale=args.throttle_scale,
        image_height=image_h,
        image_width=image_w,
        pause_physics_per_step=args.pause_physics_per_step,
        ppo_movement_threshold=args.ppo_movement_threshold,
        skip_frame_wait_after_action=args.skip_frame_wait,
        image_resize_method=args.image_resize_method,
        max_realistic_speed_mps=args.max_realistic_speed_mps,
        actuator_mode=args.actuator_mode,
        action_smoothing_alpha=args.action_smoothing_alpha,
        # Same tight reset envelope as train.py, so the spawn is consistent between
        # training and evaluation.
        reset_max_yaw_err_rad=math.radians(args.reset_max_yaw_err_deg),
        reset_max_dist_err_m=args.reset_max_dist_err_m,
        reset_max_attempts=args.reset_max_attempts,
    )


def _load_run_waypoints(world: str, home: str):
    waypoints_npy = None
    try:
        from ament_index_python.packages import get_package_share_directory
        pkg_share = get_package_share_directory('deepracer_simulation')
        candidate = os.path.join(pkg_share, 'models', world, 'waypoints.npy')
        if os.path.exists(candidate):
            waypoints_npy = candidate
    except Exception:
        pass

    if not waypoints_npy:
        candidate = os.path.join(
            str(PKG_SRC_DIR),
            'models',
            world,
            'waypoints.npy',
        )
        if os.path.exists(candidate):
            waypoints_npy = candidate

    if waypoints_npy:
        waypoints_raw = np.load(waypoints_npy)
        waypoints = waypoints_raw[:, :2] if waypoints_raw.shape[1] > 2 else waypoints_raw
        thickness = 1.20
        diffs = np.diff(waypoints, axis=0)
        track_length = float(np.sum(np.linalg.norm(diffs, axis=1)))
        print(f"[RUN] {world}: loaded {len(waypoints)} waypoints from {waypoints_npy}")
        return waypoints, thickness, track_length

    dae_file = os.path.join(
        str(PKG_SRC_DIR),
        'meshes',
        world,
        f'{world}.dae',
    )
    return extract_waypoints(dae_file, step=1)


def default_model_path(world: str, reward_mode: str) -> Path:
    return RUNS_ROOT / f"ppo_{world}_{reward_mode}" / "model_final.zip"


def main():
    p = argparse.ArgumentParser(
        description="PPO inference (defaults mirror train.py BASELINE).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--world", type=str, default="2022_april_open")
    p.add_argument("--model", type=str, default="", help="Path to .zip PPO model")
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--max-episode-steps", type=int, default=2000)
    p.add_argument("--max-laps", type=int, default=3)

    # Defaults mirror train.py (must match the training-time values)
    p.add_argument("--reward-mode", type=str, default="legacy_ppo",
                   choices=["modern", "legacy_ppo"])
    p.add_argument("--legacy-reward", action="store_true")
    p.add_argument("--image-size", type=_parse_image_size, default=(120, 160))
    p.add_argument("--max-throttle", type=float, default=5.0)
    p.add_argument("--min-throttle", type=float, default=0.0)
    p.add_argument("--steering-mode", type=str, default="angle",
                   choices=["angle", "yaw_rate"])
    p.add_argument("--max-steering-angle", type=float, default=0.785,
                   help="Steering scale (rad): commanded angle = action[0] * this. "
                        "MUST match the value the checkpoint was trained with.")
    p.add_argument("--rescale-action", action="store_true",
                   help="Add RescaleAction wrapper (only if checkpoint was trained with it)")
    p.add_argument("--frame-stack", type=int, default=1)
    p.add_argument("--step-duration", type=float, default=0.025)
    p.add_argument("--action-repeat", type=int, default=1)
    # Throttle unit scaling; must match the checkpoint. Models trained with the
    # default --throttle-scale 0.3 (as in the ROS1 reference) expect action[1] = 5
    # to give ~1.5 m/s; checkpoints trained with --throttle-scale 1.0 need 1.0.
    p.add_argument("--throttle-scale", type=float, default=0.3)

    # Observation pipeline options; must match the checkpoint's training
    # configuration.
    p.add_argument("--pause-physics-per-step", action="store_true")
    p.add_argument("--ppo-movement-threshold", type=float, default=0.0)
    p.add_argument("--skip-frame-wait", action="store_true",
                   help="See train.py --skip-frame-wait.")
    p.add_argument("--image-resize-method", type=str, default="nearest",
                   choices=["nearest", "bilinear"])
    p.add_argument("--max-realistic-speed-mps", type=float, default=0.0)
    p.add_argument("--actuator-mode", type=str, default="twist",
                   choices=["twist", "joint_pid"],
                   help="Match training config. 'joint_pid' requires "
                        "launching simulator with ppo_joint_actuators:=true.")
    p.add_argument("--action-smoothing-alpha", type=float, default=1.0,
                   help="Match training config. 1.0=no smoothing.")

    # Reset envelope (same as train.py)
    p.add_argument("--reset-max-yaw-err-deg", type=float, default=3.0)
    p.add_argument("--reset-max-dist-err-m", type=float, default=0.1)
    p.add_argument("--reset-max-attempts", type=int, default=10)

    args = p.parse_args()
    reward_mode = "legacy_ppo" if args.legacy_reward else args.reward_mode

    model_path = (Path(args.model).expanduser().resolve()
                  if args.model else default_model_path(args.world, reward_mode))
    if not model_path.exists():
        print(f"[RUN] ERROR: model not found at {model_path}")
        print("[RUN] Provide --model explicitly.")
        return

    home = os.path.expanduser("~")
    waypoints, thickness, track_length = _load_run_waypoints(args.world, home)
    if len(waypoints) == 0:
        print("[RUN] ERROR: no waypoints loaded; check world/mesh path.")
        return

    env_config = build_env_config(args, reward_mode)

    print("[RUN] Environment config:")
    print(f"  world={args.world}")
    print(f"  reward_mode={env_config.reward_mode}")
    print(f"  obs={env_config.image_height}x{env_config.image_width}x3")
    print(f"  throttle_range=[{env_config.min_throttle}, {env_config.max_throttle}]")
    print(f"  steering_mode={env_config.steering_mode}")
    print(f"  step_duration={env_config.step_duration}s  "
          f"action_repeat={env_config.action_repeat}")
    print(f"  throttle_scale={env_config.throttle_scale}    "
          f"(0.3 = JJv03 servo /0.1 mapping; 1.0 = raw Twist m/s)")
    print(f"  RescaleAction={'on' if args.rescale_action else 'off'}  "
          f"FrameStack n={args.frame_stack}")

    env = DeepRacerEnv(
        waypoints=waypoints,
        thickness=thickness,
        track_length=track_length,
        world_name=args.world,
        config=env_config,
    )

    if args.rescale_action:
        env = RescaleAction(env, min_action=-1.0, max_action=1.0)
        print("[RUN] RescaleAction wrapper enabled.")

    use_vec = args.frame_stack > 1
    if use_vec:
        env = DummyVecEnv([lambda env=env: env])
        env = VecFrameStack(env, n_stack=args.frame_stack, channels_order='last')
        ih = env_config.image_height
        iw = env_config.image_width
        print(f"[RUN] VecFrameStack n={args.frame_stack} -> "
              f"obs=({ih},{iw},{3*args.frame_stack}).")

    print(f"[RUN] Loading model: {model_path}")
    model = PPO.load(str(model_path))

    deterministic = not args.stochastic
    print(f"[RUN] Running... deterministic={deterministic} (Ctrl+C to stop)")

    if use_vec:
        obs = env.reset()
        try:
            while True:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, rewards, dones, infos = env.step(action)
                info = infos[0]
                reason = info.get("termination_reason", "")
                mode = info.get("reward_mode", "")
                a = action[0]
                print(
                    f"Steer={a[0]: .2f} Thr={a[1]: .2f} "
                    f"R={rewards[0]: .3f} Mode={mode} Reason={reason:>14}",
                    end="\r",
                )
                if dones[0]:
                    print(f"\n[RUN] Episode finished. info={info}")
                    obs = env.reset()
                    time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[RUN] Stopped by user.")
        finally:
            env.close()
        return

    # Single-env API path (frame-stack == 1)
    obs, _ = env.reset()
    try:
        while True:
            action, _states = model.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = env.step(action)
            reason = info.get("termination_reason", "")
            mode = info.get("reward_mode", "")
            print(
                f"Steer={action[0]: .2f} Thr={action[1]: .2f} "
                f"R={reward: .3f} Mode={mode} Reason={reason:>14}",
                end="\r",
            )
            if done or truncated:
                print("\n[RUN] Episode finished.")
                print(f"[RUN] done={done} truncated={truncated} info={info}")
                obs, _ = env.reset()
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[RUN] Stopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()

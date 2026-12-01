#!/usr/bin/env python3
"""
PPO baseline trainer for the DeepRacer ROS 2 / Gazebo Harmonic port.

The default flag values reproduce, as closely as the ROS 2/Harmonic stack
permits, the ROS1/Gazebo 11 PPO implementation by Juan Valle
(https://github.com/JJv03/deepracer_simulation). The PPO baseline reported
in the thesis uses additional non-default flags; see run_ppo_v5.sh and
candidates/ppo_baseline/*/info.yaml.

Reference implementation:
  - Obs:           120x160x3 RGB uint8
  - Action:        Box([-1, 0], [1, 5]), raw (no rescaling or squashing)
  - action[0]:     steering angle (rad)
  - action[1]:     speed set-point (wheel rad/s = action[1] / 0.1)
  - Control msg:   AckermannDriveStamped on a VESC mux
  - Step rate:     time.sleep(0.025) per step, no action repeat (40 Hz)
  - Wrappers:      Monitor -> DummyVecEnv -> VecTransposeImage
  - Policy:        CnnPolicy, log_std_init=0.0 (SB3 default)
  - Hparams:       lr=1e-4, gamma=0.995, gae_lambda=0.92, n_steps=2048,
                   batch=128, clip=0.2, ent_coef=0.01, vf_coef=0.5
  - Total steps:   50,000
  - Reward:        1.5*center + 1.0*orient + 2.5*prox + waypoint_bonus

Matched by the defaults:
  observation size, action space [-1, 0]-[1, 5], reward weights, 40 Hz step
  rate (step_duration=0.025, action_repeat=1) and all PPO hyper-parameters
  including log_std_init=0.0, without RescaleAction or VecFrameStack.

Differences that cannot be removed:
  1. Control message: the Harmonic AckermannSteering plugin subscribes to
     Twist, not AckermannDriveStamped. steering_mode='angle' converts the
     steering angle to angular.z by inverse Ackermann using the measured
     speed; the plugin's atan(angular.z * L / v) recovers the angle.
  2. Physics engine: Gazebo Harmonic instead of Gazebo Classic.
  3. Throttle units: the plugin maps linear.x to wheel speed through the
     wheel radius; --throttle-scale 0.3 reproduces the reference speed range.
  4. Reset noise: Harmonic's set_pose does not reset velocity, so resets
     brake the car first and use a tight tolerance envelope
     (3 deg / 0.1 m).

Optional flags for ablations (off by default):
  --image-size 64           smaller observation (DreamerV3 size)
  --rescale-action          symmetric [-1, 1]^2 action wrapper
  --min-throttle 0.5        forbid the standstill exploit
  --frame-stack 4           temporal stacking
  --steering-mode yaw_rate  raw yaw-rate steering command
  --reward-mode modern      DreamerV3 decomposed reward
  --log-std-init -1.0       narrower initial Gaussian
"""

import os
import math
import argparse
import datetime
from pathlib import Path
import numpy as np

from gymnasium.wrappers import RescaleAction

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from deepracer_env import DeepRacerEnv, EnvConfig
from utils import extract_waypoints, DomainRandomizerConfig, LapTrackerConfig, RewardConfig
from workspace_paths import PKG_SRC_DIR, RUNS_ROOT


class ActionDistributionCallback(BaseCallback):
    """Logs policy std and rollout-buffer action statistics each rollout."""

    def __init__(self, verbose: int = 1):
        super().__init__(verbose)
        self._last_log_iter = -1

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        iteration = self.model.num_timesteps // self.model.n_steps
        if iteration == self._last_log_iter:
            return
        self._last_log_iter = iteration

        log_std = self.model.policy.log_std.detach().cpu().numpy()
        std = np.exp(log_std)

        buf = self.model.rollout_buffer
        if buf.pos > 0:
            actions = buf.actions[:buf.pos].reshape(-1, self.model.action_space.shape[0])
            act_mean = np.mean(actions, axis=0)
            act_std = np.std(actions, axis=0)
            frac_hi = np.mean(actions >= 0.99, axis=0)
            frac_lo = np.mean(actions <= -0.99, axis=0)
            print(
                f"[ActionDebug] step={self.model.num_timesteps}  "
                f"log_std={np.round(log_std,3)}  std={np.round(std,3)}\n"
                f"  buffer actions  mean={np.round(act_mean,3)}  std={np.round(act_std,3)}\n"
                f"  sat_at_+1={np.round(frac_hi,3)}  sat_at_-1={np.round(frac_lo,3)}",
                flush=True,
            )
            # Persist to tensorboard so policy-collapse signatures (mean
            # runaway / saturation) are visible on curves, not just in logs.
            self.logger.record("actions/steer_mean", float(act_mean[0]))
            self.logger.record("actions/steer_std", float(act_std[0]))
            self.logger.record("actions/steer_sat_hi", float(frac_hi[0]))
            self.logger.record("actions/steer_sat_lo", float(frac_lo[0]))
            self.logger.record("actions/throttle_mean", float(act_mean[1]))
            self.logger.record("actions/policy_log_std_mean", float(np.mean(log_std)))


def build_env_config(args, reward_mode: str) -> EnvConfig:
    # Legacy PPO reward already has its own +10 waypoint bonus; the modern
    # reward path uses the LapTracker's lap_completion_bonus instead.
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
            max_laps=3,
            lap_completion_bonus=lap_bonus,
            min_waypoints_for_lap=0.5,
        ),
        reward_config=RewardConfig(),
        max_throttle=args.max_throttle,
        min_throttle=args.min_throttle,
        steering_mode=args.steering_mode,
        max_steering_angle=args.max_steering_angle,
        debug_step_log_freq=args.debug_step_log_freq,
        step_duration=args.step_duration,
        image_height=image_h,
        image_width=image_w,
        trajectory_log_dir=args.trajectory_log_dir or None,
        trajectory_log_every=args.trajectory_log_every,
        rtf_probe_every=args.rtf_probe_every,
        throttle_scale=args.throttle_scale,
        reward_scale=args.reward_scale,
        ppo_movement_threshold=args.ppo_movement_threshold,
        pause_physics_per_step=args.pause_physics_per_step,
        skip_frame_wait_after_action=args.skip_frame_wait,
        image_resize_method=args.image_resize_method,
        max_realistic_speed_mps=args.max_realistic_speed_mps,
        actuator_mode=args.actuator_mode,
        action_smoothing_alpha=args.action_smoothing_alpha,
        image_dump_dir=args.image_dump_dir or None,
        image_dump_every=args.image_dump_every,
        image_stats_every=args.image_stats_every,
        # Tight reset envelope: Gazebo Harmonic's set_pose does not reset velocity
        # (Gazebo Classic's set_model_state effectively did). DreamerV3 training
        # uses the lenient env defaults.
        reset_max_yaw_err_rad=math.radians(args.reset_max_yaw_err_deg),
        reset_max_dist_err_m=args.reset_max_dist_err_m,
        reset_max_attempts=args.reset_max_attempts,
    )


def resolve_output_dir(args) -> Path:

    if args.logdir:
        return Path(args.logdir).expanduser().resolve()

    if args.save_path:
        return Path(args.save_path).expanduser().resolve()

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return (RUNS_ROOT / f"ppo_{args.world}_{timestamp}").resolve()


def _load_ppo_waypoints(world: str, home: str):
    """Generic rule: prefer dense waypoints.npy when present; else parse DAE."""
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
        avg_spacing = track_length / max(len(waypoints) - 1, 1)
        print(f"[PPO] {world}: loaded {len(waypoints)} waypoints from {waypoints_npy}")
        print(f"[PPO] Track length: {track_length:.2f}m, avg spacing: {avg_spacing:.4f}m")
        return waypoints, thickness, track_length

    dae_file = os.path.join(
        str(PKG_SRC_DIR),
        'meshes',
        world,
        f'{world}.dae',
    )
    print(f"[PPO] Track file: {dae_file}")
    return extract_waypoints(dae_file, step=1)


def _parse_image_size(s: str):
    """Accept '120,160' or '120 160' or '64' (square). Returns (H, W)."""
    parts = s.replace(',', ' ').split()
    if len(parts) == 1:
        v = int(parts[0])
        return (v, v)
    if len(parts) == 2:
        return (int(parts[0]), int(parts[1]))
    raise argparse.ArgumentTypeError(
        f"--image-size expects 'H,W' or 'H W' or 'N' (square), got {s!r}"
    )


def _classify_profile(args) -> str:
    """Tag the printed config 'BASELINE' if every PPO setting matches the
    reference implementation, otherwise 'EXPERIMENTAL'.
    """
    baseline = (
        args.reward_mode == "legacy_ppo"
        and tuple(args.image_size) == (120, 160)
        and args.max_throttle == 5.0
        and args.min_throttle == 0.0
        and args.steering_mode == "angle"
        and not args.rescale_action
        and args.frame_stack <= 1
        and args.step_duration == 0.025
        and args.action_repeat == 1
        and args.log_std_init == 0.0
        and abs(args.throttle_scale - 0.3) < 1e-6
    )
    return "BASELINE (JJv03-faithful)" if baseline else "EXPERIMENTAL"


def main():
    p = argparse.ArgumentParser(
        description="PPO baseline trainer (JJv03-faithful by default).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Run plumbing
    p.add_argument("--world", type=str, default="2022_april_open")
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--logdir", type=str, default="", help="Output directory")
    p.add_argument("--save-path", type=str, default="", help="Alias for --logdir")
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cuda", "cpu"])
    p.add_argument("--checkpoint-freq", type=int, default=25000)
    p.add_argument("--max-episode-steps", type=int, default=2000)

    # Defaults reproducing the ROS1 reference implementation

    # Reward: legacy reward of the reference (1.5/1.0/2.5 weights + waypoint bonus).
    p.add_argument("--reward-mode", type=str, default="legacy_ppo",
                   choices=["modern", "legacy_ppo"],
                   help="legacy_ppo = JJv03 reward; modern = DreamerV3 decomposed reward")

    # Observation: 120x160 RGB as in the reference (DreamerV3 uses 64x64).
    p.add_argument("--image-size", type=_parse_image_size, default=(120, 160),
                   help="Camera observation size 'H,W' or 'N' (square)")

    # Action space: Box([-1, 0], [1, 5]) as in the reference.
    p.add_argument("--max-throttle", type=float, default=5.0)
    p.add_argument("--min-throttle", type=float, default=0.0,
                   help="0.0 = JJv03 raw asymmetric space; >0 forbids standstill")

    # Steering: 'angle' = inverse Ackermann via Twist (numerically equivalent to
    # the reference's AckermannDriveStamped.steering_angle).
    p.add_argument("--steering-mode", type=str, default="angle",
                   choices=["angle", "yaw_rate"],
                   help="angle = JJv03 semantics (recommended); yaw_rate = raw angular.z. "
                        "Ignored when --actuator-mode joint_pid.")
    p.add_argument("--max-steering-angle", type=float, default=0.785,
                   help="Steering scale in radians: the commanded steering "
                        "angle is action[0] * this value (joint_pid hinge "
                        "setpoint, or the 'angle' steering-mode conversion). "
                        "0.785 = historical runs (±45°). 1.0 = JJv03's "
                        "effective range: his action[0] went to the hinge "
                        "PID unscaled and the URDF hinge limit is ±1.0 rad "
                        "(±57°). Must match between training and inference.")

    # Wrappers: the reference used Monitor + DummyVecEnv + VecTransposeImage only.
    p.add_argument("--rescale-action", action="store_true",
                   help="Add RescaleAction wrapper (not in JJv03)")
    p.add_argument("--frame-stack", type=int, default=1,
                   help="VecFrameStack n_stack (1 = disabled, matches JJv03)")

    # Policy: the reference used SB3's default log_std_init=0.0.
    p.add_argument("--log-std-init", type=float, default=0.0,
                   help="Initial log std of the Gaussian policy (0.0 = JJv03; "
                        "-2.0 is the RL-Zoo CarRacing value when using gSDE)")
    # gSDE: state-dependent exploration noise with tanh-squashed actions. A plain
    # diagonal Gaussian can drift its unbounded mean past the action bounds,
    # where the clipped gradient is uninformative, and white per-step steering
    # noise makes the car wobble off the track. gSDE samples temporally
    # consistent noise (re-sampled every sde_sample_freq steps) and
    # squash_output bounds the action with tanh.
    # Requires --rescale-action (the tanh output lies in [-1, 1]^2).
    p.add_argument("--use-sde", action="store_true",
                   help="Enable gSDE exploration + tanh-squashed actions. "
                        "REQUIRES --rescale-action.")
    p.add_argument("--sde-sample-freq", type=int, default=4,
                   help="Re-sample the gSDE noise matrix every N steps "
                        "(-1 = once per rollout). RL-Zoo CarRacing uses 4.")
    p.add_argument("--separate-value-net", action="store_true",
                   help="Give policy and value function SEPARATE CNN "
                        "extractors (share_features_extractor=False). With "
                        "the shared default, value_loss (~250-1300 raw "
                        "scale) dwarfs the policy loss (~0.01) and the "
                        "shared representation is trained almost entirely "
                        "by value regression.")
    p.add_argument("--reward-scale", type=float, default=1.0,
                   help="Env-side multiplier on the total step reward "
                        "(structure preserved; optimal policy unchanged). "
                        "0.1 tames the value-target scale for PPO. "
                        "1.0 = raw (Dreamer-equivalent).")
    p.add_argument("--ent-coef", type=float, default=0.01,
                   help="PPO entropy coefficient. Default 0.01 = SB3 default. "
                        "Set 0.0 to disable entropy bonus on log_std (diagnostic).")
    # PPO trust-region settings. The defaults are SB3's. Lowering target_kl
    # and/or clip_range stops an update epoch before a single gradient step can
    # move the policy too far (large approx_kl spikes destabilized early runs).
    p.add_argument("--clip-range", type=float, default=0.2,
                   help="PPO policy clip range. Default 0.2 = SB3 default. "
                        "Set 0.1 to halve the per-sample policy update bound.")
    p.add_argument("--target-kl", type=float, default=None,
                   help="If set, SB3 stops the PPO update epoch as soon as "
                        "approx_kl exceeds this threshold. Typical: 0.02-0.05. "
                        "None = disabled (SB3 default; current behavior).")
    p.add_argument("--learning-rate", type=float, default=1e-4,
                   help="PPO Adam learning rate. Default 1e-4 matches the "
                        "JJv03 baseline. Lower (e.g. 5e-5) shrinks gradient "
                        "step size — useful if KL spikes persist with target_kl.")
    # PPO-only reward shaping (DreamerV3 training is unaffected)
    p.add_argument("--ppo-movement-threshold", type=float, default=0.0,
                   help="Movement gate: if >0, the per-step legacy_ppo "
                        "reward is multiplied by clip(speed/X, 0, 1). At "
                        "speed=0 the reward is 0; at speed>=X it's the full "
                        "legacy reward. Kills the stationary-crawl "
                        "attractor. Recommended X=0.5.")
    p.add_argument("--pause-physics-per-step", action="store_true",
                   help="Mirror JJv03's ROS1 step semantics: pause Gazebo "
                        "physics between agent steps so action_t produces a "
                        "fixed step_duration of physics evolution (Markovian). "
                        "Without this, physics drifts during PPO inference "
                        "and updates, breaking action-reward attribution. "
                        "Requires /sim_control bridge from simulation.launch.py.")
    # Observation pipeline options (defaults keep the DreamerV3 behaviour)
    p.add_argument("--skip-frame-wait", action="store_true",
                   help="Mirror JJv03 ROS1: take whatever camera frame is "
                        "current after the action sleep, instead of blocking "
                        "until a fresh frame arrives. Keeps per-step sim "
                        "time fixed at step_duration. Recommended whenever "
                        "the camera rate is <= the step rate (e.g. 15Hz "
                        "camera, 40Hz steps).")
    p.add_argument("--image-resize-method", type=str, default="nearest",
                   choices=["nearest", "bilinear"],
                   help="Camera-image downsample method. 'nearest' = pure "
                        "numpy strided indexing (Dreamer-equivalent; default). "
                        "'bilinear' = pure-numpy bilinear that mirrors "
                        "cv2.resize's INTER_LINEAR default — what JJv03's ROS1 "
                        "training pipeline produced.")
    p.add_argument("--max-realistic-speed-mps", type=float, default=0.0,
                   help="If >0, drop /odom callbacks whose linear-velocity "
                        "magnitude exceeds this. Filters the ~800 m/s "
                        "teleport artifact from Harmonic's OdometryPublisher "
                        "in the frame right after set_pose. Recommended 10.0 "
                        "for PPO. 0 = disabled (Dreamer-equivalent).")
    p.add_argument("--actuator-mode", type=str, default="twist",
                   choices=["twist", "joint_pid"],
                   help="Actuator pathway. 'twist' (default, Dreamer-safe) "
                        "publishes geometry_msgs/Twist to /cmd_vel for the "
                        "Harmonic AckermannSteering plugin. 'joint_pid' "
                        "publishes six std_msgs/Float64 setpoints to per-joint "
                        "PID controllers, mirroring JJv03 ROS1's "
                        "servo_commands.py + racecar_control.yaml exactly. "
                        "REQUIRES launching the simulator with "
                        "ppo_joint_actuators:=true so the URDF contains the "
                        "matching gz-sim JointController / JointPositionController "
                        "plugins.")
    p.add_argument("--action-smoothing-alpha", type=float, default=1.0,
                   help="EMA filter on the commanded action: smoothed = "
                        "(1-α)*prev + α*raw. α=1.0 (default, Dreamer-safe) "
                        "= no smoothing. α=0.3-0.5 mimics RC servo response "
                        "time and stops policy 'brusco' setpoint jumps from "
                        "exciting the joint PIDs. Recommended 0.4 for "
                        "joint_pid actuator mode.")
    # Resume support: weights are loaded with PPO.load and training continues.
    # The step counter is not reset (reset_num_timesteps=False), so TensorBoard
    # and checkpoint numbering continue from the previous run.
    p.add_argument("--resume-from-checkpoint", type=str, default="",
                   help="Path to a .zip PPO checkpoint. When set, weights "
                        "are loaded and learning continues from there. The "
                        "step counter is preserved. The --logdir must be a "
                        "new directory.")
    # Initial bias of the action_net throttle output. With the asymmetric action
    # space [0, 5] and log_std_init=0.0, half of the initial throttle samples
    # fall below 0 (clipped: car stationary). A bias of 2.0 puts most initial
    # samples in [1, 3], so the car moves from the first step. Set 0.0 to use
    # the reference initialization.
    p.add_argument("--throttle-bias-init", type=float, default=2.0,
                   help="Bias to add to action_net's throttle output at init "
                        "(0.0 = JJv03; 2.0 = recommended baseline for our env)")
    # Throttle-unit scaling. The reference divided action[1] by 0.1 to obtain
    # wheel rad/s; the Twist/AckermannSteering path divides linear.x by the
    # wheel radius (0.03 m), i.e. ~3.3x faster for the same action. With
    # throttle_scale = 0.3, linear.x = 0.3 * action[1] reproduces the
    # reference speed range.
    p.add_argument("--throttle-scale", type=float, default=0.3,
                   help="Multiplier applied to action[1] before publishing as "
                        "linear.x. 0.3 = JJv03-equivalent car speed. 1.0 = raw "
                        "(historical Dreamer-style; car drives ~3.3x faster).")

    # Step timing: the reference used 25 ms per step without action repeat (40 Hz).
    p.add_argument("--step-duration", type=float, default=0.025,
                   help="Wall-time seconds between action and observation")
    p.add_argument("--action-repeat", type=int, default=1)

    # Reset envelope (compensates for Harmonic reset noise; not a reference setting)

    p.add_argument("--reset-max-yaw-err-deg", type=float, default=3.0)
    p.add_argument("--reset-max-dist-err-m", type=float, default=0.1)
    p.add_argument("--reset-max-attempts", type=int, default=10)

    # Diagnostics

    p.add_argument("--debug-step-log-freq", type=int, default=200,
                   help="Emit a [StepDebug] line every N internal steps (0 disables)")

    # Per-episode trajectory CSV dumps (ROS1 reference format). Empty string
    # disables; 'auto' resolves to <logdir>/trajectories.
    p.add_argument("--trajectory-log-dir", type=str, default="auto",
                   help="Directory for per-episode 'trajectory_ep*.csv' dumps. "
                        "Pass empty string to disable. 'auto' = <logdir>/trajectories.")
    p.add_argument("--trajectory-log-every", type=int, default=5,
                   help="Sample stride for trajectory CSV writes (every Nth episode).")
    # Real-time-factor probe: detects a simulation slower than the agent.
    p.add_argument("--rtf-probe-every", type=int, default=200,
                   help="Emit an [RTFProbe] line every N agent steps measuring "
                        "wall-time-per-step and implied avg speed. Catches the "
                        "'fast wall clock, slow sim' failure (Gazebo RTF<1). "
                        "0 disables.")
    # Image diagnostics: detect a dead or black camera.
    p.add_argument("--image-dump-dir", type=str, default="auto",
                   help="Directory for periodic PNG dumps of the observation. "
                        "'auto' = <logdir>/img_dumps. Empty string disables.")
    p.add_argument("--image-dump-every", type=int, default=500,
                   help="Write a PNG every N internal steps (0 disables).")
    p.add_argument("--image-stats-every", type=int, default=500,
                   help="Print [ImgStats] mean/std/min/max every N steps (0 disables).")

    args = p.parse_args()

    if args.logdir and args.save_path:
        raise ValueError("Use either --logdir or --save-path, not both.")

    if args.use_sde and not args.rescale_action:
        raise ValueError(
            "--use-sde requires --rescale-action: squashed (tanh) actions "
            "live in [-1,1]^2 and SB3's on-policy rollout does NOT rescale "
            "them to the raw asymmetric space — without the wrapper the "
            "throttle would be clipped to [0,1] (max 0.3 m/s)."
        )

    reward_mode = args.reward_mode
    profile = _classify_profile(args)

    output_dir = resolve_output_dir(args)
    logs_dir = output_dir / "logs"
    ckpt_dir = output_dir / "checkpoints"
    tb_dir   = output_dir / "tensorboard"
    model_base = output_dir / "model_final"

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    # Resolve 'auto' for trajectory log dir to live under output_dir.
    if args.trajectory_log_dir == "auto":
        args.trajectory_log_dir = str(output_dir / "trajectories")
    if args.image_dump_dir == "auto":
        args.image_dump_dir = str(output_dir / "img_dumps")

    home = os.path.expanduser("~")
    waypoints, thickness, track_length = _load_ppo_waypoints(args.world, home)
    if len(waypoints) == 0:
        print("[PPO] ERROR: No waypoints loaded; check world/mesh path.")
        return

    env_config = build_env_config(args, reward_mode)

    # Startup banner listing the full configuration.
    bar = "=" * 78
    print(bar)
    print(f"[PPO] Profile: {profile}")
    print(bar)
    print(f"  world={args.world}")
    print(f"  reward_mode={env_config.reward_mode}    "
          f"lap_bonus={env_config.lap_tracker_config.lap_completion_bonus}")
    print(f"  obs={env_config.image_height}x{env_config.image_width}x3   "
          f"(JJv03=120x160; DreamerV3=64x64)")
    print(f"  action_space (raw env): "
          f"[-1, {env_config.min_throttle}] -> [1, {env_config.max_throttle}]   "
          f"(JJv03=[-1,0]->[1,5])")
    print(f"  steering_mode={env_config.steering_mode}   "
          f"(angle = JJv03-equivalent via inverse Ackermann)")
    print(f"  step_duration={env_config.step_duration}s   "
          f"action_repeat={env_config.action_repeat}   "
          f"(JJv03: 0.025s, 1)")
    print(f"  RescaleAction: {'on' if args.rescale_action else 'off (JJv03)'}    "
          f"FrameStack: n={args.frame_stack}{' (JJv03)' if args.frame_stack <= 1 else ''}")
    print(f"  log_std_init={args.log_std_init}    "
          f"(JJv03 default = 0.0)")
    print(f"  use_sde={args.use_sde}    sde_sample_freq={args.sde_sample_freq}    "
          f"squash_output={args.use_sde}    "
          f"(gSDE: smooth bounded exploration; requires --rescale-action)")
    print(f"  separate_value_net={args.separate_value_net}    "
          f"reward_scale={args.reward_scale}    "
          f"(decouple policy CNN from value regression / tame value targets)")
    print(f"  ent_coef={args.ent_coef}    "
          f"(0.01 = SB3 default; 0.0 disables entropy bonus on log_std)")
    print(f"  clip_range={args.clip_range}    target_kl={args.target_kl}    "
          f"lr={args.learning_rate}    "
          f"(defaults: 0.2 / None / 1e-4 — tighten to stop catastrophic KL spikes)")
    print(f"  ppo_movement_threshold={args.ppo_movement_threshold}    "
          f"(movement gate — 0 = disabled)")
    print(f"  max_steering_angle={env_config.max_steering_angle} rad    "
          f"(0.785 = historical ±45°; 1.0 = JJv03 hinge range ±57°)")
    print(f"  pause_physics_per_step={args.pause_physics_per_step}    "
          f"(JJv03 ROS1 step semantics; needs /sim_control bridge)")
    print(f"  skip_frame_wait={args.skip_frame_wait}    "
          f"image_resize_method={args.image_resize_method}    "
          f"max_realistic_speed_mps={args.max_realistic_speed_mps}    "
          f"(observation pipeline; Dreamer defaults: False/nearest/0.0)")
    print(f"  actuator_mode={args.actuator_mode}    "
          f"(twist = Harmonic AckermannSteering plugin / Dreamer-safe; "
          f"joint_pid = 6 joint-level PID controllers / JJv03-equivalent — "
          f"REQUIRES ppo_joint_actuators:=true at simulation.launch.py)")
    print(f"  action_smoothing_alpha={args.action_smoothing_alpha}    "
          f"(1.0=no smoothing/Dreamer-safe; 0.3-0.5=RC-servo-like, "
          f"recommended for joint_pid)")
    if args.resume_from_checkpoint:
        print(f"  RESUME from {args.resume_from_checkpoint}")
    print(f"  throttle_bias_init={args.throttle_bias_init}    "
          f"(0.0 = JJv03; >0 = positive throttle prior to avoid deadzone)")
    print(f"  throttle_scale={env_config.throttle_scale}    "
          f"(0.3 = JJv03-equivalent /0.1 wheel mapping; 1.0 = raw Twist m/s)")
    print(f"  reset envelope: yaw_err < "
          f"{math.degrees(env_config.reset_max_yaw_err_rad):.1f}°  "
          f"dist_err < {env_config.reset_max_dist_err_m:.2f}m  "
          f"max_attempts={env_config.reset_max_attempts}")
    if env_config.debug_step_log_freq > 0:
        print(f"  [StepDebug] every {env_config.debug_step_log_freq} internal steps")
    if env_config.trajectory_log_dir:
        print(f"  [Traj] dir={env_config.trajectory_log_dir}  "
              f"every={env_config.trajectory_log_every} eps")
    if env_config.rtf_probe_every > 0:
        print(f"  [RTFProbe] every {env_config.rtf_probe_every} agent steps  "
              f"(detect Gazebo RTF<<1)")
    if env_config.image_dump_dir:
        print(f"  [ImgDump] dir={env_config.image_dump_dir}  "
              f"every={env_config.image_dump_every} steps")
    if env_config.image_stats_every > 0:
        print(f"  [ImgStats] every {env_config.image_stats_every} steps  "
              f"(detect dead camera / black frame)")
    print(bar)

    env = DeepRacerEnv(
        waypoints=waypoints,
        thickness=thickness,
        track_length=track_length,
        world_name=args.world,
        config=env_config,
    )

    # Optional wrappers (off by default; not used by the reference).
    if args.rescale_action:
        env = RescaleAction(env, min_action=-1.0, max_action=1.0)
        print("[PPO] RescaleAction wrapper enabled "
              "(agent sees [-1, 1]^2; not part of JJv03 baseline).")

    # info_keywords: per-episode diagnostics the env writes into the terminal
    # step's info. Monitor appends them as extra columns in monitor.csv, so
    # any run can be diagnosed (termination reasons, steering saturation,
    # speed) from one CSV without grepping logs.
    env = Monitor(env, str(logs_dir / "monitor.csv"),
                  info_keywords=("episode_end_reason", "ep_steer_mean",
                                 "ep_steer_abs", "ep_steer_sat",
                                 "ep_throttle_mean", "ep_speed_mean",
                                 "ep_wp_progress"))

    if args.frame_stack > 1:
        env = DummyVecEnv([lambda env=env: env])
        env = VecFrameStack(env, n_stack=args.frame_stack, channels_order='last')
        print(f"[PPO] VecFrameStack enabled: n_stack={args.frame_stack} "
              "(not part of JJv03 baseline).")

    # PPO model. The defaults match the reference hyper-parameters; the policy
    # variant (shared or separate value network, gSDE) and the PPO coefficients
    # are set from the command line.
    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, args.checkpoint_freq),
        save_path=str(ckpt_dir),
        name_prefix=f"ppo_{args.world}_{reward_mode}",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    if args.resume_from_checkpoint:
        # PPO.load restores policy, value network and optimizer state. The new env
        # is passed so that changed env flags (e.g. action_smoothing_alpha) take
        # effect; learning_rate, clip_range, ent_coef and target_kl from the CLI
        # override the stored values via custom_objects.
        ckpt_path = str(Path(args.resume_from_checkpoint).expanduser().resolve())
        print(f"[PPO] Resuming from {ckpt_path}")
        model = PPO.load(
            ckpt_path,
            env=env,
            device=args.device,
            tensorboard_log=str(tb_dir),
            custom_objects={
                'learning_rate': args.learning_rate,
                'clip_range': args.clip_range,
                'ent_coef': args.ent_coef,
                'target_kl': args.target_kl,
            },
        )
    else:
        policy_kwargs = dict(log_std_init=args.log_std_init)
        if args.use_sde:
            # tanh-bounded actions; only valid together with gSDE in SB3.
            policy_kwargs["squash_output"] = True
        if args.separate_value_net:
            policy_kwargs["share_features_extractor"] = False
        model = PPO(
            policy="CnnPolicy",
            env=env,
            verbose=1,
            device=args.device,
            seed=args.seed,
            learning_rate=args.learning_rate,
            n_steps=2048,
            batch_size=128,
            gamma=0.995,
            gae_lambda=0.92,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            target_kl=args.target_kl,
            use_sde=args.use_sde,
            sde_sample_freq=args.sde_sample_freq,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
        )

    # Throttle-bias initialization. action_net is a Linear(latent_dim, 2) whose
    # bias is the initial policy mean (0 by default in SB3). On the asymmetric
    # throttle space [0, 5], half of the initial samples would be clipped to 0
    # (car stationary); bias[1] = 2.0 makes most initial samples land in
    # [1, 3]. Skipped when resuming, to keep the checkpoint's learned bias.
    if args.use_sde and abs(args.throttle_bias_init) > 1e-9:
        # With squash_output the action_net output is pre-tanh: bias 2.0
        # would mean tanh(2)≈0.96 ≈ permanent near-full throttle. With the
        # RescaleAction wrapper, tanh(0)=0 already maps to mid-throttle
        # (raw 2.5), so the car moves from step 1 without any bias.
        print(f"[PPO] use_sde: ignoring throttle_bias_init="
              f"{args.throttle_bias_init} (tanh-squashed policy; raw 0 "
              f"already maps to mid-throttle).", flush=True)
        args.throttle_bias_init = 0.0
    if abs(args.throttle_bias_init) > 1e-9 and not args.resume_from_checkpoint:
        import torch as _th
        with _th.no_grad():
            # action_net.bias is shape (2,): [steer_bias, throttle_bias].
            old_bias = model.policy.action_net.bias.detach().cpu().numpy().tolist()
            model.policy.action_net.bias[1] += float(args.throttle_bias_init)
            new_bias = model.policy.action_net.bias.detach().cpu().numpy().tolist()
            print(f"[PPO] action_net.bias  steer/throttle  "
                  f"{[round(v, 4) for v in old_bias]} -> "
                  f"{[round(v, 4) for v in new_bias]}  "
                  f"(throttle prior centered near {new_bias[1]:.2f})", flush=True)

    try:
        print(f"[PPO] Starting training. Steps={args.steps}  output={output_dir}")
        model.learn(
            total_timesteps=args.steps,
            callback=[checkpoint_callback, ActionDistributionCallback(verbose=1)],
            tb_log_name="ppo_run",
            reset_num_timesteps=not bool(args.resume_from_checkpoint),
        )
        model.save(str(model_base))
        print(f"[PPO] Training complete. Model saved: {model_base}.zip")

    except KeyboardInterrupt:
        interrupted_path = output_dir / "model_interrupted"
        print("[PPO] Interrupted. Saving partial model...")
        model.save(str(interrupted_path))
        print(f"[PPO] Interrupted model saved: {interrupted_path}.zip")

    finally:
        env.close()


if __name__ == "__main__":
    main()

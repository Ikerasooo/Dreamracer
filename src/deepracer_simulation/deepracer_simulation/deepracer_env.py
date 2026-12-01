#!/usr/bin/env python3
"""
DeepRacer Gymnasium environment for ROS 2 Jazzy and Gazebo Harmonic.

Features:
- Robust reset with velocity zeroing and pose verification
- Optional domain randomization (disabled by default)
- Lap-based or progress-based episode termination
- Random spawn with correct track direction, optionally bidirectional
- Frame-counter based camera synchronization
- Process-safe rclpy initialization and DDS warm-up for subprocess workers
"""

import os
import time
import threading
import math
import subprocess
from typing import Optional
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.srv import ControlWorld
from ros_gz_interfaces.msg import WorldControl
from geometry_msgs.msg import Twist, PoseArray
from sensor_msgs.msg import Image as sensor_image
from scipy.spatial import KDTree
from workspace_paths import PKG_SRC_DIR
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64

from utils import (
    calculate_reward,
    DomainRandomizer,
    DomainRandomizerConfig,
    LapTracker,
    LapTrackerConfig,
    ProgressTracker,
    ProgressTrackerConfig,
    RewardConfig,
    generate_waypoint_spawns,
)


_rclpy_init_pid = None

def _periodic(count: int, every: int) -> bool:
    """True every `every`-th count; an interval <= 0 disables the event."""
    return every > 0 and count % every == 0


def _ensure_rclpy_for_this_process():
    """Ensure rclpy is properly initialized for the CURRENT process."""
    global _rclpy_init_pid
    current_pid = os.getpid()
    
    if _rclpy_init_pid == current_pid and rclpy.ok():
        return
    
    # Either never initialized, or initialized in a parent/different process
    if rclpy.ok():
        # Stale context inherited from fork — tear it down
        print(f"[rclpy] Stale context detected (init_pid={_rclpy_init_pid}, current={current_pid}). Reinitializing...")
        try:
            rclpy.shutdown()
        except Exception:
            pass
    
    rclpy.init()
    _rclpy_init_pid = current_pid
    print(f"[rclpy] Initialized for PID {current_pid}")


DEFAULT_SPAWN_POINTS = {
    '2022_april_open': [
        [-0.55, -3.06, 0.05, -0.52],
    ],
    '2022_march_open': [
        [-2.42, -5.89, 0.05, -0.10],
    ],
    '2022_october_open': [
        [-7.24, 0.11, 0.05, 2.60],
    ],
    'procedural_track': None,  # Will be loaded dynamically
}


def load_spawn_info_for_world(world_name: str) -> Optional[list]:
    """
    Load spawn point from a world's spawn_info.txt file.
    Works for any map that provides a spawn_info.txt.
    
    Searches in order:
      1. Installed package share: install/.../models/{world_name}/spawn_info.txt
      2. Source tree: src/deepracer_simulation/models/{world_name}/spawn_info.txt
    
    Returns list of [[x, y, z, yaw]] or None if not found.
    """
    import os
    
    # Try installed package first
    try:
        from ament_index_python.packages import get_package_share_directory
        pkg_share = get_package_share_directory('deepracer_simulation')
        candidate = os.path.join(pkg_share, 'models', world_name, 'spawn_info.txt')
        if os.path.exists(candidate):
            return _parse_spawn_info(candidate, world_name)
    except Exception:
        pass
    
    # Fallback to source tree
    candidate = os.path.join(str(PKG_SRC_DIR), "models", world_name, "spawn_info.txt")
    if os.path.exists(candidate):
        return _parse_spawn_info(candidate, world_name)
    
    return None


def _parse_spawn_info(spawn_file: str, world_name: str) -> Optional[list]:
    """Parse a spawn_info.txt file and return [[x, y, z, yaw]]."""
    try:
        spawn_data = {}
        with open(spawn_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    spawn_data[key.strip()] = value.strip()
        
        x = float(spawn_data.get('x', 0))
        y = float(spawn_data.get('y', 0))
        z = float(spawn_data.get('z', 0.05))
        yaw = float(spawn_data.get('yaw', 0))
        print(f"[SpawnInfo] Loaded for '{world_name}': x={x:.2f}, y={y:.2f}, z={z}, yaw={yaw:.3f}")
        return [[x, y, z, yaw]]
    except (ValueError, KeyError) as e:
        print(f"[Warning] Error parsing spawn_info.txt for '{world_name}': {e}")
        return None


class EnvConfig:
    """
    Centralized configuration for the environment.

    Domain randomization is disabled by default; enable it explicitly
    (--domain-rand).
    """
    def __init__(
        self,
        # Episode settings
        max_steps: int = 10000,
        action_repeat: int = 2,
        
        # Spawn settings
        random_spawn: bool = False,
        num_spawn_points: int = 30,
        bidirectional: bool = False,
        
        # Feature flags (domain randomization disabled by default)
        domain_randomization: bool = False,
        lap_based_termination: bool = True,

        # Reward mode:
        # - modern: shaped reward from utils.calculate_reward() (DreamerV3 runs)
        # - legacy_ppo: stateful reward of the ROS1 reference PPO implementation
        reward_mode: str = "modern",
        
        # Feature configurations
        domain_rand_config: DomainRandomizerConfig = None,
        lap_tracker_config: LapTrackerConfig = None,
        progress_tracker_config: ProgressTrackerConfig = None,
        reward_config: RewardConfig = None,
        
        # Throttle settings
        max_throttle: float = 4.0,
        # Lower bound of the raw throttle action. A value > 0 rules out the
        # standstill exploit and avoids the SB3 Gaussian dead zone, where a policy
        # with a negative mean collapses to zero throttle without gradient signal.
        min_throttle: float = 0.0,

        # Steering command semantics:
        # 'yaw_rate' (default): action[0] is published as Twist.angular.z, which
        #   the AckermannSteering plugin treats as a yaw-rate set-point. Used by
        #   the DreamerV3 runs.
        # 'angle': action[0] is a normalized steering angle, converted to
        #   angular.z by inverse Ackermann (see _send_action). Used by the PPO
        #   baseline.
        steering_mode: str = 'yaw_rate',
        wheel_base: float = 0.32,
        max_steering_angle: float = 0.785,

        # Periodic per-step debug print (0 = disabled). Emits one [StepDebug] line every
        # `debug_step_log_freq` *internal* steps with full action / reward-component
        # breakdown.
        debug_step_log_freq: int = 0,

        # Reset-quality tolerances. The defaults are lenient (DreamerV3 runs); PPO
        # training tightens them because a model-free CNN policy cannot cope with
        # a start pose that varies by up to 20 degrees / 0.5 m between episodes.
        reset_max_yaw_err_rad: float = 0.349,   # 20°
        reset_max_dist_err_m: float = 0.5,      # m
        reset_max_vel_mag: float = 1.0,         # m/s
        reset_max_z_err_m: float = 0.3,         # m
        reset_max_attempts: int = 5,

        # Camera observation size after the in-callback resize: (64, 64) for
        # DreamerV3; the PPO baseline uses (120, 160), the observation shape of the
        # ROS1 reference implementation.
        image_height: int = 64,
        image_width: int = 64,

        # Diagnostics (both disabled by default).
        # trajectory_log_dir: if set, write a CSV of the (x, y) positions of every
        #   trajectory_log_every-th episode, in the format of the ROS1 reference
        #   implementation; shows where the agent crashes.
        # rtf_probe_every: if > 0, report the wall-clock step rate and distance
        #   travelled every N agent steps, to detect a simulation that cannot keep
        #   up with the agent.
        trajectory_log_dir: Optional[str] = None,
        trajectory_log_every: int = 5,
        rtf_probe_every: int = 0,

        # Throttle scaling. The ROS1 reference implementation mapped action[1] / 0.1
        # to wheel rad/s, whereas the AckermannSteering plugin computes wheel speed
        # as linear.x / wheel_radius (0.03 m), i.e. 3.3x faster for the same action.
        # linear.x = action[1] * throttle_scale, so 0.3 reproduces the reference
        # car-speed range (PPO baseline). Default 1.0 (DreamerV3).
        throttle_scale: float = 1.0,

        # Image diagnostics (no effect on training).
        # image_dump_dir: if set, save the resized observation to
        #   <dir>/img_step{N}.png every image_dump_every internal steps.
        # image_stats_every: if > 0, print [ImgStats] (mean/std/min/max of the
        #   observation) every N internal steps. A mean near 0 or 255 with std near
        #   0 indicates a dead camera.
        image_dump_dir: Optional[str] = None,
        image_dump_every: int = 500,
        image_stats_every: int = 0,

        # Uniform reward scale (default 1.0). Multiplies the total per-step reward,
        # including bonuses and penalties: the optimal policy is unchanged, but value
        # targets shrink. The PPO baseline uses 0.1 because, with raw legacy_ppo
        # returns of 200-1000, the value loss dominated the policy loss.
        reward_scale: float = 1.0,

        # Movement gate (default 0 = disabled). Scales the per-step positive reward
        # by clip(speed / threshold, 0, 1), removing the "stand still and collect
        # centre-line reward" local optimum: a stationary car then only receives the
        # stuck termination penalty (-2.5 after 250 steps). The waypoint completion
        # bonus is not gated.
        ppo_movement_threshold: float = 0.0,

        # If True, step() unpauses physics, applies the action, sleeps step_duration
        # and pauses again (the step semantics of the ROS1 reference
        # implementation), so physics does not advance during policy inference or
        # updates. Requires the /sim_control service bridge; without it this is a
        # no-op. Default False (DreamerV3 runs).
        pause_physics_per_step: bool = False,

        # If True, step() uses the current camera frame instead of waiting for a
        # fresh one after the action (as the ROS1 reference implementation did),
        # which keeps the simulated time per step fixed when the camera rate is at
        # or below the step rate. If False (default),
        # _wait_for_observation_after_action blocks up to 100 ms for a new frame.
        skip_frame_wait_after_action: bool = False,

        # Camera resize method: "nearest" (default, DreamerV3) or "bilinear", a
        # pure-numpy equivalent of cv2.resize's default INTER_LINEAR used by the PPO
        # baseline. cv2 is not used because it conflicts with the conda
        # environment's libspatialite/libgeos libraries.
        image_resize_method: str = "nearest",

        # Maximum realistic linear speed (m/s). If > 0, /odom readings above it are
        # dropped to filter the velocity spike that Harmonic's OdometryPublisher
        # reports right after a set_pose teleport (see _callback_odom).
        # Default 0 (disabled).
        max_realistic_speed_mps: float = 0.0,

        # Actuator pathway. "twist" (default): publish geometry_msgs/Twist on
        # /cmd_vel and let the AckermannSteering plugin drive the wheels.
        # "joint_pid" (experimental): publish six std_msgs/Float64 set-points to
        # per-joint controllers, mirroring the ROS1 reference controller setup;
        # requires launching with ppo_joint_actuators:=true so the URDF replaces
        # the AckermannSteering plugin with joint controllers.
        actuator_mode: str = "twist",

        # Exponential moving-average action smoothing:
        #   smoothed_t = (1 - alpha) * smoothed_{t-1} + alpha * raw_action_t
        # alpha = 1.0 (default) disables smoothing. alpha < 1 reduces abrupt
        # set-point jumps; 0.3-0.5 roughly matches an RC servo's response time.
        # The filter state is reset to (0, 0) at every reset().
        action_smoothing_alpha: float = 1.0,

        # Timing
        step_duration: float = 0.05,  # seconds per action-repeat sub-step
    ):
        self.max_steps = max_steps
        self.action_repeat = action_repeat
        self.random_spawn = random_spawn
        self.num_spawn_points = num_spawn_points
        self.bidirectional = bidirectional
        self.domain_randomization = domain_randomization
        self.lap_based_termination = lap_based_termination

        if reward_mode not in ("modern", "legacy_ppo"):
            raise ValueError(
                f"Invalid reward_mode='{reward_mode}'. Must be 'modern' or 'legacy_ppo'."
            )
        self.reward_mode = reward_mode
        
        # The domain_randomization flag overrides the enabled field of a passed config.
        if domain_rand_config is not None:
            self.domain_rand_config = domain_rand_config
            self.domain_rand_config.enabled = domain_randomization
        else:
            self.domain_rand_config = DomainRandomizerConfig(enabled=domain_randomization)
        
        self.lap_tracker_config = lap_tracker_config or LapTrackerConfig()
        self.progress_tracker_config = progress_tracker_config or ProgressTrackerConfig()
        self.reward_config = reward_config or RewardConfig()
        self.max_throttle = max_throttle
        self.min_throttle = min_throttle
        if min_throttle < 0.0 or min_throttle >= max_throttle:
            raise ValueError(
                f"min_throttle={min_throttle} must be in [0, max_throttle={max_throttle})"
            )

        if steering_mode not in ('yaw_rate', 'angle'):
            raise ValueError(
                f"steering_mode={steering_mode!r} must be 'yaw_rate' or 'angle'."
            )
        self.steering_mode = steering_mode
        self.wheel_base = float(wheel_base)
        self.max_steering_angle = float(max_steering_angle)
        self.debug_step_log_freq = int(debug_step_log_freq)

        self.reset_max_yaw_err_rad = float(reset_max_yaw_err_rad)
        self.reset_max_dist_err_m = float(reset_max_dist_err_m)
        self.reset_max_vel_mag = float(reset_max_vel_mag)
        self.reset_max_z_err_m = float(reset_max_z_err_m)
        self.reset_max_attempts = int(reset_max_attempts)

        self.image_height = int(image_height)
        self.image_width = int(image_width)

        self.trajectory_log_dir = trajectory_log_dir
        self.trajectory_log_every = int(trajectory_log_every)
        self.rtf_probe_every = int(rtf_probe_every)

        self.throttle_scale = float(throttle_scale)
        if self.throttle_scale <= 0.0:
            raise ValueError(f"throttle_scale must be > 0, got {self.throttle_scale}")

        self.image_dump_dir = image_dump_dir
        self.image_dump_every = int(image_dump_every)
        self.image_stats_every = int(image_stats_every)

        self.reward_scale = float(reward_scale)
        if self.reward_scale <= 0.0:
            raise ValueError(f"reward_scale must be > 0, got {self.reward_scale}")

        self.ppo_movement_threshold = float(ppo_movement_threshold)

        self.pause_physics_per_step = bool(pause_physics_per_step)

        self.skip_frame_wait_after_action = bool(skip_frame_wait_after_action)

        if image_resize_method not in ("nearest", "bilinear"):
            raise ValueError(
                f"image_resize_method={image_resize_method!r} must be "
                "'nearest' or 'bilinear'."
            )
        self.image_resize_method = image_resize_method

        self.max_realistic_speed_mps = float(max_realistic_speed_mps)
        if self.max_realistic_speed_mps < 0:
            raise ValueError(
                f"max_realistic_speed_mps must be >= 0, got {self.max_realistic_speed_mps}"
            )

        if actuator_mode not in ("twist", "joint_pid"):
            raise ValueError(
                f"actuator_mode={actuator_mode!r} must be 'twist' or 'joint_pid'."
            )
        self.actuator_mode = actuator_mode

        if not (0.0 < action_smoothing_alpha <= 1.0):
            raise ValueError(
                f"action_smoothing_alpha={action_smoothing_alpha} must be in (0, 1]."
            )
        self.action_smoothing_alpha = float(action_smoothing_alpha)

        self.step_duration = step_duration
    
    @classmethod
    def training(cls) -> 'EnvConfig':
        """Standard training configuration (no domain randomization)."""
        return cls(
            max_steps=10000,
            action_repeat=2,
            random_spawn=False,
            domain_randomization=False,
            lap_based_termination=True,
            domain_rand_config=DomainRandomizerConfig(enabled=False),
            lap_tracker_config=LapTrackerConfig(
                enabled=True,
                max_laps=3,
                lap_completion_bonus=0.0,
            ),
        )
    
    @classmethod
    def training_random_spawn(cls) -> 'EnvConfig':
        """Training configuration with random spawn (no domain randomization)."""
        return cls(
            max_steps=10000,
            action_repeat=2,
            random_spawn=True,
            num_spawn_points=30,
            bidirectional=True,
            domain_randomization=False,
            lap_based_termination=False,
            domain_rand_config=DomainRandomizerConfig(enabled=False),
            progress_tracker_config=ProgressTrackerConfig(
                enabled=True,
                target_progress=1500,
                progress_bonus=0.1,
                completion_bonus=0.0,
            ),
        )
    
    @classmethod
    def evaluation(cls) -> 'EnvConfig':
        """Evaluation configuration (no randomization)."""
        return cls(
            max_steps=10000,
            action_repeat=2,
            random_spawn=False,
            domain_randomization=False,
            lap_based_termination=True,
            domain_rand_config=DomainRandomizerConfig(enabled=False),
            lap_tracker_config=LapTrackerConfig(
                enabled=True,
                max_laps=3,
                lap_completion_bonus=0.0,
            ),
        )


class DeepRacerEnv(gym.Env):
    """
    DeepRacer Gymnasium environment.

    Observations are downsampled RGB camera frames; actions are
    [steering, throttle] commands sent to Gazebo through ROS 2.
    """
    
    metadata = {'render_modes': ['rgb_array']}
    
    def __init__(
        self,
        waypoints: np.ndarray,
        thickness: float,
        track_length: float,
        world_name: str = '2022_april_open',
        config: EnvConfig = None,
        spawn_index: int = 0,
    ):
        super().__init__()
        
        self.config = config or EnvConfig.training()
        self.world_name = world_name
        
        _ensure_rclpy_for_this_process()
        self.node = rclpy.create_node('deepracer_env')
        
        # Camera frame synchronization (frame-counter based).
        self._image_lock = threading.Lock()
        self._frame_counter = 0
        self._image_timestamp = 0.0

        self._start_ros_spinner()
        self._setup_ros_communication()

        # Fast pause/unpause via the bridged /sim_control service
        # (/world/racecar_world/control): ~1-3 ms per call with an rclpy client vs
        # ~280 ms for a `gz service` subprocess. If the bridge is unreachable,
        # _has_fast_pause is False and pause_physics_per_step has no effect.
        self._sim_control_client = self.node.create_client(
            ControlWorld, '/sim_control')
        self._has_fast_pause = False
        if self.config.pause_physics_per_step:
            print("[DeepRacerEnv] Waiting for /sim_control service (up to 5s)...")
            if self._sim_control_client.wait_for_service(timeout_sec=5.0):
                self._has_fast_pause = True
                print("[DeepRacerEnv] ✅ Fast pause/unpause via /sim_control enabled")
            else:
                print("[DeepRacerEnv] ⚠ /sim_control not available — "
                      "pause_physics_per_step DISABLED (bridge not configured?)")
        
        # Initialize state variables
        self.image = np.zeros((self.config.image_height, self.config.image_width, 3),
                              dtype=np.uint8)
        self.model_position = np.zeros(3)
        self.current_velocity = np.zeros(3)
        self.current_yaw_rate = 0.0
        self.current_yaw = 0.0
        self.odom_yaw = 0.0
        self.prev_closest_idx = 0
        self._prev_steering = 0.0

        # Legacy PPO reward state (ROS1 compatibility mode)
        self.legacy_prev_waypoint = 0
        self.legacy_num_waypoints = 0
        self.legacy_stuck_steps = 0
        self.legacy_prev_pos = np.zeros(2, dtype=np.float32)
        self.legacy_bonus_awarded = False

        # Per-episode action/speed aggregates, written into the terminal step's
        # info dict so a Monitor wrapper with info_keywords can log one diagnostic
        # row per episode.
        self._ep_action_steps = 0
        self._ep_steer_sum = 0.0
        self._ep_steer_abs_sum = 0.0
        self._ep_steer_sat = 0
        self._ep_throttle_sum = 0.0
        self._ep_speed_sum = 0.0

        # EMA action-smoothing state (steering, throttle), reset to (0, 0) at every
        # reset(). Unused when action_smoothing_alpha is 1.
        self._smoothed_steering = 0.0
        self._smoothed_throttle = 0.0

        # Diagnostic state for the steering-mode debug prints.
        self._last_effective_steering_rad = float('nan')
        self._last_commanded_angular_z = 0.0
        self._last_reward_components = {}

        # Per-episode trajectory buffer for CSV dump (ROS1 reference format).
        self._traj_episode_counter = 0
        self._traj_current_buffer = []  # list of (x, y) tuples for current ep
        self._traj_log_dir = self.config.trajectory_log_dir
        if self._traj_log_dir:
            os.makedirs(self._traj_log_dir, exist_ok=True)
            print(f"[Traj] Writing per-episode trajectory CSVs to {self._traj_log_dir} "
                  f"every {self.config.trajectory_log_every} episodes "
                  f"(JJv03 trajectory_ep*.csv format)", flush=True)

        # RTF (real-time-factor) probe state. We sample wall time on every agent
        # step and report the mean rate every `rtf_probe_every` agent steps.
        self._rtf_step_counter = 0
        self._rtf_window_t0 = None
        self._rtf_window_steps = 0
        # We also track displacement per agent step to detect "physics-too-slow"
        # without needing /clock subscription.
        self._rtf_pos_at_window_start = None

        # Legacy PPO reward constants (ROS1-style)
        self.legacy_weight_center = 1.5
        self.legacy_weight_orient = 1.0
        self.legacy_weight_prox = 2.5
        self.legacy_wrong_dir_threshold = 0.3
        self.legacy_stuck_limit = 250
        self.legacy_max_step = 0.045
        self.legacy_penalty = -2.5
        
        # Store track information
        self.waypoints_original = np.array(waypoints)[:, :2]
        self.waypoints = self.waypoints_original.copy()
        
        # Compute average waypoint spacing for distance-normalized calculations
        if len(self.waypoints) > 1:
            diffs = np.diff(self.waypoints, axis=0)
            self.waypoint_spacing = float(np.mean(np.linalg.norm(diffs, axis=1)))
        else:
            self.waypoint_spacing = 0.05
        print(f"[DeepRacerEnv] Waypoint spacing: {self.waypoint_spacing:.4f}m ({len(self.waypoints)} points)")
        print(
            f"[DeepRacerEnv] Waypoint debug: world={world_name} "
            f"count={len(self.waypoints)} spacing={self.waypoint_spacing:.4f} "
            f"first={self.waypoints[0]} second={self.waypoints[1]}"
        )
        
        self.thickness = thickness
        self.track_length = track_length
        self.kd_tree = KDTree(self.waypoints)
        
        # Track direction state
        self.track_reversed = False
        
        # Episode tracking
        self.steps = 0           # PER-EPISODE step counter; reset on every reset().
        self._total_env_steps = 0  # CUMULATIVE step counter across all episodes;
                                   # used by periodic diagnostics so they actually fire
                                   # when episodes are short.
        self.prevPos = None
        self.last_action = np.zeros(2)
        self._prev_steering = 0.0
        # Action space: [steering, throttle]. A throttle lower bound > 0
        # (EnvConfig.min_throttle) rules out the standstill exploit at env level.
        self.action_space = spaces.Box(
            low=np.array([-1.0, self.config.min_throttle], dtype=np.float32),
            high=np.array([1.0, self.config.max_throttle], dtype=np.float32),
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(self.config.image_height, self.config.image_width, 3),
            dtype=np.uint8,
        )
        
        # Setup spawn points
        self._setup_spawn_points()
        
        # Set initial spawn
        self.spawn_index = min(spawn_index, len(self.spawn_points) - 1)
        self._set_spawn(self.spawn_index)
        
        # Domain randomizer initialization
        self.domain_randomizer = None
        if self.config.domain_randomization and self.config.domain_rand_config.enabled:
            self.domain_randomizer = DomainRandomizer(self.config.domain_rand_config)
            print(f"[DeepRacerEnv] Domain randomization: ✅ ENABLED")
        else:
            print(f"[DeepRacerEnv] Domain randomization: ❌ DISABLED")
        
        # Initialize appropriate tracker
        self.lap_tracker = None
        self.progress_tracker = None
        
        if self.config.random_spawn:
            self.progress_tracker = ProgressTracker(
                self.waypoints,
                self.kd_tree,
                self.config.progress_tracker_config
            )
            print(f"[DeepRacerEnv] Progress tracking ENABLED (target: {self.config.progress_tracker_config.target_progress})")
        elif self.config.lap_based_termination:
            self.lap_tracker = LapTracker(
                self.waypoints,
                self.kd_tree,
                self.config.lap_tracker_config
            )
            print(f"[DeepRacerEnv] Lap tracking ENABLED (max_laps: {self.config.lap_tracker_config.max_laps})")
        
        print(f"[DeepRacerEnv] Initialized: world='{world_name}', waypoints={len(self.waypoints)}, pid={os.getpid()}")
        print(f"[DeepRacerEnv] Random spawn: {'✅' if self.config.random_spawn else '❌'}, "
              f"Spawn points: {len(self.spawn_points)}")
        # DDS warm-up: in a subprocess worker (portal.Process), DDS discovery needs
        # time to connect to ros_gz_bridge. If reset() paused physics before the
        # first frame arrived, no frame would ever arrive, so wait (up to 30 s) for
        # the first camera frame here.
        print(f"[DeepRacerEnv] Waiting for first camera frame (DDS warmup)...")
        warmup_start = time.time()
        warmup_timeout = 30.0
        while self._frame_counter == 0:
            elapsed = time.time() - warmup_start
            if elapsed > warmup_timeout:
                print(f"[DeepRacerEnv] ⚠️  WARNING: No camera frame after {warmup_timeout:.0f}s!")
                print(f"[DeepRacerEnv]   rclpy.ok()={rclpy.ok()}, node={self.node.get_name()}")
                print(f"[DeepRacerEnv]   Subscriptions: {[s.topic_name for s in self.node.subscriptions]}")
                print(f"[DeepRacerEnv]   This likely means:")
                print(f"[DeepRacerEnv]     - Gazebo is not running (check 'gz topic -l')")
                print(f"[DeepRacerEnv]     - ros_gz_bridge is down (check 'ros2 topic list')")
                print(f"[DeepRacerEnv]     - DDS cannot discover peers (check ROS_DOMAIN_ID)")
                print(f"[DeepRacerEnv]   Continuing anyway — reset() will use black frames.")
                break
            if int(elapsed) > 0 and int(elapsed) % 5 == 0 and int(elapsed * 20) % 20 == 0:
                print(f"[DeepRacerEnv]   Still waiting... {elapsed:.0f}s elapsed, frames={self._frame_counter}")
            time.sleep(0.05)
        
        if self._frame_counter > 0:
            warmup_elapsed = time.time() - warmup_start
            print(f"[DeepRacerEnv] ✅ First frame received after {warmup_elapsed:.1f}s (frames={self._frame_counter})")
    
    def _start_ros_spinner(self):
        def spin_node():
            try:
                rclpy.spin(self.node)
            except Exception:
                pass
        
        self.spin_thread = threading.Thread(target=spin_node, daemon=True)
        self.spin_thread.start()
    
    def _setup_ros_communication(self):
        # Twist publisher is always created; in joint_pid mode it remains
        # unused (a zero Twist published once on reset by _emergency_stop
        # is harmless because the plugin isn't subscribed).
        self.cmd_publisher = self.node.create_publisher(Twist, '/cmd_vel', 10)

        # Joint-level publishers, only when actuator_mode='joint_pid'.
        # Topic names match the URDF plugin <topic> entries.
        self.wheel_pubs = None
        self.steering_pubs = None
        if self.config.actuator_mode == "joint_pid":
            self.wheel_pubs = {
                'left_rear':   self.node.create_publisher(
                    Float64, '/racecar/left_rear_wheel/cmd_vel', 10),
                'right_rear':  self.node.create_publisher(
                    Float64, '/racecar/right_rear_wheel/cmd_vel', 10),
                'left_front':  self.node.create_publisher(
                    Float64, '/racecar/left_front_wheel/cmd_vel', 10),
                'right_front': self.node.create_publisher(
                    Float64, '/racecar/right_front_wheel/cmd_vel', 10),
            }
            self.steering_pubs = {
                'left':  self.node.create_publisher(
                    Float64, '/racecar/left_steering_hinge/cmd_pos', 10),
                'right': self.node.create_publisher(
                    Float64, '/racecar/right_steering_hinge/cmd_pos', 10),
            }
            print("[DeepRacerEnv] actuator_mode=joint_pid → publishing 6 "
                  "joint setpoints per step (4 wheel cmd_vel + 2 steering cmd_pos).")

        self.node.create_subscription(
            sensor_image, '/camera/image_raw',
            self._callback_image, qos_profile_sensor_data
        )
        self.node.create_subscription(
            PoseArray, '/ground_truth_poses',
            self._callback_pose, qos_profile_sensor_data
        )
        self.node.create_subscription(
            Odometry, '/odom',
            self._callback_odom, qos_profile_sensor_data
        )
    
    def _setup_spawn_points(self):
        """Setup spawn points based on configuration."""
        if self.config.random_spawn:
            self.spawn_points = generate_waypoint_spawns(
                self.waypoints_original,
                num_spawns=self.config.num_spawn_points,
                bidirectional=self.config.bidirectional
            )
        else:
            # Prefer the map's spawn_info.txt (generated maps).
            spawn_from_file = load_spawn_info_for_world(self.world_name)
            if spawn_from_file is not None:
                self.spawn_points = spawn_from_file
            else:
                # Fallback to hardcoded dict
                self.spawn_points = DEFAULT_SPAWN_POINTS.get(
                    self.world_name, [[0.0, 0.0, 0.05, 0.0]]
                )
    
    def _set_spawn(self, index: int):
        """Set spawn position and update track direction if needed."""
        spawn = self.spawn_points[index]
        self.initial_x = spawn[0]
        self.initial_y = spawn[1]
        self.initial_z = spawn[2]
        self.initial_yaw = spawn[3]
        
        is_reversed = len(spawn) > 4 and spawn[4]
        
        if is_reversed != self.track_reversed:
            self.track_reversed = is_reversed
            if is_reversed:
                self.waypoints = self.waypoints_original[::-1].copy()
            else:
                self.waypoints = self.waypoints_original.copy()
            self.kd_tree = KDTree(self.waypoints)
            
            if self.progress_tracker:
                self.progress_tracker.update_waypoints(self.waypoints, self.kd_tree)
            if self.lap_tracker:
                self.lap_tracker.waypoints = self.waypoints
                self.lap_tracker.kd_tree = self.kd_tree
    

    def reset(self, seed=None, options=None):
        """
        Reset environment with robust physics settling, z-validation,
        and frame-counted camera handshake.
        """
        # Flush the trajectory of the episode that just ended (before self.steps is cleared).
        if self._traj_log_dir is not None and len(self._traj_current_buffer) > 0:
            # Episode counter increments on every reset; we sample-write every Nth.
            self._traj_episode_counter += 1
            every = self.config.trajectory_log_every
            if (_periodic(self._traj_episode_counter, every)
                    or (every > 0 and self._traj_episode_counter == 1)):
                fname = os.path.join(
                    self._traj_log_dir,
                    f"trajectory_ep{self._traj_episode_counter}.csv",
                )
                try:
                    with open(fname, 'w') as fh:
                        fh.write("x,y\n")
                        for (xx, yy) in self._traj_current_buffer:
                            fh.write(f"{xx},{yy}\n")
                    print(f"[Traj] Wrote {len(self._traj_current_buffer)} pts to "
                          f"{os.path.basename(fname)}", flush=True)
                except Exception as e:
                    print(f"[Traj] WARNING: failed to write {fname}: {e}", flush=True)
            self._traj_current_buffer = []

        super().reset(seed=seed)
        self.steps = 0
        reset_start = time.time()

        # If step() left physics paused (pause_physics_per_step), unpause it so the
        # braking commands below take effect.
        if self.config.pause_physics_per_step and self._has_fast_pause:
            self._set_paused_fast(False)

        if self.config.random_spawn:
            self.spawn_index = np.random.randint(len(self.spawn_points))
            self._set_spawn(self.spawn_index)

        print(f"[Reset] Starting reset (spawn={self.spawn_index}, "
              f"pos=({self.initial_x:.1f},{self.initial_y:.1f}), "
              f"PID={os.getpid()})", flush=True)
        
        # Phase 1: stop the car. set_pose does not reset velocity, so residual
        # motion must be braked out before teleporting (see _brake_until_stopped).
        self._emergency_stop()
        # joint_pid brakes only through the per-joint PIDs and must also bleed off
        # residual yaw rate, so it gets a longer budget than twist (1.5 s).
        self._brake_until_stopped(
            timeout_s=3.0 if self.config.actuator_mode == "joint_pid" else 1.5,
            max_speed=0.05,
        )
        if not self._pause_physics():
            print("[Reset] ⚠ pause_physics timed out, retrying...", flush=True)
            self._pause_physics()
        time.sleep(0.05)
        
        # Phase 2: teleport and verify. After unpausing, wait until the
        # PosePublisher -> bridge -> callback chain has delivered the new pose.
        max_attempts = self.config.reset_max_attempts
        reset_success = False

        for attempt in range(max_attempts):
            if not self._teleport_robot(
                self.initial_x, self.initial_y,
                self.initial_z, self.initial_yaw
            ):
                print(f"[Reset] ⚠ teleport timed out on attempt {attempt+1}", flush=True)
            time.sleep(0.05)
            
            self._unpause_physics()
            
            # The PosePublisher only fires after a physics step completes, so allow
            # time for: physics step -> PosePublisher -> ros_gz_bridge -> DDS -> rclpy.
            target_pos = np.array([self.initial_x, self.initial_y])
            pose_wait_start = time.time()
            pose_wait_timeout = 2.0  # seconds
            
            while time.time() - pose_wait_start < pose_wait_timeout:
                self._send_action(0.0, 0.0)
                time.sleep(0.02)
                current_pos = self.model_position[:2]
                dist_error = np.linalg.norm(current_pos - target_pos)
                if dist_error < 0.5:
                    break
            
            # Final check
            current_pos = self.model_position[:2]
            dist_error = np.linalg.norm(current_pos - target_pos)
            velocity_mag = np.linalg.norm(self.current_velocity)
            z_error = abs(self.model_position[2] - self.initial_z)

            yaw_error = abs(math.atan2(
                math.sin(self.current_yaw - self.initial_yaw),
                math.cos(self.current_yaw - self.initial_yaw),
            ))

            if (dist_error < self.config.reset_max_dist_err_m
                    and velocity_mag < self.config.reset_max_vel_mag
                    and z_error < self.config.reset_max_z_err_m
                    and yaw_error < self.config.reset_max_yaw_err_rad):
                reset_success = True
                break

            if attempt < max_attempts - 1:
                print(
                    f"[Reset] ⚠ Attempt {attempt+1}: "
                    f"dist={dist_error:.2f}, vel={velocity_mag:.2f}, "
                    f"z_err={z_error:.2f}, "
                    f"pose_yaw_deg={math.degrees(self.current_yaw):.2f}, "
                    f"odom_yaw_deg={math.degrees(self.odom_yaw):.2f}, "
                    f"target_yaw_deg={math.degrees(self.initial_yaw):.2f}, "
                    f"yaw_err_deg={math.degrees(yaw_error):.2f}",
                    flush=True,
                )
                self._pause_physics()
                self._emergency_stop()
                time.sleep(0.05)
        
        if not reset_success:
            print(
                f"[Reset] ⚠ Teleport not verified after {max_attempts} attempts "
                f"(dist={dist_error:.2f}, vel={velocity_mag:.2f}, z_err={z_error:.2f}, "
                f"pose_yaw_deg={math.degrees(self.current_yaw):.2f}, "
                f"odom_yaw_deg={math.degrees(self.odom_yaw):.2f}, "
                f"target_yaw_deg={math.degrees(self.initial_yaw):.2f}, "
                f"yaw_err_deg={math.degrees(yaw_error):.2f})",
                flush=True,
            )
            self._unpause_physics()
        
        # Phase 3: physics settling.
        self._unpause_physics()

        settling_steps = 20
        for _ in range(settling_steps):
            self._send_action(0.0, 0.0)
            time.sleep(0.02)

        # joint_pid actuators do not brake the chassis internally and set_pose
        # preserves body twist, so residual crash motion can make the car drift
        # during settling. Wait until it is at rest (linear and angular) and
        # re-teleport from rest if the settled pose left the tolerance envelope.
        if self.config.actuator_mode == "joint_pid":
            settle_deadline = time.time() + 2.0
            while time.time() < settle_deadline:
                self._send_action(0.0, 0.0)
                time.sleep(0.02)
                speed = float(np.linalg.norm(self.current_velocity[:2]))
                if speed < 0.02 and abs(self.current_yaw_rate) < 0.05:
                    break

            for corr_attempt in range(2):
                yaw_err = abs(math.atan2(
                    math.sin(self.current_yaw - self.initial_yaw),
                    math.cos(self.current_yaw - self.initial_yaw),
                ))
                dist_err = float(np.linalg.norm(
                    self.model_position[:2]
                    - np.array([self.initial_x, self.initial_y])))
                if (yaw_err < self.config.reset_max_yaw_err_rad
                        and dist_err < self.config.reset_max_dist_err_m):
                    break
                print(f"[Reset] joint_pid pose drifted during settling "
                      f"(yaw_err={math.degrees(yaw_err):.1f}°, "
                      f"dist={dist_err:.2f}m) — corrective teleport "
                      f"{corr_attempt + 1}/2", flush=True)
                self._pause_physics()
                self._teleport_robot(self.initial_x, self.initial_y,
                                     self.initial_z, self.initial_yaw)
                time.sleep(0.05)
                self._unpause_physics()
                for _ in range(15):
                    self._send_action(0.0, 0.0)
                    time.sleep(0.02)

        time.sleep(0.15)
        
        # Phase 3b: z sanity check (catches under-map or in-air spawns).
        cur_z = self.model_position[2]
        if cur_z < -0.1 or cur_z > 0.5:
            print(f"[Reset] ⚠ Bad z={cur_z:.3f} after settling — force re-teleport", flush=True)
            self._pause_physics()
            time.sleep(0.1)
            self._teleport_robot(
                self.initial_x, self.initial_y,
                self.initial_z, self.initial_yaw
            )
            time.sleep(0.1)
            self._unpause_physics()
            for _ in range(30):
                self._send_action(0.0, 0.0)
                time.sleep(0.02)
            time.sleep(0.2)
        
        # Phase 4: camera handshake (frame-counter based).
        frame_before = self._frame_counter
        target_frame = frame_before + 1
        
        handshake_timeout = 15.0
        handshake_start = time.time()
        
        while self._frame_counter < target_frame:
            elapsed = time.time() - handshake_start
            if elapsed > handshake_timeout:
                print(
                    f"[DeepRacerEnv] ⚠️  Camera handshake timeout after {handshake_timeout:.0f}s.\n"
                    f"  Frames before={frame_before}, current={self._frame_counter}, PID={os.getpid()}\n"
                    f"  Continuing with current image (may be stale).\n"
                    f"  Debug: 'ros2 topic hz /camera/image_raw', 'gz topic -l'",
                    flush=True,
                )
                break
            time.sleep(0.05)
        
        handshake_elapsed = time.time() - handshake_start
        if self._frame_counter >= target_frame and handshake_elapsed > 2.0:
            print(f"[Reset] Camera handshake took {handshake_elapsed:.1f}s "
                  f"(frames {frame_before}→{self._frame_counter})", flush=True)
        
        # Phase 5: flush stale frames.
        self._flush_stale_frames(num_frames=3)
        
        # Phase 6: initialize episode state.
        self.prevPos = self.model_position[:2].copy()
        self.last_action = np.zeros(2)
        # Reset the EMA action filter so a new episode starts with zero
        # commanded setpoints regardless of what the previous episode ended on.
        self._smoothed_steering = 0.0
        self._smoothed_throttle = 0.0
        # Per-episode diagnostic aggregates.
        self._ep_action_steps = 0
        self._ep_steer_sum = 0.0
        self._ep_steer_abs_sum = 0.0
        self._ep_steer_sat = 0
        self._ep_throttle_sum = 0.0
        self._ep_speed_sum = 0.0
        _, self.prev_closest_idx = self.kd_tree.query(self.prevPos)

        if self.config.reward_mode == "legacy_ppo":
            self._reset_legacy_ppo_state(self.prevPos)
            print(
                f"[ResetDebug] reward_mode=legacy_ppo "
                f"spawn_wp={self.prev_closest_idx} "
                f"spawn=({self.prevPos[0]:.3f},{self.prevPos[1]:.3f}) "
                f"pose_yaw_deg={math.degrees(self.current_yaw):.2f} "
                f"odom_yaw_deg={math.degrees(self.odom_yaw):.2f}",
                flush=True,
            )

        if self.progress_tracker:
            self.progress_tracker.reset(self.prevPos)
        elif self.lap_tracker:
            self.lap_tracker.reset(self.prevPos)
        
        obs = self._get_observation()
        
        reset_elapsed = time.time() - reset_start
        yaw_error = abs(math.atan2(
            math.sin(self.current_yaw - self.initial_yaw),
            math.cos(self.current_yaw - self.initial_yaw),
        ))

        print(
            f"[Reset] ✅ Complete in {reset_elapsed:.2f}s "
            f"(z={self.model_position[2]:.3f}, frames={self._frame_counter}, "
            f"pose_yaw_deg={math.degrees(self.current_yaw):.2f} "
            f"odom_yaw_deg={math.degrees(self.odom_yaw):.2f}"
            f"target_yaw_deg={math.degrees(self.initial_yaw):.2f}, "
            f"yaw_err_deg={math.degrees(yaw_error):.2f})",
            flush=True,
        )

        info = {
            'spawn_index': self.spawn_index,
            'spawn_position': [self.initial_x, self.initial_y],
            'track_reversed': self.track_reversed,
            'reset_attempts': max_attempts,
            'camera_handshake_ms': int(handshake_elapsed * 1000),
        }
        
        return obs, info

    def _flush_stale_frames(self, num_frames: int = 3):
        """
        Discard potentially jittery camera frames by waiting for N new
        frames to arrive (frame-counter based).
        """
        for i in range(num_frames):
            target = self._frame_counter + 1
            deadline = time.time() + 0.3
            while self._frame_counter < target:
                if time.time() > deadline:
                    break
                time.sleep(0.01)
    
    def _reset_legacy_ppo_state(self, spawn_pos_xy: np.ndarray):
        """Initialize state for ROS1-style legacy PPO reward."""
        _, nearest_idx = self.kd_tree.query(spawn_pos_xy)
        self.legacy_prev_waypoint = int(nearest_idx)
        self.legacy_num_waypoints = 0
        self.legacy_stuck_steps = 0
        self.legacy_prev_pos = np.array(spawn_pos_xy, dtype=np.float32).copy()
        self.legacy_bonus_awarded = False

    def _calculate_legacy_ppo_reward(self, nearest_index: int):
        """
        Reward of the ROS1 reference PPO implementation (legacy_ppo mode).

        Behavior replicated:
        1. Off-track => -2.5, terminate
        2. Wrong direction (orientation_reward < 0.3) => -2.5, terminate
        3. Stuck too long => -2.5, terminate
        4. center_reward = 1 - distance_to_center / max_distance
        5. orientation_reward = dot(direction_vector_normalized, car_vector)
        6. proximity_reward = min(moved / 0.045, 1.0)
        7. weighted sum with weights (1.5, 1.0, 2.5)
        8. +10 one-time bonus when all waypoints completed in episode
        """
        if len(self.waypoints) < 2:
            return self.legacy_penalty, {'legacy_reason': 'insufficient_waypoints'}, True, False

        robot_pos = self.model_position[:2].astype(np.float32)
        nearest_waypoint = self.waypoints[nearest_index]
        next_index = (nearest_index + 1) % len(self.waypoints)
        next_waypoint = self.waypoints[next_index]

        direction_vector = np.array(next_waypoint) - np.array(nearest_waypoint)
        direction_norm = np.linalg.norm(direction_vector)
        if direction_norm < 1e-8:
            return self.legacy_penalty, {'legacy_reason': 'zero_direction_norm'}, True, False
        direction_vector_normalized = direction_vector / direction_norm

        # Yaw comes from the ground-truth pose stream. Odometry is kept for velocity.
        car_vector = np.array([np.cos(self.current_yaw), np.sin(self.current_yaw)], dtype=np.float32)

        distance_to_center = float(np.linalg.norm(robot_pos - nearest_waypoint))
        max_distance = max(self.thickness / 2.0, 1e-6)
        speed_xy = float(np.linalg.norm(self.current_velocity[:2]))

        # 1) Off-track
        if distance_to_center > max_distance:
            return self.legacy_penalty, {
                'legacy_reason': 'off_track',
                'distance_to_center': distance_to_center,
                'legacy_speed': speed_xy,
            }, True, False

        # 2) Wrong direction
        orientation_reward = float(np.dot(direction_vector_normalized, car_vector))
        if orientation_reward < self.legacy_wrong_dir_threshold:
            return self.legacy_penalty, {
                'legacy_reason': 'wrong_direction',
                'orientation_reward': orientation_reward,
                'distance_to_center': distance_to_center,
                'legacy_speed': speed_xy,
            }, True, False

        # Per-step displacement (used by the proximity reward below).
        moved = float(np.linalg.norm(robot_pos - self.legacy_prev_pos))

        # Waypoint progression + 3) stuck handling (ROS1 reference semantics: the
        # stuck counter increments while the nearest waypoint does not change and
        # resets when it advances).
        if self.legacy_prev_waypoint != nearest_index:
            diff = (nearest_index - self.legacy_prev_waypoint) % len(self.waypoints)
            self.legacy_num_waypoints += int(diff)
            self.legacy_prev_waypoint = int(nearest_index)
            self.legacy_stuck_steps = 0
        else:
            self.legacy_stuck_steps += 1

        if self.legacy_stuck_steps >= self.legacy_stuck_limit:
            return self.legacy_penalty, {
                'legacy_reason': 'stuck',
                'stuck_steps': self.legacy_stuck_steps,
                'distance_to_center': distance_to_center,
                'legacy_speed': speed_xy,
                'legacy_moved': moved,
            }, True, False

        # 4) Center reward (linear)
        center_reward = 1.0 - (distance_to_center / max_distance)

        # 6) Proximity reward from movement
        proximity_reward = min(moved / self.legacy_max_step, 1.0)

        # 8) One-time +10 bonus when all waypoints completed
        finished = False
        waypoint_bonus = 0.0
        if (self.legacy_num_waypoints >= len(self.waypoints)) and (not self.legacy_bonus_awarded):
            waypoint_bonus = 10.0
            self.legacy_bonus_awarded = True
            finished = True

        r_center_w = center_reward * self.legacy_weight_center
        r_orient_w = orientation_reward * self.legacy_weight_orient
        r_prox_w = proximity_reward * self.legacy_weight_prox

        # Movement gate (EnvConfig.ppo_movement_threshold): scale the per-step
        # positive reward by clip(speed / threshold, 0, 1). The waypoint bonus is
        # not gated.
        if self.config.ppo_movement_threshold > 0:
            movement_factor = min(speed_xy / self.config.ppo_movement_threshold, 1.0)
            r_center_w *= movement_factor
            r_orient_w *= movement_factor
            r_prox_w   *= movement_factor

        total_reward = r_center_w + r_orient_w + r_prox_w + waypoint_bonus

        # Stash weighted components for [StepDebug] / [CrashDebug] diagnostics.
        self._last_reward_components = {
            'r_center_w': float(r_center_w),
            'r_orient_w': float(r_orient_w),
            'r_prox_w': float(r_prox_w),
            'waypoint_bonus': float(waypoint_bonus),
            'total': float(total_reward),
            'distance_to_center': float(distance_to_center),
            'moved': float(moved),
            'speed': float(speed_xy),
        }

        self.legacy_prev_pos = robot_pos.copy()

        reward_debug = {
            'legacy_center_reward': center_reward,
            'legacy_orientation_reward': orientation_reward,
            'legacy_proximity_reward': proximity_reward,
            'legacy_waypoint_bonus': waypoint_bonus,
            'legacy_total_reward': float(total_reward),
            'legacy_waypoints_completed': int(self.legacy_num_waypoints),
            'legacy_stuck_steps': int(self.legacy_stuck_steps),
            'legacy_speed': speed_xy,
            'legacy_moved': moved,
            'distance_to_center': distance_to_center,
            'legacy_finished': finished,
        }
        return float(total_reward), reward_debug, False, finished

    def step(self, action):
        """Execute one agent step (action_repeat sub-steps).

        If config.pause_physics_per_step is True, physics is unpaused at the start
        of each sub-step and paused at its end, so each action is applied for a
        fixed physics window of step_duration. Otherwise physics runs continuously.
        """
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for repeat in range(self.config.action_repeat):
            self.steps += 1
            self._total_env_steps += 1

            pre_action_frame = self._frame_counter

            # Unpause -> act -> sleep -> pause: physics only advances during the
            # step_duration window, not during policy inference or updates.
            if self.config.pause_physics_per_step and self._has_fast_pause:
                self._set_paused_fast(False)

            self._send_action(float(action[0]), float(action[1]))

            time.sleep(self.config.step_duration)

            # Frame-wait policy (EnvConfig.skip_frame_wait_after_action): by default,
            # block until a fresh frame arrives so the observation strictly follows the
            # action; otherwise use the current frame, which keeps the simulated time
            # per step fixed at step_duration.
            if not self.config.skip_frame_wait_after_action:
                self._wait_for_observation_after_action(pre_action_frame)

            if self.config.pause_physics_per_step and self._has_fast_pause:
                self._set_paused_fast(True)
            
            # Find closest waypoint for this step
            _, closest_idx = self.kd_tree.query(self.model_position[:2])
            
            if self.config.reward_mode == "legacy_ppo":
                reward, reward_debug, crash, legacy_finished = self._calculate_legacy_ppo_reward(
                    nearest_index=closest_idx
                )
                if legacy_finished:
                    info['legacy_waypoints_completed'] = True
            else:
                reward, reward_debug, crash = calculate_reward(
                    position=self.model_position,
                    velocity=self.current_velocity,
                    yaw=self.current_yaw,
                    waypoints=self.waypoints,
                    track_width=self.thickness,
                    closest_idx=closest_idx,
                    prev_closest_idx=self.prev_closest_idx,
                    prev_steering=self._prev_steering,
                    current_steering=float(action[0]),
                    config=self.config.reward_config,
                    waypoint_spacing=self.waypoint_spacing,
                )
            
            # Update prev_closest_idx for next step
            self.prev_closest_idx = closest_idx
            self._prev_steering = float(action[0])       # for the next step


            bonus = 0.0
            tracker_done = False
            
            if self.progress_tracker:
                bonus, tracker_done, tracker_info = self.progress_tracker.update(
                    self.model_position[:2]
                )
                info.update(tracker_info)
            elif self.lap_tracker:
                bonus, tracker_done, tracker_info = self.lap_tracker.update(
                    self.model_position[:2]
                )
                info.update(tracker_info)
            
            total_reward += reward + bonus
            info.update(reward_debug)
            
            self.prevPos = self.model_position[:2].copy()
            
            if crash:
                terminated = True
                info['termination_reason'] = 'crash'

                reason = info.get('legacy_reason', info.get('termination_reason', 'unknown'))

                # Use orientation value from the actual crash path, not a stale repeat
                if reason == 'wrong_direction':
                    orient = float(info.get('orientation_reward', float('nan')))
                else:
                    orient = float(info.get('legacy_orientation_reward', float('nan')))

                dist_center = float(info.get('distance_to_center', float('nan')))
                speed = float(info.get('legacy_speed', np.linalg.norm(self.current_velocity[:2])))
                stuck_steps = int(info.get('legacy_stuck_steps', -1))

                # Direction vector angle for the active segment
                _next_idx = (closest_idx + 1) % len(self.waypoints)
                _seg = self.waypoints[_next_idx] - self.waypoints[closest_idx]
                _seg_angle_deg = math.degrees(math.atan2(float(_seg[1]), float(_seg[0])))

                # Effective steering angle (rad) the env actually commanded.
                eff_steer_rad = float(self._last_effective_steering_rad)
                eff_steer_deg = (math.degrees(eff_steer_rad)
                                 if not math.isnan(eff_steer_rad) else float('nan'))

                print(
                    "[CrashDebug] "
                    f"mode={self.config.reward_mode} "
                    f"steering_mode={self.config.steering_mode} "
                    f"reason={reason} "
                    f"step={self.steps} repeat={repeat} "
                    f"action=(steer={float(action[0]):.3f}, thr={float(action[1]):.3f}) "
                    f"eff_steer_deg={eff_steer_deg:.2f} "
                    f"angular_z={self._last_commanded_angular_z:.3f} "
                    f"pos=({self.model_position[0]:.3f},{self.model_position[1]:.3f},{self.model_position[2]:.3f}) "
                    f"yaw_deg={math.degrees(self.current_yaw):.2f} "
                    f"seg_angle_deg={_seg_angle_deg:.2f} "
                    f"closest_idx={closest_idx} "
                    f"reward={reward:.3f} bonus={bonus:.3f} "
                    f"dist_center={dist_center:.3f} "
                    f"orient={orient:.3f} "
                    f"speed={speed:.3f} "
                    f"stuck={stuck_steps}",
                    flush=True,
                )
                break

            # Periodic per-step diagnostics. Useful for validating the steering-mode
            # conversion and watching per-component reward shaping. Throttled by
            # `debug_step_log_freq` (in internal steps) to avoid spamming stdout.
            if (self.config.debug_step_log_freq > 0
                    and self._total_env_steps % self.config.debug_step_log_freq == 0):
                rc = self._last_reward_components or {}
                eff_steer_rad = float(self._last_effective_steering_rad)
                eff_steer_deg = (math.degrees(eff_steer_rad)
                                 if not math.isnan(eff_steer_rad) else float('nan'))
                print(
                    "[StepDebug] "
                    f"step={self.steps} repeat={repeat} "
                    f"action=(steer={float(action[0]):.3f}, thr={float(action[1]):.3f}) "
                    f"eff_steer_deg={eff_steer_deg:.2f} "
                    f"angular_z={self._last_commanded_angular_z:.3f} "
                    f"pos=({self.model_position[0]:.2f},{self.model_position[1]:.2f}) "
                    f"yaw_deg={math.degrees(self.current_yaw):.1f} "
                    f"speed={rc.get('speed', 0.0):.2f} "
                    f"dist_c={rc.get('distance_to_center', 0.0):.3f} "
                    f"moved={rc.get('moved', 0.0):.3f} "
                    f"r=[c={rc.get('r_center_w', 0.0):.2f} "
                    f"o={rc.get('r_orient_w', 0.0):.2f} "
                    f"p={rc.get('r_prox_w', 0.0):.2f}] "
                    f"r_tot={rc.get('total', 0.0):.2f}",
                    flush=True,
                )
            
            # Image diagnostics: per-frame statistics. A live camera on the track has
            # mean ~100-150 and std ~40-70; mean and std near 0 indicate a dead camera.
            if (self.config.image_stats_every > 0
                    and self._total_env_steps % self.config.image_stats_every == 0):
                with self._image_lock:
                    img_dbg = self.image
                if img_dbg is not None and img_dbg.size > 0:
                    print(
                        f"[ImgStats] step={self.steps}  "
                        f"shape={img_dbg.shape}  dtype={img_dbg.dtype}  "
                        f"mean={float(img_dbg.mean()):.1f}  std={float(img_dbg.std()):.1f}  "
                        f"min={int(img_dbg.min())}  max={int(img_dbg.max())}  "
                        f"frame_counter={self._frame_counter}",
                        flush=True,
                    )

            # Image diagnostics: dump the frame to disk.
            if (self.config.image_dump_dir is not None
                    and _periodic(self._total_env_steps, self.config.image_dump_every)):
                try:
                    import os as _os
                    _os.makedirs(self.config.image_dump_dir, exist_ok=True)
                    with self._image_lock:
                        img_save = (self.image.copy()
                                    if self.image is not None and self.image.size > 0
                                    else None)
                    if img_save is not None:
                        # Filename uses cumulative env-step counter so successive
                        # dumps don't collide across episodes (per-episode counter
                        # resets to 0 every reset()).
                        out_path = _os.path.join(
                            self.config.image_dump_dir,
                            f"img_envstep{self._total_env_steps:08d}.png",
                        )
                        try:
                            from PIL import Image as _PILImage
                            _PILImage.fromarray(img_save).save(out_path)
                        except ImportError:
                            out_path = out_path.replace('.png', '.npz')
                            np.savez_compressed(out_path, img=img_save)
                        if self._total_env_steps == self.config.image_dump_every:
                            print(f"[ImgDump] writing to {self.config.image_dump_dir}/", flush=True)
                except Exception as _e:
                    print(f"[ImgDump] WARN: {_e}", flush=True)

            if tracker_done:
                truncated = True   # NOT terminated — goal achieved, not a failure
                info['termination_reason'] = 'progress_complete' if self.progress_tracker else 'laps_complete'
                break

            if self.steps >= self.config.max_steps:
                truncated = True
                info['termination_reason'] = 'timeout'
                break
        
        self.last_action = np.array(action)
        obs = self._get_observation()
        info['steps'] = self.steps
        info['is_terminal'] = terminated  # crash→True, completion/timeout→False
        info['reward_mode'] = self.config.reward_mode

        # Uniform reward scaling (EnvConfig.reward_scale). Debug prints above show
        # unscaled components; monitor.csv episode returns are scaled.
        if self.config.reward_scale != 1.0:
            total_reward *= self.config.reward_scale

        # Trajectory buffer (per-step position).
        if self._traj_log_dir is not None:
            self._traj_current_buffer.append(
                (float(self.model_position[0]), float(self.model_position[1]))
            )

        # Real-time-factor diagnostic.
        # Goal: detect the "wall-clock advances but car barely moves" failure mode.
        # We measure two things over a sliding window of `rtf_probe_every` agent steps:
        #   1. wall_dt   — actual real time spent on those agent steps
        #   2. travel_m  — total Euclidean distance the car moved in those steps
        # The implied agent-step rate (Hz_wall) and the implied avg speed (m/s) tell
        # us whether the env is RTF-bound (Gazebo can't keep up) or policy-bound.
        if self.config.rtf_probe_every > 0:
            now_wall = time.time()
            cur_pos = self.model_position[:2].copy()
            if self._rtf_window_t0 is None:
                self._rtf_window_t0 = now_wall
                self._rtf_pos_at_window_start = cur_pos
                self._rtf_window_steps = 0
            self._rtf_window_steps += 1
            if self._rtf_window_steps >= self.config.rtf_probe_every:
                wall_dt = now_wall - self._rtf_window_t0
                travel = float(np.linalg.norm(cur_pos - self._rtf_pos_at_window_start))
                hz_wall = self._rtf_window_steps / max(wall_dt, 1e-6)
                expected_sim_dt = self._rtf_window_steps * self.config.step_duration \
                                  * self.config.action_repeat
                # If the env *intends* expected_sim_dt seconds of sim time and the
                # car *actually* moved `travel` meters, then either the agent
                # commanded ~`travel/expected_sim_dt` m/s on average, OR the sim
                # ran at < 1× real time and the agent doesn't really get the
                # sim time it asked for. Either is bad — both look the same here.
                implied_speed = travel / max(expected_sim_dt, 1e-6)
                print(
                    "[RTFProbe] "
                    f"window_steps={self._rtf_window_steps} "
                    f"wall_dt={wall_dt:.3f}s  "
                    f"hz_wall={hz_wall:.1f}Hz  "
                    f"travel={travel:.3f}m  "
                    f"expected_sim_dt={expected_sim_dt:.3f}s  "
                    f"implied_avg_speed={implied_speed:.3f}m/s  "
                    "(if speed<<1 m/s AND throttle policy known nonzero, "
                    "Gazebo RTF likely <1)",
                    flush=True,
                )
                self._rtf_window_t0 = now_wall
                self._rtf_pos_at_window_start = cur_pos
                self._rtf_window_steps = 0

        # Per-episode diagnostic aggregates on the env-space action (steering in
        # [-1, 1], throttle in raw units). On the terminal step they are written
        # into info so Monitor(info_keywords=...) logs one row per episode
        # (termination reason, steering statistics, throttle and speed means,
        # waypoint progress).
        self._ep_action_steps += 1
        _steer = float(action[0])
        self._ep_steer_sum += _steer
        self._ep_steer_abs_sum += abs(_steer)
        if abs(_steer) >= 0.99:
            self._ep_steer_sat += 1
        self._ep_throttle_sum += float(action[1])
        self._ep_speed_sum += float(np.linalg.norm(self.current_velocity[:2]))

        if terminated or truncated:
            n = max(self._ep_action_steps, 1)
            info['episode_end_reason'] = str(
                info.get('legacy_reason', info.get('termination_reason', 'unknown')))
            info['ep_steer_mean'] = self._ep_steer_sum / n
            info['ep_steer_abs'] = self._ep_steer_abs_sum / n
            info['ep_steer_sat'] = self._ep_steer_sat / n
            info['ep_throttle_mean'] = self._ep_throttle_sum / n
            info['ep_speed_mean'] = self._ep_speed_sum / n
            info['ep_wp_progress'] = int(self.legacy_num_waypoints)

        return obs, total_reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Get observation, applying domain randomization only if enabled."""
        with self._image_lock:
            img = self.image
            
            if img is None or not isinstance(img, np.ndarray) or img.size == 0:
                print("[_get_observation] Warning: Invalid image, returning blank frame")
                img = np.zeros(
                    (self.config.image_height, self.config.image_width, 3),
                    dtype=np.uint8,
                )
            else:
                img = img.copy()
        
        if self.domain_randomizer is not None:
            return self.domain_randomizer(img)
        return img
    
    def _wait_for_observation_after_action(self, pre_action_frame: int, timeout: float = 0.1):
        """
        Wait for a fresh observation after an action was applied.
        Uses frame counter.
        """
        target = pre_action_frame + 1
        start = time.time()
        while self._frame_counter < target:
            if time.time() - start > timeout:
                return False
            time.sleep(0.005)
        return True

    # Gazebo control (Python-level timeouts prevent hangs).
    _GZ_TIMEOUT = 10  # seconds — kill gz CLI if it takes longer than this
    
    def _emergency_stop(self):
        for _ in range(5):
            self._send_action(0.0, 0.0)
            time.sleep(0.01)

    def _brake_until_stopped(self, timeout_s: float = 1.5, max_speed: float = 0.05):
        """Hold a zero command until the car has actually decelerated.

        The short zero-Twist burst of `_emergency_stop` cannot bring a crashing car
        (>= 2 m/s, several rad/s) to rest, and set_pose sets only the pose, not the
        velocity, so residual motion would rotate the car during reset
        verification. This method publishes zero commands until the measured speed
        drops below `max_speed` or `timeout_s` elapses. Physics must be unpaused.

        In joint_pid mode the yaw rate must also settle: crash episodes can end
        mid-spin at near-zero linear speed, and teleporting before the spin decays
        makes the car rotate away from the spawn yaw. In twist mode the
        AckermannSteering plugin brakes rotation internally.
        """
        check_yaw_rate = (self.config.actuator_mode == "joint_pid")
        start = time.time()
        while time.time() - start < timeout_s:
            self._send_action(0.0, 0.0)
            time.sleep(0.02)
            speed = float(np.linalg.norm(self.current_velocity[:2]))
            if speed < max_speed and (
                    not check_yaw_rate or abs(self.current_yaw_rate) < 0.1):
                return True
        return False
    
    def _gz_service(self, service_path: str, reqtype: str, reptype: str,
                    req: str, timeout_ms: int = 2000) -> bool:
        """
        Call a Gazebo service with a Python-level timeout.
        Returns True on success, False on timeout/error.
        """
        cmd = (
            f"gz service -s {service_path} "
            f"--reqtype {reqtype} --reptype {reptype} "
            f"--timeout {timeout_ms} --req '{req}'"
        )
        try:
            subprocess.run(
                cmd, shell=True, capture_output=True,
                timeout=self._GZ_TIMEOUT,
            )
            return True
        except subprocess.TimeoutExpired:
            print(f"[GzService] ⚠ TIMEOUT ({self._GZ_TIMEOUT}s): {service_path}")
            return False
        except Exception as e:
            print(f"[GzService] ⚠ ERROR: {service_path}: {e}")
            return False
    
    # gz internal world name. Decoupled from world_name (file key) because
    # ROS2 service names can't start a token with a digit, so worlds named
    # e.g. "2022_april_open" need a ROS2-valid internal gz name. All our
    # .world files are edited to declare <world name="racecar_world">.
    GZ_WORLD_NAME = "racecar_world"

    def _set_paused_fast(self, paused: bool, timeout_s: float = 0.2) -> bool:
        """Fast pause/unpause via rclpy ServiceClient on /sim_control.

        ~1-3ms round-trip vs ~280ms for the subprocess `gz service` path.
        Returns True on success. The node's spin thread (started in __init__)
        processes the response; we just poll future.done().
        """
        if not self._has_fast_pause:
            return False
        req = ControlWorld.Request()
        wc = WorldControl()
        wc.pause = bool(paused)
        req.world_control = wc
        future = self._sim_control_client.call_async(req)
        deadline = time.time() + timeout_s
        while not future.done():
            if time.time() > deadline:
                return False
            time.sleep(0.0005)
        return True

    def _pause_physics(self):
        return self._gz_service(
            f"/world/{self.GZ_WORLD_NAME}/control",
            "gz.msgs.WorldControl", "gz.msgs.Boolean",
            "pause: true", timeout_ms=1000,
        )

    def _unpause_physics(self):
        return self._gz_service(
            f"/world/{self.GZ_WORLD_NAME}/control",
            "gz.msgs.WorldControl", "gz.msgs.Boolean",
            "pause: false", timeout_ms=1000,
        )

    def _teleport_robot(self, x: float, y: float, z: float, yaw: float):
        w = math.cos(yaw / 2.0)
        qz = math.sin(yaw / 2.0)
        req = (
            f'name: "racecar", '
            f'position: {{x: {x}, y: {y}, z: {z}}}, '
            f'orientation: {{x: 0.0, y: 0.0, z: {qz:.6f}, w: {w:.6f}}}'
        )
        return self._gz_service(
            f"/world/{self.GZ_WORLD_NAME}/set_pose",
            "gz.msgs.Pose", "gz.msgs.Boolean",
            req, timeout_ms=2000,
        )
    
    def _send_action(self, steering: float, throttle: float):
        """Publish an action honoring the configured actuator/steering semantics.

        actuator_mode='joint_pid' (experimental; mirrors the ROS1 reference controllers):
            Publishes six std_msgs/Float64 setpoints:
              - 4× wheel angular velocity (rad/s) = action[1] * throttle_scale / wheel_radius
              - 2× steering joint position (rad)  = action[0] * max_steering_angle
            The URDF must be launched with ppo_joint_actuators:=true so the
            corresponding gz-sim JointController / JointPositionController
            plugins are present. Returns immediately after the six publishes.

        actuator_mode='twist' (default):
            Publishes a single geometry_msgs/Twist on /cmd_vel. Steering
            interpretation depends on self.config.steering_mode:
              yaw_rate  : action[0] sent as angular.z directly (rad/s).
              angle     : action[0] treated as a normalized steering angle in
                          [-1, 1] and converted via inverse Ackermann to the
                          angular.z that *the plugin will re-derive into the
                          intended steering angle*.

                          The plugin re-derives steering as atan(angular_z * L / v), so the
                          conversion uses the measured linear speed v, not the commanded
                          throttle.
        """
        # Apply EMA smoothing if enabled. alpha=1.0 → no-op.
        if self.config.action_smoothing_alpha < 1.0:
            alpha = self.config.action_smoothing_alpha
            steering = ((1.0 - alpha) * self._smoothed_steering
                        + alpha * float(steering))
            throttle = ((1.0 - alpha) * self._smoothed_throttle
                        + alpha * float(throttle))
            self._smoothed_steering = float(steering)
            self._smoothed_throttle = float(throttle)

        if self.config.actuator_mode == "joint_pid":
            # Joint-level split, equivalent to the ROS1 reference mapping
            # (action[1] / 0.1 rad/s) for throttle_scale = 0.3, wheel_radius = 0.03 m:
            #   action[1] * 0.3 / 0.03 = action[1] * 10 rad/s.
            # All four wheels share one velocity set-point and both hinges one angle
            # set-point (no differential or Ackermann compensation), as in the
            # reference implementation.
            wheel_radius = 0.03  # matches URDF AckermannSteering and joint URDFs
            scaled_speed_ms = float(throttle) * self.config.throttle_scale
            wheel_vel_rad_s = scaled_speed_ms / wheel_radius
            steering_rad = float(steering) * self.config.max_steering_angle

            vel_msg = Float64()
            vel_msg.data = float(wheel_vel_rad_s)
            self.wheel_pubs['left_rear'].publish(vel_msg)
            self.wheel_pubs['right_rear'].publish(vel_msg)
            self.wheel_pubs['left_front'].publish(vel_msg)
            self.wheel_pubs['right_front'].publish(vel_msg)

            pos_msg = Float64()
            pos_msg.data = float(steering_rad)
            self.steering_pubs['left'].publish(pos_msg)
            self.steering_pubs['right'].publish(pos_msg)

            self._last_effective_steering_rad = steering_rad
            self._last_commanded_angular_z = float('nan')
            return

        msg = Twist()
        # Throttle unit scaling (see EnvConfig.throttle_scale).
        scaled_throttle = float(throttle) * self.config.throttle_scale
        msg.linear.x = scaled_throttle

        if self.config.steering_mode == 'angle':
            steering_angle_rad = float(steering) * self.config.max_steering_angle
            # Use the measured linear speed so that the plugin's
            # atan(angular_z * L / v) recovers the intended steering angle at every
            # speed, including during acceleration.
            actual_speed = float(np.linalg.norm(self.current_velocity[:2]))

            # At rest we can't physically yaw the chassis (no forward motion),
            # so angular_z=0 here is the correct Ackermann behavior. As the car
            # accelerates from this command, angular_z grows with actual_speed
            # and the realized steering smoothly takes effect.
            if actual_speed > 0.05:
                angular_z = (actual_speed * math.tan(steering_angle_rad)
                             / self.config.wheel_base)
            else:
                angular_z = 0.0
            # Stash the realized steering angle (rad) for debug prints downstream.
            self._last_effective_steering_rad = steering_angle_rad
            self._last_commanded_angular_z = float(angular_z)
        else:
            angular_z = float(steering)
            self._last_effective_steering_rad = float('nan')
            self._last_commanded_angular_z = float(angular_z)

        msg.angular.z = float(angular_z)
        self.cmd_publisher.publish(msg)
    
    
    def _callback_image(self, msg):
        try:
            # Pure numpy decoding and resizing: cv_bridge and cv2 conflict with the
            # conda environment's numpy/libspatialite/libgeos libraries.
            raw = bytes(msg.data)
            h, w = msg.height, msg.width
            
            if msg.encoding in ('rgb8', 'bgr8'):
                img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                if msg.encoding == 'bgr8':
                    img = img[:, :, ::-1]  # BGR → RGB
            elif msg.encoding in ('rgba8', 'bgra8'):
                img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
                if msg.encoding == 'bgra8':
                    img = img[:, :, ::-1]
            else:
                # Unknown encoding — skip frame
                return
            
            # Resize to (image_height, image_width): nearest-neighbour by default
            # (DreamerV3) or bilinear (PPO baseline). Bilinear avoids the aliased
            # edges that nearest-neighbour downsampling of 640x480 to 120x160 produces.
            ih, iw = self.config.image_height, self.config.image_width
            if self.config.image_resize_method == "bilinear":
                resized = self._bilinear_resize(img, ih, iw)
            else:
                row_idx = (np.arange(ih) * h / ih).astype(int)
                col_idx = (np.arange(iw) * w / iw).astype(int)
                resized = img[row_idx][:, col_idx].copy()
            
            with self._image_lock:
                self.image = resized
                self._image_timestamp = time.time()
                self._frame_counter += 1
                if self._frame_counter == 1:
                    print(f"[DeepRacerEnv] 📸 First camera frame received! "
                          f"(encoding={msg.encoding}, {w}x{h}, PID={os.getpid()})")
        except Exception as e:
            if self._frame_counter == 0:
                print(f"[DeepRacerEnv] ❌ Image callback error: {e}")
    
    @staticmethod
    def _quaternion_to_yaw(q) -> float:
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    @staticmethod
    def _bilinear_resize(img: np.ndarray, ih: int, iw: int) -> np.ndarray:
        """Bilinear downsample (H,W,C) uint8 → (ih,iw,C) uint8 (pure numpy).

        Maps output pixel i to input float coordinate i*(H-1)/(ih-1), then
        takes the weighted average of the four neighboring pixels — exactly
        what cv2.resize(...,(iw,ih),interpolation=cv2.INTER_LINEAR) does.
        """
        h, w = img.shape[:2]
        if ih > 1:
            ys = np.arange(ih) * (h - 1) / (ih - 1)
        else:
            ys = np.array([0.0])
        if iw > 1:
            xs = np.arange(iw) * (w - 1) / (iw - 1)
        else:
            xs = np.array([0.0])
        y0 = np.floor(ys).astype(int)
        y1 = np.minimum(y0 + 1, h - 1)
        x0 = np.floor(xs).astype(int)
        x1 = np.minimum(x0 + 1, w - 1)
        dy = (ys - y0).astype(np.float32)[:, None, None]
        dx = (xs - x0).astype(np.float32)[None, :, None]
        a = img[y0[:, None], x0[None, :]].astype(np.float32)
        b = img[y0[:, None], x1[None, :]].astype(np.float32)
        c = img[y1[:, None], x0[None, :]].astype(np.float32)
        d = img[y1[:, None], x1[None, :]].astype(np.float32)
        out = (a * (1 - dy) * (1 - dx) + b * (1 - dy) * dx
               + c * dy * (1 - dx) + d * dy * dx)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _callback_pose(self, msg):
        if len(msg.poses) == 1:
            pose = msg.poses[0]
            self.model_position = np.array([pose.position.x, pose.position.y, pose.position.z])
            self.current_yaw = self._quaternion_to_yaw(pose.orientation)

    def _callback_odom(self, msg):
        raw_vel = np.array([msg.twist.twist.linear.x,
                            msg.twist.twist.linear.y,
                            msg.twist.twist.linear.z])
        raw_yaw_rate = float(msg.twist.twist.angular.z)
        # Filter teleport artifacts. Harmonic's OdometryPublisher computes
        # velocity by differentiating pose, so the first /odom frame after a
        # set_pose teleport reports a spurious spike. Two artifact shapes:
        #   - position jump  → linear spike (up to ~800 m/s for cross-track
        #     teleports, but only 4-10 m/s for the small chassis-origin
        #     displacement of an orientation-only jump — set the threshold
        #     just above the real top speed, NOT at 10, or these slip
        #     through and poison the reset verification).
        #   - orientation jump → angular spike (a 30° jump over one 20 ms
        #     odom period reads ~26 rad/s; real yaw rates stay below ~3).
        # When max_realistic_speed_mps > 0, readings exceeding either bound are
        # dropped. Default 0 accepts all readings.
        _MAX_REALISTIC_YAW_RATE = 10.0  # rad/s
        if (self.config.max_realistic_speed_mps > 0
                and (float(np.linalg.norm(raw_vel))
                         > self.config.max_realistic_speed_mps
                     or abs(raw_yaw_rate) > _MAX_REALISTIC_YAW_RATE)):
            return
        self.current_velocity = raw_vel
        self.current_yaw_rate = raw_yaw_rate
        self.odom_yaw = self._quaternion_to_yaw(msg.pose.pose.orientation)
    
    
    def close(self):
        try:
            if hasattr(self, 'node') and self.node:
                self.node.destroy_node()
        except Exception:
            pass
    
    def teleport_robot(self, x, y, yaw):
        """Public teleport method for external use."""
        self._teleport_robot(x, y, 0.05, yaw)
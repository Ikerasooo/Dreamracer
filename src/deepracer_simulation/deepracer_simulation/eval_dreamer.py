#!/usr/bin/env python3
"""
Evaluate one DreamerV3 candidate on one or more worlds.

A fresh headless Gazebo is launched per world (GazeboSession) while the agent
is loaded only once. Environment, agent build, deterministic policy and
checkpoint loading follow train_dreamer.py. In addition:

  1. The candidate's info.yaml provides logdir, checkpoint and max_throttle.
  2. Waypoints are loaded from models/<world>/waypoints.npy, as in
     eval_ppo.py, so lap counting, off-track detection and progress use the
     same track definition for both agents.
  3. A MetricsRecorderWrapper between the env and FromGym runs in the env
     subprocess (where model_position, velocity and the lap tracker are
     available), computes the shared eval_common metrics and writes the
     per-episode CSV; embodied's FromGym does not forward the env info dict
     to the main process.

The agent, its observation/action spaces and the driving configuration are
identical to training (action_repeat=2, yaw_rate steering,
throttle_scale=1.0, 64x64 observations, max_throttle from info.yaml).

Usage:
  python eval_dreamer.py --candidate candidates/dreamer_speed/seed123 \\
      --worlds "eval_easy_1 f1_Monza" --episodes 5 --out-dir results/
"""

import os
import sys
import argparse
import functools
import pathlib
import signal
import subprocess
import time

import rclpy
import ruamel.yaml as yaml
import numpy as np
import gymnasium as gym

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import jax  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from workspace_paths import DREAMER_ROOT, PKG_SRC_DIR, resolve_run_path  # noqa: E402
dreamer_root = str(DREAMER_ROOT)
if os.path.exists(dreamer_root):
    sys.path.append(dreamer_root)

import dreamerv3            # noqa: E402,F401
import dreamerv3.agent      # noqa: E402,F401
import embodied             # noqa: E402
import embodied.envs.from_gym  # noqa: E402
import elements             # noqa: E402

from deepracer_env import DeepRacerEnv, EnvConfig          # noqa: E402
from utils import (extract_waypoints, DomainRandomizerConfig,   # noqa: E402
                   LapTrackerConfig, RewardConfig)
from eval_common import (EpisodeTracker, StuckDetector,          # noqa: E402
                         CsvEpisodeWriter, TrajectoryWriter, tier_of,
                         agent_step_seconds)
from process_utils import terminate_group, warn_if_simulators_running  # noqa: E402


class SafeDeepRacerEnv(DeepRacerEnv):
    """DeepRacerEnv that does not call rclpy.shutdown on close."""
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


class MetricsRecorderWrapper(gym.Wrapper):
    """Runs in the env subprocess; records shared eval_common metrics and
    writes the per-episode CSV. Forces episode end on stuck / step / wall cap
    so DNFs are bounded uniformly with eval_ppo.py. Obs/action pass through
    unchanged (agent sees exactly what it trained on)."""

    def __init__(self, env, writer: CsvEpisodeWriter, target_laps: int,
                 stuck_window: int, stuck_disp: float,
                 hard_step_cap: int, max_wall_s: float, max_episodes: int = 10**9,
                 traj_writer: TrajectoryWriter = None):
        super().__init__(env)
        self.writer = writer
        self.traj_writer = traj_writer
        self.max_episodes = max_episodes
        self.target_laps = target_laps
        self.stuck_window = stuck_window
        self.stuck_disp = stuck_disp
        self.hard_step_cap = hard_step_cap
        self.max_wall_s = max_wall_s
        self.tracker = None
        self.stuck = None
        self._t0 = None
        self._ep_active = False

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        n_wp = len(self.env.waypoints)
        spawn_idx = int(self.env.kd_tree.query(self.env.model_position[:2])[1])
        self.tracker = EpisodeTracker(
            agent_step_seconds(self.env.config), n_wp, spawn_idx, self.target_laps)
        self.stuck = StuckDetector(self.stuck_window, self.stuck_disp)
        self._t0 = time.time()
        self._ep_active = True
        if self.traj_writer is not None:
            self.traj_writer.start()
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)

        pos = self.env.model_position[:2].copy()
        speed = float(np.linalg.norm(self.env.current_velocity[:2]))
        closest = int(self.env.kd_tree.query(pos)[1])
        a = np.asarray(action).reshape(-1)
        lt = getattr(self.env, "lap_tracker", None)
        laps = int(info.get("laps_completed",
                            getattr(lt, "laps_completed", 0) if lt else 0))
        self.tracker.update(pos, speed, a[0], a[1] if a.size > 1 else 0.0,
                            laps, closest)
        if self.traj_writer is not None:
            self.traj_writer.log(
                self.tracker.steps, self.tracker.steps * self.tracker.dt,
                float(pos[0]), float(pos[1]),
                float(getattr(self.env, "current_yaw", 0.0)),
                speed, float(a[0]), float(a[1] if a.size > 1 else 0.0),
                laps, closest)

        reason, crash = None, None
        is_stuck = self.stuck.update(pos)

        if terminated or truncated:
            tr = info.get("termination_reason", "")
            if tr in ("laps_complete", "progress_complete"):
                reason = "completed"
            elif info.get("is_terminal", terminated) or tr == "crash":
                reason = info.get("legacy_reason", "off_track")
                crash = reason
            else:
                reason = tr or "crash"
        elif is_stuck:
            reason, crash, terminated = "stuck", "stuck", True
        elif self.env.steps >= self.hard_step_cap:
            reason, terminated = "timeout", True
        elif time.time() - self._t0 > self.max_wall_s:
            reason, terminated = "timeout_wall", True

        if (terminated or truncated) and self._ep_active:
            self._ep_active = False
            if self.writer.count >= self.max_episodes:
                return obs, r, terminated, truncated, info  # budget reached; don't bloat CSV
            ep_idx = self.writer.count  # 0-based; matches the CSV episode_idx
            m = self.tracker.finalize(reason or "crash", crash,
                                      time.time() - self._t0)
            self.writer.append(m)
            if self.traj_writer is not None:
                self.traj_writer.end(ep_idx)
            print(f"  [ep {self.writer.count}] laps={m['laps_completed']}/"
                  f"{self.target_laps} prog={m['normalized_progress']:.2f} "
                  f"time={m['total_time_s']:.1f}s dist={m['distance_m']:.1f}m "
                  f"reason={reason}", flush=True)

        return obs, r, terminated, truncated, info


def wrap_env(env, config):
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.NormalizeAction(env, name)
    env = embodied.wrappers.UnifyDtypes(env)
    env = embodied.wrappers.CheckSpaces(env)
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.ClipAction(env, name)
    return env


def _load_waypoints_npy(world: str):
    """As in eval_ppo.py: prefer waypoints.npy, fall back to the DAE."""
    cands = []
    try:
        from ament_index_python.packages import get_package_share_directory
        share = pathlib.Path(get_package_share_directory("deepracer_simulation"))
        cands.append(share / "models" / world / "waypoints.npy")
    except Exception:
        pass
    cands.append(PKG_SRC_DIR / "models" / world / "waypoints.npy")
    for npy in cands:
        if npy.exists():
            arr = np.load(npy)
            wp = arr[:, :2] if arr.ndim == 2 and arr.shape[1] > 2 else arr
            length = float(np.sum(np.linalg.norm(np.diff(wp, axis=0), axis=1)))
            print(f"[make_env] {world}: {len(wp)} waypoints from {npy.name}, "
                  f"length={length:.1f}m", flush=True)
            return wp, 1.20, length
    # Fallback: parse DAE
    dae = PKG_SRC_DIR / "meshes" / world / f"{world}.dae"
    return extract_waypoints(str(dae))


def make_env(config, index, world_name, env_config, recorder_kwargs):
    waypoints, thickness, track_length = _load_waypoints_npy(world_name)
    env = SafeDeepRacerEnv(
        waypoints=waypoints, thickness=thickness, track_length=track_length,
        world_name=world_name, config=env_config,
    )
    writer = CsvEpisodeWriter(
        recorder_kwargs["out_path"], recorder_kwargs["config"],
        recorder_kwargs["agent"], "dreamer",
        world_name, tier_of(world_name))
    traj_writer = None
    traj_dir = recorder_kwargs.get("traj_dir")
    if traj_dir:
        pkg = pathlib.Path(__file__).parent.parent
        traj_writer = TrajectoryWriter(traj_dir, world_name, pkg_dir=pkg)
    env = MetricsRecorderWrapper(
        env, writer,
        target_laps=recorder_kwargs["target_laps"],
        stuck_window=recorder_kwargs["stuck_window"],
        stuck_disp=recorder_kwargs["stuck_disp"],
        hard_step_cap=recorder_kwargs["hard_step_cap"],
        max_wall_s=recorder_kwargs["max_wall_s"],
        max_episodes=recorder_kwargs.get("max_episodes", 10**9),
        traj_writer=traj_writer,
    )
    env = embodied.envs.from_gym.FromGym(env, obs_key="image")
    return wrap_env(env, config)


def make_agent(config, env_obs_space, env_act_space):
    # Must match train_dreamer.py: build a single merged agent_config and pass
    # it positionally.
    act_space = {k: v for k, v in env_act_space.items() if k != "reset"}
    obs_space = {k: v for k, v in env_obs_space.items()
                 if not k.startswith("log/")}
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
    return dreamerv3.agent.Agent(obs_space, act_space, agent_config)


class _EpisodeCounter:
    """Main-process callback: count episode ends to know when to stop."""
    def __init__(self):
        self.n = 0
    def __call__(self, tran, worker):
        if bool(tran.get("is_last", False)):
            self.n += 1


def _read_info_yaml(path):
    import yaml as _pyyaml
    with open(path) as f:
        return _pyyaml.safe_load(f) or {}


def _read_track_length(world):
    for base in [None, str(PKG_SRC_DIR)]:
        try:
            if base is None:
                from ament_index_python.packages import get_package_share_directory
                root = get_package_share_directory("deepracer_simulation")
            else:
                root = base
            p = pathlib.Path(root) / "models" / world / "spawn_info.txt"
            if p.exists():
                for line in p.read_text().splitlines():
                    line = line.strip()
                    if line.startswith("track_length") and "=" in line:
                        return float(line.split("=", 1)[1].strip())
        except Exception:
            pass
    return 50.0


class GazeboSession:
    """Launch one headless Gazebo for a world and tear it down on exit.

    Runs inside this process so that the JAX agent is loaded once and reused
    across worlds, while every world gets a fresh Gazebo and camera (a single
    long-lived simulator shared by many agent processes produced stale camera
    frames). Gazebo runs in its own session/process group; only that group is
    stopped on exit (SIGINT, then SIGTERM, then SIGKILL).
    """

    def __init__(self, world, camera_rate=30, warmup=30, log_path=None):
        self.world = world
        self.camera_rate = camera_rate
        self.warmup = warmup
        self.log_path = log_path
        self.proc = None

    def __enter__(self):
        warn_if_simulators_running(lambda msg: print(f"[GazeboSession] WARNING: {msg}",
                                                     flush=True))
        logf = open(self.log_path, "w") if self.log_path else subprocess.DEVNULL
        self._logf = logf
        cmd = ["ros2", "launch", "deepracer_simulation", "simulation.launch.py",
               f"world:={self.world}", "gui:=false",
               f"camera_rate:={self.camera_rate}"]
        # start_new_session => own process group, so we can kill the whole tree.
        self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        print(f"[GazeboSession] launched {self.world} (pid={self.proc.pid}), "
              f"warmup {self.warmup}s", flush=True)
        try:
            time.sleep(self.warmup)
        except BaseException:
            # __exit__ is not called if __enter__ raises (e.g. Ctrl+C during warm-up).
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        terminate_group(self.proc)
        self.proc = None
        try:
            if self._logf not in (None, subprocess.DEVNULL):
                self._logf.close()
        except Exception:
            pass
        time.sleep(3)
        return False


def _csv_complete(path, episodes) -> bool:
    """A world is done only if its CSV has header + all `episodes` rows."""
    p = pathlib.Path(path)
    if not p.exists():
        return False
    try:
        with open(p) as f:
            return sum(1 for _ in f) >= episodes + 1
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--config", default="",
                    help="Contestant/config name (e.g. dreamer_complete). "
                         "Defaults to the candidate dir's PARENT name.")
    ap.add_argument("--run", default="",
                    help="Agent/run id within the config (e.g. seed123). "
                         "Defaults to the candidate dir name.")
    ap.add_argument("--worlds", default="",
                    help="Space-separated worlds. The agent is loaded ONCE and "
                         "reused across them (a fresh Gazebo is launched per "
                         "world internally).")
    ap.add_argument("--world", default="",
                    help="Single world (back-compat; equivalent to --worlds with one).")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--traj-dir", default="",
                    help="Root for per-episode trajectory CSVs + map assets. "
                         "Defaults to <out-dir>/trajectories.")
    ap.add_argument("--target-laps", type=int, default=1)
    ap.add_argument("--stuck-window", type=int, default=400)
    ap.add_argument("--stuck-displacement", type=float, default=0.5)
    ap.add_argument("--hard-step-cap", type=int, default=None)
    ap.add_argument("--max-wall-s", type=float, default=600.0)
    ap.add_argument("--camera-rate", type=int, default=30)
    ap.add_argument("--gz-warmup", type=int, default=30)
    args = ap.parse_args()

    worlds = args.worlds.split() if args.worlds else (
        [args.world] if args.world else [])
    if not worlds:
        print("[eval_dreamer] no worlds given (use --worlds or --world)")
        return 1

    cand_dir = pathlib.Path(args.candidate).resolve()
    info = _read_info_yaml(cand_dir / "info.yaml")
    if str(info.get("type", "")).lower() != "dreamer":
        print(f"[eval_dreamer] candidate type '{info.get('type')}' != 'dreamer'")
        return 1
    config_name = args.config or cand_dir.parent.name
    run_id = args.run or cand_dir.name
    logdir = resolve_run_path(info["logdir"])
    ckpt_rel = info["checkpoint"]
    max_throttle = float(info.get("max_throttle", 4.0))
    action_repeat = int(info.get("action_repeat", 2))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_root = pathlib.Path(args.traj_dir) if args.traj_dir else (out_dir / "trajectories")

    # Load the DreamerV3 config once
    config_path = logdir / "config.yaml"
    if not config_path.exists():
        print(f"[eval_dreamer] no config.yaml at {config_path}")
        return 1
    with open(config_path) as f:
        config = elements.Config(yaml.YAML(typ="safe").load(f))
    config = config.update({"logdir": str(logdir)})

    print(f"[eval_dreamer] config='{config_name}' run='{run_id}' worlds={worlds} "
          f"episodes={args.episodes} laps={args.target_laps} "
          f"max_throttle={max_throttle} (agent loaded ONCE, fresh Gazebo per world)")

    agent = None  # built lazily on the first world (needs obs/act space), reused after
    failed_worlds = []

    for world in worlds:
        out_path = out_dir / f"{config_name}__{run_id}__{world}.csv"
        if _csv_complete(out_path, args.episodes):
            print(f"[eval_dreamer] {world}: complete CSV exists — skip (resume)", flush=True)
            continue
        out_path.unlink(missing_ok=True)  # clear any partial

        track_length = _read_track_length(world)
        hard_step_cap = args.hard_step_cap or int(args.target_laps * track_length * 40)
        env_config = EnvConfig(
            max_steps=hard_step_cap, action_repeat=action_repeat,
            random_spawn=False, domain_randomization=False,
            lap_based_termination=True,
            domain_rand_config=DomainRandomizerConfig(enabled=False),
            lap_tracker_config=LapTrackerConfig(
                enabled=True, max_laps=args.target_laps,
                lap_completion_bonus=0.0, min_waypoints_for_lap=0.5),
            reward_config=RewardConfig(), max_throttle=max_throttle,
        )
        recorder_kwargs = dict(
            out_path=str(out_path), config=config_name, agent=run_id,
            traj_dir=str(traj_root),
            target_laps=args.target_laps, stuck_window=args.stuck_window,
            stuck_disp=args.stuck_displacement, hard_step_cap=hard_step_cap,
            max_wall_s=args.max_wall_s, max_episodes=args.episodes,
        )
        env_fn = functools.partial(
            make_env, config=config, world_name=world,
            env_config=env_config, recorder_kwargs=recorder_kwargs)

        print(f"\n[eval_dreamer] === {world} (track={track_length:.0f}m, "
              f"step_cap={hard_step_cap}) ===", flush=True)
        gz_log = out_dir / f"gz_{world}.log"
        try:
            with GazeboSession(world, camera_rate=args.camera_rate,
                               warmup=args.gz_warmup, log_path=str(gz_log)):
                driver = embodied.Driver([lambda: env_fn(index=0)])
                try:
                    if agent is None:
                        agent = make_agent(config, driver.obs_space, driver.act_space)
                        checkpoint = elements.Checkpoint(
                            elements.Path(str(logdir)) / "checkpoint.ckpt")
                        checkpoint.agent = agent
                        ckpt_dir = elements.Path(str(logdir)) / ckpt_rel
                        latest_file = ckpt_dir / "latest"
                        if not latest_file.exists():
                            print(f"[eval_dreamer] no 'latest' in {ckpt_dir}")
                            return 1
                        with open(str(latest_file)) as f:
                            ckpt_path = ckpt_dir / f.read().strip()
                        print(f"[eval_dreamer] loading checkpoint {ckpt_path} (once)")
                        checkpoint.load(ckpt_path, keys=["agent"])

                    counter = _EpisodeCounter()
                    driver.on_step(counter)
                    driver.reset(agent.init_policy)
                    EVAL_CHUNK = 16
                    max_total = args.episodes * (hard_step_cap + 50)
                    steps_run = 0
                    while counter.n < args.episodes and steps_run < max_total:
                        driver(lambda *a: agent.policy(*a, mode="eval_deterministic"),
                               steps=EVAL_CHUNK)
                        steps_run += EVAL_CHUNK
                    print(f"[eval_dreamer] {world}: {counter.n} episodes -> {out_path}",
                          flush=True)
                    if counter.n < args.episodes:
                        print(f"[eval_dreamer] {world}: INCOMPLETE "
                              f"({counter.n}/{args.episodes} episodes)", flush=True)
                        failed_worlds.append(world)
                finally:
                    try:
                        driver.close()
                    except Exception:
                        pass
        except Exception as e:
            print(f"[eval_dreamer] {world} FAILED: {e}", flush=True)
            import traceback
            traceback.print_exc()
            failed_worlds.append(world)

    if failed_worlds:
        print(f"[eval_dreamer] FAILED or incomplete worlds: {' '.join(failed_worlds)}",
              flush=True)
        return 1
    print("[eval_dreamer] all worlds done.", flush=True)
    return 0


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    # SIGTERM (e.g. from `timeout` in run_final_eval.sh) unwinds like Ctrl+C, so
    # GazeboSession stops the simulator it started.
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    exit_code = 1
    try:
        exit_code = main()
    except SystemExit as e:  # argparse (--help, usage errors)
        exit_code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except KeyboardInterrupt:
        print("[eval_dreamer] interrupted", flush=True)
        exit_code = 130
    except BaseException:
        import traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        # os._exit skips interpreter shutdown (embodied/portal worker threads could
        # keep it alive), so flush buffered output (e.g. argparse --help) first.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code if isinstance(exit_code, int) else 1)

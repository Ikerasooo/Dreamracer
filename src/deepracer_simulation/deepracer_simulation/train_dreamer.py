#!/usr/bin/env python3
"""
DreamerV3 training script for the DeepRacer simulation.

Components:
- utils.py: waypoint extraction, domain randomization, lap/progress
  tracking, reward functions and their configuration dataclasses.
- deepracer_env.py: EnvConfig and the DeepRacerEnv Gymnasium environment.
- train_dreamer.py (this file): builds the EnvConfig from the command line,
  creates the DreamerV3 agent and replay buffer, and runs the training
  loop, either on a single map or with in-process map rotation
  (--lifelong, supervised by lifelong_training.py).
"""

import sys
import os
import argparse
import functools
import pathlib
import rclpy
import ruamel.yaml as yaml
import numpy as np
import time
import shutil
import json
import pickle
import datetime
# Prevent JAX from pre-allocating all GPU memory
# (needed so subprocesses don't OOM when re-importing this module)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
import jax
import subprocess

# Startup info (guarded: subprocesses re-import this module)
if __name__ == "__main__":
    print(f"[Dreamer] JAX devices: {jax.devices()}")
    print("[Dreamer] Starting train_dreamer.py")

# DreamerV3 import path
from workspace_paths import DREAMER_ROOT, PKG_SRC_DIR, REPO_ROOT, RUNS_ROOT  # noqa: E402
dreamer_root = str(DREAMER_ROOT)
if os.path.exists(dreamer_root):
    sys.path.append(dreamer_root)
else:
    print(f"[Warning] Dreamer root not found at {dreamer_root}.")

import dreamerv3
import dreamerv3.agent 
import embodied
import embodied.envs.from_gym 
import elements 

from deepracer_env import DeepRacerEnv, EnvConfig
from utils import (
    extract_waypoints,
    DomainRandomizerConfig,
    LapTrackerConfig,
    ProgressTrackerConfig,
    RewardConfig,
)

class SafeDeepRacerEnv(DeepRacerEnv):
    """
    Thin wrapper around DeepRacerEnv that ensures clean cleanup on close.
    """
    def __init__(self, *args, **kwargs):
        self.node = None
        self.spin_thread = None
        super().__init__(*args, **kwargs)

    def close(self):
        try:
            if hasattr(self, 'node') and self.node:
                self.node.destroy_node()
        except Exception:
            pass


class ScoreLogger:
    """
    Logs per-episode score, length and termination type, and feeds the
    episode statistics to the SegmentTracker.
    """
    def __init__(self, segment_tracker=None):
        self.current_score = 0.0
        self.current_length = 0
        self.best_score = -9999.0
        self.last_score = 0.0
        self.episodes_completed = 0
        self.segment_tracker = segment_tracker
        

    def __call__(self, tran, worker):
        # Accumulate reward
        reward = float(tran['reward'])
        self.current_score += reward
        self.current_length += 1
        
        
        # Episode termination
        if tran['is_last']:
            self.episodes_completed += 1
            
            # Update best score
            if self.current_score > self.best_score:
                self.best_score = self.current_score
            
            self.last_score = self.current_score
            
            # Determine termination type
            is_crash = tran.get('is_terminal', False)
            term_type = "💥 CRASH" if is_crash else "🏁 COMPLETED"
            
            # Print detailed episode summary
            print(f"\n{'='*50}")
            print(f"🏎️  EPISODE #{self.episodes_completed} FINISHED - {term_type}")
            print(f"{'='*50}")
            print(f"   📊 Score:     {self.current_score:.2f}")
            print(f"   📏 Steps:     {self.current_length}")
            print(f"   📈 AvgRew:    {self.current_score / max(self.current_length, 1):.4f}")
            print(f"   🏆 Best:      {self.best_score:.2f}")
            print(f"{'='*50}\n")

            # Feed episode stats to segment tracker for checkpoint selection
            if self.segment_tracker:
                self.segment_tracker.add_episode(
                    self.current_score, self.current_length, bool(is_crash)
                )
            
            # Reset counters
            self.current_score = 0.0
            self.current_length = 0

class SegmentTracker:
    """
    Collects episode statistics in a rolling window for checkpoint quality
    estimation.
    
    A "segment" = one map in lifelong mode, or a window of episodes otherwise.
    
    Quality uses a rolling window that persists across segment boundaries,
    while segment-local stats are tracked separately for logging at swap time.
    
    Quality metric (additive):
        quality = mean_score - CRASH_WEIGHT * crash_rate
    
    mean_score already includes crash penalties from the reward function.
    The additive crash_rate term is a mild tiebreaker: 10 points per unit
    crash_rate (e.g., 100% crashes costs 10 points).

    Limitations:
    - WINDOW_SIZE=20, MIN_EPISODES=5: Work well for typical episode lengths
      (100-500 steps) and steps_per_map (10k-30k).  If episodes become much
      shorter or longer, consider scaling the window.
    - Cross-map score comparability: Different maps produce different score
      ranges.  A z-score normalization per segment could improve this, but
      adds complexity.  For now the rolling window smooths across 1-2 segment
      boundaries, which is acceptable for ranking within a single run.
    - Upgrade to eval-based selection: Replace get_quality() with actual
      rollout scores on held-out maps.  The BestCheckpointSelector interface
      is already decoupled, so only get_quality() needs changing.
    """

    WINDOW_SIZE = 20      # Rolling window for quality computation
    MIN_EPISODES = 5      # Minimum episodes before quality is considered valid
    CRASH_WEIGHT = 10.0   # Additive penalty per unit crash rate

    def __init__(self):
        # Rolling window (persists across segment boundaries)
        self._scores = []
        self._lengths = []
        self._crashes = []

        # Segment-local accumulators (reset at map swap)
        self._seg_scores = []
        self._seg_lengths = []
        self._seg_crashes = []
        self.segments_completed = 0

    def add_episode(self, score: float, length: int, is_crash: bool):
        """Record a completed episode."""
        # Rolling window
        self._scores.append(score)
        self._lengths.append(length)
        self._crashes.append(float(is_crash))
        if len(self._scores) > self.WINDOW_SIZE:
            self._scores.pop(0)
            self._lengths.pop(0)
            self._crashes.pop(0)

        # Segment-local
        self._seg_scores.append(score)
        self._seg_lengths.append(length)
        self._seg_crashes.append(float(is_crash))

    def get_quality(self):
        """
        Compute quality from rolling window.
        Returns (quality, info_dict) or (None, info_dict) if insufficient data.

        Formula:
            quality = mean_score - CRASH_WEIGHT * crash_rate

        The additive form keeps the crash penalty harmful even when mean_score is
        negative (common for short early-training episodes); a multiplicative
        factor such as ``mean_score * (1 - 0.3 * crash_rate)`` would invert it.

        CRASH_WEIGHT = 10 is mild: decisive for tiebreaking between two
        checkpoints with similar mean_score, but dominated by actual episode
        score for checkpoints that are clearly better (typical good episodes
        score 50-500).
        """
        n = len(self._scores)
        if n < self.MIN_EPISODES:
            return None, {'reason': f'only {n}/{self.MIN_EPISODES} episodes in window'}

        mean_score = float(np.mean(self._scores))
        crash_rate = float(np.mean(self._crashes))
        mean_length = float(np.mean(self._lengths))

        quality = mean_score - self.CRASH_WEIGHT * crash_rate

        info = {
            'quality': quality,
            'mean_score': mean_score,
            'crash_rate': crash_rate,
            'mean_length': mean_length,
            'window_episodes': n,
        }
        return quality, info

    def get_segment_summary(self):
        """Summary stats for the current segment (since last reset_segment)."""
        n = len(self._seg_scores)
        if n == 0:
            return {'segment_episodes': 0}
        return {
            'segment_episodes': n,
            'segment_mean_score': float(np.mean(self._seg_scores)),
            'segment_crash_rate': float(np.mean(self._seg_crashes)),
            'segment_mean_length': float(np.mean(self._seg_lengths)),
        }

    def reset_segment(self):
        """Reset segment-local accumulators. Called at map swap boundaries."""
        self.segments_completed += 1
        self._seg_scores.clear()
        self._seg_lengths.clear()
        self._seg_crashes.clear()


class BestCheckpointSelector:
    """
    Promotes the current agent weights to a separate 'best.ckpt' directory
    when rolling-window quality exceeds the previous best.

    - checkpoint.ckpt/latest  -> used for training resume (always most recent)
    - best.ckpt/latest        -> highest-quality checkpoint found during training

    Metadata is written to best_checkpoint_info.json for inspection.
    """

    def __init__(self, logdir, agent, logger_step):
        """
        Args:
            logdir: elements.Path — the run's log directory
            agent: the DreamerV3 agent (shared reference)
            logger_step: the logger.step counter
        """
        self.logdir = logdir
        self.logger_step = logger_step
        self.best_quality = -float('inf')
        self.best_step = None
        self.promotions = 0

        # Separate Checkpoint object — saves agent weights only
        self._ckpt = elements.Checkpoint(logdir / 'best.ckpt')
        self._ckpt.agent = agent

        # Load previous best info if resuming
        self._info_path = str(logdir / 'best_checkpoint_info.json')
        if os.path.exists(self._info_path):
            try:
                with open(self._info_path, 'r') as f:
                    prev = json.load(f)
                self.best_quality = prev.get('quality', -float('inf'))
                self.best_step = prev.get('step')
                self.promotions = prev.get('promotions', 0)
                print(f"[BestCkpt] Resumed: previous best quality={self.best_quality:.3f} "
                      f"at step={self.best_step}")
            except Exception as e:
                print(f"[BestCkpt] Could not load previous best info: {e}")

    def maybe_promote(self, segment_tracker, reason='periodic'):
        """
        Evaluate quality and promote if it beats the current best.

        Args:
            segment_tracker: SegmentTracker instance
            reason: tag for logging ('periodic', 'segment_boundary', 'final', etc.)

        Returns:
            True if promoted, False otherwise.
        """
        quality, info = segment_tracker.get_quality()
        step = int(self.logger_step)

        if quality is None:
            print(f"[BestCkpt] Skip ({reason}): {info.get('reason', '?')}")
            return False

        if quality > self.best_quality:
            old_quality = self.best_quality
            self.best_quality = quality
            self.best_step = step
            self.promotions += 1

            # Save agent to best.ckpt (lightweight — no replay)
            self._ckpt.save()

            # Write human-readable metadata
            meta = {
                'quality': float(quality),
                'previous_quality': float(old_quality) if old_quality > -float('inf') else None,
                'step': step,
                'promotions': self.promotions,
                'reason': reason,
                'timestamp': datetime.datetime.now().isoformat(),
            }
            meta.update({
                k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                for k, v in info.items()
            })
            meta['segment'] = segment_tracker.get_segment_summary()
            meta['segments_completed'] = segment_tracker.segments_completed

            with open(self._info_path, 'w') as f:
                json.dump(meta, f, indent=2)

            print(f"[BestCkpt] PROMOTED ({reason}) step={step}: "
                  f"quality={quality:.3f} (prev={old_quality:.3f}) | "
                  f"mean_score={info['mean_score']:.2f}, "
                  f"crash={info['crash_rate']:.0%}, "
                  f"mean_len={info['mean_length']:.0f}")
            return True
        else:
            print(f"[BestCkpt] No promotion ({reason}) step={step}: "
                  f"quality={quality:.3f} <= best={self.best_quality:.3f}")
            return False
        

def make_stream(replay, config, mode='train'):
    """
    Proper Dreamer stream pipeline: Stateless → Consec.
    Matches upstream dreamerv3/main.py make_stream().
    Consec produces the 'consec' field automatically.
    """
    fn = functools.partial(replay.sample, config.batch_size, mode)
    stream = embodied.streams.Stateless(fn)
    stream = embodied.streams.Consec(
        stream,
        length=config.batch_length if mode == 'train' else config.report_length,
        consec=config.consec_train if mode == 'train' else config.consec_report,
        prefix=config.replay_context,
        strict=(mode == 'train'),
        contiguous=True,
    )
    return stream


def wrap_env(env, config):
    """
    Apply standard embodied wrappers.
    
    IMPORTANT: NormalizeAction wrapper converts agent's [-1, 1] output
    to the environment's actual action ranges:
    - Steering: [-1, 1] -> [-1, 1] (no change)
    - Throttle: [-1, 1] -> [0, max_throttle]
    """
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.NormalizeAction(env, name)
    env = embodied.wrappers.UnifyDtypes(env)
    env = embodied.wrappers.CheckSpaces(env)
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.ClipAction(env, name)
    return env


def make_env(config, index, world_name, dae_path, env_config=None, **overrides):
    """
    Create a DeepRacer environment wrapped for DreamerV3.
    
    Args:
        config: DreamerV3 config
        index: Environment index (for multi-env setups)
        world_name: Gazebo world name
        dae_path: Path to track DAE file
        env_config: EnvConfig instance (uses training defaults if None)
    """
    # Procedural tracks: the DAE centerline is dashed (the gaps fragment the
    # waypoints), so use the dense waypoints.npy written by
    # create_procedural_world.py (uniform 0.05 m spacing) instead.
    if world_name == 'procedural_track':
        # Try package share first, then source tree
        waypoints_npy = None
        
        try:
            from ament_index_python.packages import get_package_share_directory
            pkg_share = get_package_share_directory('deepracer_simulation')
            candidate = os.path.join(pkg_share, 'models', 'procedural_track', 'waypoints.npy')
            if os.path.exists(candidate):
                waypoints_npy = candidate
        except Exception:
            pass
        
        if not waypoints_npy:
            candidate = str(PKG_SRC_DIR / "models" / "procedural_track" / "waypoints.npy")
            if os.path.exists(candidate):
                waypoints_npy = candidate
        
        if waypoints_npy and os.path.exists(waypoints_npy):
            waypoints_raw = np.load(waypoints_npy)
            # Ensure Nx2 shape (the .npy is already 2D from create_procedural_world)
            waypoints = waypoints_raw[:, :2] if waypoints_raw.shape[1] > 2 else waypoints_raw
            thickness = 1.20  # Standard DeepRacer track width
            # Calculate track length from waypoint distances
            diffs = np.diff(waypoints, axis=0)
            segment_lengths = np.linalg.norm(diffs, axis=1)
            track_length = float(np.sum(segment_lengths))
            print(f"[make_env] Procedural track: loaded {len(waypoints)} waypoints from {waypoints_npy}")
            print(f"[make_env]   Track length: {track_length:.1f}m, spacing: {track_length/len(waypoints):.3f}m")
        else:
            print(f"[make_env] WARNING: waypoints.npy not found for procedural_track, falling back to DAE parsing")
            waypoints, thickness, track_length = extract_waypoints(dae_path)
    else:
        # Static worlds: parse waypoints from DAE centerline as before
        waypoints, thickness, track_length = extract_waypoints(dae_path)
    
    # Use provided config or create training config
    if env_config is None:
        env_config = EnvConfig.training()
    
    # Create environment with modular config
    env = SafeDeepRacerEnv(
        waypoints=waypoints,
        thickness=thickness,
        track_length=track_length,
        world_name=world_name,
        config=env_config,
    )
    
    # Wrap for DreamerV3
    env = embodied.envs.from_gym.FromGym(env, obs_key='image')
    return wrap_env(env, config)


def make_agent(config, env_obs_space, env_act_space):
    act_space = {k: v for k, v in env_act_space.items() if k != 'reset'}
    obs_space = {k: v for k, v in env_obs_space.items() if not k.startswith('log/')}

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


def make_replay(config, logdir):
    directory = elements.Path(logdir) / 'replay'
    total_length = config.batch_length + config.replay_context
    capacity = int(config.replay.size)
    
    kwargs = dict(
        length=total_length,
        capacity=capacity,
        chunksize=config.replay.chunksize,
        directory=directory,
        online=config.replay.online,
    )
    
    # Recency-biased sampling (used for lifelong training)
    if config.replay.fracs.uniform < 1:
        recency = 1.0 / np.arange(1, capacity + 1) ** config.replay.recexp
        selectors = embodied.replay.selectors
        kwargs['selector'] = selectors.Mixture(dict(
            uniform=selectors.Uniform(),
            priority=selectors.Prioritized(**config.replay.prio),
            recency=selectors.Recency(recency),
        ), config.replay.fracs)
    
    return embodied.Replay(**kwargs)


def make_logger(config, logdir):
    step = elements.Counter()
    outputs = [
        elements.logger.TerminalOutput(),
        elements.logger.JSONLOutput(logdir, 'metrics.jsonl'),
        elements.logger.TensorBoardOutput(logdir),
    ]
    return elements.Logger(step, outputs)

# Partial pretrained loading: regex patterns for common transfer scopes.
# Keys in agent.params are prefixed by module name (e.g. enc/..., dyn/...).
PRELOAD_GROUPS = {
    'world_model':     r'^(enc|dyn|dec)/',     # visual encoder + dynamics + decoder
    'world_model_con': r'^(enc|dyn|dec|con)/', # + continue head
}


def preload_world_model(agent, donor_logdir, regex, *, use_best=False):
    """
    Load selected parameters from a donor checkpoint into the current agent,
    WITHOUT restoring counters/optimizer state.

    This is NOT resume. It copies parameter tensors that match `regex` from
    the donor into the agent, while leaving everything else (policy, value,
    reward, optimizer, counters) at their freshly-initialized values.

    Safety guarantees:
    - Counters (n_updates, n_batches, n_actions) are preserved at their
      pre-call (fresh) values. agent.load() unconditionally overwrites them,
      so we save/restore around the call.
    - Shape mismatches cause an explicit error before any mutation.
    - policy_params are refreshed by agent.load() after param update,
      so enc/dyn/dec changes propagate to the policy-side copies.

    Args:
        agent:       The embodied.jax.Agent instance (already initialized).
        donor_logdir: Path (str or elements.Path) to the donor run directory.
        regex:       Compiled or string regex for re.match against param keys.
        use_best:    If True, load from best.ckpt instead of checkpoint.ckpt.
    """
    import re as _re
    import pickle

    donor_logdir = elements.Path(str(donor_logdir))
    ckpt_name = 'best.ckpt' if use_best else 'checkpoint.ckpt'
    ckpt_dir = donor_logdir / ckpt_name

    # 1. Resolve the donor checkpoint path
    latest_file = ckpt_dir / 'latest'
    if not latest_file.exists():
        raise FileNotFoundError(
            f"[Preload] No '{ckpt_name}/latest' in {donor_logdir}. "
            f"Is this a valid training logdir?")
    with open(str(latest_file), 'r') as f:
        latest_folder = f.read().strip()
    ckpt_path = ckpt_dir / latest_folder

    done_file = ckpt_path / 'done'
    if not done_file.exists():
        raise FileNotFoundError(
            f"[Preload] Checkpoint at {ckpt_path} is incomplete (no 'done' file).")

    # 2. Load the donor agent data (params + counters)
    agent_pkl = ckpt_path / 'agent.pkl'
    if not agent_pkl.exists():
        raise FileNotFoundError(
            f"[Preload] No agent.pkl in {ckpt_path}")

    print(f"[Preload] Loading donor checkpoint from {ckpt_path}")
    with open(str(agent_pkl), 'rb') as f:
        donor_data = pickle.load(f)

    donor_params = donor_data['params']
    donor_counters = donor_data.get('counters', {})
    print(f"[Preload] Donor has {len(donor_params)} param groups, "
          f"counters: updates={donor_counters.get('updates', '?')}, "
          f"actions={donor_counters.get('actions', '?')}")

    # 3. Filter donor params by regex
    pattern = _re.compile(regex)
    matched_keys = [k for k in donor_params if pattern.match(k)]

    if not matched_keys:
        raise ValueError(
            f"[Preload] Regex '{regex}' matched 0 keys in donor. "
            f"Available keys: {sorted(donor_params.keys())}")

    # 4. Shape validation before loading
    current_params = agent.params
    mismatches = []
    missing_in_agent = []
    for k in matched_keys:
        if k not in current_params:
            missing_in_agent.append(k)
            continue
        donor_shape = donor_params[k].shape
        agent_shape = current_params[k].shape
        if donor_shape != agent_shape:
            mismatches.append((k, donor_shape, agent_shape))

    if missing_in_agent:
        raise ValueError(
            f"[Preload] {len(missing_in_agent)} donor keys not in current agent: "
            f"{missing_in_agent[:10]}... "
            f"Architectures are incompatible (different model config?).")

    if mismatches:
        msg = "\n".join(
            f"  {k}: donor={ds} vs agent={as_}" for k, ds, as_ in mismatches[:10])
        raise ValueError(
            f"[Preload] Shape mismatches detected ({len(mismatches)} keys):\n{msg}\n"
            f"Architectures are incompatible (different model config?).")

    # 5. Build minimal load data with only the matched keys
    # We construct a data dict that agent.load(data, regex=...) expects,
    # but with zeroed counters so the fresh state is not contaminated.
    # After calling agent.load(), we restore the agent's pre-call counters.

    # Save current fresh counters
    fresh_updates = int(agent.n_updates)
    fresh_batches = int(agent.n_batches)
    fresh_actions = int(agent.n_actions)

    # Build data with dummy counters (will be overwritten, then restored)
    load_data = {
        'params': donor_params,  # Full donor params — agent.load filters by regex
        'counters': {'updates': 0, 'batches': 0, 'actions': 0},
    }

    # 6. Load params via agent.load (handles sharding + policy_params sync)
    agent.load(load_data, regex=regex)

    # 7. Restore fresh counters (agent.load overwrites them unconditionally)
    with agent.n_updates.lock:
        agent.n_updates.value = fresh_updates
    with agent.n_batches.lock:
        agent.n_batches.value = fresh_batches
    with agent.n_actions.lock:
        agent.n_actions.value = fresh_actions

    # 8. Report
    print(f"[Preload] SUCCESS: Loaded {len(matched_keys)} parameter groups "
          f"matching '{regex}'")
    print(f"[Preload]   Transferred: {sorted(set(k.split('/')[0] for k in matched_keys))}")
    print(f"[Preload]   Kept fresh:  counters={{'updates': {fresh_updates}, "
          f"'batches': {fresh_batches}, 'actions': {fresh_actions}}}")
    print(f"[Preload]   NOT loaded:  "
          f"{sorted(set(k.split('/')[0] for k in current_params if not pattern.match(k)))}")


def create_training_config(args) -> EnvConfig:
    """Create environment configuration based on command-line arguments."""
    
    # Select domain randomization config based on level
    if args.domain_rand:
        if args.rand_level == 'light':
            dr_config = DomainRandomizerConfig.light()
        elif args.rand_level == 'aggressive':
            dr_config = DomainRandomizerConfig.aggressive()
        else:
            dr_config = DomainRandomizerConfig.medium()
        dr_config.enabled = True
    else:
        dr_config = DomainRandomizerConfig(enabled=False)
    
    # Select reward preset
    reward_presets = {
        'complete': RewardConfig.complete,
        'center_progress': RewardConfig.center_progress,
        'speed': RewardConfig.speed,
    }
    reward_config = reward_presets[args.reward_preset]()

    # For random spawn, use progress tracking instead of lap tracking
    if args.random_spawn:
        return EnvConfig(
            max_steps=args.max_episode_steps,
            action_repeat=2,
            random_spawn=True,
            num_spawn_points=30,
            bidirectional=True,  # Both track directions
            domain_randomization=args.domain_rand,
            lap_based_termination=False,  # Use progress instead
            domain_rand_config=dr_config,
            progress_tracker_config=ProgressTrackerConfig(
                enabled=True,
                target_progress=args.target_progress,
                progress_bonus=0.05,
                completion_bonus=50.0,
            ),
            reward_config=reward_config,
            max_throttle=args.max_throttle,
        )
    else:
        return EnvConfig(
            max_steps=args.max_episode_steps,
            action_repeat=2,
            random_spawn=False,
            domain_randomization=args.domain_rand,
            lap_based_termination=args.lap_based,
            domain_rand_config=dr_config,
            lap_tracker_config=LapTrackerConfig(
                enabled=args.lap_based,
                max_laps=args.max_laps,
                lap_completion_bonus=100.0,
                min_waypoints_for_lap=0.5,
            ),
            reward_config=reward_config,
            max_throttle=args.max_throttle,
        )

def main():
    parser = argparse.ArgumentParser(description='Train DreamerV3 on DeepRacer')
    
    # Basic arguments
    default_logdir = os.getenv("DREAMER_LOGDIR", str(RUNS_ROOT))
    parser.add_argument('--logdir', type=str, default=default_logdir)
    parser.add_argument('--world', type=str, default='2022_april_open')
    parser.add_argument('--steps', type=int, default=400000)
    parser.add_argument('--seed', type=int, default=0,
                        help='Run seed. Sets the DreamerV3 config seed (network '
                             'init / JAX RNG) AND, in --lifelong mode, seeds the '
                             'procedural map curriculum so a given seed fully '
                             'reproduces both. Default 0 = original behavior.')
    parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    
    # Environment configuration
    parser.add_argument('--domain-rand', action='store_true', default=False,
                        help='Enable domain randomization (default: False)')
    parser.add_argument('--no-domain-rand', action='store_false', dest='domain_rand',
                        help='Disable domain randomization')
    
    parser.add_argument('--lap-based', action='store_true', default=True,
                        help='Enable lap-based termination (default: True)')
    parser.add_argument('--no-lap-based', action='store_false', dest='lap_based',
                        help='Disable lap-based termination')
    
    parser.add_argument('--random-spawn', action='store_true', default=False,
                        help='Enable random spawn positions')
    
    parser.add_argument('--max-throttle', type=float, default=4.0,
                        help='Maximum throttle value (default: 4.0)')
    
    parser.add_argument('--max-laps', type=int, default=3,
                        help='Number of laps per episode (default: 3)')
    # Domain randomization level
    parser.add_argument('--rand-level', type=str, default='light',
                        choices=['light', 'medium', 'aggressive'],
                        help='Domain randomization level (default: light)')
    # --continue-training: reuse the same logdir (lifelong training)
    parser.add_argument('--continue-training', action='store_true', default=False,
                        help='Continue training in the SAME logdir (for lifelong training). '
                             'Uses logdir as-is, auto-loads checkpoint if present.')
    
    # --lifelong: in-process map rotation
    parser.add_argument('--lifelong', action='store_true', default=False,
                        help='Enable lifelong mode: rotate procedural tracks every --steps-per-map env steps '
                             'WITHOUT restarting the training process.')
    parser.add_argument('--steps-per-map', type=int, default=30000,
                        help='Env steps per map in lifelong mode (default: 30000). '
                             'Map rotation waits for the current episode to finish.')
    parser.add_argument('--track-style', type=str, default='technical',
                        choices=['technical', 'fast', 'mixed', 'random'],
                        help='Procedural track style for lifelong mode (default: technical)')
    # Episode length control
    parser.add_argument('--max-episode-steps', type=int, default=2000,
                        help='Max steps per episode (default: 2000). '
                             'With action_repeat=2, this means ~1000 agent decisions.')
    parser.add_argument('--target-progress', type=float, default=75.0,
                        help='Meters of forward progress per episode with --random-spawn '
                             '(default: 75.0m ≈ 1.3 laps on a 57m track).')
    # Reward preset
    parser.add_argument('--reward-preset', type=str, default='complete',
                        choices=['complete', 'center_progress', 'speed'],
                        help='Reward function preset (default: complete). '
                             'complete = rich multi-component reward; '
                             'center_progress = centering+progress dominant, safe driving; '
                             'speed = aggressive speed-seeking ablation.')
    # Partial pretrained loading — initialize world model from another run
    parser.add_argument('--preload-from', type=str, default=None, metavar='LOGDIR',
                        help='Donor run logdir to preload selected params from. '
                             'Creates a FRESH run (new logdir, step=0) but initializes '
                             'selected model components from the donor checkpoint. '
                             'Default loads world model only (enc+dyn+dec). '
                             'Incompatible with --resume and --continue-training.')
    parser.add_argument('--preload-groups', type=str, default='world_model',
                        choices=['world_model', 'world_model_con', 'custom'],
                        help='Which parameter groups to preload (default: world_model). '
                             'world_model = enc+dyn+dec; '
                             'world_model_con = enc+dyn+dec+con; '
                             'custom = use --preload-regex.')
    parser.add_argument('--preload-regex', type=str, default=None,
                        help='Custom regex for parameter keys to preload '
                             '(only used with --preload-groups=custom). '
                             'Applied via re.match against param key names like enc/..., dyn/..., etc.')
    
    args = parser.parse_args()
    # Validate mutually exclusive initialization modes
    if args.preload_from:
        if args.resume:
            print("[Dreamer] ERROR: --preload-from and --resume are mutually exclusive.")
            sys.exit(1)
        if args.continue_training:
            print("[Dreamer] ERROR: --preload-from and --continue-training are mutually exclusive.")
            sys.exit(1)
    # Do not initialize ROS 2 here: each environment calls rclpy.init() in its
    # own process, so subprocesses get fresh ROS 2 contexts.

    # Load DreamerV3 configuration
    dreamer_module_path = pathlib.Path(dreamerv3.__file__).parent
    config_file = dreamer_module_path / 'configs.yaml'
    
    with open(config_file, 'r') as f:
        configs = yaml.YAML(typ='safe').load(f)
    
    config = elements.Config(configs['defaults'])
    config = config.update(configs['size12m']) 
    
    # Setup logging directory
    base_logdir = os.path.expanduser(args.logdir)
    
    # Build descriptive run name with training configuration
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create descriptive suffix with key training parameters
    config_suffix = f"{args.world}_thr{args.max_throttle:.1f}_r{args.reward_preset}"
    if args.domain_rand:
        config_suffix += "_dr"  # domain randomization
    if args.lap_based:
        config_suffix += f"_lap{args.max_laps}"
    if args.random_spawn:
        config_suffix += "_rspawn"
    if args.preload_from:
        # PRELOAD MODE: fresh run in the provided logdir, step=0, then lifelong training
        final_logdir = base_logdir
        print(f"[Dreamer] PRELOAD MODE: new lifelong run with a pretrained world model")
        print(f"[Dreamer] PRELOAD MODE: donor: {args.preload_from}")
        print(f"[Dreamer] PRELOAD MODE: target: {final_logdir}")
        os.makedirs(final_logdir, exist_ok=True)
    elif args.continue_training or args.lifelong:
        final_logdir = base_logdir
        print(f"[Dreamer] CONTINUE MODE: reusing logdir {final_logdir}")
    elif args.resume:
        run_name = f"{timestamp}_{config_suffix}_resume"
        source_logdir = base_logdir
        parent_dir = pathlib.Path(source_logdir).parent
        final_logdir = os.path.join(parent_dir, run_name)
        print(f"[Dreamer] RESUME MODE: source: {source_logdir}")
        print(f"[Dreamer] RESUME MODE: target: {final_logdir}")
        os.makedirs(final_logdir, exist_ok=True)
        if os.path.exists(os.path.join(source_logdir, 'config.yaml')):
             shutil.copy(os.path.join(source_logdir, 'config.yaml'), os.path.join(final_logdir, 'config.yaml'))
        src_replay = os.path.join(source_logdir, 'replay')
        dst_replay = os.path.join(final_logdir, 'replay')
        def copy_recursive_hardlink(src, dst):
            if not os.path.exists(dst):
                os.makedirs(dst)
            for item in os.listdir(src):
                s = os.path.join(src, item)
                d = os.path.join(dst, item)
                if os.path.isdir(s):
                    copy_recursive_hardlink(s, d)
                else:
                    if not os.path.exists(d):
                        try:
                            os.link(s, d)
                        except OSError:
                            shutil.copy2(s, d)
        if os.path.exists(src_replay):
            print(f"[Dreamer] Hard-linking replay buffer from {src_replay} to {dst_replay}...")
            copy_recursive_hardlink(src_replay, dst_replay)
            print("[Dreamer] Replay buffer linked.")
    else:
        run_name = f"{timestamp}_{config_suffix}"
        final_logdir = os.path.join(base_logdir, run_name)
        print(f"[Dreamer] NEW TRAINING RUN: {final_logdir}")

    # Run configuration (applies to all modes)
    config = config.update({
        'logdir': final_logdir,
        'task': 'deepracer_track',
        'seed': args.seed,             # run seed (network init / JAX RNG)
        'run.train_ratio': 64,
        'run.log_every': 300,
        'run.save_every': 10000,
        'run.report_every': 2000,
        'batch_size': 16,
        'batch_length': 48,
        'replay_context': 1,
        'consec_train': 1,             # needed by make_stream
        'consec_report': 1,            # needed by make_stream
        'replay.size': 1e6,
        'replay.fracs': {'uniform': 0.8, 'priority': 0.0, 'recency': 0.2},
        'replay.recexp': 1.0,
        'run.envs': 1,
        'run.actor_batch': 1,
        'jax.prealloc': False,
    })

    DRIVER_CHUNK = 16  # env steps per driver call (decoupled from train_ratio)

    logdir = elements.Path(config.logdir)
    logdir.mkdir()
    config.save(logdir / 'config.yaml')
    
    # Resolve mesh path dynamically
    dae_path = None
    
    try:
        from ament_index_python.packages import get_package_share_directory
        pkg_share = get_package_share_directory('deepracer_simulation')
        candidate = os.path.join(pkg_share, "meshes", args.world, f"{args.world}.dae")
        if os.path.exists(candidate):
            dae_path = candidate
            print(f"[DeepRacer] Found track mesh in package share: {dae_path}")
    except Exception as e:
        print(f"[DeepRacer] Could not resolve package share: {e}")

    if not dae_path:
        candidate = str(PKG_SRC_DIR / "meshes" / args.world / f"{args.world}.dae")
        if os.path.exists(candidate):
            dae_path = candidate
            print(f"[DeepRacer] Found track mesh in source path: {dae_path}")
    
    if not dae_path or not os.path.exists(dae_path):
        print(f"[Error] Could not find track mesh for world '{args.world}'.")
        sys.exit(1)

    # Environment configuration shared by all environments.
    env_config = create_training_config(args)
    
    # Print configuration summary
    print("\n" + "="*60)
    print("🏎️  DEEPRACER TRAINING CONFIGURATION")
    print("="*60)
    print(f"  World:              {args.world}")
    print(f"  Domain Rand:        {'✅ ' + args.rand_level.upper() if env_config.domain_randomization else '❌ DISABLED'}")
    
    if env_config.random_spawn:
        print(f"  Random Spawn:       ✅ ENABLED ({env_config.num_spawn_points} points)")
        print(f"  Bidirectional:      ✅ ENABLED" if env_config.bidirectional else "  Bidirectional:      ❌")
        print(f"  Progress Target:    {env_config.progress_tracker_config.target_progress} m")
    else:
        print(f"  Random Spawn:       ❌ DISABLED (start line only)")
        print(f"  Lap-Based Term:     {'✅ ENABLED' if env_config.lap_based_termination else '❌ DISABLED'}")
        print(f"  Max Laps:           {env_config.lap_tracker_config.max_laps}")
    
    print(f"  Max Throttle:       {env_config.max_throttle:.1f}")
    print(f"  Action Repeat:      {env_config.action_repeat}")
    print(f"  Reward Preset:      {args.reward_preset}")
    rc = env_config.reward_config
    print(f"    speed_scale={rc.speed_scale}, speed_max={rc.speed_max_reward}, "
          f"progress_scale={rc.progress_scale}")
    print(f"    centering_sharp={rc.centering_sharpness}, center_bonus={rc.center_reward_scale}, "
          f"edge_pen={rc.edge_penalty_scale}")
    print("="*60 + "\n")
    
    # Create components
    logger = make_logger(config, logdir)
    replay = make_replay(config, logdir)
    
    env_fn = functools.partial(
        make_env,
        config=config,
        world_name=args.world,
        dae_path=dae_path,
        env_config=env_config,
    )

    import collections as _collections

    _episodes = _collections.defaultdict(elements.Agg)

    def logfn(tran, worker):
        """Upstream-style episode statistics logging."""
        ep = _episodes[worker]
        if tran['is_first']:
            ep.reset()
        ep.add('score', tran['reward'], agg='sum')
        ep.add('length', 1, agg='sum')
        if tran['is_last']:
            result = ep.result()
            logger.add({
                'score': result.pop('score'),
                'length': result.pop('length'),
            }, prefix='episode')


    # Segment tracker for checkpoint quality estimation
    segment_tracker = SegmentTracker()

    # Create score_logger (feeds episode stats to segment_tracker)
    score_logger = ScoreLogger(segment_tracker=segment_tracker)

    # The driver spawns the env in a subprocess; read the spaces from it.
    driver = embodied.Driver([lambda: env_fn(index=0)])
    # Callbacks are registered later by register_driver_callbacks().

    obs_space = driver.obs_space
    act_space = driver.act_space

    agent = make_agent(config, obs_space, act_space)


    checkpoint = elements.Checkpoint(logdir / 'checkpoint.ckpt')
    checkpoint.step = logger.step
    checkpoint.agent = agent
    checkpoint.replay = replay
    
    if args.preload_from:
        # PRELOAD MODE: if logdir already has a checkpoint, continue from it;
        # otherwise initialize from donor and save step-0 checkpoint.
        if checkpoint.exists():
            print(f"[Dreamer] PRELOAD/LIFELONG: Existing checkpoint found in {logdir}, loading it.")
            checkpoint.load_or_save()
            print(f"[Dreamer] PRELOAD/LIFELONG: Checkpoint loaded. Step: {int(logger.step)}")
        else:
            if args.preload_groups == 'custom':
                if not args.preload_regex:
                    print("[Dreamer] ERROR: --preload-groups=custom requires --preload-regex")
                    sys.exit(1)
                preload_regex = args.preload_regex
            else:
                preload_regex = PRELOAD_GROUPS[args.preload_groups]

            print(f"[Dreamer] PRELOAD: group={args.preload_groups}, regex='{preload_regex}'")
            try:
                preload_world_model(agent, args.preload_from, preload_regex)
            except (FileNotFoundError, ValueError) as e:
                print(f"[Dreamer] PRELOAD FAILED: {e}")
                sys.exit(1)

            checkpoint.save()
            print(f"[Dreamer] PRELOAD: Initial checkpoint saved (step=0).")
    elif args.continue_training or args.lifelong:
        # LIFELONG / CONTINUE MODE: auto-load if checkpoint exists, otherwise start fresh
        if checkpoint.exists():
            print(f"[Dreamer] CONTINUE: loading existing checkpoint...")
            checkpoint.load_or_save()
            print(f"[Dreamer] CONTINUE: checkpoint loaded. Step: {int(logger.step)}")
        else:
            print("[Dreamer] CONTINUE: No checkpoint found, starting fresh.")
            checkpoint.save()
    elif args.resume:
        source_ckpt_dir = elements.Path(source_logdir) / 'checkpoint.ckpt'
        
        latest_file = source_ckpt_dir / 'latest'
        if latest_file.exists():
            with open(latest_file, 'r') as f:
                latest_folder = f.read().strip()
            source_ckpt_path = source_ckpt_dir / latest_folder
            
            print(f"[Dreamer] Loading checkpoint from {source_ckpt_path}")
            checkpoint.load(source_ckpt_path, keys=['step', 'agent', 'replay'])
            print("[Dreamer] Checkpoint loaded.")
        else:
             print(f"[Dreamer] ERROR: no 'latest' file found in {source_ckpt_dir}")
             sys.exit(1)    

    elif not args.resume and checkpoint.exists():
        print(f"[Dreamer] Unexpected checkpoint found in the new run directory.")
    else:
        print("[Dreamer] Starting from scratch.")

    # Best checkpoint selector — separate from main checkpoint.
    # Saves agent-only to logdir/best.ckpt/ when rolling-window quality improves.
    best_selector = BestCheckpointSelector(logdir, agent, logger.step)

    # Proper Dreamer stream pipeline (Stateless → Consec → Prefetch)
    _stream_train = make_stream(replay, config, mode='train')
    _stream_report = make_stream(replay, config, mode='report')
    # IMPORTANT: Do NOT call iter() yet. Prefetch worker starts on iter()
    # and immediately does device_put to GPU, which contends with agent.policy().
    _prefetch_train = agent.stream(_stream_train)
    _prefetch_report = agent.stream(_stream_report)
    _dataset_iter = None       # Lazily initialized for train
    _report_iter = None        # Lazily initialized for report
    train_carry = agent.init_train(config.batch_size)
    report_carry = agent.init_report(config.batch_size)

    report_len = config.report_length + config.replay_context
    @jax.jit
    def prepare_report_batch(batch):
        sliced = {k: v[:, :report_len] for k, v in batch.items() if k != 'seed'}
        sliced['seed'] = batch['seed']
        return sliced

    seq_len = config.batch_length + config.replay_context
    min_steps = config.batch_size * seq_len
    
    first_train_call = True

    # train_ratio=64 means 64 replayed transitions per env transition.
    # Each agent.train() processes batch_size * batch_length transitions.
    # Train once every (batch_size * batch_length / train_ratio) env steps.
    _batch_steps = config.batch_size * config.batch_length  # 16 * 48 = 768
    _train_every = max(1, round(_batch_steps / config.run.train_ratio))  # 768/64 = 12
    _env_step_counter = 0
    print(f"[TrainRatio] Training every {_train_every} env steps "
          f"(batch_steps={_batch_steps}, train_ratio={config.run.train_ratio})")

    def train_step(tran, worker):
        nonlocal train_carry, first_train_call, _env_step_counter, _dataset_iter
        
        _env_step_counter += 1
        if _env_step_counter % _train_every != 0:
            return  # Not time to train yet — respect the train ratio
        
        if len(replay) > min_steps:
            try:
                # Lazy init: start Prefetch worker only when we actually need data.
                # This avoids GPU contention during the initial driver steps.
                if _dataset_iter is None:
                    print("[Train] Starting dataset prefetch...", flush=True)
                    _dataset_iter = iter(_prefetch_train)
                    print("[Train] Dataset prefetch started.", flush=True)

                batch = next(_dataset_iter)
                if first_train_call:
                    print("[Train] Compiling the JAX train step (first call)...", flush=True)
                
                t0 = time.time()
                train_carry, _, metrics = agent.train(train_carry, batch)
                dt = time.time() - t0
                
                if first_train_call:
                    print(f"[Train] JAX train step compiled ({dt:.1f}s)", flush=True)
                    first_train_call = False
                elif dt > 30.0:
                    print(f"[Train] ⚠ agent.train() took {dt:.1f}s", flush=True)

                step_val = int(logger.step)
                if step_val % config.run.log_every == 0:
                    logger.add(metrics)

            except Exception as e:
                print(f"[Train] CRITICAL ERROR: {e}")
                import traceback
                traceback.print_exc()
                os._exit(1)


    # Lifelong map rotation: count env steps on the current map; when the budget
    # is reached, set a pending flag and swap the map only when the current
    # episode ends (is_last), so no replay trajectory is cut in half.
    steps_on_current_map = 0
    episodes_on_current_map = 0
    maps_completed = 0
    current_track_id = "initial"  # track identifier for diagnostics
    _rotation_pending = False     # True once step budget exhausted, waiting for ep end
    # Reproducible map curriculum: all rotation map seeds are drawn from one RNG
    # seeded by the run seed, so a given --seed reproduces the track sequence.
    import random as _maprandom
    _map_rng = _maprandom.Random(args.seed)

    def lifelong_step_counter(tran, worker):
        nonlocal steps_on_current_map, episodes_on_current_map, _rotation_pending
        steps_on_current_map += 1
        if tran['is_last']:
            episodes_on_current_map += 1
            if steps_on_current_map >= args.steps_per_map:
                _rotation_pending = True
    

    def register_driver_callbacks(drv):
        """Register ALL driver callbacks. Called for initial driver and after swaps."""
        drv.on_step(lambda tran, _: replay.add(tran))
        drv.on_step(score_logger)
        drv.on_step(logfn)
        drv.on_step(lambda tran, _: logger.step.increment())
        drv.on_step(train_step)
        if args.lifelong:
            drv.on_step(lifelong_step_counter)

    # Single point of initial registration:
    register_driver_callbacks(driver)
    driver.reset(agent.init_policy)

    # Pre-fill replay buffer (MUST be after register_driver_callbacks
    # so that replay.add callback is active)
    if len(replay) < 1000:
        print("[Dreamer] Pre-filling the replay buffer (1000 steps)...")
        def random_schema_policy(state, obs):
            new_state, act, outs = agent.policy(state, obs, mode='train')
            random_action = np.random.uniform(-1.0, 1.0, size=(1, 2)).astype(np.float32)
            random_action[0, 1] = np.random.uniform(0.5, 1.0)
            act = {'action': random_action}
            return new_state, act, outs

        driver(random_schema_policy, steps=1000)
        print(f"[Dreamer] Pre-fill complete.")

    
    def generate_and_swap_track(track_style):
        """Generate new procedural track, signal supervisor, wait for Gazebo, swap env."""
        nonlocal driver, _env_step_counter, current_track_id

        seed = _map_rng.randint(1, 999_999)

        print(f"\n[Lifelong] {'='*50}")
        print(f"[Lifelong] 🗺️  Generating new track (seed={seed}, style={track_style})")
        print(f"[Lifelong] {'='*50}")
        
        # 1. Generate track files (with retry for arena fit)
        max_gen_retries = 5
        gen_result = None
        
        for gen_attempt in range(max_gen_retries):
            gen_result = subprocess.run(
                [sys.executable, 
                 os.path.join(os.path.dirname(__file__), 'create_procedural_world.py'),
                 '--seed', str(seed), '--style', track_style],
                cwd=os.path.dirname(__file__),
                capture_output=True, text=True, timeout=120,
            )
            if gen_result.returncode != 0:
                print(f"[Lifelong] ERROR generating track: {gen_result.stderr[:500]}")
                return False
            
            # Check if track fits the background arena
            if "TRACK_DOESNT_FIT" not in gen_result.stdout:
                break  # Track fits — proceed
            
            # Track too big for both arenas — try a different seed (still
            # from the seeded RNG, so the curriculum stays reproducible).
            seed = _map_rng.randint(1, 999_999)
            print(f"[Lifelong] Track didn't fit arena, retrying with seed={seed} "
                  f"(attempt {gen_attempt + 2}/{max_gen_retries})")
        
        for line in gen_result.stdout.splitlines():
            if line.strip().startswith("✓") or line.strip().startswith("⚠"):
                print(f"[Lifelong]   {line.strip()}")
        
        # 2. Close old driver BEFORE Gazebo restart (prevents stale connections)
        print(f"[Lifelong] Closing old environment...")
        try:
            driver.close()
        except Exception as e:
            print(f"[Lifelong] Warning closing old driver: {e}")
        
        # 3. Signal supervisor to restart Gazebo with new mesh
        print(f"[Lifelong] GAZEBO_RESTART_NEEDED", flush=True)
        
        # 4. Wait for supervisor to restart Gazebo
        sentinel = str(REPO_ROOT / ".gazebo_ready")   # written by lifelong_training.py
        if os.path.exists(sentinel):
            os.remove(sentinel)
        
        print(f"[Lifelong] Waiting for Gazebo restart...")
        wait_start = time.time()
        timeout = 60
        while not os.path.exists(sentinel):
            if time.time() - wait_start > timeout:
                print(f"[Lifelong] ERROR: Gazebo restart timeout ({timeout}s)")
                return False
            time.sleep(1.0)
        
        os.remove(sentinel)
        elapsed = time.time() - wait_start
        print(f"[Lifelong] Gazebo ready after {elapsed:.1f}s")
        
        # 5. Resolve DAE path (symlinks point to new files already)
        new_dae_path = None
        try:
            from ament_index_python.packages import get_package_share_directory
            pkg_share = get_package_share_directory('deepracer_simulation')
            candidate = os.path.join(pkg_share, "meshes", "procedural_track", "procedural_track.dae")
            if os.path.exists(candidate):
                new_dae_path = candidate
        except Exception:
            pass
        
        if not new_dae_path:
            candidate = str(PKG_SRC_DIR / "meshes" / "procedural_track" / "procedural_track.dae")
            if os.path.exists(candidate):
                new_dae_path = candidate
        
        if not new_dae_path:
            print(f"[Lifelong] ERROR: Could not find new DAE file")
            return False
        
        # 6. Create new driver (Gazebo is confirmed ready)
        _env_step_counter = 0
        current_track_id = f"procedural_{seed}"
        
        new_env_fn = functools.partial(
            make_env,
            config=config,
            world_name="procedural_track",
            dae_path=new_dae_path,
            env_config=env_config,
        )
        
        driver = embodied.Driver([lambda: new_env_fn(index=0)])
        register_driver_callbacks(driver)
        driver.reset(agent.init_policy)
        
        print(f"[Lifelong] 🏁 New track ready (seed={seed})")
        return True

    # Training loop
    start_step = int(logger.step)
    target_steps = start_step + args.steps
    print(f"--- TRAINING DREAMERV3 (start: {start_step} -> target: {target_steps} (+{args.steps})) ---")
    if args.lifelong:
        print(f"--- LIFELONG MODE: rotating maps every {args.steps_per_map} env steps ---")
    
    last_save_step = int(logger.step)
    last_report_step = 0
    save_interval = config.run.save_every

    exit_code = 1  # set to 0 only when training reaches the step target
    try:
        while logger.step < target_steps:
            logger.write()

            t0 = time.time()
            if int(logger.step) < start_step + DRIVER_CHUNK * 5:
                print(f"[Loop] Calling driver(steps={DRIVER_CHUNK}) at step={int(logger.step)}...", flush=True)

            driver(agent.policy, steps=DRIVER_CHUNK)
            driver_dt = time.time() - t0

            if int(logger.step) < start_step + DRIVER_CHUNK * 5:
                print(f"[Loop] Driver returned in {driver_dt:.1f}s", flush=True)


            step_val = int(logger.step)
            
            # Heartbeat: print every iteration for first 10, then every 5th
            first_loops = step_val < start_step + config.run.train_ratio * 10
            periodic = step_val % (config.run.train_ratio * 5) == 0
            if first_loops or periodic or driver_dt > 60.0:
                print(f"[Heartbeat] step={step_val} driver_dt={driver_dt:.1f}s "
                      f"eps={score_logger.episodes_completed} "
                      f"replay={len(replay)} env_counter={_env_step_counter}", flush=True)

            if step_val - last_report_step >= config.run.report_every:
                print(f"[Report] Generating report at step {step_val}...")
                if len(replay) > config.batch_size * seq_len:
                    if _report_iter is None:
                        print("[Report] Starting report prefetch...", flush=True)
                        _report_iter = iter(_prefetch_report)
                        print("[Report] Report prefetch started.", flush=True)
                    report_batch = next(_report_iter)
                    report_carry, report_mets = agent.report(report_carry, report_batch)
                    logger.add(report_mets)
                    last_report_step = step_val

                    # Log key world-model metrics with the track identifier.
                    image_loss = float(report_mets.get('image', 0.0))
                    reward_loss = float(report_mets.get('rew', 0.0))
                    print(f"[Report] ✅ step={step_val} track={current_track_id} "
                          f"image_loss={image_loss:.4f} reward_loss={reward_loss:.4f}")

            if step_val - last_save_step >= save_interval:
                checkpoint.save()
                last_save_step = step_val
                print(f"[Checkpoint] Saved at step {step_val}")
                
                snapshot_name = f"checkpoint_{step_val}"
                snapshot_path = logdir / snapshot_name
                if os.path.exists(snapshot_path):
                    shutil.rmtree(snapshot_path)
                shutil.copytree(logdir / 'checkpoint.ckpt', snapshot_path)
                print(f"[Checkpoint] Snapshot saved: {snapshot_name}")

                # Check if this checkpoint should be promoted as "best"
                best_selector.maybe_promote(segment_tracker, reason='periodic')
            
            # Lifelong: rotate the map after N env steps (waits for the episode end).
            if args.lifelong and _rotation_pending:
                maps_completed += 1
                print(f"\n[Lifelong] Map #{maps_completed} done "
                      f"({steps_on_current_map} steps, {episodes_on_current_map} eps). "
                      f"Rotating...")
                
                # Save checkpoint before swap
                checkpoint.save()
                print(f"[Checkpoint] Saved before map change (step {step_val})")
                last_save_step = step_val

                # Segment boundary: evaluate quality and maybe promote
                seg_summary = segment_tracker.get_segment_summary()
                print(f"[Segment] Map #{maps_completed} summary: {seg_summary}")
                best_selector.maybe_promote(segment_tracker, reason='segment_boundary')
                segment_tracker.reset_segment()
                
                # Generate new track and swap env
                if generate_and_swap_track(args.track_style):
                    steps_on_current_map = 0
                    episodes_on_current_map = 0
                    _rotation_pending = False
                else:
                    print("[Lifelong] Track swap failed, continuing on current track")
                    _rotation_pending = False  # Don't retry every loop iteration
        
        print(f"[Dreamer] Training finished (target: {target_steps}). Saving final state...")
        checkpoint.save()
        print("[Checkpoint] Final save complete.")
        best_selector.maybe_promote(segment_tracker, reason='final')
            
        exit_code = 0
    except KeyboardInterrupt:
        print("[Dreamer] Interrupt received, saving...")
        checkpoint.save()
        best_selector.maybe_promote(segment_tracker, reason='interrupted')
        exit_code = 130
    except Exception as e:
        print(f"[MAIN LOOP EXCEPTION] {e}")
        import traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        driver.close()
        if rclpy.ok(): rclpy.shutdown()
        # os._exit: worker threads could keep the interpreter alive. Non-zero on
        # interruption or error so callers (lifelong_training.py, run_seed_round.sh)
        # do not treat an unfinished run as complete.
        os._exit(exit_code)


if __name__ == "__main__":
    main()
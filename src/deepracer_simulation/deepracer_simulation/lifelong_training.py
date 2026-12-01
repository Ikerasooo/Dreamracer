#!/usr/bin/env python3
"""
Lifelong training supervisor.

Runs continuous DreamerV3 training on procedurally generated tracks. Map
rotation happens inside train_dreamer.py (--lifelong), which swaps the
environment subprocess without restarting JAX, the agent or the replay
buffer; this supervisor only manages Gazebo.

Flow:
  1. Generate the initial procedural track (seeded from the run seed).
  2. colcon build.
  3. Launch Gazebo (headless).
  4. Run train_dreamer.py --lifelong --continue-training. It rotates the map
     every --steps-per-map agent steps (waiting for the current episode to
     end) and requests a Gazebo restart when the track mesh changes
     ("[Lifelong] GAZEBO_RESTART_NEEDED" on stdout).
  5. Exit when train_dreamer.py reaches the step target.

Prerequisites:
  - conda activate deepracer_env
  - source /opt/ros/jazzy/setup.bash
  - source <workspace>/install/setup.bash

Usage:
    # 500k steps, new map every 10k agent steps
    python3 lifelong_training.py --logdir <runs_dir>/lifelong_001 \\
        --steps 500000 --steps-per-map 10000

    # With additional training options:
    python3 lifelong_training.py --logdir <runs_dir>/lifelong_001 \\
        --steps 500000 --steps-per-map 10000 \\
        --domain-rand --random-spawn --max-throttle 4.0

    # Resume a crashed run (auto-detects the existing checkpoint):
    python3 lifelong_training.py --logdir <runs_dir>/lifelong_001 \\
        --steps 500000 --steps-per-map 10000
"""

import os
import sys
import re
import time
import signal
import random
import subprocess
import argparse
import datetime
from pathlib import Path

from process_utils import terminate_group, warn_if_simulators_running
from workspace_paths import PKG_SRC_DIR, REPO_ROOT

# Paths

WS_DIR = REPO_ROOT          # colcon workspace root; also holds the .gazebo_ready sentinel
SRC_PKG = PKG_SRC_DIR
TRAIN_SCRIPT = SRC_PKG / "deepracer_simulation" / "train_dreamer.py"
TRACK_GENERATOR = SRC_PKG / "deepracer_simulation" / "create_procedural_world.py"

# Defaults

GAZEBO_STARTUP_WAIT = 15       # seconds to wait for Gazebo to initialize
SIGINT_GRACE_PERIOD = 60       # seconds to wait for checkpoint save after SIGINT

# stdout patterns printed by train_dreamer.py (keep in sync with its print calls)
EPISODE_RE = re.compile(r"EPISODE\s*#(\d+)\s*FINISHED")
CKPT_STEP_RE = re.compile(r"\[Checkpoint\] Saved at step (\d+)")
MAP_DONE_RE = re.compile(r"\[Lifelong\] Map #(\d+) done")
GAZEBO_RESTART_RE = re.compile(r"\[Lifelong\] GAZEBO_RESTART_NEEDED")


# Helpers

def ts():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log(msg, level="INFO"):
    print(f"[{ts()}] [{level}] {msg}", flush=True)


def generate_track(seed=None, style="random"):
    """Run create_procedural_world.py. Returns seed on success, None on failure."""
    if seed is None:
        seed = random.randint(1, 999_999)

    log(f"Generating procedural track  seed={seed}  style={style}")
    result = subprocess.run(
        [sys.executable, str(TRACK_GENERATOR),
         "--seed", str(seed), "--style", style],
        cwd=str(SRC_PKG / "deepracer_simulation"),
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        # stderr may be empty — the generator prints to stdout
        detail = result.stderr.strip() or result.stdout.strip()
        log(f"Track generation FAILED (seed={seed}):\n{detail[-2000:]}", "ERROR")
        return None

    for line in result.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("✓") or "Track generated" in stripped:
            log(f"  {stripped}")
    return seed


def colcon_build():
    """Incremental rebuild of deepracer_simulation."""
    log("colcon build --packages-select deepracer_simulation --symlink-install ...")
    result = subprocess.run(
        ["colcon", "build", "--packages-select", "deepracer_simulation",
         "--symlink-install"],
        cwd=str(WS_DIR), capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        log(f"colcon build FAILED:\n{result.stderr[:2000]}", "ERROR")
        return False
    log("colcon build ✓")
    return True


def launch_gazebo(gui=False):
    """Start ros2 launch in a new process group. Returns Popen or None."""
    gui_str = "true" if gui else "false"
    log(f"Launching Gazebo  world=procedural_track  gui={gui_str}")

    proc = subprocess.Popen(
        ["ros2", "launch", "deepracer_simulation", "simulation.launch.py",
         "world:=procedural_track", f"gui:={gui_str}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        cwd=str(WS_DIR),
        preexec_fn=os.setsid,
    )
    log(f"Gazebo PID {proc.pid} — waiting {GAZEBO_STARTUP_WAIT}s …")
    time.sleep(GAZEBO_STARTUP_WAIT)

    if proc.poll() is not None:
        out = ""
        try:
            out = proc.stdout.read()[-2000:]
        except Exception:
            pass
        log(f"Gazebo DIED during startup (rc={proc.returncode})\n{out}", "ERROR")
        terminate_group(proc)   # stop any launch children left in its group
        return None

    log("Gazebo is running ✓")
    return proc


def restart_gazebo(gz_proc, gui=False):
    """Kill current Gazebo, clean up, and launch a new one."""
    log("Restarting Gazebo for new track mesh...")
    terminate_group(gz_proc)
    return launch_gazebo(gui=gui)


# Main

def main():
    p = argparse.ArgumentParser(
        description="Lifelong DreamerV3 training on random procedural tracks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Supervisor args
    p.add_argument("--logdir", required=True,
                   help="Persistent logdir for the ENTIRE lifelong run")
    p.add_argument("--seed", type=int, default=0,
                   help="Run seed. Seeds the initial procedural map here AND is "
                        "forwarded to train_dreamer.py (network init + the "
                        "rotation map curriculum), so a given seed fully "
                        "reproduces the run. Default 0 = original behavior.")
    p.add_argument("--steps", type=int, default=500_000,
                   help="Total training steps (default: 500000)")
    p.add_argument("--steps-per-map", type=int, default=30000,
                   help="Env steps per map before rotating (default: 30000). "
                        "Waits for current episode to finish before swapping.")
    p.add_argument("--track-style", default="random",
                   choices=["technical", "fast", "mixed", "random"])
    p.add_argument("--gui", action="store_true", default=False,
                   help="Launch Gazebo with GUI")
    p.add_argument("--gazebo-wait", type=int, default=GAZEBO_STARTUP_WAIT,
                   help=f"Seconds to wait for Gazebo startup (default: {GAZEBO_STARTUP_WAIT})")

    # Forwarded to train_dreamer.py
    p.add_argument("--domain-rand", action="store_true", default=False)
    p.add_argument("--random-spawn", action="store_true", default=False)
    p.add_argument("--max-throttle", type=float, default=4.0)
    p.add_argument("--max-laps", type=int, default=3)
    p.add_argument("--rand-level", default="medium",
                   choices=["light", "medium", "aggressive"])
    p.add_argument("--max-episode-steps", type=int, default=2000,
                   help="Max steps per episode (default: 2000)")
    p.add_argument("--target-progress", type=float, default=75.0,
                   help="Meters per episode with --random-spawn (default: 75.0)")
    
    p.add_argument("--reward-preset", type=str, default="complete",
                   choices=["complete", "center_progress", "speed"],
                   help="Reward preset to forward to train_dreamer.py")

    p.add_argument("--preload-from", type=str, default=None,
                   help="Donor logdir for fresh world-model preload")

    p.add_argument("--preload-groups", type=str, default="world_model",
                   choices=["world_model", "world_model_con", "custom"],
                   help="Parameter groups to preload")

    p.add_argument("--preload-regex", type=str, default=None,
                   help="Custom regex used only with --preload-groups=custom")
    # Resume from another checkpoint
    p.add_argument("--resume-from", type=str, default=None,
                   help="Path to a DIFFERENT logdir to load checkpoint from "
                        "(copies weights into --logdir without overwriting source)")

    args = p.parse_args()

    gazebo_wait = args.gazebo_wait

    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    # --resume-from: copy the checkpoint into the new logdir
    if args.resume_from:
        src_ckpt = Path(args.resume_from) / "checkpoint.ckpt"
        dst_ckpt = logdir / "checkpoint.ckpt"
        if src_ckpt.exists() and not dst_ckpt.exists():
            import shutil
            log(f"Copying checkpoint from {src_ckpt} → {dst_ckpt}")
            shutil.copytree(str(src_ckpt), str(dst_ckpt))
            # Also copy replay if it exists
            src_replay = Path(args.resume_from) / "replay"
            dst_replay = logdir / "replay"
            if src_replay.exists() and not dst_replay.exists():
                log(f"Hard-linking replay buffer...")
                def hardlink_tree(src, dst):
                    dst.mkdir(parents=True, exist_ok=True)
                    for item in src.iterdir():
                        target = dst / item.name
                        if item.is_dir():
                            hardlink_tree(item, target)
                        elif not target.exists():
                            try:
                                os.link(str(item), str(target))
                            except OSError:
                                import shutil
                                shutil.copy2(str(item), str(target))
                hardlink_tree(src_replay, dst_replay)
            log("Checkpoint + replay copied ✓")
        elif dst_ckpt.exists():
            log(f"Checkpoint already exists in {logdir}, ignoring --resume-from")

    log(f"  Reward preset:     {args.reward_preset}")
    if args.preload_from:
        log(f"  Preload from:      {args.preload_from}")
        log(f"  Preload groups:    {args.preload_groups}")
        if args.preload_groups == "custom":
            log(f"  Preload regex:     {args.preload_regex}")

    # Banner
    log("=" * 62)
    log("🏁  LIFELONG TRAINING SUPERVISOR (v2 — in-process rotation)")
    log("=" * 62)
    log(f"  Logdir:            {logdir}")
    log(f"  Total steps:       {args.steps}")
    log(f"  Steps/map:         {args.steps_per_map}")
    log(f"  Track style:       {args.track_style}")
    log(f"  Domain rand:       {args.domain_rand}")
    log(f"  Random spawn:      {args.random_spawn}")
    log(f"  Max throttle:      {args.max_throttle}")
    log(f"  Max laps:          {args.max_laps}")
    log(f"  GUI:               {args.gui}")
    if args.resume_from:
        log(f"  Resume from:       {args.resume_from}")
    log("=" * 62)

    # Ctrl+C handler
    interrupted = False
    force_exit = False
    train_proc = None

    def on_sigint(signum, frame):
        nonlocal interrupted, force_exit, train_proc

        if not interrupted:
            interrupted = True
            log("Ctrl+C → requesting graceful stop from training process...", "WARN")
            if train_proc and train_proc.poll() is None:
                try:
                    os.killpg(os.getpgid(train_proc.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
            return

        force_exit = True
        log("Second Ctrl+C → force-stopping child processes (terminal should stay open).", "WARN")
        if train_proc and train_proc.poll() is None:
            try:
                os.killpg(os.getpgid(train_proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGINT, on_sigint)
    signal.signal(signal.SIGTERM, on_sigint)   # e.g. `timeout` or `kill`: same graceful stop

    # Initialise summary variables BEFORE try block so finally can always see them
    total_episodes = 0
    maps_completed = 0
    last_step = 0
    gz_proc = None
    exit_code = 1          # failure unless training completes successfully
    gazebo_failed = False

    try:
        # Step 1: clean up
        log("[1/4] Checking for running simulators …")
        warn_if_simulators_running(lambda msg: log(msg, "WARN"))

        # Step 2: generate the initial track
        # Seed the initial map deterministically from the run seed so the
        # curriculum is reproducible (rotation maps are seeded inside
        # train_dreamer from the same run seed).
        log("[2/4] Generating initial procedural track …")
        seed = generate_track(seed=args.seed, style=args.track_style)
        if seed is None:
            log("Initial track generation failed!", "ERROR")
            return 1

        # Step 3: build and launch Gazebo
        log("[3/4] Building and launching Gazebo …")
        if not colcon_build():
            log("colcon build failed!", "ERROR")
            return 1

        gz_proc = launch_gazebo(gui=args.gui)
        if gz_proc is None:
            log("Gazebo failed to start!", "ERROR")
            return 1

        # Step 4: run training with --lifelong
        log("[4/4] Starting lifelong training …")

        cmd = [
            sys.executable, "-u", str(TRAIN_SCRIPT),
            "--logdir",            str(logdir),
            "--steps",             str(args.steps),
            "--seed",              str(args.seed),
            "--world",             "procedural_track",
            "--lifelong",
            "--steps-per-map",     str(args.steps_per_map),
            "--track-style",       args.track_style,
            "--max-throttle",      str(args.max_throttle),
            "--max-laps",          str(args.max_laps),
            "--rand-level",        args.rand_level,
            "--max-episode-steps", str(args.max_episode_steps),
            "--target-progress",   str(args.target_progress),
            "--reward-preset",     args.reward_preset,
        ]

        if args.preload_from:
            cmd.extend([
                "--preload-from", args.preload_from,
                "--preload-groups", args.preload_groups,
            ])
            if args.preload_groups == "custom" and args.preload_regex:
                cmd.extend(["--preload-regex", args.preload_regex])

        if args.domain_rand:
            cmd.append("--domain-rand")

        if args.random_spawn:
            cmd.append("--random-spawn")
        else:
            cmd.append("--lap-based")  # Explicit: use lap-based termination

        log(f"CMD: {' '.join(cmd)}")

        train_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            cwd=str(SRC_PKG / "deepracer_simulation"),
            preexec_fn=os.setsid,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

        total_episodes = 0
        maps_completed = 0
        last_step = 0

        for line in train_proc.stdout:
            line = line.rstrip("\n")
            print(f"  [TRAIN] {line}", flush=True)

            # Track episodes
            m = EPISODE_RE.search(line)
            if m:
                total_episodes = int(m.group(1))

            # Track steps
            m = CKPT_STEP_RE.search(line)
            if m:
                last_step = int(m.group(1))

            # Track map rotations
            m = MAP_DONE_RE.search(line)
            if m:
                maps_completed = int(m.group(1))

            if GAZEBO_RESTART_RE.search(line):
                log(f"Map rotation detected — restarting Gazebo for new mesh...")
                sentinel = WS_DIR / ".gazebo_ready"
                if sentinel.exists():
                    sentinel.unlink()
                gz_proc = restart_gazebo(gz_proc, gui=args.gui)
                if gz_proc is None:
                    log("Gazebo restart failed! Sending SIGINT to training.", "ERROR")
                    gazebo_failed = True
                    os.kill(train_proc.pid, signal.SIGINT)
                    break
                # Tell the worker that Gazebo is ready
                sentinel.write_text("ready\n")
                log("Gazebo restarted ✓ — sentinel written")

        # Wait for training to finish
        try:
            train_proc.wait(timeout=SIGINT_GRACE_PERIOD)
        except subprocess.TimeoutExpired:
            log("Training process didn't exit — terminating its process group", "WARN")
            terminate_group(train_proc, sigint_timeout=1.0)

        rc = train_proc.returncode
        log(f"Training exited  rc={rc}  episodes={total_episodes}  "
            f"maps={maps_completed}  last_step={last_step}")
        if interrupted:
            exit_code = 130
        elif gazebo_failed:
            exit_code = 1
        elif rc != 0:
            exit_code = rc if rc > 0 else 128 - rc   # negative rc = killed by signal
        else:
            exit_code = 0

    except Exception as exc:
        log(f"Unexpected error: {exc}", "ERROR")
        import traceback; traceback.print_exc()

    finally:
        # Stop only the process groups started here (trainer, Gazebo).
        for proc in (train_proc, gz_proc):
            try:
                terminate_group(proc)
            except Exception as exc:
                log(f"Cleanup error: {exc}", "WARN")

        log("")
        log("=" * 62)
        log("🏁  LIFELONG TRAINING SUPERVISOR — FINISHED")
        log(f"  Total episodes:    {total_episodes}")
        log(f"  Maps rotated:      {maps_completed}")
        log(f"  Last step:         {last_step}")
        log(f"  Logdir:            {logdir}")
        log(f"  Exit code:         {exit_code}")
        log("=" * 62)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
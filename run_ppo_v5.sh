#!/bin/bash
# PPO baseline (thesis configuration, original seed 42).
#
# Trains the model-free PPO baseline on 2022_april_open (fixed spawn) for
# 180k steps with: plain Gaussian policy + RescaleAction, target_kl 0.05,
# log_std_init -0.7, ent_coef 0.0, separate value network, reward scale
# 0.1, legacy_ppo reward with a 0.5 m/s movement gate, angle steering
# (0.785 rad), throttle scale 0.3, 20 Hz decisions (step 0.05 s) with
# physics paused between steps, no frame wait, 30 Hz camera, bilinear
# 120x160 observations and a 4-frame stack.
#
# The frame stack gives the policy ~200 ms of motion history. A single frame
# contains lane position and heading but no drift-rate information, so a
# single-frame policy acts like a proportional controller and weaves between
# the track edges; DreamerV3's recurrent state integrates this information
# implicitly. The rollout buffer (2048 x 12x120x160 float32) needs ~1.9 GB.
#
# The benchmarked checkpoint is the 125k-step snapshot (see
# candidates/ppo_baseline/seed42/info.yaml). Inference must also use
# --frame-stack 4.

set -o pipefail

WORLD="2022_april_open"
WS_PATH="${WS_PATH:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # repository root
CONDA_ENV="${CONDA_ENV:-deepracer_env}"
export DEEPRACER_RUNS_ROOT="${DEEPRACER_RUNS_ROOT:-$WS_PATH/runs}"   # outputs and checkpoints
SEED=42
STEPS=180000
MAX_EPISODE_STEPS=10000
CKPT_FREQ=25000
OUT_ROOT="${OUT_ROOT:-$DEEPRACER_RUNS_ROOT/ppo_v5}"


mkdir -p "$OUT_ROOT" "$OUT_ROOT/runner_logs"

source /opt/ros/jazzy/setup.bash
if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
    echo "ERROR: conda not found"; exit 1
fi
conda activate "$CONDA_ENV"

echo "[runner] colcon build (incremental) before training"
cd "$WS_PATH"
colcon build --packages-select deepracer_simulation --symlink-install 2>&1 \
    | tail -20
build_rc=${PIPESTATUS[0]}
if [ "$build_rc" -ne 0 ]; then
    echo "[runner] ERROR: colcon build failed (rc=$build_rc), aborting."
    exit 1
fi
source "$WS_PATH/install/setup.bash"

GZ_PGID=""   # process group of the Gazebo instance started by this script

# Stop a process group started by this script: SIGINT, then SIGTERM, then
# SIGKILL as a last resort. Processes are never matched by name, so other
# simulations (other runs, other users) are not affected.
stop_group() {
    local pgid="$1" sig i
    [ -n "$pgid" ] || return 0
    for sig in INT TERM KILL; do
        kill -0 -- "-$pgid" 2>/dev/null || return 0
        kill -s "$sig" -- "-$pgid" 2>/dev/null || return 0
        for i in $(seq 1 30); do
            kill -0 -- "-$pgid" 2>/dev/null || return 0
            sleep 0.5
        done
    done
}

cleanup_gazebo() {
    stop_group "$GZ_PGID"
    GZ_PGID=""
}

warn_running_gazebo() {
    if pgrep -u "$(id -u)" -f "gz sim" >/dev/null 2>&1; then
        echo "[runner] WARNING: Gazebo is already running and will not be stopped;" \
             "concurrent simulations share topics unless GZ_PARTITION / ROS_DOMAIN_ID differ."
    fi
}

launch_gazebo() {
    local gz_log="$OUT_ROOT/runner_logs/gz.log"
    echo "[runner] launching Gazebo (camera_rate:=30, twist actuators = Dreamer-identical)"
    warn_running_gazebo
    setsid ros2 launch deepracer_simulation simulation.launch.py \
        world:=$WORLD gui:=false \
        camera_rate:=30 \
        > "$gz_log" 2>&1 &
    GZ_PGID=$!
    sleep 30
}

trap cleanup_gazebo EXIT
trap 'echo "[runner] interrupted"; exit 130' INT TERM

START=$(date +%s)
echo "================================================================"
echo " PPO v5 (v4 + frame-stack 4: velocity perception)  $(date)"
echo " Output: $OUT_ROOT"
echo "================================================================"

cleanup_gazebo
launch_gazebo

LOG="$OUT_ROOT/runner_logs/train.log"
python3 "$WS_PATH/src/deepracer_simulation/deepracer_simulation/train.py" \
    --world "$WORLD" --seed "$SEED" \
    --steps "$STEPS" --checkpoint-freq "$CKPT_FREQ" \
    --max-episode-steps "$MAX_EPISODE_STEPS" \
    --actuator-mode twist \
    --steering-mode angle \
    --max-steering-angle 0.785 \
    --rescale-action \
    --frame-stack 4 \
    --step-duration 0.05 \
    --log-std-init -0.7 \
    --ent-coef 0.0 \
    --separate-value-net \
    --reward-scale 0.1 \
    --throttle-bias-init 0.0 \
    --target-kl 0.05 \
    --throttle-scale 0.3 \
    --max-throttle 5.0 \
    --reward-mode legacy_ppo \
    --ppo-movement-threshold 0.5 \
    --pause-physics-per-step \
    --skip-frame-wait \
    --image-resize-method bilinear \
    --max-realistic-speed-mps 2.0 \
    --image-dump-dir "" --rtf-probe-every 0 \
    --trajectory-log-every 20 \
    --logdir "$OUT_ROOT" \
    --trajectory-log-dir "$OUT_ROOT/trajectories" \
    2>&1 | tee "$LOG"

echo "[runner] training rc=${PIPESTATUS[0]}"
cleanup_gazebo

END=$(date +%s)
EL=$((END - START))
echo ""
echo "================================================================"
echo " COMPLETE  $(date)"
echo " Wall time: $((EL/3600))h $((EL%3600/60))m"
echo "================================================================"

# Post-run analysis
echo ""
echo "==== RESET QUALITY (must be <3° throughout) ===="
grep "✅ Complete" "$LOG" | grep -o "yaw_err_deg=[0-9.]*" | awk -F= '{print $2}' | python3 -c "
import sys
v=[float(l) for l in sys.stdin]
if not v: print('  no resets found'); raise SystemExit
n=len(v); s=sorted(v)
print(f'  n={n}  mean={sum(v)/n:.2f}°  p50={s[n//2]:.2f}°  p90={s[int(0.9*n)]:.2f}°  max={max(v):.2f}°')
print('  RESET QUALITY: ' + ('OK' if s[int(0.9*n)] < 3.0 else 'STILL BROKEN — distrust this run'))"

echo ""
echo "==== EPISODE WINDOWS: learning curve + termination reasons + action stats ===="
echo "     (r is in SCALED units: x0.1 of previous runs)"
python3 << EOF
import csv, collections
try:
    with open('$OUT_ROOT/logs/monitor.csv') as fh:
        lines = fh.readlines()
    rows = list(csv.DictReader(lines[1:]))
except FileNotFoundError:
    print('NO monitor.csv'); raise SystemExit
n = len(rows)
print(f'{n} episodes')
hdr = (f'{"window":>8} {"eps":>4} {"r_mean":>7} {"l_mean":>6} {"l_max":>5} '
       f'{"wp_max":>6} {"steer":>6} {"sat":>5} {"speed":>5}  reasons')
print(hdr)
for i in range(10):
    seg = rows[i*n//10:(i+1)*n//10]
    if not seg: continue
    f = lambda k: [float(r[k]) for r in seg if r.get(k) not in (None, '')]
    rs = collections.Counter(r.get('episode_end_reason','?') for r in seg)
    reasons = ' '.join(f'{k}:{v}' for k,v in rs.most_common(3))
    wp = f('ep_wp_progress'); st = f('ep_steer_mean'); sat = f('ep_steer_sat'); sp = f('ep_speed_mean')
    m = lambda v: sum(v)/max(len(v),1)
    print(f'  {i*10:>2}-{(i+1)*10:>2}% {len(seg):>4} {m(f("r")):>7.1f} '
          f'{m(f("l")):>6.0f} {max(f("l")):>5.0f} {max(wp) if wp else 0:>6.0f} '
          f'{m(st):>+6.2f} {m(sat):>5.2f} {m(sp):>5.2f}  {reasons}')
EOF

echo ""
echo "==== TRAJECTORY DISTANCES ACROSS TRAINING (sampled) ===="
python3 - "$OUT_ROOT/trajectories" << 'PYEOF'
import sys, csv, os, re
import numpy as np
d = sys.argv[1]
if not os.path.isdir(d):
    print(f"  no trajectory dir at {d}"); sys.exit(0)
def ep_num(name):
    m = re.search(r"ep(\d+)", name)
    return int(m.group(1)) if m else 0
files = sorted([f for f in os.listdir(d) if f.startswith("trajectory_ep") and f.endswith(".csv")],
               key=ep_num)
n = len(files)
print(f"  {n} trajectories total")
if n == 0: sys.exit(0)
idxs = sorted(set([0] + [i * n // 10 for i in range(1, 10)] + [n - 3, n - 2, n - 1]))
for i in idxs:
    if not (0 <= i < n): continue
    f = files[i]
    rows = list(csv.DictReader(open(os.path.join(d, f))))
    if len(rows) < 2:
        print(f"  {f}: too few"); continue
    xy = np.array([[float(r['x']), float(r['y'])] for r in rows])
    df = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    print(f"  {f}: steps={len(rows):>4}  total={df.sum():>5.2f}m  "
          f"end=({xy[-1,0]:>+6.2f},{xy[-1,1]:>+6.2f})")
PYEOF

echo ""
echo "==== TENSORBOARD CURVES (15 samples) ===="
python3 << EOF
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
d = '$OUT_ROOT/tensorboard'
ef = list(Path(d).rglob('events*'))
if not ef: raise SystemExit
ea = EventAccumulator(str(ef[0].parent), size_guidance={'scalars': 20000}); ea.Reload()
tags = ea.Tags()['scalars']
for tag in ['train/std', 'train/approx_kl', 'train/clip_fraction',
            'train/value_loss', 'train/entropy_loss',
            'rollout/ep_rew_mean', 'rollout/ep_len_mean',
            'actions/steer_mean', 'actions/steer_sat_hi', 'actions/steer_sat_lo']:
    if tag not in tags: continue
    ev = ea.Scalars(tag); n=len(ev)
    print(f'\n  {tag}:')
    for i in range(min(15, n)):
        idx = (n-1)*i//14
        print(f'    step={ev[idx].step:>7}  val={ev[idx].value:>10.4f}')
EOF

echo ""
echo "==== CHECKPOINTS ===="
ls "$OUT_ROOT/checkpoints/" 2>&1 | head

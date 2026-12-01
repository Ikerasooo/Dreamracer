#!/bin/bash
# Seed round: re-train all five benchmark contestants with a new seed
# (default 123) to estimate seed variance. Each contestant uses the training
# setup of its original (seed 0 / PPO seed 42) run; only the seed changes.
#
# Contestants:
#   ppo_baseline      PPO on 2022_april_open (fixed spawn) with the thesis
#                     PPO flags (see run_ppo_v5.sh), 180k steps.
#   dreamer_baseline  DreamerV3 on a single fixed map (the current
#                     procedural_track asset; procedural seed 91422 in the
#                     reported seed-123 run), reward 'complete',
#                     max_throttle 4.0, 3-lap episodes, 200k steps.
#   dreamer_complete, dreamer_speed, dreamer_center
#                     DreamerV3 with lifelong procedural map rotation
#                     (10k agent steps per map, technical track style,
#                     random spawn), reward complete / speed /
#                     center_progress, max_throttle 4.0, 200k steps, world
#                     model (enc/dyn/dec) preloaded from DONOR.
#
# The procedural map curriculum is seeded from --seed, so the round is
# reproducible except for maps replaced by the arena-fit fallback of
# create_procedural_world.py, which draws unseeded retry seeds.
#
# Gazebo plugin caps: 3.0 m/s and 3.0 m/s^2 (urdf/racecar.gazebo).
#
# Contestants run sequentially (~20-25 h in total); a contestant with a
# .done marker in its output directory is skipped.
#
# Usage:
#   ./run_seed_round.sh                 # SEED=123, all 5 contestants
#   SEED=456 ./run_seed_round.sh
#   CONTESTANTS="ppo_baseline" SEED=123 ./run_seed_round.sh   # subset (smoke)
set -o pipefail

SEED="${SEED:-123}"
WS_PATH="${WS_PATH:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # repository root
CONDA_ENV="${CONDA_ENV:-deepracer_env}"
export DEEPRACER_RUNS_ROOT="${DEEPRACER_RUNS_ROOT:-$WS_PATH/runs}"   # outputs and checkpoints
SRC="$WS_PATH/src/deepracer_simulation/deepracer_simulation"
OUT_ROOT="${OUT_ROOT:-$DEEPRACER_RUNS_ROOT/seed_round_${SEED}}"
CAMERA_RATE="${CAMERA_RATE:-30}"
GZ_WARMUP="${GZ_WARMUP:-30}"

# Training lengths (as in the original runs)
PPO_STEPS="${PPO_STEPS:-180000}"
PPO_MAX_EP_STEPS="${PPO_MAX_EP_STEPS:-10000}"
DREAMER_STEPS="${DREAMER_STEPS:-200000}"
DREAMER_SPM="${DREAMER_SPM:-10000}"
CKPT_FREQ="${CKPT_FREQ:-25000}"

# World-model preload donor: the seed-0 lifelong run with the complete reward,
# 10k steps per map and no preload.
DONOR="${DONOR:-$DEEPRACER_RUNS_ROOT/lifelong_18runs_20260326_114359/ll_complete_spm10000_nopreload}"

CONTESTANTS="${CONTESTANTS:-ppo_baseline dreamer_baseline dreamer_complete dreamer_speed dreamer_center}"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
    echo "ERROR: conda not found"; exit 1
fi
source /opt/ros/jazzy/setup.bash
conda activate "$CONDA_ENV"

mkdir -p "$OUT_ROOT" "$OUT_ROOT/logs"

echo "[seed-round] building package"
cd "$WS_PATH"
colcon build --packages-select deepracer_simulation --symlink-install 2>&1 | tail -3
[ "${PIPESTATUS[0]}" -ne 0 ] && { echo "[seed-round] build failed"; exit 1; }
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
        echo "[seed-round] WARNING: Gazebo is already running and will not be stopped;" \
             "concurrent simulations share topics unless GZ_PARTITION / ROS_DOMAIN_ID differ."
    fi
}

launch_gazebo() {  # $1=world
    local gz_log="$OUT_ROOT/logs/gz_$1.log"
    warn_running_gazebo
    setsid ros2 launch deepracer_simulation simulation.launch.py \
        world:="$1" gui:=false camera_rate:="$CAMERA_RATE" \
        > "$gz_log" 2>&1 &
    GZ_PGID=$!
    sleep "$GZ_WARMUP"
}

is_done() { [ -f "$OUT_ROOT/$1/.done" ]; }
mark_done() { touch "$OUT_ROOT/$1/.done"; }

trap cleanup_gazebo EXIT
trap 'echo "[seed-round] interrupted"; exit 130' INT TERM

START=$(date +%s)
echo "============================================================"
echo " SEED ROUND  seed=$SEED  $(date)"
echo " out=$OUT_ROOT"
echo " contestants: $CONTESTANTS"
echo "============================================================"

for CAND in $CONTESTANTS; do
    CLOG="$OUT_ROOT/logs/${CAND}.log"
    if is_done "$CAND"; then echo "[seed-round] $CAND already done — skip"; continue; fi
    mkdir -p "$OUT_ROOT/$CAND"
    echo ""; echo "===== TRAIN $CAND (seed=$SEED)  $(date) ====="
    cleanup_gazebo

    case "$CAND" in
      ppo_baseline)
        launch_gazebo "2022_april_open"
        python3 "$SRC/train.py" \
            --world 2022_april_open --seed "$SEED" \
            --steps "$PPO_STEPS" --checkpoint-freq "$CKPT_FREQ" \
            --max-episode-steps "$PPO_MAX_EP_STEPS" \
            --actuator-mode twist --steering-mode angle --max-steering-angle 0.785 \
            --rescale-action --frame-stack 4 --step-duration 0.05 \
            --log-std-init -0.7 --ent-coef 0.0 --separate-value-net \
            --reward-scale 0.1 --throttle-bias-init 0.0 --target-kl 0.05 \
            --throttle-scale 0.3 --max-throttle 5.0 --reward-mode legacy_ppo \
            --ppo-movement-threshold 0.5 --pause-physics-per-step --skip-frame-wait \
            --image-resize-method bilinear --max-realistic-speed-mps 2.0 \
            --image-dump-dir "" --rtf-probe-every 0 --trajectory-log-every 20 \
            --logdir "$OUT_ROOT/$CAND" \
            --trajectory-log-dir "$OUT_ROOT/$CAND/trajectories" \
            2>&1 | tee "$CLOG"
        RC=${PIPESTATUS[0]}; cleanup_gazebo
        ;;

      dreamer_baseline)
        launch_gazebo "procedural_track"
        python3 "$SRC/train_dreamer.py" \
            --world procedural_track --seed "$SEED" \
            --steps "$DREAMER_STEPS" \
            --reward-preset complete --max-throttle 4.0 --max-laps 3 \
            --logdir "$OUT_ROOT/$CAND" \
            2>&1 | tee "$CLOG"
        RC=${PIPESTATUS[0]}; cleanup_gazebo
        ;;

      dreamer_complete|dreamer_speed|dreamer_center)
        case "$CAND" in
          dreamer_complete) PRESET=complete ;;
          dreamer_speed)    PRESET=speed ;;
          dreamer_center)   PRESET=center_progress ;;
        esac
        # lifelong_training.py manages its own Gazebo + map rotation/restarts.
        python3 "$SRC/lifelong_training.py" \
            --logdir "$OUT_ROOT/$CAND" --seed "$SEED" \
            --steps "$DREAMER_STEPS" --steps-per-map "$DREAMER_SPM" \
            --track-style technical --reward-preset "$PRESET" \
            --max-throttle 4.0 --max-laps 3 --random-spawn \
            --preload-from "$DONOR" --preload-groups world_model \
            2>&1 | tee "$CLOG"
        RC=${PIPESTATUS[0]}; cleanup_gazebo
        ;;

      *) echo "[seed-round] unknown contestant '$CAND' — skip"; continue ;;
    esac

    if [ "${RC:-1}" -eq 0 ]; then
        mark_done "$CAND"
        echo "[seed-round] $CAND DONE (rc=0)"
    else
        echo "[seed-round] WARNING: $CAND exited rc=$RC (see $CLOG) — not marking done"
    fi
done

END=$(date +%s); EL=$((END-START))
echo ""
echo "============================================================"
echo " SEED ROUND COMPLETE  seed=$SEED  $(date)  wall $((EL/3600))h $((EL%3600/60))m"
echo " logdirs under $OUT_ROOT/  (run the eval suite on these next)"
echo "============================================================"

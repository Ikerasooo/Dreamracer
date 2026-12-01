#!/bin/bash
# Final benchmark: PPO vs DreamerV3, two trained agents (seeds) per config.
# Both agents of every config are evaluated and the aggregator averages them.
#
# Protocol:
#   - 5 episodes per (agent, map), 1 lap each.
#   - Classification metric: fastest lap of the 5 episodes; F1-style points
#     per map, summed into Procedural / F1 / Combined championships
#     (config level).
#   - All other metrics are kept for further analysis.
#
# Run order: config -> agent -> all maps -> next agent -> next config.
#
# Layout written under $OUT_DIR/:
#   <config>/<agent>/<config>__<agent>__<world>.csv         (one row per episode)
#   <config>/<agent>/trajectories/<world>/episode_NN.csv    (every run's path)
#   <config>/<agent>/trajectories/<world>/<world>.dae/.png/waypoints.npy  (map)
# Rollups (written by aggregate_eval.py at the end):
#   <config>/<agent>/(all_episodes.csv, by_map.csv)
#   <config>/(config_all_episodes.csv, config_by_map.csv)   <- both agents merged
#   $OUT_DIR/(all_episodes.csv, aggregate.csv, config_aggregate.csv,
#             ranking.csv, report.md)
#
# Robustness for long unattended runs:
#   - Resume: any (config, agent, world) whose CSV already has all rows is
#     skipped.
#   - Agents without a checkpoint (training not finished) are skipped with a
#     warning; re-run after training to fill them in.
#   - Fresh Gazebo per (PPO agent, world); DreamerV3 agents are loaded once
#     and launch a fresh Gazebo per world internally (avoids stale camera
#     frames).
#
# Usage:
#   ./run_final_eval.sh                          # full, 5 ep / 1 lap, 13 maps
#   CONFIGS="ppo_baseline" ./run_final_eval.sh   # subset
#   WORLDS="eval_easy_1 f1_Catalunya" EPISODES=2 ./run_final_eval.sh   # smoke
set -o pipefail

WS_PATH="${WS_PATH:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # repository root
CONDA_ENV="${CONDA_ENV:-deepracer_env}"
export DEEPRACER_RUNS_ROOT="${DEEPRACER_RUNS_ROOT:-$WS_PATH/runs}"   # outputs and checkpoints
SRC="$WS_PATH/src/deepracer_simulation/deepracer_simulation"
CAND_DIR="$WS_PATH/candidates"
OUT_DIR="${OUT_DIR:-$DEEPRACER_RUNS_ROOT/final_benchmark_2seed}"
EPISODES="${EPISODES:-5}"
TARGET_LAPS="${TARGET_LAPS:-1}"
CAMERA_RATE="${CAMERA_RATE:-30}"
PER_RUN_TIMEOUT="${PER_RUN_TIMEOUT:-3600}"    # cap per (PPO agent, world)
PER_EP_WALL="${PER_EP_WALL:-600}"             # cap per episode
PER_AGENT_TIMEOUT="${PER_AGENT_TIMEOUT:-21600}"  # cap per Dreamer agent (all worlds)
GZ_WARMUP="${GZ_WARMUP:-30}"

WORLDS="${WORLDS:-eval_easy_1 eval_easy_2 eval_easy_3 \
eval_med_1 eval_med_2 eval_med_3 \
eval_hard_1 eval_hard_2 eval_hard_3 \
f1_Catalunya f1_Monza f1_Budapest f1_Spa}"

CONFIGS="${CONFIGS:-ppo_baseline dreamer_baseline dreamer_complete dreamer_speed dreamer_center}"

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
    echo "ERROR: conda not found"; exit 1
fi
source /opt/ros/jazzy/setup.bash
conda activate "$CONDA_ENV"

mkdir -p "$OUT_DIR" "$OUT_DIR/logs"

echo "[final-eval] building package"
cd "$WS_PATH"
colcon build --packages-select deepracer_simulation --symlink-install 2>&1 | tail -5
[ "${PIPESTATUS[0]}" -ne 0 ] && { echo "[final-eval] build failed"; exit 1; }
source "$WS_PATH/install/setup.bash"

GZ_INTERNAL_WORLD="racecar_world"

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
        echo "[final-eval] WARNING: Gazebo is already running and will not be stopped;" \
             "concurrent simulations share topics unless GZ_PARTITION / ROS_DOMAIN_ID differ."
    fi
}

force_unpause() {
    gz service -s "/world/${GZ_INTERNAL_WORLD}/control" \
        --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean \
        --timeout 2000 --req 'pause: false' >/dev/null 2>&1 || true
}

trap cleanup_gazebo EXIT
trap 'echo "[final-eval] interrupted — cleaning up"; exit 130' INT TERM

# A (config,agent,world) CSV is DONE only if it has header + all EPISODES rows.
is_done() {
    local csv="$1"
    [ -f "$csv" ] || return 1
    local lines; lines=$(wc -l < "$csv" 2>/dev/null || echo 0)
    [ "$lines" -ge "$((EPISODES + 1))" ]
}

# Agent is READY iff its checkpoint resolves (training finished).
agent_ready() { python3 "$SRC/check_candidate_ready.py" "$1" >/dev/null 2>&1; }

# Discover this config's agents = subdirs of candidates/<config> with info.yaml.
agents_of() {
    local cfg="$1" d
    for d in "$CAND_DIR/$cfg"/*/; do
        [ -f "${d}info.yaml" ] && basename "$d"
    done | sort
}

agent_type() {
    grep -E '^type:' "$CAND_DIR/$1/$2/info.yaml" | head -1 \
        | awk '{print $2}' | tr -d '"'"'"' '
}

START=$(date +%s)
echo "============================================================"
echo " FINAL BENCHMARK (2 trainings/config)  $(date)"
echo " out=$OUT_DIR  episodes=$EPISODES  laps=$TARGET_LAPS"
echo " worlds: $WORLDS"
echo " configs: $CONFIGS"
echo "============================================================"

for CONFIG in $CONFIGS; do
    AGENTS=$(agents_of "$CONFIG")
    if [ -z "$AGENTS" ]; then
        echo "[final-eval] $CONFIG: no agents under $CAND_DIR/$CONFIG — skip"; continue
    fi
    echo ""; echo "########## CONFIG $CONFIG  (agents: $(echo $AGENTS | tr '\n' ' ')) ##########"

    for RUN in $AGENTS; do
        CAND="$CAND_DIR/$CONFIG/$RUN"
        AGENT_OUT="$OUT_DIR/$CONFIG/$RUN"
        TRAJ_DIR="$AGENT_OUT/trajectories"
        TYPE=$(agent_type "$CONFIG" "$RUN")
        mkdir -p "$AGENT_OUT"

        echo ""; echo "===== $CONFIG / $RUN ($TYPE) ====="
        if ! agent_ready "$CAND"; then
            echo "  PENDING: checkpoint not ready (training unfinished?) — skip."
            echo "           re-run this script after training to fill it in."
            continue
        fi

        if [ "$TYPE" = "dreamer" ]; then
            TODO_WORLDS=""
            for WORLD in $WORLDS; do
                is_done "$AGENT_OUT/${CONFIG}__${RUN}__${WORLD}.csv" \
                    && echo "  $WORLD: complete — skip (resume)" \
                    || TODO_WORLDS="$TODO_WORLDS $WORLD"
            done
            if [ -z "$TODO_WORLDS" ]; then echo "  all worlds done — skip"; continue; fi
            cleanup_gazebo
            RUN_LOG="$OUT_DIR/logs/${CONFIG}__${RUN}__ALL.log"
            timeout "$PER_AGENT_TIMEOUT" python3 "$SRC/eval_dreamer.py" \
                --candidate "$CAND" --config "$CONFIG" --run "$RUN" \
                --worlds "$TODO_WORLDS" \
                --episodes "$EPISODES" --target-laps "$TARGET_LAPS" \
                --max-wall-s "$PER_EP_WALL" --camera-rate "$CAMERA_RATE" \
                --gz-warmup "$GZ_WARMUP" \
                --out-dir "$AGENT_OUT" --traj-dir "$TRAJ_DIR" \
                2>&1 | tee "$RUN_LOG"
            RC=${PIPESTATUS[0]}
            [ "$RC" -ne 0 ] && echo "  WARNING: $CONFIG/$RUN exited rc=$RC (see $RUN_LOG)"
            cleanup_gazebo
        else
            for WORLD in $WORLDS; do
                OUT_CSV="$AGENT_OUT/${CONFIG}__${RUN}__${WORLD}.csv"
                if is_done "$OUT_CSV"; then echo "  $WORLD: complete — skip (resume)"; continue; fi
                rm -f "$OUT_CSV"
                echo "----- $CONFIG/$RUN on $WORLD -----"
                cleanup_gazebo
                GZ_LOG="$OUT_DIR/logs/gz_${CONFIG}__${RUN}__${WORLD}.log"
                warn_running_gazebo
                setsid ros2 launch deepracer_simulation simulation.launch.py \
                    world:="$WORLD" gui:=false camera_rate:="$CAMERA_RATE" \
                    > "$GZ_LOG" 2>&1 &
                GZ_PGID=$!
                sleep "$GZ_WARMUP"
                RUN_LOG="$OUT_DIR/logs/${CONFIG}__${RUN}__${WORLD}.log"
                timeout "$PER_RUN_TIMEOUT" python3 "$SRC/eval_ppo.py" \
                    --candidate "$CAND" --config "$CONFIG" --run "$RUN" \
                    --world "$WORLD" \
                    --episodes "$EPISODES" --target-laps "$TARGET_LAPS" \
                    --max-wall-s "$PER_EP_WALL" \
                    --out-dir "$AGENT_OUT" --traj-dir "$TRAJ_DIR" \
                    > "$RUN_LOG" 2>&1
                RC=$?
                [ "$RC" -ne 0 ] && echo "  WARNING: $CONFIG/$RUN on $WORLD rc=$RC (see $RUN_LOG)"
                force_unpause
                cleanup_gazebo
            done
        fi
    done
done

echo ""; echo "===== AGGREGATING ====="
python3 "$SRC/aggregate_eval.py" --results-dir "$OUT_DIR"

END=$(date +%s); EL=$((END-START))
echo ""
echo "============================================================"
echo " DONE  $(date)   wall $((EL/3600))h $((EL%3600/60))m"
echo " results: $OUT_DIR  (ranking.csv, report.md, config_aggregate.csv, aggregate.csv)"
echo "============================================================"

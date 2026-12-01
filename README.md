# DreamRacer

**DreamRacer** (Dreamer + DeepRacer): model-based vs. model-free reinforcement
learning for autonomous racing in ROS 2 and Gazebo.

Simulation and training code accompanying the Master's thesis
**"Analysis of Reinforcement Learning Techniques for Autonomous Driving"**
(Master's Degree in Robotics, Graphics and Computer Vision, University of
Zaragoza, 2026).

The repository ports the AWS DeepRacer simulation to **ROS 2 Jazzy and Gazebo
Harmonic** and uses it to compare a model-based agent, **DreamerV3**, with a
model-free **PPO** baseline on camera-based autonomous racing. Agents are trained
on a fixed track or on a curriculum of procedurally generated tracks, and are
evaluated on unseen procedural circuits and on circuits derived from real
Formula 1 tracks.

## Main contributions

- **ROS 2 / Gazebo Harmonic port** of a ROS 1 DeepRacer simulation, with a
  Gymnasium environment (`deepracer_env.py`) that handles robust resets
  (velocity braking, pose verification), process-safe ROS 2 initialisation for
  subprocess workers and optional per-step physics pausing.
- **DreamerV3 integration** (`train_dreamer.py`) with configurable reward presets
  (`complete`, `speed`, `center_progress`), selective world-model preloading from
  a previous run and checkpoint promotion.
- **Lifelong training on procedural tracks** (`lifelong_training.py`): the map
  is rotated every N agent steps inside a single training process; Gazebo is
  restarted for each new track mesh.
- **Procedural track generation** (`procedural_track_generator.py`,
  `create_procedural_world*.py`) and an **F1 track importer**
  (`import_f1_track.py`, `batch_import_f1.py`).
- **PPO baseline** (`train.py`, Stable-Baselines3) reproducing the ROS 1
  reference configuration by default, plus the tuned configuration used in the
  thesis.
- **Benchmark harness**: uniform metrics for both agent types (`eval_common.py`,
  `eval_dreamer.py`, `eval_ppo.py`), F1-style championship aggregation
  (`aggregate_eval.py`) and a checkpoint-selection tool
  (`checkpoint_selection.py`).

## Requirements

- Ubuntu 24.04, **ROS 2 Jazzy**, **Gazebo Harmonic** (`ros-jazzy-ros-gz`),
  `ros-jazzy-xacro`, `ros-jazzy-robot-state-publisher`.
- Conda with Python 3.12 (`environment.yml`): JAX 0.4.33 (CUDA 12),
  Stable-Baselines3 2.7, PyTorch, Gymnasium 1.2, NumPy < 2, SciPy, Shapely.
- An NVIDIA GPU is required for DreamerV3 training (developed on an RTX 3080).
- OpenCV is deliberately not used (it conflicts with the conda geometry stack).

## Installation

```bash
# ROS 2 Jazzy and Gazebo Harmonic (see https://docs.ros.org/en/jazzy/)
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-robot-state-publisher

git clone https://github.com/Ikerasooo/DreamRacer.git
cd DreamRacer

conda env create -f environment.yml
conda activate deepracer_env

source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select deepracer_simulation
source install/setup.bash
```

`dreamerv3/` is a vendored copy of DreamerV3 (with a `COLCON_IGNORE` marker) and
is found automatically; set `DREAMER_ROOT` to use another copy. Scripts are run
from the source tree. Training and evaluation outputs go to `runs/` unless
`DEEPRACER_RUNS_ROOT` is set.

Every terminal needs `conda activate deepracer_env`, `source /opt/ros/jazzy/setup.bash`
and `source install/setup.bash`. Below, `PKG=src/deepracer_simulation/deepracer_simulation`.

## Quick start

```bash
# Terminal 1: headless simulator
ros2 launch deepracer_simulation simulation.launch.py world:=2022_april_open gui:=false

# Terminal 2: PPO with the ROS 1 reference configuration
python3 $PKG/train.py --world 2022_april_open --steps 200000
```

## Training

**PPO (thesis configuration).** `run_ppo_v5.sh` launches Gazebo and trains the
PPO baseline with the exact flags used in the thesis (frame stack 4, action
rescaling, separate value network, reward scale 0.1, 20 Hz decisions, ...):

```bash
./run_ppo_v5.sh
```

**DreamerV3 on a single track.** Generate a procedural map, start Gazebo on it,
then train:

```bash
python3 $PKG/create_procedural_world.py --seed 91422 --style technical
colcon build --symlink-install --packages-select deepracer_simulation
ros2 launch deepracer_simulation simulation.launch.py world:=procedural_track gui:=false &
python3 $PKG/train_dreamer.py --world procedural_track --reward-preset complete \
    --max-throttle 4.0 --max-laps 3 --steps 200000 --logdir runs/dreamer_single
```

**DreamerV3 lifelong training on procedural tracks.** The supervisor generates
the tracks and manages Gazebo itself:

```bash
python3 $PKG/lifelong_training.py --logdir runs/lifelong_complete --steps 200000 \
    --steps-per-map 10000 --track-style technical --reward-preset complete \
    --max-throttle 4.0 --random-spawn \
    [--preload-from <previous_run_logdir> --preload-groups world_model]
```

`run_seed_round.sh` re-trains all five benchmark contestants (PPO, DreamerV3 on a
fixed track, and the three lifelong reward presets) with a new seed, using the
thesis settings.

## Evaluation

The benchmark contestants are described in `candidates/<config>/<seed>/info.yaml`
(checkpoint location relative to `DEEPRACER_RUNS_ROOT`, plus the inference
configuration each agent was trained with). Trained checkpoints are not yet
distributed with the repository.

```bash
# Full benchmark: 5 configs x 2 seeds x 13 maps (9 procedural, 4 F1), 5 episodes, 1 lap
DEEPRACER_RUNS_ROOT=/path/to/runs ./run_final_eval.sh

# Smoke test on a subset
WORLDS="eval_easy_1 f1_Monza" EPISODES=1 ./run_final_eval.sh

# Aggregate results into rankings and a markdown report
python3 $PKG/aggregate_eval.py --results-dir runs/final_benchmark_2seed
```

`eval_dreamer.py` (one DreamerV3 candidate; starts its own Gazebo per world) and
`eval_ppo.py` (one PPO candidate on an already running world) can also be used
directly; see `--help`. `checkpoint_selection.py` ranks the checkpoints of
DreamerV3 runs on three fixed validation maps.

## Track generation

```bash
# Procedural training track (arena-constrained) -> models/procedural_track
python3 $PKG/create_procedural_world.py --seed 42 --style technical --visualize

# Harder tracks without background
python3 $PKG/create_procedural_world_2.py --length 70 --name hard_70m_001 --style technical

# The nine fixed-seed evaluation maps (eval_easy/med/hard_1..3)
python3 $PKG/generate_eval_suite.py

# F1 tracks from a local checkout of f1tenth/f1tenth_racetracks
python3 $PKG/batch_import_f1.py --root /path/to/f1tenth_racetracks --only Monza Spa

# Waypoint sanity checks and track statistics
python3 $PKG/check_waypoints.py --worlds eval_easy_1 f1_Monza
python3 $PKG/compute_track_stats.py --worlds eval_easy_1 eval_hard_1
```

Rebuild the package (`colcon build ...`) after generating or importing tracks.

## Repository structure

```
├── dreamerv3/                     vendored DreamerV3 (MIT) + PATCHES.md
├── candidates/                    benchmark contestant manifests (info.yaml)
├── run_ppo_v5.sh                  PPO baseline, thesis configuration
├── run_seed_round.sh              re-train all contestants with a new seed
├── run_final_eval.sh              final benchmark
├── environment.yml                conda environment
└── src/deepracer_simulation/      ROS 2 package (ament_python)
    ├── deepracer_simulation/      Python: environment, training, evaluation, tools
    ├── launch/                    simulation.launch.py (Gazebo + bridge + spawn)
    ├── urdf/                      DeepRacer robot description
    ├── meshes/ models/ worlds/    vehicle and track assets
    └── test/                      lightweight regression tests (no Gazebo needed)
```

Run the regression tests (no Gazebo needed) with
`python -m pytest src/deepracer_simulation/test -k "not flake8 and not pep257 and not copyright"`.

## Known limitations

- The conda environment has not yet been re-created from `environment.yml` on a
  clean machine; package versions are those of the development environment.
- Gazebo steps asynchronously with respect to the agent and JAX on GPU is not
  deterministic: the methodology is reproducible, identical numbers are not.
- Procedural tracks that do not fit the arena are replaced using an unseeded
  fallback seed. The seed actually used is printed (`✓ Track generated ...
  (seed=N)`) and written to `models/procedural_track/spawn_info.txt`, so a
  curriculum can be replayed from the training log, but not from `--seed` alone.
- DreamerV3 and PPO use different action semantics (yaw-rate vs. steering
  angle) and speed ranges (Gazebo caps 3 m/s; PPO is limited to 1.5 m/s), so lap
  times partly reflect the action-space design.
- Evaluation CSVs produced before the timing fix in `eval_common.agent_step_seconds`
  report DreamerV3 times at half their nominal value (action repeat 2); the
  thesis reports corrected times.
- Concurrent simulations on one machine must use different `GZ_PARTITION` /
  `ROS_DOMAIN_ID` values. The tools only stop processes they started themselves.
- Linux only (process management uses `/proc`).
- Third-party assets keep their own terms (the F1 circuits are GPL-3.0); see
  `THIRD_PARTY_NOTICES.md`.

## Authorship, acknowledgements and citation

Developed by Iker Moreno Ochoa (ikermor1010@gmail.com) as part of the Master's thesis above.
The internal ROS 2 package keeps its original name, `deepracer_simulation`.

- DreamRacer builds upon **Juan Valle**'s original DeepRacer simulation
  framework for ROS 1
  ([JJv03/deepracer_simulation](https://github.com/JJv03/deepracer_simulation)),
  which provided the robot description, the simulation setup and the PPO
  reference environment. This thesis ports it to ROS 2 Jazzy and Gazebo
  Harmonic and adds the contributions listed above.
- [DreamerV3](https://github.com/danijar/dreamerv3) by Danijar Hafner.
- AWS DeepRacer simulation assets (see also
  [aws-deepracer-community/deepracer-simapp](https://github.com/aws-deepracer-community/deepracer-simapp)).
- F1 circuit centrelines from
  [f1tenth/f1tenth_racetracks](https://github.com/f1tenth/f1tenth_racetracks)
  (GPL-3.0), based on the TUM
  [racetrack-database](https://github.com/TUMFTM/racetrack-database).

The original code of this project is released under the Apache License 2.0
(`LICENSE`). Third-party components keep their own terms and are **not**
covered by that licence; see `THIRD_PARTY_NOTICES.md`. Citation information is
in `CITATION.cff`.

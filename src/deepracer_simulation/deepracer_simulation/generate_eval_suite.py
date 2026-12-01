#!/usr/bin/env python3
"""
Generate the final-evaluation procedural test suite.

Produces 9 deterministic procedural maps in three difficulty tiers:

  eval_easy_1, eval_easy_2, eval_easy_3   — fast/mixed style, mild geometry
  eval_med_1,  eval_med_2,  eval_med_3    — mixed style, moderate geometry
  eval_hard_1, eval_hard_2, eval_hard_3   — technical, create_procedural_world_2 settings

All maps are no-background (minimal SDF), variable length, fixed
seed for reproducibility.

Each map produces the standard asset set:
  meshes/<name>/<name>.dae   + textures/
  models/<name>/{model.config, <name>.sdf, spawn_info.txt, waypoints.npy}
  worlds/<name>.world

Usage:
  python generate_eval_suite.py                  # generate all 9
  python generate_eval_suite.py --only eval_hard_1 eval_med_2
  python generate_eval_suite.py --clean          # remove existing eval_* maps first
  python generate_eval_suite.py --visualize
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from procedural_track_generator import (
    ProceduralTrackGenerator,
    ColladaExporter,
    TrackConfig,
    visualize_track,
)
from create_procedural_world import resample_waypoints_uniform
from create_procedural_world_2 import (
    VERY_HARD_MODE_OVERRIDES,
    VERY_HARD_STYLE_WEIGHTS,
    SPLINE_SHRINKAGE_INFLATION,
)


# Moderate overrides for the medium tier (between the defaults and the v2 hard settings)
MEDIUM_MODE_OVERRIDES = {
    "technical": {"segment_length_range": (0.8, 1.5), "max_turn_angle": 75.0, "smoothness": 0.25},
    "chicane":   {"segment_length_range": (0.8, 1.4), "max_turn_angle": 60.0, "smoothness": 0.20},
    "hairpin":   {"segment_length_range": (0.8, 1.2), "max_turn_angle": 80.0, "smoothness": 0.15},
    "fast":      {"segment_length_range": (1.3, 2.2), "max_turn_angle": 22.0, "smoothness": 0.55},
    "straight":  {"segment_length_range": (1.3, 2.5), "max_turn_angle": 10.0, "smoothness": 0.75},
}
MEDIUM_STYLE_WEIGHTS = {
    "technical": 0.22,
    "chicane":   0.22,
    "hairpin":   0.18,
    "fast":      0.20,
    "straight":  0.18,
}


# Suite specification
#  (name, style, desired_length_m, tier, seed)
EVAL_SUITE = [
    # Easy: default settings
    ("eval_easy_1", "fast",      30.0,  "easy",   10001),
    ("eval_easy_2", "fast",      35.0,  "easy",   10002),
    ("eval_easy_3", "mixed",     40.0,  "easy",   10003),
    # Medium: moderate overrides
    ("eval_med_1",  "mixed",     40.0,  "medium", 20001),
    ("eval_med_2",  "mixed",     50.0,  "medium", 20002),
    ("eval_med_3",  "technical", 60.0,  "medium", 20003),
    # Hard: create_procedural_world_2 settings
    ("eval_hard_1", "technical", 60.0,  "hard",   30001),
    ("eval_hard_2", "technical", 80.0,  "hard",   30002),
    ("eval_hard_3", "technical", 95.0, "hard",   30003),
]

MAX_SEED_RETRIES = 30
INTERNAL_ATTEMPTS = 120


def _build_config(tier: str, desired_length: float) -> TrackConfig:
    cfg = TrackConfig()

    # Length compensation for spline shrinkage
    cfg.TARGET_LENGTH_OVERRIDE = desired_length * SPLINE_SHRINKAGE_INFLATION
    cfg.MIN_TRACK_LENGTH = max(20.0, desired_length * 0.85)
    cfg.MAX_TRACK_LENGTH = desired_length * 1.50
    cfg.MIN_LENGTH_RETENTION = 0.85

    # Larger generation budget for stricter targets
    cfg.MAX_BACKTRACKS = 2200
    cfg.ANGLE_CANDIDATES = 96

    if tier == "easy":
        # Defaults: no MODE_OVERRIDES, mild geometry
        cfg.SPLINE_SMOOTHING_FACTOR = 0.30
        cfg.MIN_CURVATURE_RADIUS_FACTOR = 0.65
        cfg.PRIMITIVE_INTERVAL = 10.0           # less frequent
        cfg.PRIMITIVE_END_RATIO = 0.55
        cfg.PRIMITIVE_MIN_RADIUS_FACTOR = 1.5   # wider primitives
        cfg.CLOSURE_START_RATIO = 0.75
        # No MODE_OVERRIDES — use built-in defaults

    elif tier == "medium":
        cfg.SPLINE_SMOOTHING_FACTOR = 0.22
        cfg.MIN_CURVATURE_RADIUS_FACTOR = 0.60
        cfg.PRIMITIVE_INTERVAL = 6.0
        cfg.PRIMITIVE_END_RATIO = 0.70
        cfg.PRIMITIVE_MIN_RADIUS_FACTOR = 1.2
        cfg.CLOSURE_START_RATIO = 0.78
        cfg.MODE_OVERRIDES = MEDIUM_MODE_OVERRIDES
        cfg.STYLE_WEIGHTS = MEDIUM_STYLE_WEIGHTS

    elif tier == "hard":
        # v2 settings (matches create_procedural_world_2)
        cfg.SPLINE_SMOOTHING_FACTOR = 0.15
        cfg.MIN_CURVATURE_RADIUS_FACTOR = 0.55
        cfg.PRIMITIVE_INTERVAL = 4.0
        cfg.PRIMITIVE_END_RATIO = 0.80
        cfg.PRIMITIVE_MIN_RADIUS_FACTOR = 1.0
        cfg.CLOSURE_START_RATIO = 0.82
        cfg.MODE_OVERRIDES = VERY_HARD_MODE_OVERRIDES
        cfg.STYLE_WEIGHTS = VERY_HARD_STYLE_WEIGHTS

    else:
        raise ValueError(f"Unknown tier: {tier}")

    return cfg


def _try_generate(seed: int, style: str, cfg: TrackConfig):
    gen = ProceduralTrackGenerator(seed=seed, config=cfg, style=style)
    if not gen.generate(max_attempts=INTERNAL_ATTEMPTS):
        return None
    return gen


def _create_model_config(name: str, tier: str) -> str:
    return f'''<?xml version='1.0' encoding='utf-8'?>
<model>
<name>{name}</name>
<version>1.0</version>
<sdf version="1.4">{name}.sdf</sdf>
<author>
<name>Eval Suite Generator</name>
<email>eval@deepracer.local</email>
</author>
<description>Evaluation track ({tier} tier): {name}</description>
</model>
'''


def _create_model_sdf(name: str, min_x, max_x, min_y, max_y) -> str:
    size_x = (max_x - min_x) + 6.0
    size_y = (max_y - min_y) + 6.0
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    return f'''<?xml version='1.0' encoding='utf-8'?>
<sdf version="1.4">
<model name="{name}">
  <static>true</static>
  <link name="ground_plane">
    <pose>{cx} {cy} 0 0 0 0</pose>
    <collision name="collision">
      <geometry>
        <box><size>{size_x} {size_y} 0.01</size></box>
      </geometry>
      <surface>
        <friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction>
        <contact><ode><kp>1e6</kp><kd>100</kd><min_depth>0.001</min_depth><max_vel>0.01</max_vel></ode></contact>
      </surface>
    </collision>
  </link>
  <link name="track_visual">
    <pose>0 0 0 0 0 0</pose>
    <visual name="visual">
      <geometry>
        <mesh><uri>package://deepracer_simulation/meshes/{name}/{name}.dae</uri></mesh>
      </geometry>
    </visual>
  </link>
</model>
</sdf>
'''


def _create_world(name: str, spawn_x, spawn_y, spawn_yaw) -> str:
    return f'''<?xml version='1.0' encoding='utf-8'?>
<sdf version="1.4">
<world name="racecar_world">
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
    <render_engine>ogre2</render_engine>
  </plugin>
  <scene><ambient>0.5 0.5 0.5 1.0</ambient><shadows>0</shadows><sky/></scene>
  <light type="point" name="Light 1">
    <pose>0 0 15 0 0 0</pose>
    <diffuse>0.5 0.5 0.5 1</diffuse><specular>0.1 0.1 0.1 1</specular>
    <attenuation><constant>0.4</constant><linear>0.01</linear><quadratic>0.00</quadratic><range>50</range></attenuation>
    <direction>0 0 -1</direction><cast_shadows>false</cast_shadows>
  </light>
  <include>
    <uri>package://deepracer_simulation/models/{name}</uri>
    <pose>0 0 0 0 0 0</pose>
    <name>racetrack</name>
  </include>
  <gui>
    <camera name="gzclient_camera">
      <near>0.10</near><far>5000.00</far>
      <pose>{spawn_x + 5} {spawn_y - 10} 8 0.0 0.5 1.57</pose>
    </camera>
  </gui>
</world>
</sdf>
'''


def generate_one(name: str, style: str, desired_length: float,
                 tier: str, seed: int, visualize: bool = False) -> bool:
    pkg = Path(__file__).parent.parent
    meshes_dir = pkg / "meshes" / name
    models_dir = pkg / "models" / name
    worlds_dir = pkg / "worlds"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    worlds_dir.mkdir(parents=True, exist_ok=True)

    cfg = _build_config(tier, desired_length)

    print(f"  Generating {name} ({tier}, {style}, target={desired_length:.0f}m, seed={seed})...")

    actual_seed = seed
    generator = None
    for attempt in range(MAX_SEED_RETRIES + 1):
        s = seed + attempt * 1000 if attempt > 0 else seed
        gen = _try_generate(s, style, cfg)
        if gen is not None:
            generator = gen
            actual_seed = s
            break

    if generator is None:
        print(f"    ✗ FAILED for {name} after {MAX_SEED_RETRIES + 1} seeds")
        return False

    all_pts = np.vstack([generator.inner_edge, generator.outer_edge])
    min_x, min_y = all_pts.min(axis=0)
    max_x, max_y = all_pts.max(axis=0)
    spawn_x, spawn_y, heading_deg = generator.get_spawn_points(1)[0]
    spawn_yaw = float(np.radians(heading_deg))

    generator.config.FIELD_MARGIN = 4.0

    src_textures = pkg / "meshes" / "2022_april_open" / "textures"
    dae_path = meshes_dir / f"{name}.dae"
    ColladaExporter(generator).export(str(dae_path),
                                       source_textures_dir=str(src_textures))

    (models_dir / "model.config").write_text(_create_model_config(name, tier))
    (models_dir / f"{name}.sdf").write_text(
        _create_model_sdf(name, min_x, max_x, min_y, max_y)
    )
    (worlds_dir / f"{name}.world").write_text(
        _create_world(name, spawn_x, spawn_y, spawn_yaw)
    )
    (models_dir / "spawn_info.txt").write_text(
        f"# Eval Suite: {name}\n"
        f"# Tier: {tier} | Style: {style} | Desired length: {desired_length:.1f}m\n"
        f"x={spawn_x:.4f}\n"
        f"y={spawn_y:.4f}\n"
        f"z=0.05\n"
        f"yaw={spawn_yaw:.4f}\n"
        f"heading_deg={heading_deg:.1f}\n"
        f"track_length={generator.track_length:.2f}\n"
        f"seed={actual_seed}\n"
        f"style={style}\n"
        f"tier={tier}\n"
        f"track_width={cfg.TRACK_WIDTH:.2f}\n"
        f"desired_length={desired_length:.2f}\n"
        f"min_x={min_x:.4f}\n"
        f"max_x={max_x:.4f}\n"
        f"min_y={min_y:.4f}\n"
        f"max_y={max_y:.4f}\n"
    )

    waypoints = resample_waypoints_uniform(generator.centerline, spacing=0.05)
    np.save(models_dir / "waypoints.npy", waypoints)

    print(f"    ✓ {name}: length={generator.track_length:.1f}m, "
          f"waypoints={len(waypoints)}, seed={actual_seed}")

    if visualize:
        try:
            visualize_track(generator, save_path=str(meshes_dir / f"{name}.png"))
        except Exception as e:
            print(f"    visualization failed: {e}")

    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="Only generate these maps (by name)")
    ap.add_argument("--clean", action="store_true",
                    help="Remove existing eval_* asset folders before generating")
    ap.add_argument("-v", "--visualize", action="store_true")
    args = ap.parse_args()

    pkg = Path(__file__).parent.parent
    suite = [s for s in EVAL_SUITE if (args.only is None or s[0] in args.only)]

    if args.clean:
        for name, *_ in suite:
            for sub in ("meshes", "models"):
                d = pkg / sub / name
                if d.exists():
                    shutil.rmtree(d)
                    print(f"  removed {d}")
            w = pkg / "worlds" / f"{name}.world"
            if w.exists():
                w.unlink()
                print(f"  removed {w}")

    print(f"Generating {len(suite)} evaluation maps...")
    ok = 0
    for name, style, length, tier, seed in suite:
        if generate_one(name, style, length, tier, seed, visualize=args.visualize):
            ok += 1
    print()
    print(f"Done: {ok}/{len(suite)} maps generated.")
    print()
    print("Next steps:")
    print("  colcon build --packages-select deepracer_simulation && source install/setup.bash")
    print("  python check_waypoints.py --glob 'eval_*'")
    print("  python compute_track_stats.py --glob 'eval_*' --csv eval_stats.csv")
    return 0 if ok == len(suite) else 1


if __name__ == "__main__":
    sys.exit(main())
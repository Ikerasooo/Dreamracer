#!/usr/bin/env python3
"""
Procedural world generator v2: harder tracks, no background, F1-like complexity.

Differences from create_procedural_world.py:
- No background mesh, no arena-fit constraint.
- Minimal SDF (collision plane + visual mesh, no decorations).
- Aggressive geometry: hairpins and chicanes dominate.
- More frequent primitive injection, extended into 80% of the path.
- Lower spline smoothing → sharper effective corners.
- Multi-seed retry up to MAX_SEED_RETRIES.

LENGTH TARGETING:
The spline smoothing step typically shrinks the final track length by 15–25%.
With --length you set the *desired* final length; we inflate the snake target
internally to compensate, and we tighten MIN_LENGTH_RETENTION so any output
that comes out too short is rejected and a new seed is tried.

Usage:
    python create_procedural_world_2.py --length 70 --name hard_70m_001 -v
    python create_procedural_world_2.py --length 100 --name hard_100m_001 --style technical
    python create_procedural_world_2.py --min-length 50 --max-length 90  # range mode
"""

import os
import sys
import argparse
import random
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from procedural_track_generator import (
    ProceduralTrackGenerator,
    ColladaExporter,
    TrackConfig,
    TrackStyle,
    visualize_track,
)
from create_procedural_world import resample_waypoints_uniform


MAX_SEED_RETRIES = 30
INTERNAL_ATTEMPTS = 120

# Average spline-induced shrinkage. Snake builds raw path to ~0.95 * target;
# spline smoothing typically removes another 15-25% on twisty tracks. We
# inflate the snake target by this factor so the final length lands near
# what the user asked for.
SPLINE_SHRINKAGE_INFLATION = 1.32


# Aggressive geometry: hairpins and chicanes dominate, few straights
VERY_HARD_MODE_OVERRIDES = {
    "technical": {"segment_length_range": (0.6, 1.2), "max_turn_angle": 95.0,  "smoothness": 0.15},
    "chicane":   {"segment_length_range": (0.6, 1.1), "max_turn_angle": 80.0,  "smoothness": 0.10},
    "hairpin":   {"segment_length_range": (0.6, 1.0), "max_turn_angle": 110.0, "smoothness": 0.05},
    "fast":      {"segment_length_range": (1.0, 1.8), "max_turn_angle": 25.0,  "smoothness": 0.50},
    "straight":  {"segment_length_range": (1.0, 2.2), "max_turn_angle": 12.0,  "smoothness": 0.70},
}

VERY_HARD_STYLE_WEIGHTS = {
    "technical": 0.30,
    "chicane":   0.32,
    "hairpin":   0.28,
    "fast":      0.05,
    "straight":  0.05,
}


def _build_hard_config(desired_length: float = None,
                       min_length: float = None,
                       max_length: float = None) -> TrackConfig:
    """
    Build a TrackConfig with aggressive 'hard' geometry settings.

    If `desired_length` is provided, TARGET_LENGTH_OVERRIDE is set to compensate
    for spline shrinkage and MIN/MAX lengths are set around it.

    If `min_length`/`max_length` are provided (range mode), they pass through to
    the style-based sampler.
    """
    cfg = TrackConfig()

    # Length targeting
    if desired_length is not None:
        cfg.TARGET_LENGTH_OVERRIDE = desired_length * SPLINE_SHRINKAGE_INFLATION
        cfg.MIN_TRACK_LENGTH = max(20.0, desired_length * 0.85)
        cfg.MAX_TRACK_LENGTH = desired_length * 1.50
    else:
        cfg.MIN_TRACK_LENGTH = min_length if min_length is not None else 50.0
        cfg.MAX_TRACK_LENGTH = max_length if max_length is not None else 120.0

    # Reject tracks whose post-spline length falls below 85% of MIN.
    # This forces retries until length lands near what we asked for.
    cfg.MIN_LENGTH_RETENTION = 0.85

    # Generation budget — necessary for the stricter retention gate
    cfg.MAX_BACKTRACKS = 2500
    cfg.ANGLE_CANDIDATES = 96

    # Geometry — lower spline smoothing preserves sharp corners
    cfg.SPLINE_SMOOTHING_FACTOR = 0.15

    # Curvature floor — allow tighter corners than default 0.72m
    cfg.MIN_CURVATURE_RADIUS_FACTOR = 0.55   # 0.66m at width 1.20

    # Inject primitives more often and continue them deeper into the path, so
    # long tracks keep their complexity instead of degenerating into ovals.
    cfg.PRIMITIVE_INTERVAL = 4.0             # half the default
    cfg.PRIMITIVE_END_RATIO = 0.80           # default 0.65
    cfg.PRIMITIVE_MIN_RADIUS_FACTOR = 1.0    # tighter primitives

    # Delay loop closure so the home-stretch doesn't eat the last 25% of the map
    cfg.CLOSURE_START_RATIO = 0.82

    cfg.MODE_OVERRIDES = VERY_HARD_MODE_OVERRIDES
    cfg.STYLE_WEIGHTS = VERY_HARD_STYLE_WEIGHTS
    return cfg


def _try_generate(seed: int, style: str, cfg: TrackConfig):
    gen = ProceduralTrackGenerator(seed=seed, config=cfg, style=style)
    if not gen.generate(max_attempts=INTERNAL_ATTEMPTS):
        return None
    return gen


def _create_model_config(name: str) -> str:
    return f'''<?xml version='1.0' encoding='utf-8'?>
<model>
<name>{name}</name>
<version>1.0</version>
<sdf version="1.4">{name}.sdf</sdf>
<author>
<name>Hard Procedural Generator v2</name>
<email>hardproc@deepracer.local</email>
</author>
<description>Hard procedural track (v2, no background): {name}</description>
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


def create_hard_world(seed: int = None,
                      name: str = None,
                      style: str = TrackStyle.TECHNICAL,
                      desired_length: float = None,
                      min_length: float = None,
                      max_length: float = None,
                      visualize: bool = False) -> dict:
    pkg = Path(__file__).parent.parent
    if name is None:
        name = f"hard_track_{seed if seed is not None else 'rand'}"

    meshes_dir = pkg / "meshes" / name
    models_dir = pkg / "models" / name
    worlds_dir = pkg / "worlds"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    worlds_dir.mkdir(parents=True, exist_ok=True)

    cfg = _build_hard_config(desired_length=desired_length,
                             min_length=min_length,
                             max_length=max_length)

    print("=" * 70)
    print(f"  HARD PROCEDURAL v2  —  name={name}  style={style}")
    if desired_length is not None:
        print(f"  desired length = {desired_length:.0f}m   "
              f"(snake target = {cfg.TARGET_LENGTH_OVERRIDE:.0f}m, "
              f"retain ≥ {cfg.MIN_TRACK_LENGTH * cfg.MIN_LENGTH_RETENTION:.0f}m)")
    else:
        print(f"  length range: [{cfg.MIN_TRACK_LENGTH:.0f}, {cfg.MAX_TRACK_LENGTH:.0f}] m")
    print(f"  primitives: interval={cfg.PRIMITIVE_INTERVAL}m, "
          f"end_ratio={cfg.PRIMITIVE_END_RATIO}, "
          f"min_r_factor={cfg.PRIMITIVE_MIN_RADIUS_FACTOR}")
    print(f"  curvature floor: {cfg.MIN_CURVATURE_RADIUS_FACTOR} × {cfg.TRACK_WIDTH} "
          f"= {cfg.MIN_CURVATURE_RADIUS_FACTOR * cfg.TRACK_WIDTH:.2f}m")
    print(f"  spline_smoothing={cfg.SPLINE_SMOOTHING_FACTOR}, "
          f"closure_start={cfg.CLOSURE_START_RATIO}")
    print("=" * 70)

    actual_seed = seed
    generator = None
    for attempt in range(MAX_SEED_RETRIES + 1):
        s = (actual_seed if (attempt == 0 and actual_seed is not None)
             else random.randint(1, 999_999))
        print(f"  Attempt {attempt+1}/{MAX_SEED_RETRIES+1}: seed={s}")
        gen = _try_generate(s, style, cfg)
        if gen is not None:
            generator = gen
            actual_seed = s
            print(f"  ✓ Generated: {generator.track_length:.1f}m, "
                  f"{len(generator.centerline)} pts")
            break

    if generator is None:
        print(f"\n  ✗ FAILED after {MAX_SEED_RETRIES + 1} seeds.")
        return None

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

    (models_dir / "model.config").write_text(_create_model_config(name))
    (models_dir / f"{name}.sdf").write_text(
        _create_model_sdf(name, min_x, max_x, min_y, max_y)
    )
    (worlds_dir / f"{name}.world").write_text(
        _create_world(name, spawn_x, spawn_y, spawn_yaw)
    )

    (models_dir / "spawn_info.txt").write_text(
        f"# Hard Procedural v2: {name}\n"
        f"x={spawn_x:.4f}\n"
        f"y={spawn_y:.4f}\n"
        f"z=0.05\n"
        f"yaw={spawn_yaw:.4f}\n"
        f"heading_deg={heading_deg:.1f}\n"
        f"track_length={generator.track_length:.2f}\n"
        f"seed={actual_seed}\n"
        f"style={style}\n"
        f"category=hard_v2\n"
        f"track_width={cfg.TRACK_WIDTH:.2f}\n"
        + (f"desired_length={desired_length:.2f}\n" if desired_length is not None else "")
        + f"min_x={min_x:.4f}\n"
        f"max_x={max_x:.4f}\n"
        f"min_y={min_y:.4f}\n"
        f"max_y={max_y:.4f}\n"
    )

    waypoints = resample_waypoints_uniform(generator.centerline, spacing=0.05)
    np.save(models_dir / "waypoints.npy", waypoints)

    print(f"  ✓ {name}: length={generator.track_length:.1f}m, "
          f"waypoints={len(waypoints)}, seed={actual_seed}")
    print()
    print("Next steps:")
    print("  colcon build --packages-select deepracer_simulation && source install/setup.bash")
    print(f"  ros2 launch deepracer_simulation simulation.launch.py world:={name}")

    if visualize:
        try:
            viz_path = str(meshes_dir / f"{name}.png")
            visualize_track(generator, save_path=viz_path)
            print(f"  Visualization: {viz_path}")
        except Exception as e:
            print(f"  Visualization failed: {e}")

    return {
        "name": name, "seed": actual_seed, "style": style,
        "length": generator.track_length,
        "num_waypoints": len(waypoints),
        "bounds": (float(min_x), float(max_x), float(min_y), float(max_y)),
    }


def main():
    ap = argparse.ArgumentParser(description="Hard procedural world generator v2")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--style", type=str, default="technical",
                    choices=["technical", "fast", "mixed", "random"])
    ap.add_argument("--length", type=float, default=None,
                    help="Desired final track length in meters (preferred over min/max)")
    ap.add_argument("--min-length", type=float, default=None,
                    help="Legacy: lower bound of style-based sampling")
    ap.add_argument("--max-length", type=float, default=None,
                    help="Legacy: upper bound of style-based sampling")
    ap.add_argument("-v", "--visualize", action="store_true")
    args = ap.parse_args()

    if args.length is not None and (args.min_length is not None or args.max_length is not None):
        print("[Warn] --length overrides --min-length / --max-length")

    res = create_hard_world(
        seed=args.seed,
        name=args.name,
        style=args.style,
        desired_length=args.length,
        min_length=args.min_length,
        max_length=args.max_length,
        visualize=args.visualize,
    )
    return 0 if res is not None else 1


if __name__ == "__main__":
    sys.exit(main())
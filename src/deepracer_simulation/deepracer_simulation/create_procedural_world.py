#!/usr/bin/env python3
"""
Create a procedural world for Gazebo.
Generates a procedural track and creates all necessary files to load it in Gazebo:
- Track mesh (DAE file) - for visuals
- Collision mesh (simplified plane DAE) - for physics
- SDF model file
- model.config
- World file

Robustness: if a generated track does not fit inside the background arena
even after auto-rotation and scaling, new seeds are tried (up to
MAX_SEED_RETRIES times). Retry seeds come from the unseeded global RNG, so
only the first attempt is reproducible from --seed.

Usage:
    python create_procedural_world.py --seed 42 --style mixed
    python create_procedural_world.py --seed 123 --style technical --visualize
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import random

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from procedural_track_generator import (
    ProceduralTrackGenerator, 
    ColladaExporter, 
    TrackStyle,
    visualize_track
)

ARENA_MARGIN = 3.5
PREFERRED_BACKGROUND = "2022_october_open"
MAX_SEED_RETRIES = 20  # seeds to try when a track does not fit


def resample_waypoints_uniform(centerline: np.ndarray, spacing: float = 0.05) -> np.ndarray:
    """
    Resample centerline to uniform spacing for accurate reward calculation.
    
    Standard DeepRacer tracks have ~5cm (0.05m) waypoint spacing.
    The procedural generator creates ~17cm spacing, which causes:
    - Inaccurate track direction vectors in curves
    - Low speed_projected rewards even for good driving
    
    Args:
        centerline: Original centerline points (N x 2)
        spacing: Target spacing in meters (default 0.05m)
    
    Returns:
        Resampled waypoints (M x 2) where M ≈ track_length / spacing
    """
    n_points = len(centerline)
    
    # Calculate cumulative arc length
    distances = np.zeros(n_points)
    for i in range(1, n_points):
        distances[i] = distances[i-1] + np.linalg.norm(centerline[i] - centerline[i-1])
    
    # Add final segment (close loop)
    total_length = distances[-1] + np.linalg.norm(centerline[0] - centerline[-1])
    
    # Number of uniform samples
    n_samples = int(np.ceil(total_length / spacing))
    uniform_distances = np.linspace(0, total_length, n_samples, endpoint=False)
    
    # Extend for interpolation
    extended_centerline = np.vstack([centerline, centerline[0]])
    extended_distances = np.append(distances, total_length)
    
    # Interpolate
    resampled = np.zeros((n_samples, 2))
    resampled[:, 0] = np.interp(uniform_distances, extended_distances, extended_centerline[:, 0])
    resampled[:, 1] = np.interp(uniform_distances, extended_distances, extended_centerline[:, 1])
    
    return resampled

def get_package_path() -> Path:
    """Get the path to the deepracer_simulation package."""
    current_dir = Path(__file__).parent
    package_dir = current_dir.parent
    return package_dir


def create_model_config(model_name: str) -> str:
    """Create model.config XML content."""
    return f'''<?xml version='1.0' encoding='utf-8'?>
<model>
<name>{model_name}</name>
<version>1.0</version>
<sdf version="1.4">{model_name}.sdf</sdf>
<author>
<name>Procedural Generator</name>
<email>procedural@deepracer.local</email>
</author>
<description>Procedurally generated DeepRacer track with simplified collision</description>
</model>
'''


# Background-specific configurations
# Measured from the inner fence perimeters of each background.dae
BACKGROUND_CONFIGS = {
    "2022_april_open": {
        "offset_x": -2.0,    # Original SDF pose offset
        "offset_y": 0.0,
        # Inner fence bounds (world coords after offset)
        "arena_min_x": -12.5,
        "arena_max_x": 13.5,
        "arena_min_y": -12.0,
        "arena_max_y": 10.5,
    },
    "2022_october_open": {
        "offset_x": 0.0,     # No offset in original SDF
        "offset_y": 0.0,
        # Inner fence bounds
        "arena_min_x": -17.5,
        "arena_max_x": 16.5,
        "arena_min_y": -13.5,
        "arena_max_y": 12.5,
    },
}


# Auto-fit: rotate and scale the track to fit within the arena fences

def fit_track_to_arena(generator, bg_cfg, margin=ARENA_MARGIN, min_scale=0.80):
    """
    Rotate and optionally scale a generated track to fit within an arena.
    
    Strategy:
      1. Try every 5deg rotation (0-175deg)
      2. For each, compute uniform scale needed to fit
      3. Pick the rotation that requires the LEAST scaling (max scale)
      4. Apply rotation + scale + re-center into the arena
    
    Modifies generator.centerline, .inner_edge, .outer_edge IN-PLACE.
    Also adjusts generator.track_length by the scale factor.
    
    Args:
        generator: ProceduralTrackGenerator with generated geometry
        bg_cfg: BACKGROUND_CONFIGS entry with arena bounds
        margin: Min gap (meters) between track edge and arena boundary
        min_scale: Refuse to scale below this (track simply too large)
    
    Returns:
        (rotation_deg, scale_factor) or None if impossible
    """
    usable_min_x = bg_cfg["arena_min_x"] + margin
    usable_max_x = bg_cfg["arena_max_x"] - margin
    usable_min_y = bg_cfg["arena_min_y"] + margin
    usable_max_y = bg_cfg["arena_max_y"] - margin
    usable_w = usable_max_x - usable_min_x
    usable_h = usable_max_y - usable_min_y
    usable_cx = (usable_min_x + usable_max_x) / 2
    usable_cy = (usable_min_y + usable_max_y) / 2

    # Combine all track edge points for bounding-box checks
    all_pts = np.vstack([generator.inner_edge, generator.outer_edge])
    center = all_pts.mean(axis=0)               # geometric center

    best_angle_deg = 0
    best_scale = 0.0

    for angle_deg in range(0, 180, 5):
        angle_rad = np.radians(angle_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        shifted = all_pts - center
        rot_x = shifted[:, 0] * cos_a - shifted[:, 1] * sin_a
        rot_y = shifted[:, 0] * sin_a + shifted[:, 1] * cos_a

        track_w = rot_x.max() - rot_x.min()
        track_h = rot_y.max() - rot_y.min()

        # Scale needed to fit (capped at 1.0 — never enlarge)
        scale = min(usable_w / track_w, usable_h / track_h, 1.0)

        if scale > best_scale:
            best_scale = scale
            best_angle_deg = angle_deg

    if best_scale < min_scale:
        print(f"  ❌ Cannot fit track: best rotation {best_angle_deg}deg "
              f"still needs scale={best_scale:.3f} < {min_scale}")
        return None

    # Apply transform
    angle_rad = np.radians(best_angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    def transform(pts):
        shifted = pts - center
        rotated = np.column_stack([
            shifted[:, 0] * cos_a - shifted[:, 1] * sin_a,
            shifted[:, 0] * sin_a + shifted[:, 1] * cos_a,
        ])
        rotated *= best_scale
        rotated[:, 0] += usable_cx
        rotated[:, 1] += usable_cy
        return rotated

    generator.centerline = transform(generator.centerline)
    generator.inner_edge = transform(generator.inner_edge)
    generator.outer_edge = transform(generator.outer_edge)
    generator.track_length *= best_scale

    return (best_angle_deg, best_scale)


def _check_fits(min_x, min_y, max_x, max_y, bg_cfg, margin):
    """Return True if track bounds fit inside the arena with margin."""
    return (min_x >= bg_cfg["arena_min_x"] + margin and
            max_x <= bg_cfg["arena_max_x"] - margin and
            min_y >= bg_cfg["arena_min_y"] + margin and
            max_y <= bg_cfg["arena_max_y"] - margin)


def _try_fit_track(generator, margin=ARENA_MARGIN):
    """
    Try to fit a generated track inside one of the background arenas.
    
    Attempts in order:
      1. Random background (no transform)
      2. October background (no transform)
      3. October background + auto-fit (rotate + scale, min 80%)
    
    Returns:
        (bg_map, bg_cfg, min_x, min_y, max_x, max_y) on success, or None.
    """
    all_points = np.vstack([generator.inner_edge, generator.outer_edge])
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)
    
    # Prefer the larger arena for robustness in long sweeps
    bg_map = PREFERRED_BACKGROUND
    bg_cfg = BACKGROUND_CONFIGS[bg_map]

    if _check_fits(min_x, min_y, max_x, max_y, bg_cfg, margin):
        return bg_map, bg_cfg, min_x, min_y, max_x, max_y
    
    # Try october (larger arena)
    bg_map = "2022_october_open"
    bg_cfg = BACKGROUND_CONFIGS[bg_map]
    
    if _check_fits(min_x, min_y, max_x, max_y, bg_cfg, margin):
        return bg_map, bg_cfg, min_x, min_y, max_x, max_y
    
    # Auto-fit (rotate + scale)
    fit_result = fit_track_to_arena(generator, bg_cfg, margin=margin)
    if fit_result is None:
        return None
    
    rot_deg, scale = fit_result
    if scale < 1.0:
        print(f"  ✅ Auto-fitted: rotation={rot_deg}deg, scale={scale:.3f} "
              f"(track width: {1.20 * scale:.2f}m)")
    else:
        print(f"  ✅ Auto-fitted: rotation={rot_deg}deg (no scaling needed)")
    
    # Recompute bounds after transform
    all_points = np.vstack([generator.inner_edge, generator.outer_edge])
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)

    if not _check_fits(min_x, min_y, max_x, max_y, bg_cfg, margin):
        print("  ❌ Auto-fit produced bounds too close to arena fences; rejecting track")
        return None

    return bg_map, bg_cfg, min_x, min_y, max_x, max_y


def create_model_sdf_with_background(model_name: str, min_x: float, max_x: float,
                                      min_y: float, max_y: float,
                                      background_map: str = "2022_october_open") -> str:
    """
    Create model SDF with:
    - Visual: complex track mesh
    - Collision: THICK plane covering the background arena (prevents tunneling)
    - Background: borrowed from an existing map for visual richness
    """
    bg_cfg = BACKGROUND_CONFIGS.get(background_map, BACKGROUND_CONFIGS["2022_october_open"])
    
    # Collision plane covers the full background arena
    arena_min_x = bg_cfg["arena_min_x"]
    arena_max_x = bg_cfg["arena_max_x"]
    arena_min_y = bg_cfg["arena_min_y"]
    arena_max_y = bg_cfg["arena_max_y"]
    
    col_size_x = (arena_max_x - arena_min_x) + 2.0  # 1m margin per side
    col_size_y = (arena_max_y - arena_min_y) + 2.0
    col_center_x = (arena_min_x + arena_max_x) / 2
    col_center_y = (arena_min_y + arena_max_y) / 2
    
    # Thick collision box: 0.5 m tall, top surface at z ~ +0.005
    # Prevents tunneling: even at 10 m/s downward with 1ms physics step,
    # the car only moves 1cm per step — well within 50cm.
    col_thickness = 0.5
    col_top_z     = 0.005
    col_center_z  = col_top_z - col_thickness / 2      # ~ -0.245
    
    # Background offset: use the per-map original offset
    bg_offset_x = bg_cfg["offset_x"]
    bg_offset_y = bg_cfg["offset_y"]
    
    return f'''<?xml version='1.0' encoding='utf-8'?>
<sdf version="1.4">
<model name="{model_name}">
  <static>true</static>
  
  <!-- Ground collision plane - covers full background arena, 0.5m thick -->
  <link name="ground_plane">
    <pose>{col_center_x} {col_center_y} {col_center_z:.4f} 0 0 0</pose>
    <collision name="collision">
      <geometry>
        <box>
          <size>{col_size_x} {col_size_y} {col_thickness}</size>
        </box>
      </geometry>
      <surface>
        <friction>
          <ode>
            <mu>1.0</mu>
            <mu2>1.0</mu2>
          </ode>
        </friction>
        <contact>
          <ode>
            <kp>1e6</kp>
            <kd>100</kd>
            <min_depth>0.001</min_depth>
            <max_vel>0.01</max_vel>
          </ode>
        </contact>
      </surface>
    </collision>
  </link>

  <!-- Track visual only - NO collision on the mesh -->
  <link name="track_visual">
    <pose>0 0 0 0 0 0</pose>
    <visual name="visual">
      <geometry>
        <mesh>
          <uri>package://deepracer_simulation/meshes/procedural_track/{model_name}.dae</uri>
        </mesh>
      </geometry>
    </visual>
  </link>

  <!-- Background decorations borrowed from {background_map} -->
  <link name="background">
    <visual name="visual">
      <pose>{bg_offset_x:.3f} {bg_offset_y:.3f} 0 0 0 0</pose>
      <geometry>
        <mesh>
          <uri>package://deepracer_simulation/meshes/{background_map}/background.dae</uri>
        </mesh>
      </geometry>
    </visual>
  </link>

</model>
</sdf>
'''

def create_world_file(model_name: str, spawn_x: float, spawn_y: float, spawn_yaw: float) -> str:
    """Create world file content with physics configuration matching the AWS DeepRacer maps."""
    return f'''<?xml version='1.0' encoding='utf-8'?>
<sdf version="1.4">
<world name="racecar_world">

  <plugin
    filename="gz-sim-physics-system"
    name="gz::sim::systems::Physics">
  </plugin>
  <plugin
    filename="gz-sim-user-commands-system"
    name="gz::sim::systems::UserCommands">
  </plugin>
  <plugin
    filename="gz-sim-scene-broadcaster-system"
    name="gz::sim::systems::SceneBroadcaster">
  </plugin>
  <plugin
    filename="gz-sim-sensors-system"
    name="gz::sim::systems::Sensors">
    <render_engine>ogre2</render_engine>
  </plugin>
  
  <scene>
    <ambient>0.5 0.5 0.5 1.0</ambient>
    <shadows>0</shadows>
    <sky/>
  </scene>
  
  <light type="point" name="Light 1">
    <pose>0 0 15 0 0 0</pose>
    <diffuse>0.5 0.5 0.5 1</diffuse>
    <specular>0.1 0.1 0.1 1</specular>
    <attenuation>
      <constant>0.4</constant>
      <linear>0.01</linear>
      <quadratic>0.00</quadratic>
      <range>50</range>
    </attenuation>
    <direction>0 0 -1</direction>
    <cast_shadows>false</cast_shadows>
  </light>

  <include>
    <uri>package://deepracer_simulation/models/procedural_track</uri>
    <pose>0 0 0 0 0 0</pose>
    <name>racetrack</name>
  </include>

  <gui>
    <camera name="gzclient_camera">
      <near>0.10</near>
      <far>5000.00</far>
      <pose>{spawn_x + 5} {spawn_y - 10} 8 0.0 0.5 1.57</pose>
    </camera>
  </gui>
</world>
</sdf>
'''


def _generate_and_fit(seed, style, margin=ARENA_MARGIN):
    """
    Generate a track with the given seed/style and try to fit it in an arena.
    
    Returns:
        (generator, bg_map, bg_cfg, min_x, min_y, max_x, max_y) on success,
        or None if the track was generated but couldn't fit.
        Raises if the generator itself fails (all 50 internal attempts exhausted).
    """
    generator = ProceduralTrackGenerator(seed=seed, style=style)
    
    if not generator.generate():
        print(f"  ⚠ Generator failed for seed={seed} (all internal attempts exhausted)")
        return None
    
    print(f"  Generated: {generator.track_length:.1f}m, "
          f"{len(generator.centerline)} pts, seed={seed}")
    
    all_points = np.vstack([generator.inner_edge, generator.outer_edge])
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)
    track_w = max_x - min_x
    track_h = max_y - min_y
    print(f"  Bounds: {track_w:.1f}m x {track_h:.1f}m  "
          f"X=[{min_x:.1f},{max_x:.1f}] Y=[{min_y:.1f},{max_y:.1f}]")
    
    fit = _try_fit_track(generator, margin=margin)
    if fit is None:
        print(f"  ❌ Track too large for any arena (seed={seed})")
        return None
    
    bg_map, bg_cfg, min_x, min_y, max_x, max_y = fit
    return generator, bg_map, bg_cfg, min_x, min_y, max_x, max_y


def create_procedural_world(seed: int = None, style: str = TrackStyle.MIXED, 
                            visualize: bool = False) -> dict:
    """
    Generate a procedural track and create all necessary Gazebo files.
    
    If the requested seed produces a track that is too large for any arena,
    new random seeds are tried (up to MAX_SEED_RETRIES times; retry seeds are
    not reproducible).
    
    Returns dict with track info including spawn point, or None on total failure.
    """
    pkg_path = get_package_path()
    
    # Create directories if they don't exist
    meshes_dir = pkg_path / "meshes" / "procedural_track"
    models_dir = pkg_path / "models" / "procedural_track"
    worlds_dir = pkg_path / "worlds"
    
    meshes_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    worlds_dir.mkdir(parents=True, exist_ok=True)
    
    model_name = "procedural_track"
    margin = ARENA_MARGIN
    
    print(f"=" * 60)
    print(f"PROCEDURAL TRACK GENERATOR - GAZEBO INTEGRATION")
    print(f"=" * 60)
    print(f"Seed: {seed}")
    print(f"Style: {style}")
    print()
    
    # Generation loop: try the seed; if the track does not fit, try new seeds.
    result = None
    actual_seed = seed
    
    # First attempt with the requested seed
    print(f"Generating track (seed={actual_seed})...")
    result = _generate_and_fit(actual_seed, style, margin)
    
    # If that didn't work, retry with random seeds
    if result is None:
        for retry in range(MAX_SEED_RETRIES):
            actual_seed = random.randint(1, 999_999)
            print(f"\n  🔄 Retry {retry+1}/{MAX_SEED_RETRIES} with new seed={actual_seed}")
            result = _generate_and_fit(actual_seed, style, margin)
            if result is not None:
                break
    
    if result is None:
        print(f"\n❌ FATAL: Failed to generate a fitting track after "
              f"{MAX_SEED_RETRIES + 1} attempts!")
        return None
    
    generator, bg_map, bg_cfg, min_x, min_y, max_x, max_y = result
    
    print(f"\n✓ Track generated: {generator.track_length:.1f}m, "
          f"{len(generator.centerline)} points (seed={actual_seed})")
    print(f"✓ Track bounds: X=[{min_x:.1f}, {max_x:.1f}], Y=[{min_y:.1f}, {max_y:.1f}]")
    print(f"✓ Background: {bg_map}")
    
    # Spawn point, computed from the (possibly transformed) centerline
    spawn_points = generator.get_spawn_points(1)
    spawn_x, spawn_y, spawn_heading_deg = spawn_points[0]
    spawn_yaw = spawn_heading_deg * 3.14159 / 180.0
    
    print(f"✓ Spawn point: ({spawn_x:.2f}, {spawn_y:.2f}), heading: {spawn_heading_deg:.1f}°")
    
    # Field margin: fill grass up to the fence perimeter
    source_textures_dir = pkg_path / "meshes" / "2022_april_open" / "textures"
    
    arena_half_x = max(abs(bg_cfg["arena_min_x"]), abs(bg_cfg["arena_max_x"]))
    arena_half_y = max(abs(bg_cfg["arena_min_y"]), abs(bg_cfg["arena_max_y"]))
    needed_margin_x = arena_half_x - min(abs(min_x), abs(max_x))
    needed_margin_y = arena_half_y - min(abs(min_y), abs(max_y))
    generator.config.FIELD_MARGIN = max(needed_margin_x, needed_margin_y, 3.0) + 1.0
    print(f"  Field margin set to: {generator.config.FIELD_MARGIN:.1f}m (fills arena)")
    
    # Export
    dae_path = meshes_dir / f"{model_name}.dae"
    print(f"Exporting visual mesh to: {dae_path}")
    exporter = ColladaExporter(generator)
    exporter.export(str(dae_path), source_textures_dir=str(source_textures_dir))
    print(f"✓ DAE mesh exported: {dae_path.stat().st_size / 1024:.1f} KB")
    
    # Check if textures were copied
    textures_dir = meshes_dir / "textures"
    if textures_dir.exists():
        texture_files = list(textures_dir.glob("*.png"))
        print(f"✓ Textures copied: {len(texture_files)} files")
    
    # Create model.config
    config_path = models_dir / "model.config"
    with open(config_path, 'w') as f:
        f.write(create_model_config(model_name))
    print(f"✓ Created: {config_path}")
    
    # Create model SDF
    sdf_path = models_dir / f"{model_name}.sdf"
    with open(sdf_path, 'w') as f:
        f.write(create_model_sdf_with_background(model_name, min_x, max_x, min_y, max_y,
                                                  background_map=bg_map))
    print(f"✓ Created: {sdf_path} (with simplified collision plane)")
    
    # Create world file
    world_path = worlds_dir / "procedural_track.world"
    with open(world_path, 'w') as f:
        f.write(create_world_file(model_name, spawn_x, spawn_y, spawn_yaw))
    print(f"✓ Created: {world_path}")
    
    # Save spawn point info for the launch file
    spawn_info = {
        'x': spawn_x,
        'y': spawn_y,
        'z': 0.05,
        'yaw': spawn_yaw,
        'heading_deg': spawn_heading_deg,
        'track_length': generator.track_length,
        'num_waypoints': len(generator.centerline),
        'seed': actual_seed,
        'style': style,
        'bounds': {
            'min_x': min_x,
            'max_x': max_x,
            'min_y': min_y,
            'max_y': max_y
        }
    }
    
    # Save spawn info to a simple file for the launch script
    spawn_file = models_dir / "spawn_info.txt"
    with open(spawn_file, 'w') as f:
        f.write(f"# Procedural Track Spawn Info\n")
        f.write(f"x={spawn_x:.4f}\n")
        f.write(f"y={spawn_y:.4f}\n")
        f.write(f"z=0.05\n")
        f.write(f"yaw={spawn_yaw:.4f}\n")
        f.write(f"heading_deg={spawn_heading_deg:.1f}\n")
        f.write(f"track_length={generator.track_length:.2f}\n")
        f.write(f"seed={actual_seed}\n")
        f.write(f"style={style}\n")
        f.write(f"# Track bounds for collision plane\n")
        f.write(f"min_x={min_x:.4f}\n")
        f.write(f"max_x={max_x:.4f}\n")
        f.write(f"min_y={min_y:.4f}\n")
        f.write(f"max_y={max_y:.4f}\n")
    print(f"✓ Created: {spawn_file}")
    
    # Save waypoints for potential use
    dense_waypoints = resample_waypoints_uniform(generator.centerline, spacing=0.05)
    
    waypoints_file = models_dir / "waypoints.npy"
    np.save(waypoints_file, dense_waypoints)
    print(f"✓ Waypoints saved: {waypoints_file}")
    print(f"  - Original: {len(generator.centerline)} pts (~{generator.track_length/len(generator.centerline):.2f}m spacing)")
    print(f"  - Resampled: {len(dense_waypoints)} pts (0.05m spacing)")
    
    print()
    print(f"=" * 60)
    print("FILES CREATED SUCCESSFULLY!")
    print(f"=" * 60)
    print()
      
    if visualize:
        print("Showing track visualization...")
        visualize_track(generator)
    
    return spawn_info


def main():
    parser = argparse.ArgumentParser(description='Create Procedural Track World for Gazebo')
    parser.add_argument('--seed', type=int, default=None, 
                        help='Random seed for track generation')
    parser.add_argument('--style', type=str, default='mixed',
                        choices=['technical', 'fast', 'mixed', 'random'],
                        help='Track style')
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='Show track visualization')
    
    args = parser.parse_args()
    
    result = create_procedural_world(
        seed=args.seed,
        style=args.style,
        visualize=args.visualize
    )
    
    if result is None:
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
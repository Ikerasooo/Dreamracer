#!/usr/bin/env python3
"""
Import F1-style track layouts from f1tenth/f1tenth_racetracks centerline CSVs.

Modes:
- --scale X      : fixed scale (no search).
- --auto-scale   : search UP from 1.0 (use when 1.0 is too tight at width 1.20).
- --auto-shrink  : search DOWN from 1.0 to --min-scale (use when 1.0 fits but
                   you want the smallest map that still validates).

Output layout (default with --prefix ""):
  meshes/<name>/<name>.dae   + textures/
  models/<name>/model.config
  models/<name>/<name>.sdf
  models/<name>/spawn_info.txt
  models/<name>/waypoints.npy
  worlds/<name>.world

With --prefix f1_, everything is prefixed (e.g. meshes/f1_Imola/...) so the
imported F1 tracks group together when listed.
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from procedural_track_generator import (
    ProceduralTrackGenerator,
    ColladaExporter,
    TrackStyle,
)
from create_procedural_world import resample_waypoints_uniform


def _read_centerline_csv(csv_path: str) -> np.ndarray:
    """Read x_m,y_m from f1tenth/TUMFTM centerline CSV (tolerant of headers)."""
    pts = []
    with open(csv_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(",")
            try:
                x = float(parts[0]); y = float(parts[1])
            except (ValueError, IndexError):
                continue
            pts.append((x, y))
    if len(pts) < 10:
        raise ValueError(f"Too few centerline points parsed from {csv_path}")
    arr = np.array(pts, dtype=np.float64)
    if np.linalg.norm(arr[0] - arr[-1]) < 1e-6:
        arr = arr[:-1]
    return arr


def _center_at_origin(pts: np.ndarray) -> np.ndarray:
    return pts - pts.mean(axis=0)


class _ImportedTrackShim:
    """
    Minimal duck-typed object that ColladaExporter and validate_track expect.
    Reuses ProceduralTrackGenerator for normals/edges/validation; bypasses
    the random snake generator.
    """
    def __init__(self, centerline: np.ndarray, track_width: float = 1.20):
        self._gen = ProceduralTrackGenerator(seed=0, style=TrackStyle.MIXED)
        self._gen.config.TRACK_WIDTH = track_width
        spacing = 1.0 / max(self._gen.config.POINTS_PER_METER, 1)
        cl = resample_waypoints_uniform(centerline, spacing=spacing)
        normals = self._gen.compute_normals(cl)
        inner, outer = self._gen.generate_track_edges(cl, normals)

        self._gen.centerline = cl
        self._gen.inner_edge = inner
        self._gen.outer_edge = outer
        self._gen.track_length = float(
            np.sum(np.linalg.norm(np.diff(cl, axis=0, append=cl[:1]), axis=1))
        )

        self.config = self._gen.config
        self.centerline = self._gen.centerline
        self.inner_edge = self._gen.inner_edge
        self.outer_edge = self._gen.outer_edge
        self.track_length = self._gen.track_length

    def validate(self) -> bool:
        return self._gen.validate_track(self.centerline, self.inner_edge, self.outer_edge)

    def get_spawn_points(self, count: int = 1):
        n = len(self.centerline)
        idxs = np.linspace(0, n - 1, count, dtype=int)
        out = []
        for i in idxs:
            x, y = self.centerline[i]
            ni = (i + 1) % n
            dx = self.centerline[ni, 0] - x
            dy = self.centerline[ni, 1] - y
            out.append((float(x), float(y), float(np.degrees(np.arctan2(dy, dx)))))
        return out

    def compute_normals(self, cl):
        return self._gen.compute_normals(cl)


def _try_with_scale(centerline: np.ndarray, scale: float, track_width: float):
    pts = centerline * float(scale)
    shim = _ImportedTrackShim(pts, track_width=track_width)
    return shim if shim.validate() else None


def _auto_scale(centerline, track_width, start=1.0, stop=4.0, step=0.1):
    """Search UP from `start` to `stop` for smallest valid scale."""
    s = start
    while s <= stop + 1e-9:
        shim = _try_with_scale(centerline, s, track_width)
        if shim is not None:
            return shim, s
        s += step
    return None, None


def _auto_shrink(centerline, track_width, start=1.0, stop=0.3, step=0.05):
    """
    Search DOWN from `start` toward `stop` (inclusive) for the smallest valid
    scale (i.e. the smallest map that still passes validation).

    Assumes monotonicity: if scale X fails, all scales < X also fail.
    """
    # If start itself fails, escalate up via _auto_scale.
    if _try_with_scale(centerline, start, track_width) is None:
        return _auto_scale(centerline, track_width, start=start, stop=4.0, step=step)

    last_ok_shim = None
    last_ok_scale = None
    s = start
    while s >= stop - 1e-9:
        shim = _try_with_scale(centerline, s, track_width)
        if shim is None:
            break
        last_ok_shim = shim
        last_ok_scale = s
        s -= step
    return last_ok_shim, last_ok_scale


def _create_model_config(name: str) -> str:
    return f'''<?xml version='1.0' encoding='utf-8'?>
<model>
<name>{name}</name>
<version>1.0</version>
<sdf version="1.4">{name}.sdf</sdf>
<author>
<name>F1 Track Importer</name>
<email>imported@deepracer.local</email>
</author>
<description>Imported F1-style track: {name}</description>
</model>
'''


def _create_model_sdf(name: str, min_x, max_x, min_y, max_y) -> str:
    """Minimal SDF: collision plane + track visual, no background."""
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


def import_track(
    csv_path: str,
    name: str,
    *,
    mode: str = "fixed",         # "fixed" | "auto-scale" | "auto-shrink"
    scale: float = 1.0,
    min_scale: float = 0.3,
    max_scale: float = 4.0,
    step: float = 0.05,
    track_width: float = 1.20,
    prefix: str = "",
    pkg_path: Path = None,
    verbose: bool = True,
) -> dict:
    """
    Programmatic entrypoint. Returns dict with keys:
      ok, name, scale, length, num_waypoints, error
    """
    if pkg_path is None:
        pkg_path = Path(__file__).parent.parent

    final_name = f"{prefix}{name}"
    meshes_dir = pkg_path / "meshes" / final_name
    models_dir = pkg_path / "models" / final_name
    worlds_dir = pkg_path / "worlds"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    worlds_dir.mkdir(parents=True, exist_ok=True)

    try:
        raw = _read_centerline_csv(csv_path)
    except Exception as e:
        return {"ok": False, "name": final_name, "scale": None,
                "length": None, "num_waypoints": None,
                "error": f"csv_read_failed: {e}"}
    raw = _center_at_origin(raw)
    if verbose:
        print(f"[Import] {final_name}: read {len(raw)} centerline points")

    if mode == "fixed":
        shim = _try_with_scale(raw, scale, track_width)
        used = scale
    elif mode == "auto-scale":
        shim, used = _auto_scale(raw, track_width, start=1.0,
                                 stop=max_scale, step=step)
    elif mode == "auto-shrink":
        shim, used = _auto_shrink(raw, track_width, start=1.0,
                                  stop=min_scale, step=step)
    else:
        return {"ok": False, "name": final_name, "scale": None,
                "length": None, "num_waypoints": None,
                "error": f"unknown mode: {mode}"}

    if shim is None:
        return {"ok": False, "name": final_name, "scale": None,
                "length": None, "num_waypoints": None,
                "error": f"validation_failed (mode={mode})"}
    if verbose:
        print(f"[Import] {final_name}: scale chosen = {used:.3f}")

    inner = shim.inner_edge; outer = shim.outer_edge
    all_pts = np.vstack([inner, outer])
    min_x, min_y = all_pts.min(axis=0)
    max_x, max_y = all_pts.max(axis=0)

    sx, sy, hd = shim.get_spawn_points(1)[0]
    spawn_yaw = float(np.radians(hd))

    src_textures = pkg_path / "meshes" / "2022_april_open" / "textures"
    dae_path = meshes_dir / f"{final_name}.dae"
    ColladaExporter(shim).export(str(dae_path), source_textures_dir=str(src_textures))

    (models_dir / "model.config").write_text(_create_model_config(final_name))
    (models_dir / f"{final_name}.sdf").write_text(
        _create_model_sdf(final_name, min_x, max_x, min_y, max_y)
    )
    (worlds_dir / f"{final_name}.world").write_text(
        _create_world(final_name, sx, sy, spawn_yaw)
    )

    (models_dir / "spawn_info.txt").write_text(
        f"# Imported F1 Track: {final_name}\n"
        f"x={sx:.4f}\n"
        f"y={sy:.4f}\n"
        f"z=0.05\n"
        f"yaw={spawn_yaw:.4f}\n"
        f"heading_deg={hd:.1f}\n"
        f"track_length={shim.track_length:.2f}\n"
        f"source={csv_path}\n"
        f"scale={used:.3f}\n"
        f"track_width={track_width:.2f}\n"
        f"min_x={min_x:.4f}\n"
        f"max_x={max_x:.4f}\n"
        f"min_y={min_y:.4f}\n"
        f"max_y={max_y:.4f}\n"
    )

    waypoints = resample_waypoints_uniform(shim.centerline, spacing=0.05)
    np.save(models_dir / "waypoints.npy", waypoints)

    if verbose:
        print(f"[Import] ✓ {final_name}: length={shim.track_length:.1f}m, "
              f"waypoints={len(waypoints)}, scale={used:.3f}")

    return {"ok": True, "name": final_name, "scale": float(used),
            "length": float(shim.track_length),
            "num_waypoints": int(len(waypoints)), "error": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to *_centerline.csv (f1tenth or TUMFTM)")
    ap.add_argument("--name", required=True, help="Map name (without prefix), e.g. Imola, Spa, Monza")
    ap.add_argument("--prefix", default="", help="Prefix prepended to name (e.g. 'f1_')")

    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--scale", type=float, default=None, help="Fixed scale factor")
    mode.add_argument("--auto-scale", action="store_true",
                      help="Search UP from 1.0 for the smallest valid scale")
    mode.add_argument("--auto-shrink", action="store_true",
                      help="Search DOWN from 1.0 to --min-scale for the smallest valid scale")

    ap.add_argument("--min-scale", type=float, default=0.3,
                    help="Lower bound for --auto-shrink (default: 0.3)")
    ap.add_argument("--max-scale", type=float, default=4.0,
                    help="Upper bound for --auto-scale (default: 4.0)")
    ap.add_argument("--step", type=float, default=0.05, help="Scale search step")
    ap.add_argument("--track-width", type=float, default=1.20,
                    help="Width to rebuild at (default: 1.20m)")
    args = ap.parse_args()

    if args.auto_scale:
        mode = "auto-scale"; scale = 1.0
    elif args.auto_shrink:
        mode = "auto-shrink"; scale = 1.0
    else:
        mode = "fixed"; scale = args.scale if args.scale is not None else 1.0

    result = import_track(
        csv_path=args.csv,
        name=args.name,
        mode=mode,
        scale=scale,
        min_scale=args.min_scale,
        max_scale=args.max_scale,
        step=args.step,
        track_width=args.track_width,
        prefix=args.prefix,
    )

    if not result["ok"]:
        print(f"[Import] FAILED: {result['error']}")
        return 1

    print("[Import] Next steps:")
    print("  colcon build --packages-select deepracer_simulation && source install/setup.bash")
    print(f"  ros2 launch deepracer_simulation simulation.launch.py world:={result['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
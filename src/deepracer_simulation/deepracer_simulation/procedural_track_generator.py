"""
Procedural track generator for DeepRacer ("snake" algorithm).

Generates random closed-loop racing tracks by an iterative random walk with
backtracking, producing S-curves, hairpins and mixed fast/technical
sections.

Algorithm: step-by-step path generation with collision detection and
backtracking for robust, non-intersecting closed loops, followed by spline
smoothing and validation:
  - width-aware collision margin (>= TRACK_WIDTH)
  - strict Shapely validation (is_simple only, no tolerant fallbacks)
  - corridor overlap check: the road surface never overlaps itself
  - minimum curvature radius >= TRACK_WIDTH/2 enforced after the spline
  - re-validation after curvature smoothing

Usage:
    python procedural_track_generator.py --visualize
    python procedural_track_generator.py --seed 42 --style technical --visualize
    python procedural_track_generator.py --output /path/to/track.dae
"""

import argparse
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter1d
from typing import Tuple, List, Optional, NamedTuple, Dict
import os
from xml.etree import ElementTree as ET
from xml.dom import minidom
from collections import defaultdict

# Shapely for robust geometry operations
from shapely.geometry import LineString, Polygon


class TrackConfig:
    """Configuration parameters for procedural track generation."""
    TRACK_WIDTH = 1.20
    OUTER_LINE_WIDTH = 0.076
    INNER_LINE_WIDTH = 0.076
    CENTER_LINE_WIDTH = 0.025
    MIN_TURN_RADIUS = 0.6
    POINTS_PER_METER = 6
    FIELD_MARGIN = 3.0

    # Z-heights matching the AWS DeepRacer track meshes
    Z_FIELD = 0.0
    Z_ROAD = 0.001
    Z_LINES = 0.0015

    # Snake algorithm parameters
    MIN_TRACK_LENGTH = 30.0
    MAX_TRACK_LENGTH = 65.0
    CLOSURE_START_RATIO = 0.75
    MIN_CLOSURE_DISTANCE = 3.0
    SAFETY_MARGIN = 1.0

    # Collision detection tuning
    # MUST be ≥ 1.0 so that two parallel centerlines are at least
    # TRACK_WIDTH apart, preventing road-surface overlap.
    COLLISION_MARGIN_FACTOR: float = 1.1
    COLLISION_SKIP_LAST: int = 6
    COLLISION_GRID_CELL: float = 2.0

    # Backtracking tuning
    MAX_BACKTRACKS: int = 1200   # more room since margin is stricter
    ANGLE_CANDIDATES: int = 64   # more tries to find valid angles

    # Spline smoothing
    SPLINE_SMOOTHING_FACTOR: float = 0.3

    # Post-spline length gate
    MIN_LENGTH_RETENTION: float = 0.50

    # Geometric primitive injection (hairpin / chicane / s-curve)
    PRIMITIVE_INTERVAL: float = 8.0           # min meters between injected primitives
    PRIMITIVE_END_RATIO: float = 0.65         # stop injecting after this fraction of target length
    PRIMITIVE_MIN_RADIUS_FACTOR: float = 1.2  # min primitive turn radius as multiple of TRACK_WIDTH

    # Curvature enforcement floor (smooths anything tighter than this radius)
    MIN_CURVATURE_RADIUS_FACTOR: float = 0.6  # multiple of TRACK_WIDTH

    # Optional override: bypass style-based length sampling and use a fixed target
    TARGET_LENGTH_OVERRIDE: float = None

    # Optional overrides
    MODE_OVERRIDES: dict = None
    STYLE_WEIGHTS: dict = None


class TrackStyle:
    TECHNICAL = "technical"
    FAST = "fast"
    MIXED = "mixed"
    RANDOM = "random"


class SegmentMode(NamedTuple):
    name: str
    segment_length_range: Tuple[float, float]
    max_turn_angle: float
    turn_bias: float
    smoothness: float


class SpatialGrid:
    """Fast O(1) spatial lookup for collision detection."""

    def __init__(self, cell_size: float = 2.0):
        self.cell_size = cell_size
        self.cells: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        self.points: List[np.ndarray] = []

    def _key(self, point: np.ndarray) -> Tuple[int, int]:
        return (int(np.floor(point[0] / self.cell_size)),
                int(np.floor(point[1] / self.cell_size)))

    def add(self, index: int, point: np.ndarray):
        self.points.append(point)
        self.cells[self._key(point)].append(index)

    def remove_last(self, n: int):
        for _ in range(min(n, len(self.points))):
            if not self.points:
                break
            pt = self.points.pop()
            idx = len(self.points)
            key = self._key(pt)
            cell = self.cells[key]
            if idx in cell:
                cell.remove(idx)
            if not cell:
                del self.cells[key]

    def query_nearby(self, point: np.ndarray, radius: float) -> List[int]:
        cx, cy = self._key(point)
        r_cells = int(np.ceil(radius / self.cell_size)) + 1
        result = []
        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                key = (cx + dx, cy + dy)
                if key in self.cells:
                    result.extend(self.cells[key])
        return result


class SnakeGenerator:
    """Generates track centerlines using the Snake Algorithm."""

    def __init__(self, rng: np.random.Generator, config: TrackConfig, style: str):
        self.rng = rng
        self.config = config
        self.style = style
        self.modes = self._create_modes()

    def _create_modes(self) -> dict:
        fast_mode = SegmentMode("fast", (1.3, 2.4), 18.0, 0.0, 0.7)
        technical_mode = SegmentMode("technical", (0.8, 1.5), 75.0, 0.0, 0.3)
        chicane_mode = SegmentMode("chicane", (0.6, 1.2), 60.0, 0.0, 0.2)
        hairpin_mode = SegmentMode("hairpin", (0.5, 0.8), 90.0, 0.0, 0.1)
        straight_mode = SegmentMode("straight", (1.8, 3.2), 8.0, 0.0, 0.9)

        modes = {
            "fast": fast_mode, "technical": technical_mode,
            "chicane": chicane_mode, "hairpin": hairpin_mode,
            "straight": straight_mode,
        }

        if self.config.MODE_OVERRIDES:
            for mode_name, ov in self.config.MODE_OVERRIDES.items():
                if mode_name in modes:
                    b = modes[mode_name]
                    modes[mode_name] = SegmentMode(
                        b.name,
                        ov.get("segment_length_range", b.segment_length_range),
                        ov.get("max_turn_angle", b.max_turn_angle),
                        ov.get("turn_bias", b.turn_bias),
                        ov.get("smoothness", b.smoothness),
                    )
        return modes

    # Mode sequence
    def _get_mode_sequence(self, target_length: float) -> List[Tuple[str, float]]:
        sequence = []
        remaining = target_length * 0.85

        if self.config.STYLE_WEIGHTS:
            w = self.config.STYLE_WEIGHTS
            names = list(w.keys())
            probs = np.array([w[m] for m in names])
            probs /= probs.sum()
            while remaining > 0:
                mode = self.rng.choice(names, p=probs)
                length = min(self.rng.uniform(2, 6), remaining)
                sequence.append((mode, length))
                remaining -= length
            return sequence

        if self.style == TrackStyle.FAST:
            while remaining > 0:
                if self.rng.random() < 0.70:
                    mode = "fast" if self.rng.random() < 0.55 else "straight"
                    length = self.rng.uniform(5, 9)
                else:
                    mode = "technical"
                    length = self.rng.uniform(2.5, 4.5)
                length = min(length, remaining)
                sequence.append((mode, length)); remaining -= length

        elif self.style == TrackStyle.TECHNICAL:
            while remaining > 0:
                r = self.rng.random()
                if r < 0.35:   mode, length = "technical", self.rng.uniform(4, 8)
                elif r < 0.55: mode, length = "chicane", self.rng.uniform(3, 5)
                elif r < 0.70: mode, length = "hairpin", self.rng.uniform(2, 4)
                elif r < 0.85: mode, length = "fast", self.rng.uniform(4, 8)
                else:          mode, length = "straight", self.rng.uniform(3, 6)
                length = min(length, remaining)
                sequence.append((mode, length)); remaining -= length

        elif self.style == TrackStyle.MIXED:
            while remaining > 0:
                r = self.rng.random()
                if r < 0.25:   mode, length = "fast", self.rng.uniform(5, 10)
                elif r < 0.45: mode, length = "technical", self.rng.uniform(4, 7)
                elif r < 0.60: mode, length = "chicane", self.rng.uniform(2, 4)
                elif r < 0.75: mode, length = "hairpin", self.rng.uniform(2, 3)
                else:          mode, length = "straight", self.rng.uniform(4, 8)
                length = min(length, remaining)
                sequence.append((mode, length)); remaining -= length

        else:  # RANDOM
            while remaining > 0:
                r = self.rng.random()
                if r < 0.15:   mode, length = "fast", self.rng.uniform(4, 8)
                elif r < 0.40: mode, length = "technical", self.rng.uniform(3, 6)
                elif r < 0.60: mode, length = "chicane", self.rng.uniform(2, 4)
                elif r < 0.75: mode, length = "hairpin", self.rng.uniform(2, 3)
                else:          mode, length = "straight", self.rng.uniform(3, 6)
                length = min(length, remaining)
                sequence.append((mode, length)); remaining -= length

        return sequence

    # Collision detection
    def _check_segment_collision(self, new_point: np.ndarray,
                                  points: List[np.ndarray],
                                  margin: float,
                                  grid: 'SpatialGrid' = None) -> bool:
        """
        Check proximity AND segment intersection.
        ``margin`` must be ≥ TRACK_WIDTH so that two parallel sections of
        road never overlap.
        """
        if len(points) < 3:
            return False

        skip_last = self.config.COLLISION_SKIP_LAST
        n = len(points)

        if grid is not None:
            nearby = grid.query_nearby(new_point, margin)
            candidate_indices = [idx for idx in nearby if idx < n - skip_last]
        else:
            candidate_indices = list(range(n - skip_last))

        for idx in candidate_indices:
            if idx < 0 or idx >= n:
                continue
            # Allow proximity to start when closing the loop
            if idx < 3 and n > 20:
                dist_to_start = np.linalg.norm(new_point - points[0])
                if dist_to_start < margin * 2:
                    continue
            dist = np.linalg.norm(new_point - points[idx])
            if dist < margin:
                return True

        # Segment intersection
        current = points[-1]
        new_seg = LineString([current, new_point])

        segs_to_check = set()
        for idx in candidate_indices:
            if idx < n - skip_last - 1:
                segs_to_check.add(idx)
            if idx - 1 >= 0 and idx - 1 < n - skip_last - 1:
                segs_to_check.add(idx - 1)
        if not segs_to_check:
            return False

        buf = new_seg.buffer(margin * 0.5)  # half-margin for segment sweep
        for i in segs_to_check:
            if i + 1 >= n:
                continue
            old_seg = LineString([points[i], points[i + 1]])
            if new_seg.intersects(old_seg):
                return True
            if buf.intersects(old_seg):
                if i < 3 and n > 20:
                    if np.linalg.norm(new_point - points[0]) < margin * 2:
                        continue
                return True

        return False

    def _calculate_angle_to_target(self, current: np.ndarray,
                                    current_heading: float,
                                    target: np.ndarray) -> float:
        direction = np.arctan2(target[1] - current[1], target[0] - current[0])
        diff = direction - current_heading
        while diff > np.pi: diff -= 2 * np.pi
        while diff < -np.pi: diff += 2 * np.pi
        return np.degrees(diff)

    # Geometric primitive injection
    def _inject_geometric_primitives(self, points: List[np.ndarray],
                                      heading: float,
                                      primitive_type: str,
                                      grid: SpatialGrid,
                                      margin: float) -> Tuple[Optional[List[np.ndarray]], Optional[float]]:
        """
        Inject a pre-defined shape (hairpin, S-curve, chicane).
        Turn radii are clamped ≥ TRACK_WIDTH to guarantee the road
        surface doesn't overlap inside the primitive itself.
        """
        origin = points[-1]
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        tw = self.config.TRACK_WIDTH

        def rotate(pts):
            out = []
            for p in pts:
                rx = origin[0] + p[0] * cos_h - p[1] * sin_h
                ry = origin[1] + p[0] * sin_h + p[1] * cos_h
                out.append(np.array([rx, ry]))
            return out

        # All turn radii must be ≥ TRACK_WIDTH so the inner edge doesn't
        # cross the outer edge of the returning lane.
        min_r = tw * float(self.config.PRIMITIVE_MIN_RADIUS_FACTOR)

        if primitive_type == "hairpin_right":
            r = self.rng.uniform(max(min_r, 1.5), max(min_r, 1.5) + 1.0)
            n_arc = 10
            raw_pts = [np.array([0.8, 0.0])]
            for i in range(1, n_arc + 1):
                a = -np.pi * i / n_arc
                raw_pts.append(np.array([0.8 + r * np.sin(-a), r - r * np.cos(a)]))
            raw_pts.append(np.array([0.0, 2 * r]))
            new_heading = heading + np.pi

        elif primitive_type == "hairpin_left":
            r = self.rng.uniform(max(min_r, 1.5), max(min_r, 1.5) + 1.0)
            n_arc = 10
            raw_pts = [np.array([0.8, 0.0])]
            for i in range(1, n_arc + 1):
                a = np.pi * i / n_arc
                raw_pts.append(np.array([0.8 + r * np.sin(a), -(r - r * np.cos(a))]))
            raw_pts.append(np.array([0.0, -2 * r]))
            new_heading = heading + np.pi

        elif primitive_type == "s_curve":
            r = self.rng.uniform(max(min_r, 1.8), max(min_r, 1.8) + 1.0)
            n_arc = 8
            d = 1 if self.rng.random() > 0.5 else -1
            raw_pts = []
            for i in range(1, n_arc + 1):
                a = d * (np.pi / 2) * i / n_arc
                raw_pts.append(np.array([r * np.sin(abs(a)), d * (r - r * np.cos(a))]))
            cx, cy = r, d * r
            for i in range(1, n_arc + 1):
                a = -d * (np.pi / 2) * i / n_arc
                raw_pts.append(np.array([cx + r * np.sin(abs(a)),
                                          cy + (-d) * (r - r * np.cos(a))]))
            new_heading = heading

        elif primitive_type == "chicane":
            offset = self.rng.uniform(max(tw * 1.2, 1.5), max(tw * 1.2, 1.5) + 1.0)
            length = self.rng.uniform(3.0, 5.0)
            d = 1 if self.rng.random() > 0.5 else -1
            raw_pts = [
                np.array([length * 0.20, d * offset * 0.3]),
                np.array([length * 0.40, d * offset * 0.8]),
                np.array([length * 0.50, d * offset]),
                np.array([length * 0.60, d * offset * 0.8]),
                np.array([length * 0.80, d * offset * 0.3]),
                np.array([length, 0.0]),
            ]
            new_heading = heading
        else:
            return None, None

        candidate_pts = rotate(raw_pts)
        for p in candidate_pts:
            if self._check_segment_collision(p, points, margin, grid):
                return None, None
        return candidate_pts, new_heading

    # Main snake generation loop
    def _generate_snake_path(self, target_length: float) -> Optional[np.ndarray]:
        mode_sequence = self._get_mode_sequence(target_length)

        points = [np.array([0.0, 0.0])]
        heading = self.rng.uniform(0, 2 * np.pi)
        total_length = 0.0

        grid = SpatialGrid(self.config.COLLISION_GRID_CELL)
        grid.add(0, points[0])

        mode_idx = 0
        mode_distance = 0.0
        current_mode = self.modes[mode_sequence[0][0]]
        mode_length = mode_sequence[0][1]

        chicane_direction = 1
        max_backtracks = self.config.MAX_BACKTRACKS
        backtracks = 0
        stuck_counter = 0
        prev_turn_angle = 0.0

        primitives_injected = 0
        last_primitive_length = 0.0
        PRIMITIVE_INTERVAL = float(self.config.PRIMITIVE_INTERVAL)
        PRIMITIVE_END_RATIO = float(self.config.PRIMITIVE_END_RATIO)

        margin = self.config.TRACK_WIDTH * self.config.COLLISION_MARGIN_FACTOR

        while total_length < target_length * 0.95:
            if mode_distance >= mode_length and mode_idx < len(mode_sequence) - 1:
                mode_idx += 1
                current_mode = self.modes[mode_sequence[mode_idx][0]]
                mode_length = mode_sequence[mode_idx][1]
                mode_distance = 0.0
                chicane_direction *= -1

            # Primitive injection
            if (current_mode.name in ("chicane", "hairpin", "technical") and
                total_length - last_primitive_length > PRIMITIVE_INTERVAL and
                total_length < target_length * PRIMITIVE_END_RATIO and
                stuck_counter == 0):

                if current_mode.name == "hairpin":
                    pt = self.rng.choice(["hairpin_right", "hairpin_left"])
                elif current_mode.name == "chicane":
                    pt = "chicane"
                else:
                    pt = self.rng.choice(["s_curve", "chicane", "hairpin_right", "hairpin_left"])

                prim_pts, new_hd = self._inject_geometric_primitives(
                    points, heading, pt, grid, margin)
                if prim_pts is not None:
                    for p in prim_pts:
                        idx = len(points)
                        sl = np.linalg.norm(p - points[-1])
                        points.append(p)
                        grid.add(idx, p)
                        total_length += sl
                        mode_distance += sl
                    heading = new_hd
                    primitives_injected += 1
                    last_primitive_length = total_length
                    prev_turn_angle = 0.0
                    continue

            seg_len = self.rng.uniform(*current_mode.segment_length_range)
            max_angle = current_mode.max_turn_angle

            dist_to_start = np.linalg.norm(points[-1] - points[0])
            progress_ratio = total_length / target_length

            home_bias = 0.0
            if progress_ratio > self.config.CLOSURE_START_RATIO:
                bs = (progress_ratio - self.config.CLOSURE_START_RATIO) / \
                     (1.0 - self.config.CLOSURE_START_RATIO)
                ha = self._calculate_angle_to_target(points[-1], heading, points[0])
                home_bias = ha * bs * 0.6

            best_point = None
            best_angle = None

            for attempt in range(self.config.ANGLE_CANDIDATES):
                if current_mode.name == "chicane":
                    base_angle = self.rng.uniform(30, max_angle) * chicane_direction
                    if attempt > 0 and attempt % 3 == 0:
                        chicane_direction *= -1
                elif current_mode.name == "hairpin":
                    d = 1 if self.rng.random() > 0.5 else -1
                    base_angle = self.rng.uniform(60, max_angle) * d
                else:
                    base_angle = self.rng.uniform(-max_angle, max_angle)

                smoothed = current_mode.smoothness * prev_turn_angle + \
                           (1 - current_mode.smoothness) * base_angle
                turn_angle = np.clip(smoothed + home_bias,
                                     -max_angle * 1.5, max_angle * 1.5)

                new_heading = heading + np.radians(turn_angle)
                new_point = points[-1] + seg_len * np.array(
                    [np.cos(new_heading), np.sin(new_heading)])

                if not self._check_segment_collision(new_point, points, margin, grid):
                    best_point = new_point
                    best_angle = turn_angle
                    break

            if best_point is not None:
                idx = len(points)
                points.append(best_point)
                grid.add(idx, best_point)
                heading += np.radians(best_angle)
                prev_turn_angle = best_angle
                total_length += seg_len
                mode_distance += seg_len
                stuck_counter = 0

                if (total_length > target_length * 0.8 and
                    dist_to_start < self.config.MIN_CLOSURE_DISTANCE * 2 and
                    dist_to_start > self.config.TRACK_WIDTH):
                    if self._try_close_loop(points, heading):
                        break
            else:
                stuck_counter += 1
                backtracks += 1
                if backtracks > max_backtracks:
                    return None

                remove_count = min(stuck_counter + 2, len(points) - 2, 10)
                if len(points) <= remove_count + 1:
                    return None

                grid.remove_last(remove_count)
                for _ in range(remove_count):
                    removed = points.pop()
                    total_length -= np.linalg.norm(removed - points[-1])

                if len(points) >= 2:
                    diff = points[-1] - points[-2]
                    heading = np.arctan2(diff[1], diff[0])
                    heading += self.rng.uniform(-0.3, 0.3) * min(stuck_counter, 5)
                mode_distance = max(0, mode_distance - remove_count * 1.5)

        # Final closure
        if len(points) > 10:
            if not self._try_close_loop(points, heading):
                self._force_close_loop(points, heading)

        if len(points) < 15:
            return None
        return np.array(points)

    def _try_close_loop(self, points: List[np.ndarray], heading: float) -> bool:
        current = points[-1]
        start = points[0]
        dist = np.linalg.norm(current - start)

        if dist < self.config.TRACK_WIDTH:
            return True
        if dist > self.config.MIN_CLOSURE_DISTANCE * 3:
            return False

        start_dir = np.arctan2(points[1][1] - points[0][1],
                               points[1][0] - points[0][0])
        n_bridge = max(5, int(dist * 3))
        ctrl1 = current + np.array([np.cos(heading), np.sin(heading)]) * dist * 0.4
        ctrl2 = start - np.array([np.cos(start_dir), np.sin(start_dir)]) * dist * 0.4

        bridge_points = []
        for i in range(1, n_bridge):
            t = i / n_bridge
            p = ((1 - t)**3 * current + 3 * (1 - t)**2 * t * ctrl1 +
                 3 * (1 - t) * t**2 * ctrl2 + t**3 * start)

            test_points = points + bridge_points if bridge_points else points
            if self._check_segment_collision(
                    p, test_points, self.config.TRACK_WIDTH * 0.8):
                return False
            bridge_points.append(p)

        points.extend(bridge_points)
        return True

    def _force_close_loop(self, points: List[np.ndarray], heading: float = None):
        current = points[-1]
        start = points[0]
        dist = np.linalg.norm(current - start)
        if dist < 0.5:
            return

        if heading is None and len(points) >= 2:
            diff = points[-1] - points[-2]
            heading = np.arctan2(diff[1], diff[0])
        elif heading is None:
            heading = 0.0

        start_dir = np.arctan2(points[1][1] - points[0][1],
                               points[1][0] - points[0][0]) if len(points) >= 2 else 0.0

        n_pts = max(4, int(dist * 3))
        ctrl1 = current + np.array([np.cos(heading), np.sin(heading)]) * dist * 0.35
        ctrl2 = start - np.array([np.cos(start_dir), np.sin(start_dir)]) * dist * 0.35
        for i in range(1, n_pts):
            t = i / n_pts
            p = ((1 - t)**3 * current + 3 * (1 - t)**2 * t * ctrl1 +
                 3 * (1 - t) * t**2 * ctrl2 + t**3 * start)
            points.append(p)

    def generate(self) -> Optional[np.ndarray]:
        # Optional override: skip style-based sampling, target a fixed length.
        if self.config.TARGET_LENGTH_OVERRIDE is not None:
            return self._generate_snake_path(float(self.config.TARGET_LENGTH_OVERRIDE))

        min_len = self.config.MIN_TRACK_LENGTH
        max_len = self.config.MAX_TRACK_LENGTH

        if self.style == TrackStyle.FAST:
            target = self.rng.uniform(min_len + (max_len - min_len) * 0.5, max_len)
        elif self.style == TrackStyle.TECHNICAL:
            target = self.rng.uniform(min_len, min_len + (max_len - min_len) * 0.55)
        else:
            target = self.rng.uniform(min_len, min_len + (max_len - min_len) * 0.65)
        return self._generate_snake_path(target)


# ProceduralTrackGenerator: spline, validation, export

class ProceduralTrackGenerator:
    """Generates procedural racing tracks for DeepRacer simulation."""

    def __init__(self, seed: Optional[int] = None,
                 config: Optional[TrackConfig] = None,
                 style: str = TrackStyle.MIXED):
        self.rng = np.random.default_rng(seed)
        self.config = config or TrackConfig()
        self.style = style
        self.centerline: Optional[np.ndarray] = None
        self.inner_edge: Optional[np.ndarray] = None
        self.outer_edge: Optional[np.ndarray] = None
        self.track_length: float = 0.0

    def create_smooth_spline(self, control_points: np.ndarray,
                             num_samples: int) -> np.ndarray:
        if len(control_points) < 4:
            return control_points

        clean = [control_points[0]]
        for i in range(1, len(control_points)):
            if np.linalg.norm(control_points[i] - clean[-1]) > 0.05:
                clean.append(control_points[i])
        if np.linalg.norm(clean[-1] - clean[0]) > 0.1:
            clean.append(clean[0].copy())

        cp = np.array(clean)
        if len(cp) < 4:
            return cp

        s_val = len(cp) * self.config.SPLINE_SMOOTHING_FACTOR
        try:
            tck, _ = splprep([cp[:, 0], cp[:, 1]], s=s_val, per=True, k=3)
        except Exception:
            try:
                tck, _ = splprep([cp[:, 0], cp[:, 1]], s=s_val * 3, per=True, k=2)
            except Exception:
                return cp[:-1] if len(cp) > 1 else cp

        u_new = np.linspace(0, 1, num_samples, endpoint=False)
        x, y = splev(u_new, tck)
        return np.column_stack([x, y])

    # Normals
    def compute_normals(self, centerline: np.ndarray) -> np.ndarray:
        n = len(centerline)
        tangents = np.zeros_like(centerline)
        for i in range(n):
            im2, im1 = (i - 2) % n, (i - 1) % n
            ip1, ip2 = (i + 1) % n, (i + 2) % n
            tangents[i] = (-centerline[im2] - 4 * centerline[im1] +
                            4 * centerline[ip1] + centerline[ip2]) / 10.0

        lengths = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)
        tangents /= lengths
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

        # Smooth normals
        sig = max(2, int(n * 0.004))
        pad = sig * 3
        for c in range(2):
            normals[:, c] = gaussian_filter1d(
                np.pad(normals[:, c], pad, mode='wrap'), sig
            )[pad:pad + n]
        lengths = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        normals /= lengths

        # Outward direction
        center = centerline.mean(axis=0)
        votes = 0
        for i in range(0, n, max(1, n // 20)):
            tc = center - centerline[i]
            votes += 1 if np.dot(normals[i], tc) < 0 else -1
        if votes < 0:
            normals = -normals
        return normals

    def generate_track_edges(self, centerline: np.ndarray,
                            normals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hw = self.config.TRACK_WIDTH / 2
        return centerline - normals * hw, centerline + normals * hw

    # Curvature enforcement
    def _enforce_minimum_curvature_radius(self, centerline: np.ndarray) -> np.ndarray:
        """
        Smooth any section where curvature radius < TRACK_WIDTH * factor.
        At curvature radius < half-width the inner edge folds onto itself.
        """
        min_radius = self.config.TRACK_WIDTH * float(self.config.MIN_CURVATURE_RADIUS_FACTOR)
        n = len(centerline)
        if n < 5:
            return centerline

        result = centerline.copy()
        for pass_num in range(5):
            dx = np.zeros(n); dy = np.zeros(n)
            ddx = np.zeros(n); ddy = np.zeros(n)
            for i in range(n):
                ip, im = (i + 1) % n, (i - 1) % n
                dx[i] = (result[ip, 0] - result[im, 0]) / 2.0
                dy[i] = (result[ip, 1] - result[im, 1]) / 2.0
                ddx[i] = result[ip, 0] - 2 * result[i, 0] + result[im, 0]
                ddy[i] = result[ip, 1] - 2 * result[i, 1] + result[im, 1]

            curv = np.abs(dx * ddy - dy * ddx) / ((dx**2 + dy**2)**1.5 + 1e-10)
            radius = 1.0 / (curv + 1e-10)
            tight = radius < min_radius
            if not np.any(tight):
                break

            mask = tight.astype(float)
            ks = max(5, int(n * 0.03) * (pass_num + 1))
            if ks % 2 == 0: ks += 1
            mask = np.convolve(np.pad(mask, ks, mode='wrap'),
                               np.ones(ks) / ks, mode='same')[ks:ks + n]
            mask = np.clip(mask, 0, 1)

            sig = max(4, int(n * 0.02)) * (pass_num + 1)
            pad = sig * 3
            sx = gaussian_filter1d(np.pad(result[:, 0], pad, mode='wrap'), sig)[pad:pad + n]
            sy = gaussian_filter1d(np.pad(result[:, 1], pad, mode='wrap'), sig)[pad:pad + n]
            result[:, 0] = result[:, 0] * (1 - mask) + sx * mask
            result[:, 1] = result[:, 1] * (1 - mask) + sy * mask

        # Final light global smooth
        fs = max(2, int(n * 0.005))
        pad = fs * 3
        result[:, 0] = gaussian_filter1d(np.pad(result[:, 0], pad, mode='wrap'), fs)[pad:pad + n]
        result[:, 1] = gaussian_filter1d(np.pad(result[:, 1], pad, mode='wrap'), fs)[pad:pad + n]
        return result

    # Strict validation

    def _check_edge_self_intersection(self, edge: np.ndarray) -> bool:
        """STRICT: return True if the closed edge is not simple."""
        try:
            line = LineString(np.vstack([edge, edge[0]]))
            return not line.is_simple
        except Exception:
            return True

    def _check_corridor_overlap(self, centerline: np.ndarray) -> bool:
        """
        Check whether the track *corridor* (the full-width road surface)
        overlaps itself.  This catches the case where centerline and edges
        are individually simple but the road still crosses itself because
        two distant sections are closer than TRACK_WIDTH.

        Method: buffer the centerline by half_width to get the road polygon.
        If that polygon is not simple/valid (has self-intersections), the
        road surface overlaps.
        """
        try:
            line = LineString(np.vstack([centerline, centerline[0]]))
            corridor = line.buffer(self.config.TRACK_WIDTH / 2,
                                   cap_style='round', join_style='round')

            if not corridor.is_valid:
                return True

            # A valid buffered closed ring should be a single Polygon.
            # If it's a MultiPolygon, the corridor pinched off and is broken.
            if corridor.geom_type == 'MultiPolygon':
                return True

            # Check that the corridor has no holes (which indicate self-overlap)
            if hasattr(corridor, 'interiors') and len(list(corridor.interiors)) > 1:
                # A simple closed track has exactly 1 hole (the interior).
                # More than 1 hole means the road doubled back through itself.
                return True

            return False
        except Exception:
            return True

    def _validate_track_polygon(self, inner_edge: np.ndarray,
                                 outer_edge: np.ndarray) -> bool:
        """Strict polygon validation: edges must be simple, inner inside outer."""
        try:
            outer_ring = np.vstack([outer_edge, outer_edge[0]])
            inner_ring = np.vstack([inner_edge, inner_edge[0]])

            outer_line = LineString(outer_ring)
            inner_line = LineString(inner_ring)

            if not outer_line.is_simple or not inner_line.is_simple:
                return False

            outer_poly = Polygon(outer_ring)
            inner_poly = Polygon(inner_ring)

            if not outer_poly.is_valid or not inner_poly.is_valid:
                return False

            # Inner polygon must be fully inside outer
            if not outer_poly.contains(inner_poly):
                return False

            return True
        except Exception:
            return False

    def _compute_track_length(self, centerline: np.ndarray) -> float:
        diffs = np.diff(centerline, axis=0, append=centerline[:1])
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    def validate_track(self, centerline: np.ndarray,
                       inner_edge: np.ndarray,
                       outer_edge: np.ndarray) -> bool:
        """Full validation suite."""
        # 1. Centerline must be simple
        if self._check_edge_self_intersection(centerline):
            return False

        # 2. Both edges must be simple
        if self._check_edge_self_intersection(inner_edge):
            return False
        if self._check_edge_self_intersection(outer_edge):
            return False

        # 3. Polygon validity: inner inside outer, no crossings
        if not self._validate_track_polygon(inner_edge, outer_edge):
            return False

        # 4. Corridor overlap: full-width road must not self-overlap
        if self._check_corridor_overlap(centerline):
            return False

        return True

    # Generation pipeline
    def generate(self, max_attempts: int = 50) -> bool:
        for attempt in range(max_attempts):
            try:
                snake = SnakeGenerator(self.rng, self.config, self.style)
                raw_path = snake.generate()
                if raw_path is None or len(raw_path) < 10:
                    continue

                perimeter = sum(
                    np.linalg.norm(raw_path[i] - raw_path[(i + 1) % len(raw_path)])
                    for i in range(len(raw_path)))
                num_samples = max(80, int(perimeter * self.config.POINTS_PER_METER))

                centerline = self.create_smooth_spline(raw_path, num_samples)
                if len(centerline) < 30:
                    continue

                # Length gate after spline
                sl = self._compute_track_length(centerline)
                min_ok = self.config.MIN_TRACK_LENGTH * self.config.MIN_LENGTH_RETENTION
                if sl < min_ok:
                    print(f"  [attempt {attempt+1}/{max_attempts}] spline collapsed "
                          f"({sl:.1f}m < {min_ok:.1f}m), retrying...")
                    continue

                # Curvature enforcement
                centerline = self._enforce_minimum_curvature_radius(centerline)

                # Length gate after curvature
                pcl = self._compute_track_length(centerline)
                if pcl < min_ok:
                    print(f"  [attempt {attempt+1}/{max_attempts}] curvature fix collapsed "
                          f"({pcl:.1f}m < {min_ok:.1f}m), retrying...")
                    continue

                normals = self.compute_normals(centerline)
                inner_edge, outer_edge = self.generate_track_edges(centerline, normals)

                if not self.validate_track(centerline, inner_edge, outer_edge):
                    print(f"  [attempt {attempt+1}/{max_attempts}] validation failed, retrying...")
                    continue

                # Center at origin
                all_pts = np.vstack([centerline, inner_edge, outer_edge])
                centroid = all_pts.mean(axis=0)
                centerline -= centroid
                inner_edge -= centroid
                outer_edge -= centroid

                self.centerline = centerline
                self.inner_edge = inner_edge
                self.outer_edge = outer_edge
                self.track_length = self._compute_track_length(centerline)

                print(f"  [attempt {attempt+1}/{max_attempts}] success!")
                return True

            except Exception as e:
                print(f"  [attempt {attempt+1}/{max_attempts}] exception: {e}")
                continue

        print(f"ERROR: All {max_attempts} generation attempts failed!")
        return False

    def get_waypoints(self) -> np.ndarray:
        if self.centerline is None:
            raise ValueError("No track generated. Call generate() first.")
        return self.centerline.copy()

    def get_spawn_points(self, count: int = 10) -> List[Tuple[float, float, float]]:
        if self.centerline is None:
            raise ValueError("No track generated. Call generate() first.")
        n = len(self.centerline)
        indices = np.linspace(0, n - 1, count, dtype=int)
        result = []
        for idx in indices:
            x, y = self.centerline[idx]
            ni = (idx + 1) % n
            dx = self.centerline[ni, 0] - x
            dy = self.centerline[ni, 1] - y
            result.append((x, y, np.degrees(np.arctan2(dy, dx))))
        return result


# Collada exporter

class ColladaExporter:
    """Exports procedural tracks to Collada DAE format."""

    def __init__(self, generator: ProceduralTrackGenerator):
        self.gen = generator
        self.config = generator.config

    def _create_quad_strip_vertices(self, edge1: np.ndarray, edge2: np.ndarray,
                                    z: float) -> np.ndarray:
        n = len(edge1)
        verts = np.zeros((2 * n, 3))
        for i in range(n):
            verts[2 * i] = [edge1[i, 0], edge1[i, 1], z]
            verts[2 * i + 1] = [edge2[i, 0], edge2[i, 1], z]
        return verts

    def _create_dashed_center_line_geometry(self) -> ET.Element:
        cl = self.gen.centerline
        n_pts = len(cl)

        dists = np.zeros(n_pts)
        for i in range(1, n_pts):
            dists[i] = dists[i - 1] + np.linalg.norm(cl[i] - cl[i - 1])
        total = dists[-1]

        sp = 0.02
        ns = int(total / sp)
        ud = np.linspace(0, total, ns, endpoint=False)
        ucl = np.zeros((ns, 2))
        ucl[:, 0] = np.interp(ud, dists, cl[:, 0])
        ucl[:, 1] = np.interp(ud, dists, cl[:, 1])

        un = np.zeros((ns, 2))
        for i in range(ns):
            pi, ni = (i - 1) % ns, (i + 1) % ns
            t = ucl[ni] - ucl[pi]
            le = np.linalg.norm(t)
            if le > 1e-8: t /= le
            un[i] = [-t[1], t[0]]

        dash, gap = 0.10, 0.05
        cycle = dash + gap
        all_v, all_t, all_i = [], [], []
        vo = 0
        cd = 0.0
        while cd < total:
            si = int(cd / sp)
            ei = int(min(cd + dash, total) / sp)
            if ei - si >= 2:
                sv, st, sidx = self._create_line_segment(
                    ucl[si:ei], un[si:ei],
                    self.config.CENTER_LINE_WIDTH, self.config.Z_LINES, vo)
                all_v.extend(sv); all_t.extend(st); all_i.extend(sidx)
                vo += len(sv)
            cd += cycle

        if not all_v:
            return self._create_geometry_element(
                'cl',
                np.array([[0, 0, self.config.Z_LINES], [.1, 0, self.config.Z_LINES],
                          [.1, .1, self.config.Z_LINES], [0, .1, self.config.Z_LINES]]),
                np.array([[0, 0], [1, 0], [1, 1], [0, 1]]),
                [0, 1, 2, 0, 2, 3], 'cl_materialref')

        return self._create_geometry_element(
            'cl', np.array(all_v), np.array(all_t), all_i, 'cl_materialref')

    def _create_line_segment(self, points, normals, width, z, vo):
        n = len(points)
        hw = width / 2
        verts, texc, inds = [], [], []
        for i in range(n):
            inn = points[i] - normals[i] * hw
            out = points[i] + normals[i] * hw
            verts.append([inn[0], inn[1], z])
            verts.append([out[0], out[1], z])
            u = i / max(n - 1, 1)
            texc.append([u, 0]); texc.append([u, 2])
        for i in range(n - 1):
            v0 = vo + 2 * i; v1 = v0 + 1; v2 = v0 + 2; v3 = v0 + 3
            inds.extend([v0, v2, v1, v1, v2, v3, v0, v1, v2, v1, v3, v2])
        return verts, texc, inds

    def _create_triangle_indices(self, n_quads: int) -> List[int]:
        indices = []
        nv = 2 * n_quads
        for i in range(n_quads):
            v0 = 2 * i; v1 = v0 + 1
            v2 = (v0 + 2) % nv; v3 = (v0 + 3) % nv
            indices.extend([v0, v2, v1, v1, v2, v3, v0, v1, v2, v1, v3, v2])
        return indices

    def _format_float_array(self, arr: np.ndarray) -> str:
        return ' '.join(f'{v:.6g}' for v in arr.flatten())

    def _create_geometry_element(self, name, vertices, texcoords, indices,
                                 material_ref) -> ET.Element:
        geo = ET.Element('geometry', {'id': f'{name}mesh0', 'name': f'{name}Shape-mesh'})
        mesh = ET.SubElement(geo, 'mesh')
        nv = len(vertices)

        vs = ET.SubElement(mesh, 'source', {'id': f'{name}-verts'})
        ET.SubElement(vs, 'float_array',
                      {'count': str(nv * 3), 'id': f'{name}-verts-array'}).text = \
            self._format_float_array(vertices)
        tc = ET.SubElement(vs, 'technique_common')
        acc = ET.SubElement(tc, 'accessor',
                            {'count': str(nv), 'source': f'#{name}-verts-array', 'stride': '3'})
        for p in 'XYZ': ET.SubElement(acc, 'param', {'name': p, 'type': 'float'})

        ns = ET.SubElement(mesh, 'source', {'id': f'{name}-normals'})
        ET.SubElement(ns, 'float_array',
                      {'count': '3', 'id': f'{name}-normals-array'}).text = '0 0 1'
        tc = ET.SubElement(ns, 'technique_common')
        acc = ET.SubElement(tc, 'accessor',
                            {'count': '1', 'source': f'#{name}-normals-array', 'stride': '3'})
        for p in 'XYZ': ET.SubElement(acc, 'param', {'name': p, 'type': 'float'})

        ts = ET.SubElement(mesh, 'source', {'id': f'{name}-texcoords'})
        ET.SubElement(ts, 'float_array',
                      {'count': str(nv * 2), 'id': f'{name}-texcoords-array'}).text = \
            self._format_float_array(texcoords)
        tc = ET.SubElement(ts, 'technique_common')
        acc = ET.SubElement(tc, 'accessor',
                            {'count': str(nv), 'source': f'#{name}-texcoords-array', 'stride': '2'})
        for p in 'ST': ET.SubElement(acc, 'param', {'name': p, 'type': 'float'})

        ve = ET.SubElement(mesh, 'vertices', {'id': f'{name}-verts-vertices'})
        ET.SubElement(ve, 'input', {'semantic': 'POSITION', 'source': f'#{name}-verts'})

        tri = ET.SubElement(mesh, 'triangles',
                            {'count': str(len(indices) // 3), 'material': material_ref})
        ET.SubElement(tri, 'input', {'offset': '0', 'semantic': 'VERTEX',
                                     'source': f'#{name}-verts-vertices'})
        ET.SubElement(tri, 'input', {'offset': '1', 'semantic': 'NORMAL',
                                     'source': f'#{name}-normals'})
        ET.SubElement(tri, 'input', {'offset': '2', 'semantic': 'TEXCOORD',
                                     'source': f'#{name}-texcoords'})
        pi = []
        for idx in indices: pi.extend([idx, 0, idx])
        ET.SubElement(tri, 'p').text = ' '.join(str(i) for i in pi)
        return geo

    def _create_field_geometry(self) -> ET.Element:
        ap = np.vstack([self.gen.inner_edge, self.gen.outer_edge])
        mn = ap.min(axis=0) - self.config.FIELD_MARGIN
        mx = ap.max(axis=0) + self.config.FIELD_MARGIN
        zf = getattr(self.config, 'Z_FIELD', 0.0)
        v = np.array([[mn[0], mn[1], zf], [mx[0], mn[1], zf],
                       [mx[0], mx[1], zf], [mn[0], mx[1], zf]])
        t = np.array([[0, 0], [(mx[0] - mn[0]) / 2, 0],
                       [(mx[0] - mn[0]) / 2, (mx[1] - mn[1]) / 2],
                       [0, (mx[1] - mn[1]) / 2]])
        return self._create_geometry_element('field', v, t, [0, 1, 2, 0, 2, 3],
                                             'field_materialref')

    def _create_effect_with_texture(self, eid, sid, smid, iref) -> ET.Element:
        eff = ET.Element('effect', {'id': eid, 'name': eid})
        prof = ET.SubElement(eff, 'profile_COMMON')

        sp = ET.SubElement(prof, 'newparam', {'sid': sid})
        surf = ET.SubElement(sp, 'surface', {'type': '2D'})
        ET.SubElement(surf, 'init_from').text = iref

        samp = ET.SubElement(prof, 'newparam', {'sid': smid})
        s2d = ET.SubElement(samp, 'sampler2D')
        ET.SubElement(s2d, 'source').text = sid
        ET.SubElement(s2d, 'wrap_s').text = 'WRAP'
        ET.SubElement(s2d, 'wrap_t').text = 'WRAP'

        tech = ET.SubElement(prof, 'technique', {'sid': 'common'})
        phong = ET.SubElement(tech, 'phong')
        ET.SubElement(ET.SubElement(phong, 'emission'), 'color').text = '0 0 0 1'
        ET.SubElement(ET.SubElement(phong, 'ambient'), 'color').text = '0.2 0.2 0.2 1'
        diff = ET.SubElement(phong, 'diffuse')
        ET.SubElement(diff, 'texture', {'texture': smid, 'texcoord': 'UVSET0'})
        ET.SubElement(ET.SubElement(phong, 'specular'), 'color').text = '0.1 0.1 0.1 1'
        ET.SubElement(ET.SubElement(phong, 'shininess'), 'float').text = '20'

        extra = ET.SubElement(prof, 'extra')
        te = ET.SubElement(extra, 'technique', {'profile': 'GOOGLEEARTH'})
        ET.SubElement(te, 'double_sided').text = '1'
        return eff

    def export(self, output_path: str, source_textures_dir: Optional[str] = None):
        import shutil
        if self.gen.centerline is None:
            raise ValueError("No track generated.")

        odir = os.path.dirname(output_path)
        tdir = os.path.join(odir, 'textures')
        if source_textures_dir and os.path.exists(source_textures_dir):
            os.makedirs(tdir, exist_ok=True)
            for f in ['road.png', 'outerLine.png', 'centerLine.png', 'field.png']:
                src = os.path.join(source_textures_dir, f)
                if os.path.exists(src): shutil.copy2(src, tdir)

        root = ET.Element('COLLADA', {'xmlns': 'http://www.collada.org/2005/11/COLLADASchema',
                                       'version': '1.4.1'})
        asset = ET.SubElement(root, 'asset')
        ET.SubElement(asset, 'created').text = '2024-01-01T00:00:00'
        ET.SubElement(asset, 'modified').text = '2024-01-01T00:00:00'
        ET.SubElement(asset, 'up_axis').text = 'Z_UP'

        lib_img = ET.SubElement(root, 'library_images')
        for iid, fn in [('roadimage0', 'road.png'), ('olimage0', 'outerLine.png'),
                         ('ilimage0', 'outerLine.png'), ('climage0', 'centerLine.png'),
                         ('fieldimage0', 'field.png')]:
            im = ET.SubElement(lib_img, 'image', {'id': iid, 'name': iid})
            ET.SubElement(im, 'init_from').text = f'textures/{fn}'   # relative to the .dae

        lib_eff = ET.SubElement(root, 'library_effects')
        for args in [('roadeffect0', 'roadsurface0', 'road_sampler', 'roadimage0'),
                     ('oleffect0', 'olsurface0', 'ol_sampler', 'olimage0'),
                     ('ileffect0', 'ilsurface0', 'il_sampler', 'ilimage0'),
                     ('cleffect0', 'clsurface0', 'cl_sampler', 'climage0'),
                     ('fieldeffect0', 'fieldsurface0', 'field_sampler', 'fieldimage0')]:
            lib_eff.append(self._create_effect_with_texture(*args))

        lib_mat = ET.SubElement(root, 'library_materials')
        for mid, mn, eref in [('road_material0', 'road_materialref', 'roadeffect0'),
                               ('ol_material0', 'ol_materialref', 'oleffect0'),
                               ('il_material0', 'il_materialref', 'ileffect0'),
                               ('cl_material0', 'cl_materialref', 'cleffect0'),
                               ('field_material0', 'field_materialref', 'fieldeffect0')]:
            m = ET.SubElement(lib_mat, 'material', {'id': mid, 'name': mn})
            ET.SubElement(m, 'instance_effect', {'url': f'#{eref}'})

        lib_geo = ET.SubElement(root, 'library_geometries')
        cl = self.gen.centerline
        ie = self.gen.inner_edge
        oe = self.gen.outer_edge
        np_ = len(cl)

        rv = self._create_quad_strip_vertices(ie, oe, self.config.Z_ROAD)
        rt = np.zeros((len(rv), 2))
        cd = 0.0
        for i in range(np_):
            if i > 0: cd += np.linalg.norm(cl[i] - cl[i - 1])
            u = cd / 2.0
            rt[2 * i] = [u, 0]; rt[2 * i + 1] = [u, 1]
        lib_geo.append(self._create_geometry_element('road', rv, rt,
                                                      self._create_triangle_indices(np_),
                                                      'road_materialref'))

        norms = self.gen.compute_normals(cl)
        for prefix, edge, lw in [('ol', oe, self.config.OUTER_LINE_WIDTH),
                                  ('il', ie, self.config.INNER_LINE_WIDTH)]:
            e1 = edge - norms * lw / 2
            e2 = edge + norms * lw / 2
            lv = self._create_quad_strip_vertices(e1, e2, self.config.Z_LINES)
            lt = np.zeros((len(lv), 2))
            for i in range(np_):
                lt[2 * i] = [i * 0.1, 0]; lt[2 * i + 1] = [i * 0.1, 1]
            lib_geo.append(self._create_geometry_element(
                prefix, lv, lt, self._create_triangle_indices(np_),
                f'{prefix}_materialref'))

        lib_geo.append(self._create_dashed_center_line_geometry())
        lib_geo.append(self._create_field_geometry())

        lib_vs = ET.SubElement(root, 'library_visual_scenes')
        vs = ET.SubElement(lib_vs, 'visual_scene', {'id': 'myscene'})
        for nid, gref, msym, mtgt in [
                ('road', 'roadmesh0', 'road_materialref', 'road_material0'),
                ('ol', 'olmesh0', 'ol_materialref', 'ol_material0'),
                ('il', 'ilmesh0', 'il_materialref', 'il_material0'),
                ('cl', 'clmesh0', 'cl_materialref', 'cl_material0'),
                ('field', 'fieldmesh0', 'field_materialref', 'field_material0')]:
            nd = ET.SubElement(vs, 'node', {'id': nid, 'name': nid})
            inst = ET.SubElement(nd, 'instance_geometry', {'url': f'#{gref}'})
            bm = ET.SubElement(inst, 'bind_material')
            tc = ET.SubElement(bm, 'technique_common')
            ET.SubElement(tc, 'instance_material', {'symbol': msym, 'target': f'#{mtgt}'})

        sc = ET.SubElement(root, 'scene')
        ET.SubElement(sc, 'instance_visual_scene', {'url': '#myscene'})

        xml_str = ET.tostring(root, encoding='unicode')
        pretty = minidom.parseString(xml_str).toprettyxml(indent='  ')
        with open(output_path, 'w') as f:
            f.write(pretty)


# Visualization

def visualize_track(generator: ProceduralTrackGenerator, save_path: Optional[str] = None):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon
    except ImportError:
        print("matplotlib not available"); return
    if generator.centerline is None:
        print("No track to visualize"); return

    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    ax.set_facecolor('#228B22')
    track_verts = np.vstack([generator.outer_edge, generator.inner_edge[::-1]])
    ax.add_patch(MplPolygon(track_verts, closed=True, facecolor='#404040',
                            edgecolor='white', linewidth=2))
    c = np.vstack([generator.centerline, generator.centerline[0]])
    ax.plot(c[:, 0], c[:, 1], 'y--', linewidth=1, alpha=0.7, label='Centerline')
    for x, y, h in generator.get_spawn_points(10):
        ax.scatter(x, y, c='lime', s=50, zorder=5, edgecolors='white', linewidths=0.5)
        ax.arrow(x, y, 0.4 * np.cos(np.radians(h)), 0.4 * np.sin(np.radians(h)),
                 head_width=0.2, head_length=0.12, fc='white', ec='white', zorder=5)
    ax.scatter(*generator.centerline[0], c='red', s=250, zorder=6, marker='*',
              edgecolors='white', linewidths=1, label='Start')
    ax.set_aspect('equal')
    ax.set_title(f'{generator.style.upper()} Track | Length: {generator.track_length:.1f}m '
                 f'| Points: {len(generator.centerline)}')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, color='white')
    ax.set_xlabel('X (meters)'); ax.set_ylabel('Y (meters)')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")
    else:
        plt.show()


def visualize_all_styles(seed: int = 42, save_path: Optional[str] = None):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon
    except ImportError:
        print("matplotlib not available"); return

    styles = [TrackStyle.TECHNICAL, TrackStyle.FAST, TrackStyle.MIXED, TrackStyle.RANDOM]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for idx, style in enumerate(styles):
        ax = axes.flat[idx]
        ax.set_facecolor('#228B22')
        gen = ProceduralTrackGenerator(seed=seed, style=style)
        if gen.generate():
            tv = np.vstack([gen.outer_edge, gen.inner_edge[::-1]])
            ax.add_patch(MplPolygon(tv, closed=True, facecolor='#404040',
                                    edgecolor='white', linewidth=1.5))
            c = np.vstack([gen.centerline, gen.centerline[0]])
            ax.plot(c[:, 0], c[:, 1], 'y--', linewidth=0.8, alpha=0.7)
            ax.scatter(*gen.centerline[0], c='red', s=150, zorder=6, marker='*',
                      edgecolors='white')
            ax.set_title(f'{style.upper()}\n{gen.track_length:.1f}m')
        else:
            ax.set_title(f'{style.upper()}\nFailed')
        ax.set_aspect('equal'); ax.grid(True, alpha=0.2, color='white')
    fig.suptitle(f'Track Style Comparison (seed={seed})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison to: {save_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Procedural Track Generator (Snake Algorithm)')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--style', type=str, default='mixed',
                       choices=['technical', 'fast', 'mixed', 'random'])
    parser.add_argument('--output', '-o', type=str, default=None)
    parser.add_argument('--visualize', '-v', action='store_true')
    parser.add_argument('--save-viz', type=str, default=None)
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()

    if args.compare:
        visualize_all_styles(seed=args.seed, save_path=args.save_viz)
        return 0

    print(f"Generating track (seed={args.seed}, style={args.style})...")
    gen = ProceduralTrackGenerator(seed=args.seed, style=args.style)
    if gen.generate():
        print(f"✓ Track generated!")
        print(f"  - Points: {len(gen.centerline)}")
        print(f"  - Length: {gen.track_length:.2f}m")
        print(f"  - Width: {gen.config.TRACK_WIDTH}m")
        if args.output:
            ColladaExporter(gen).export(args.output)
            print(f"  - Exported to: {args.output}")
        if args.visualize or args.save_viz:
            visualize_track(gen, args.save_viz)
    else:
        print("✗ Failed"); return 1
    return 0


if __name__ == '__main__':
    exit(main())
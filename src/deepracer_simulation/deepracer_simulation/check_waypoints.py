#!/usr/bin/env python3
"""
Audit waypoints for every map under models/.

Checks per map:
  1. waypoints.npy loadable and shape (N, 2)
  2. all finite (no NaN/Inf)
  3. min/max/mean spacing reasonable
  4. closure gap (first ↔ last waypoint) is small relative to spacing
  5. KDTree builds without error
  6. "KDTree confusion": for each waypoint i, the nearest non-adjacent
     waypoint (outside [i-K, i+K]) must be > TRACK_WIDTH meters away,
     otherwise the closest-waypoint lookup in reward could pick the
     wrong segment when the car is at i.
  7. A synthetic reward call (modern + legacy) does not crash.

Usage:
  python check_waypoints.py                   # check all maps
  python check_waypoints.py --glob 'f1_*'     # only F1 maps
  python check_waypoints.py --worlds eval_easy_1 procedural_track f1_Austin
  python check_waypoints.py --strict          # exit non-zero if any warning
"""

import os
import sys
import argparse
import fnmatch
from pathlib import Path
from typing import Optional, List
import numpy as np
from scipy.spatial import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TRACK_WIDTH = 1.20
SKIP_NEIGHBORS_FRAC = 0.01  # K = max(5, N * 0.01)


def _load_waypoints(pkg: Path, world: str) -> Optional[np.ndarray]:
    npy = pkg / "models" / world / "waypoints.npy"
    if npy.exists():
        arr = np.load(npy)
        return arr[:, :2] if arr.ndim == 2 and arr.shape[1] > 2 else arr
    dae = pkg / "meshes" / world / f"{world}.dae"
    if dae.exists():
        try:
            from utils import extract_waypoints
            wp, _, _ = extract_waypoints(str(dae))
            return wp
        except Exception:
            return None
    return None


def _check_spacing(wp: np.ndarray) -> dict:
    diffs = np.diff(wp, axis=0, append=wp[:1])
    seg = np.linalg.norm(diffs, axis=1)
    return {
        "n": int(len(wp)),
        "length_m": float(np.sum(seg)),
        "spacing_min": float(np.min(seg)),
        "spacing_mean": float(np.mean(seg)),
        "spacing_max": float(np.max(seg)),
        "spacing_std": float(np.std(seg)),
        "closure_gap": float(seg[-1]),  # last segment = wraparound
    }


def _check_kdtree_confusion(wp: np.ndarray, track_width: float = TRACK_WIDTH):
    """
    For each waypoint i, find the nearest waypoint j with |i - j| > K
    (circular distance). If that nearest non-neighbor is closer than
    `track_width`, the reward's nearest-waypoint lookup may misfire
    when the car is near i.

    Returns: (worst_distance, worst_pair, fraction_below_width)
    """
    n = len(wp)
    K = max(5, int(n * SKIP_NEIGHBORS_FRAC))
    tree = KDTree(wp)
    worst_d = float("inf")
    worst_pair = (-1, -1)
    bad_count = 0

    # For each i, query K+5 nearest and pick the first one that's not in window
    k_query = min(n, K + 6)
    for i in range(n):
        d_arr, idx_arr = tree.query(wp[i], k=k_query)
        # Skip self and ring-neighbors within K
        for d, j in zip(d_arr, idx_arr):
            if j == i:
                continue
            circ = min(abs(i - j), n - abs(i - j))
            if circ <= K:
                continue
            # First non-neighbor
            if d < worst_d:
                worst_d = float(d); worst_pair = (int(i), int(j))
            if d < track_width:
                bad_count += 1
            break
    return worst_d, worst_pair, bad_count / max(n, 1)


def _try_reward(wp: np.ndarray) -> Optional[str]:
    """Run one calculate_reward call. Returns error message or None on success."""
    try:
        from utils import calculate_reward, RewardConfig
    except Exception as e:
        return f"import failed: {e}"
    try:
        kd = KDTree(wp)
        pos = np.array([wp[0, 0], wp[0, 1], 0.05])
        vel = np.array([0.5, 0.0, 0.0])
        yaw = 0.0
        _, closest = kd.query(pos[:2])
        prev = (closest - 1) % len(wp)
        r, _, _ = calculate_reward(
            position=pos, velocity=vel, yaw=yaw,
            waypoints=wp, track_width=TRACK_WIDTH,
            closest_idx=closest, prev_closest_idx=prev,
            prev_steering=0.0, current_steering=0.0,
            config=RewardConfig(), waypoint_spacing=0.05,
        )
        if not np.isfinite(r):
            return f"non-finite reward: {r}"
        return None
    except Exception as e:
        return f"calculate_reward crashed: {type(e).__name__}: {e}"


def audit_world(pkg: Path, world: str) -> dict:
    out = {"world": world, "ok": True, "warnings": [], "errors": []}
    wp = _load_waypoints(pkg, world)
    if wp is None:
        out["ok"] = False
        out["errors"].append("no waypoints.npy and no DAE fallback")
        return out

    # 1. Shape
    if wp.ndim != 2 or wp.shape[1] != 2:
        out["ok"] = False
        out["errors"].append(f"bad shape: {wp.shape}")
        return out
    if len(wp) < 10:
        out["ok"] = False
        out["errors"].append(f"too few waypoints: {len(wp)}")
        return out

    # 2. Finite
    if not np.all(np.isfinite(wp)):
        out["ok"] = False
        out["errors"].append("contains NaN or Inf")
        return out

    # 3-4. Spacing and closure
    sp = _check_spacing(wp)
    out.update(sp)

    if sp["spacing_min"] < 1e-6:
        out["errors"].append(f"duplicate consecutive waypoints (min spacing {sp['spacing_min']:.2e})")
        out["ok"] = False
    if sp["spacing_max"] > 1.0:
        out["warnings"].append(
            f"large spacing gap: max {sp['spacing_max']:.3f}m (>1m means sparse curve)"
        )
    if sp["spacing_std"] / max(sp["spacing_mean"], 1e-9) > 0.3:
        out["warnings"].append(
            f"non-uniform spacing: std/mean = "
            f"{sp['spacing_std'] / max(sp['spacing_mean'], 1e-9):.2f}"
        )
    if sp["closure_gap"] > 3 * sp["spacing_mean"]:
        out["warnings"].append(
            f"closure gap {sp['closure_gap']:.3f}m vs mean spacing "
            f"{sp['spacing_mean']:.3f}m — track may not be properly closed"
        )

    # 5-6. KDTree confusion
    try:
        worst_d, worst_pair, frac_bad = _check_kdtree_confusion(wp, TRACK_WIDTH)
        out["kdtree_min_nonadj"] = round(worst_d, 4)
        out["kdtree_worst_pair"] = worst_pair
        if worst_d < TRACK_WIDTH:
            out["warnings"].append(
                f"non-adjacent waypoints {worst_pair} only {worst_d:.3f}m apart "
                f"(< TRACK_WIDTH {TRACK_WIDTH}m): reward may pick wrong segment there. "
                f"{frac_bad*100:.1f}% of waypoints affected."
            )
    except Exception as e:
        out["errors"].append(f"KDTree confusion check crashed: {e}")
        out["ok"] = False

    # 7. Synthetic reward call
    err = _try_reward(wp)
    if err is not None:
        out["errors"].append(err)
        out["ok"] = False

    if out["errors"]:
        out["ok"] = False
    return out


def _list_worlds(pkg: Path) -> List[str]:
    models = pkg / "models"
    if not models.exists():
        return []
    return sorted(p.name for p in models.iterdir() if p.is_dir())


def _resolve(pkg: Path, names, glob) -> List[str]:
    all_w = _list_worlds(pkg)
    if names:
        return [w for w in names if w in all_w]
    if glob:
        return [w for w in all_w if fnmatch.fnmatch(w, glob)]
    return all_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="*", default=None)
    ap.add_argument("--glob", default=None)
    ap.add_argument("--strict", action="store_true",
                    help="Exit non-zero if any warning, not just errors")
    args = ap.parse_args()

    pkg = Path(__file__).parent.parent
    worlds = _resolve(pkg, args.worlds, args.glob)
    if not worlds:
        print("[check] no worlds matched")
        return 1

    results = []
    for w in worlds:
        r = audit_world(pkg, w)
        results.append(r)

    # Print
    print()
    print(f"{'world':28s} {'n':>6s} {'length':>8s} {'min_sp':>7s} "
          f"{'mean_sp':>8s} {'kd_min':>7s}   status")
    print("-" * 88)
    for r in results:
        n = r.get("n", "-")
        L = r.get("length_m", None)
        L_s = f"{L:7.2f}" if isinstance(L, (int, float)) else "  -"
        smn = r.get("spacing_min", None)
        smn_s = f"{smn:6.4f}" if isinstance(smn, (int, float)) else "   -"
        sme = r.get("spacing_mean", None)
        sme_s = f"{sme:7.4f}" if isinstance(sme, (int, float)) else "    -"
        kd = r.get("kdtree_min_nonadj", None)
        kd_s = f"{kd:6.3f}" if isinstance(kd, (int, float)) else "    -"
        status = "OK" if r["ok"] and not r["warnings"] else (
            "WARN" if r["ok"] else "FAIL")
        print(f"{r['world']:28s} {str(n):>6s} {L_s:>8s}m {smn_s:>7s} "
              f"{sme_s:>8s} {kd_s:>7s}   {status}")
        for e in r["errors"]:
            print(f"   ERROR : {e}")
        for w in r["warnings"]:
            print(f"   warn  : {w}")
    print()

    n_fail = sum(1 for r in results if not r["ok"])
    n_warn = sum(1 for r in results if r["ok"] and r["warnings"])
    n_ok = sum(1 for r in results if r["ok"] and not r["warnings"])
    print(f"[check] {n_ok} clean, {n_warn} warnings, {n_fail} failures "
          f"out of {len(results)} maps")

    if n_fail > 0:
        return 1
    if args.strict and n_warn > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
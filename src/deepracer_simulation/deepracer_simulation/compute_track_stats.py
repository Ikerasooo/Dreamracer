#!/usr/bin/env python3
"""
Compute complexity statistics for one or more tracks.

For each track it reads `models/<world>/waypoints.npy` if present, falling
back to parsing `meshes/<world>/<world>.dae` via utils.extract_waypoints.

Metrics per track:
  - length_m            : sum of centerline segment lengths
  - num_waypoints       : count of (resampled) centerline points
  - mean_curvature     ┐
  - std_curvature      │  curvature magnitude |κ| in 1/m
  - p95_curvature      │
  - max_curvature      ┘
  - min_turn_radius_m   : 1 / max_curvature (smaller = sharper corner)
  - frac_high_curvature : fraction of waypoints with |κ| > --kappa-threshold
  - num_high_segments   : count of contiguous high-curvature runs

Examples:
  python compute_track_stats.py --worlds 2022_april_open procedural_track eval_hard_1
  python compute_track_stats.py --glob 'f1_*' --csv f1_stats.csv
  python compute_track_stats.py --glob 'eval_*' --plot f1_vs_eval.png
  python compute_track_stats.py --glob '*' --csv all.csv
"""

import os
import sys
import argparse
import fnmatch
from pathlib import Path
from typing import Optional, List
import csv as csv_mod
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load_waypoints_for_world(pkg: Path, world: str) -> Optional[np.ndarray]:
    """Prefer waypoints.npy, fall back to DAE centerline extraction."""
    npy = pkg / "models" / world / "waypoints.npy"
    if npy.exists():
        arr = np.load(npy)
        return arr[:, :2] if arr.ndim == 2 and arr.shape[1] > 2 else arr

    dae = pkg / "meshes" / world / f"{world}.dae"
    if dae.exists():
        try:
            from utils import extract_waypoints
        except ImportError:
            print(f"  [warn] cannot import utils.extract_waypoints; skipping DAE fallback for '{world}'")
            return None
        wp, _, _ = extract_waypoints(str(dae))
        return wp if len(wp) > 0 else None

    return None


def _arc_length(wp: np.ndarray) -> float:
    """Closed-curve arc length: sum |wp[i+1] - wp[i]| including wraparound."""
    if len(wp) < 2:
        return 0.0
    diffs = np.diff(wp, axis=0, append=wp[:1])
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _curvature(wp: np.ndarray) -> np.ndarray:
    """
    Approximate planar curvature magnitude at each waypoint, treating the
    curve as closed. Uses central finite differences.

    κ_i = |x' y'' - y' x''| / (x'² + y'²)^(3/2)
    """
    n = len(wp)
    if n < 3:
        return np.zeros(n)
    x = wp[:, 0]; y = wp[:, 1]
    xm1 = np.roll(x, 1); xp1 = np.roll(x, -1)
    ym1 = np.roll(y, 1); yp1 = np.roll(y, -1)
    dx = (xp1 - xm1) * 0.5
    dy = (yp1 - ym1) * 0.5
    ddx = xp1 - 2 * x + xm1
    ddy = yp1 - 2 * y + ym1
    denom = (dx * dx + dy * dy) ** 1.5 + 1e-12
    return np.abs(dx * ddy - dy * ddx) / denom


def _count_high_segments(kappa: np.ndarray, threshold: float) -> int:
    """Count contiguous runs of high-curvature waypoints (circular)."""
    n = len(kappa)
    if n == 0:
        return 0
    high = kappa > threshold
    if not np.any(high):
        return 0
    # Detect rising edges on a circular array
    prev = np.roll(high, 1)
    rising = high & ~prev
    return int(np.sum(rising))


def compute_stats(world: str, wp: np.ndarray, kappa_threshold: float) -> dict:
    length = _arc_length(wp)
    kappa = _curvature(wp)
    if len(kappa) == 0:
        return {"world": world, "ok": False, "error": "no_waypoints"}
    max_k = float(np.max(kappa))
    p95_k = float(np.percentile(kappa, 95))
    mean_k = float(np.mean(kappa))
    std_k = float(np.std(kappa))
    min_r = float(1.0 / max_k) if max_k > 1e-12 else float("inf")
    frac_high = float(np.mean(kappa > kappa_threshold))
    n_high_seg = _count_high_segments(kappa, kappa_threshold)
    return {
        "world": world,
        "ok": True,
        "num_waypoints": int(len(wp)),
        "length_m": round(length, 2),
        "mean_curvature": round(mean_k, 5),
        "std_curvature": round(std_k, 5),
        "p95_curvature": round(p95_k, 5),
        "max_curvature": round(max_k, 5),
        "min_turn_radius_m": round(min_r, 3) if min_r != float("inf") else None,
        "frac_high_curvature": round(frac_high, 4),
        "num_high_segments": n_high_seg,
        "error": None,
    }


def _list_world_dirs(pkg: Path) -> List[str]:
    models = pkg / "models"
    if not models.exists():
        return []
    return sorted(p.name for p in models.iterdir() if p.is_dir())


def _resolve_worlds(pkg: Path, names: Optional[List[str]],
                    glob: Optional[str]) -> List[str]:
    all_worlds = _list_world_dirs(pkg)
    if names:
        unknown = [w for w in names if w not in all_worlds]
        if unknown:
            print(f"[stats] warning: not found in models/: {unknown}")
        return [w for w in names if w in all_worlds]
    if glob:
        return [w for w in all_worlds if fnmatch.fnmatch(w, glob)]
    return all_worlds


def _print_table(rows: List[dict]):
    if not rows:
        return
    cols = ["world", "length_m", "num_waypoints",
            "mean_curvature", "p95_curvature", "max_curvature",
            "min_turn_radius_m", "frac_high_curvature", "num_high_segments"]
    widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))


def _maybe_plot(rows: List[dict], path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"[stats] matplotlib not installed; skipping plot {path}")
        return

    rows = [r for r in rows if r.get("ok", False)]
    if not rows:
        return
    names = [r["world"] for r in rows]
    lengths = [r["length_m"] for r in rows]
    p95 = [r["p95_curvature"] for r in rows]
    fracs = [r["frac_high_curvature"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].barh(names, lengths); axes[0].set_xlabel("length (m)")
    axes[0].set_title("Track length")
    axes[1].barh(names, p95); axes[1].set_xlabel("|κ| 95th percentile (1/m)")
    axes[1].set_title("Curvature (high quantile)")
    axes[2].barh(names, fracs); axes[2].set_xlabel("fraction high-curvature")
    axes[2].set_title("Complexity ratio")
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[stats] plot saved: {path}")


def main():
    ap = argparse.ArgumentParser(description="Compute track complexity statistics")
    ap.add_argument("--worlds", nargs="*", default=None,
                    help="Explicit list of world names (folder names under models/)")
    ap.add_argument("--glob", default=None,
                    help="Glob over folder names under models/ (e.g. 'f1_*')")
    ap.add_argument("--csv", default=None, help="Write CSV output to this path")
    ap.add_argument("--plot", default=None, help="Save a comparison bar plot to this path")
    ap.add_argument("--kappa-threshold", type=float, default=0.5,
                    help="Curvature threshold for high-curvature segments (default 0.5 -> r ≈ 2m)")
    args = ap.parse_args()

    pkg = Path(__file__).parent.parent
    worlds = _resolve_worlds(pkg, args.worlds, args.glob)
    if not worlds:
        print("[stats] no worlds matched. Use --worlds or --glob.")
        return 1

    rows = []
    for w in worlds:
        wp = _load_waypoints_for_world(pkg, w)
        if wp is None or len(wp) < 3:
            print(f"[stats] {w}: no waypoints (skipped)")
            rows.append({"world": w, "ok": False, "error": "no_waypoints"})
            continue
        stats = compute_stats(w, wp, args.kappa_threshold)
        rows.append(stats)

    ok_rows = [r for r in rows if r.get("ok", False)]
    print()
    _print_table(ok_rows)
    print()

    fail = [r for r in rows if not r.get("ok", False)]
    if fail:
        print("Failed:")
        for r in fail:
            print(f"  - {r['world']}: {r.get('error')}")
        print()

    if args.csv:
        keys = ["world", "length_m", "num_waypoints",
                "mean_curvature", "std_curvature", "p95_curvature",
                "max_curvature", "min_turn_radius_m",
                "frac_high_curvature", "num_high_segments"]
        with open(args.csv, "w", newline="") as f:
            w = csv_mod.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in ok_rows:
                w.writerow({k: r.get(k, "") for k in keys})
        print(f"[stats] CSV written: {args.csv}")

    if args.plot:
        _maybe_plot(ok_rows, args.plot)

    return 0


if __name__ == "__main__":
    sys.exit(main())

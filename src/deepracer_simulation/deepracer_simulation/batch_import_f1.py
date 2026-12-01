#!/usr/bin/env python3
"""
Batch-import F1 tracks from a checkout of f1tenth/f1tenth_racetracks
(or any directory tree containing *_centerline.csv files).

Strategy per track:
  1. Try --auto-shrink: search DOWN from 1.0 to --min-scale for the smallest
     map that still validates corridor geometry at width 1.20m.
  2. If shrink hits the floor and validation still fails at every step, fall
     back to --auto-scale (search UP from 1.0).
  3. If both fail, log and skip.

All imports use prefix 'f1_' by default, so they group together in listings:
  meshes/f1_Austin/...
  models/f1_Austin/...
  worlds/f1_Austin.world

Usage:
    python batch_import_f1.py --root /path/to/f1tenth_racetracks
    python batch_import_f1.py --root ... --only Austin Spa Imola
    python batch_import_f1.py --root ... --min-scale 0.3 --max-scale 4.0
"""

import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from import_f1_track import import_track


def _find_centerline_csvs(root: Path):
    """Recursively find *_centerline.csv under `root`."""
    return sorted(p for p in root.rglob("*_centerline.csv") if p.is_file())


def _track_name_from_csv(csv_path: Path) -> str:
    """`Austin_centerline.csv` -> `Austin`."""
    stem = csv_path.stem  # 'Austin_centerline'
    if stem.endswith("_centerline"):
        return stem[: -len("_centerline")]
    return stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="Root directory to scan recursively for *_centerline.csv")
    ap.add_argument("--prefix", default="f1_",
                    help="Prefix prepended to each map name (default: 'f1_')")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Only import tracks whose base name is in this list "
                         "(case-insensitive match)")
    ap.add_argument("--skip", nargs="*", default=None,
                    help="Skip tracks whose base name is in this list")
    ap.add_argument("--min-scale", type=float, default=0.3)
    ap.add_argument("--max-scale", type=float, default=4.0)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--track-width", type=float, default=1.20)
    ap.add_argument("--dry-run", action="store_true",
                    help="List tracks that would be imported, then exit")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        print(f"[Batch] ERROR: root not found: {root}")
        return 1

    csvs = _find_centerline_csvs(root)
    if not csvs:
        print(f"[Batch] No *_centerline.csv files under {root}")
        return 1

    only = {s.lower() for s in args.only} if args.only else None
    skip = {s.lower() for s in args.skip} if args.skip else set()

    tracks = []
    for csv in csvs:
        name = _track_name_from_csv(csv)
        if only is not None and name.lower() not in only:
            continue
        if name.lower() in skip:
            continue
        tracks.append((name, csv))

    print(f"[Batch] {len(tracks)} candidate track(s) under {root}")
    for name, csv in tracks:
        print(f"  - {name:20s} <- {csv}")

    if args.dry_run:
        return 0

    results = []
    for i, (name, csv) in enumerate(tracks, 1):
        print()
        print(f"[Batch] ({i}/{len(tracks)}) Importing {name} ...")

        # 1. auto-shrink (smallest valid map down to min_scale)
        res = import_track(
            csv_path=str(csv),
            name=name,
            mode="auto-shrink",
            min_scale=args.min_scale,
            max_scale=args.max_scale,
            step=args.step,
            track_width=args.track_width,
            prefix=args.prefix,
            verbose=True,
        )

        # 2. If shrink failed (e.g. scale 1.0 itself doesn't validate even after
        #    escalating up via auto-shrink's internal fallback), the result is
        #    already a failure -> report. We don't double-fall-back here because
        #    auto-shrink already internally walks UP if start fails.
        if not res["ok"]:
            print(f"[Batch] ✗ {name}: {res['error']}")
        results.append((name, res))

    # Summary
    print()
    print("=" * 78)
    print(f"  BATCH SUMMARY  ({sum(1 for _, r in results if r['ok'])} / {len(results)} ok)")
    print("=" * 78)
    print(f"  {'name':24s} {'status':>7s}  {'scale':>6s}  {'length':>8s}  {'wps':>6s}")
    for name, r in results:
        if r["ok"]:
            print(f"  {r['name']:24s} {'ok':>7s}  "
                  f"{r['scale']:6.2f}  {r['length']:7.1f}m  {r['num_waypoints']:6d}")
        else:
            print(f"  {(args.prefix + name):24s} {'FAIL':>7s}  "
                  f"{'-':>6s}  {'-':>8s}  {'-':>6s}   ({r['error']})")
    print()
    print("Next steps:")
    print("  colcon build --packages-select deepracer_simulation && source install/setup.bash")
    print("  ros2 launch deepracer_simulation simulation.launch.py world:=f1_<name>")
    print()
    return 0 if all(r["ok"] for _, r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
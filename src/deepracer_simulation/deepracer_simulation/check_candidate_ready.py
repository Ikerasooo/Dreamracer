#!/usr/bin/env python3
"""Exit 0 iff a candidate's checkpoint is present (training finished), else 1.

Used by run_final_eval.sh to skip agents whose seed-round training hasn't
produced a usable checkpoint yet (so a premature full run doesn't crash).

  python3 check_candidate_ready.py <candidate_dir>
"""
import sys
from pathlib import Path

from workspace_paths import resolve_run_path


def main():
    if len(sys.argv) != 2:
        print("usage: check_candidate_ready.py <candidate_dir>", file=sys.stderr)
        return 2
    cand = Path(sys.argv[1])
    info_path = cand / "info.yaml"
    if not info_path.exists():
        print(f"no info.yaml in {cand}", file=sys.stderr)
        return 1
    try:
        import yaml
        info = yaml.safe_load(info_path.read_text()) or {}
    except Exception as e:
        print(f"cannot parse info.yaml: {e}", file=sys.stderr)
        return 1

    typ = str(info.get("type", "")).lower()
    if typ == "ppo":
        # Relative to the candidate dir if present there, else to RUNS_ROOT.
        ck_rel = Path(str(info["checkpoint"]))
        ck = (cand / ck_rel) if (cand / ck_rel).exists() else resolve_run_path(ck_rel)
        ck = ck.resolve()
        ok = ck.is_file()
        print(f"ppo checkpoint {'OK' if ok else 'MISSING'}: {ck}", file=sys.stderr)
        return 0 if ok else 1
    if typ == "dreamer":
        logdir = resolve_run_path(info["logdir"])
        cfg = logdir / "config.yaml"
        latest = logdir / info["checkpoint"] / "latest"
        ok = logdir.is_dir() and cfg.is_file() and latest.is_file()
        print(f"dreamer {'OK' if ok else 'PENDING'}: logdir={logdir.is_dir()} "
              f"config={cfg.is_file()} latest={latest.is_file()} ({logdir})",
              file=sys.stderr)
        return 0 if ok else 1
    print(f"unknown type '{typ}'", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

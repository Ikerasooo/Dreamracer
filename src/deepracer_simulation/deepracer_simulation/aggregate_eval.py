#!/usr/bin/env python3
"""
Aggregate the final PPO-vs-Dreamer benchmark into comparison tables + an
F1-championship ranking + a markdown report.

Benchmark design:
  - Each CONFIG (contestant: ppo_baseline, dreamer_complete, ...) is trained
    TWICE (two seeds -> two AGENTS). Per-config results are the MEAN of its two
    agents, for a fair comparison.
  - 5 episodes per (agent, map), 1 lap each. The classification metric is the
    FASTEST LAP across those 5 episodes.

Directory layout read (written by eval_ppo.py / eval_dreamer.py):
    <results>/<config>/<agent>/<config>__<agent>__<world>.csv   (one row/episode)
    <results>/<config>/<agent>/trajectories/<world>/episode_NN.csv   (skipped here)

Outputs (all under <results>/):
  GLOBAL
    all_episodes.csv      : every episode, every agent (tidy long format)
    aggregate.csv         : one row per (config, agent, world)
    config_aggregate.csv  : one row per (config, world), agents averaged
    ranking.csv           : F1 championships at CONFIG level (proc / f1 / combined)
    report.md             : human-readable tables for the thesis
  PER CONFIG  (<results>/<config>/)
    config_all_episodes.csv : both agents' episodes
    config_by_map.csv       : per-world summary, agents averaged
  PER AGENT   (<results>/<config>/<agent>/)
    all_episodes.csv        : that agent's episodes
    by_map.csv              : that agent's per-world summary

F1 scoring (one "race" = one world):
  rank the configs on that world by the fastest-lap metric (mean of the two
  agents' fastest-lap-of-5), award points [25,18,15,12,10,8,6,4,2,1] by finish,
  sum across the championship's worlds. Per-world order (best -> worst):
    1. has a completed lap            (configs with a real lap rank first)
    2. fastest lap, s                 (asc — the classification metric)
    3. progress                       (desc — mean over agents of each agent's
                                       best normalized_progress; orders DNFs)
  (No separate fastest-lap bonus: ranking is already BY fastest lap, so the
  winner is the fastest-lap holder — a bonus would just double-count.)
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

F1_POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]

CRASH_REASONS = {"off_track", "wrong_direction", "crash", "zero_direction_norm"}
STUCK_REASONS = {"stuck"}
TIMEOUT_REASONS = {"timeout", "timeout_wall", "max_steps", "truncated"}

ROLLUP_NAMES = {
    "aggregate.csv", "config_aggregate.csv", "ranking.csv", "episodes.csv",
    "all_episodes.csv", "by_map.csv", "config_all_episodes.csv",
    "config_by_map.csv",
}


def _f(x, default=math.nan):
    if x is None or x == "":
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _isnan(x):
    return isinstance(x, float) and math.isnan(x)


def _clean(xs):
    return [x for x in xs if not _isnan(x)]


def _median(xs):
    xs = _clean(xs)
    return statistics.median(xs) if xs else math.nan


def _mean(xs):
    xs = _clean(xs)
    return statistics.fmean(xs) if xs else math.nan


def _completed(r):
    return str(r.get("completed", "")) in ("1", "True", "true")


# Loading
def _read_csv_rows(csv_path: Path) -> list:
    with open(csv_path) as f:
        return list(csv.DictReader(f))


def load_episodes(results_dir: Path):
    """Recursively read every per-episode result CSV.

    A result CSV is named `<config>__<agent>__<world>.csv` (two '__'). We skip
    rollup files and anything under a `trajectories/` folder (different schema).
    Rows already carry `config` / `agent` / `world` columns, so grouping uses
    the columns, not the path.
    """
    rows = []
    for p in sorted(results_dir.rglob("*.csv")):
        if "trajectories" in p.parts:
            continue
        if p.name in ROLLUP_NAMES or "__" not in p.name:
            continue
        rows.extend(_read_csv_rows(p))
    return rows


# Aggregation
def _summ(eps: list) -> dict:
    """Summarise a list of episode rows (one agent on one world, or any set)."""
    n = len(eps)
    completed = [r for r in eps if _completed(r)]
    reasons = [r.get("termination_reason", "") for r in eps]
    n_crash = sum(1 for x in reasons if x in CRASH_REASONS)
    n_stuck = sum(1 for x in reasons if x in STUCK_REASONS)
    n_timeout = sum(1 for x in reasons if x in TIMEOUT_REASONS)

    comp_times = [_f(r["total_time_s"]) for r in completed]
    best_laps = _clean([_f(r["best_lap_s"]) for r in eps])  # only completers have one

    return {
        "n_episodes": n,
        "n_completed": len(completed),
        "completion_rate": len(completed) / n if n else 0.0,
        "crash_rate": n_crash / n if n else 0.0,
        "stuck_rate": n_stuck / n if n else 0.0,
        "timeout_rate": n_timeout / n if n else 0.0,
        # Classification metric: fastest lap across this set's episodes.
        "fastest_lap_s": min(best_laps) if best_laps else math.nan,
        "median_total_time_s": _median(comp_times),
        "mean_norm_progress": _mean([_f(r["normalized_progress"]) for r in eps]),
        "max_norm_progress": max([_f(r["normalized_progress"], 0.0) for r in eps],
                                 default=0.0),
        "mean_speed_ms": _mean([_f(r["mean_speed_ms"]) for r in eps]),
        "max_speed_ms": max([_f(r["max_speed_ms"], 0.0) for r in eps], default=0.0),
        "mean_distance_m": _mean([_f(r["distance_m"]) for r in eps]),
        "mean_steering_change": _mean([_f(r["mean_steering_change"]) for r in eps]),
        "mean_abs_steering": _mean([_f(r["mean_abs_steering"]) for r in eps]),
    }


def aggregate_agent_world(episodes: list) -> dict:
    """{(config, agent, world): summary} — per trained agent, per world."""
    groups = defaultdict(list)
    for r in episodes:
        groups[(r["config"], r["agent"], r["world"])].append(r)
    out = {}
    for (config, agent, world), eps in groups.items():
        s = _summ(eps)
        s.update({"config": config, "agent": agent, "world": world,
                  "tier": eps[0].get("tier", ""),
                  "agent_type": eps[0].get("agent_type", "")})
        out[(config, agent, world)] = s
    return out


def aggregate_config_world(agent_world: dict) -> dict:
    """{(config, world): summary} — the config's two agents AVERAGED."""
    by_cw = defaultdict(list)
    for (config, agent, world), s in agent_world.items():
        by_cw[(config, world)].append(s)

    out = {}
    for (config, world), agents in by_cw.items():
        fls = [a["fastest_lap_s"] for a in agents]
        out[(config, world)] = {
            "config": config, "world": world,
            "tier": agents[0]["tier"], "agent_type": agents[0]["agent_type"],
            "n_agents": len(agents),
            "n_episodes": sum(a["n_episodes"] for a in agents),
            "n_completed": sum(a["n_completed"] for a in agents),
            "completion_rate": _mean([a["completion_rate"] for a in agents]),
            "crash_rate": _mean([a["crash_rate"] for a in agents]),
            "stuck_rate": _mean([a["stuck_rate"] for a in agents]),
            "timeout_rate": _mean([a["timeout_rate"] for a in agents]),
            # mean of the agents' fastest laps = the per-config race metric
            "fastest_lap_s": _mean(fls),
            "fastest_lap_min_s": (min(_clean(fls)) if _clean(fls) else math.nan),
            "fastest_lap_max_s": (max(_clean(fls)) if _clean(fls) else math.nan),
            "n_agents_with_lap": sum(1 for x in fls if not _isnan(x)),
            "median_total_time_s": _mean([a["median_total_time_s"] for a in agents]),
            "mean_norm_progress": _mean([a["mean_norm_progress"] for a in agents]),
            "max_norm_progress": max([a["max_norm_progress"] for a in agents],
                                     default=0.0),
            # Progress score used to rank DNFs (no lap): per-seed MAX progress
            # (best of its episodes), then meaned across the config's seeds.
            "progress_score": _mean([a["max_norm_progress"] for a in agents]),
            "mean_speed_ms": _mean([a["mean_speed_ms"] for a in agents]),
            "max_speed_ms": max([a["max_speed_ms"] for a in agents], default=0.0),
            "mean_distance_m": _mean([a["mean_distance_m"] for a in agents]),
            "mean_steering_change": _mean([a["mean_steering_change"] for a in agents]),
            "mean_abs_steering": _mean([a["mean_abs_steering"] for a in agents]),
        }
    return out


# Ranking / championship (config level)
def rank_configs_for_world(cfg_for_world: dict) -> list:
    """Best -> worst config on one world.

    Primary metric = FASTEST LAP (configs that completed >=1 lap rank first, by
    mean fastest-lap asc). Configs with NO completed lap rank below, ordered by
    PROGRESS (mean of the two seeds' max progress). When NO config completed a
    lap on this world, every config has has_lap=0 so the whole order falls back
    to progress.
    """
    def key(cfg):
        a = cfg_for_world[cfg]
        fl = a["fastest_lap_s"]
        has = 0 if _isnan(fl) else 1
        flk = fl if has else 1e18
        prog = a.get("progress_score", math.nan)
        prog = prog if not _isnan(prog) else 0.0
        return (-has, flk, -prog)
    return sorted(cfg_for_world.keys(), key=key)


def championship(cfg_world: dict, worlds: list) -> dict:
    """Sum F1 points across `worlds`. {config: {points, wins, mean_fastest_lap_s}}."""
    by_world = defaultdict(dict)
    for (config, world), a in cfg_world.items():
        if world in worlds:
            by_world[world][config] = a

    configs = sorted({c for (c, w) in cfg_world.keys()})
    pts = defaultdict(float)
    wins = defaultdict(int)
    fl_acc = defaultdict(list)
    for world in worlds:
        present = by_world.get(world, {})
        if not present:
            continue
        order = rank_configs_for_world(present)
        for pos, cfg in enumerate(order):
            if pos < len(F1_POINTS):
                pts[cfg] += F1_POINTS[pos]
        wins[order[0]] += 1
        for cfg, a in present.items():
            if not _isnan(a["fastest_lap_s"]):
                fl_acc[cfg].append(a["fastest_lap_s"])
    return {c: {"points": pts[c], "wins": wins[c],
                "mean_fastest_lap_s": (_mean(fl_acc[c]) if fl_acc[c] else math.nan)}
            for c in configs}


# Writing
AGENT_AGG_COLS = [
    "config", "agent", "agent_type", "world", "tier",
    "n_episodes", "n_completed", "completion_rate",
    "crash_rate", "stuck_rate", "timeout_rate",
    "fastest_lap_s", "median_total_time_s",
    "mean_norm_progress", "max_norm_progress",
    "mean_speed_ms", "max_speed_ms", "mean_distance_m",
    "mean_steering_change", "mean_abs_steering",
]

CONFIG_AGG_COLS = [
    "config", "agent_type", "world", "tier",
    "n_agents", "n_episodes", "n_completed", "completion_rate",
    "crash_rate", "stuck_rate", "timeout_rate",
    "fastest_lap_s", "fastest_lap_min_s", "fastest_lap_max_s", "n_agents_with_lap",
    "median_total_time_s", "progress_score", "mean_norm_progress", "max_norm_progress",
    "mean_speed_ms", "max_speed_ms", "mean_distance_m",
    "mean_steering_change", "mean_abs_steering",
]


def _r(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else round(v, 4)
    return v


def _write_table(path, cols, rows, sort_key=None):
    rows = list(rows)
    if sort_key:
        rows = sorted(rows, key=sort_key)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for a in rows:
            w.writerow([_r(a.get(c, "")) for c in cols])


def write_episodes(path, episodes):
    if not episodes:
        return
    from eval_common import CSV_COLUMNS
    cols = CSV_COLUMNS if set(CSV_COLUMNS).issubset(episodes[0].keys()) \
        else list(episodes[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(episodes)


def write_ranking(path, champs: dict):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["championship", "position", "config", "points",
                    "wins", "mean_fastest_lap_s"])
        for champ_name, table in champs.items():
            order = sorted(table.keys(),
                           key=lambda c: (-table[c]["points"], -table[c]["wins"]))
            for pos, cfg in enumerate(order):
                t = table[cfg]
                w.writerow([champ_name, pos + 1, cfg, t["points"], t["wins"],
                            _r(t["mean_fastest_lap_s"])])


def write_report(path, cfg_world, champs):
    configs = sorted({c for (c, w) in cfg_world.keys()})
    worlds = sorted({w for (c, w) in cfg_world.keys()})

    lines = ["# Final benchmark report",
             "",
             "_Per config = mean of its two trained agents. 5 episodes / 1 lap "
             "per map. Classification metric = fastest lap of the 5._",
             ""]

    for champ_name, table in champs.items():
        lines.append(f"\n## {champ_name} championship\n")
        lines.append("| Pos | Config | Points | Wins | Mean fastest lap (s) |")
        lines.append("|----:|--------|-------:|-----:|---------------------:|")
        order = sorted(table.keys(),
                       key=lambda c: (-table[c]["points"], -table[c]["wins"]))
        for pos, cfg in enumerate(order):
            t = table[cfg]
            fl = t["mean_fastest_lap_s"]
            lines.append(f"| {pos+1} | {cfg} | {t['points']:.0f} | {t['wins']} | "
                         f"{'' if math.isnan(fl) else f'{fl:.2f}'} |")

    lines.append("\n## Fastest lap, s (config x world) — the ranking metric\n")
    lines.append("| Config | " + " | ".join(worlds) + " |")
    lines.append("|--------|" + "|".join(["---:"] * len(worlds)) + "|")
    for cfg in configs:
        cells = []
        for w in worlds:
            a = cfg_world.get((cfg, w))
            fl = a["fastest_lap_s"] if a else math.nan
            cells.append(f"{fl:.2f}" if (a and not math.isnan(fl)) else "-")
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")

    lines.append("\n## Completion rate (config x world)\n")
    lines.append("| Config | " + " | ".join(worlds) + " |")
    lines.append("|--------|" + "|".join(["---:"] * len(worlds)) + "|")
    for cfg in configs:
        cells = []
        for w in worlds:
            a = cfg_world.get((cfg, w))
            cells.append(f"{a['completion_rate']*100:.0f}%" if a else "-")
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")

    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True,
                    help="Root holding <config>/<agent>/ result CSVs. All "
                         "outputs (global + per-config + per-agent) go under it.")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    episodes = load_episodes(results_dir)
    if not episodes:
        print(f"[aggregate] no episode CSVs found under {results_dir}")
        return 1

    aw = aggregate_agent_world(episodes)        # (config, agent, world)
    cw = aggregate_config_world(aw)             # (config, world)
    worlds = sorted({w for (c, w) in cw.keys()})
    proc_worlds = [w for w in worlds if w.startswith("eval_")]
    f1_worlds = [w for w in worlds if w.startswith("f1_")]

    champs = {
        "Procedural": championship(cw, proc_worlds),
        "F1": championship(cw, f1_worlds),
        "Combined": championship(cw, worlds),
    }

    # Global files
    write_episodes(results_dir / "all_episodes.csv", episodes)
    _write_table(results_dir / "aggregate.csv", AGENT_AGG_COLS, aw.values(),
                 sort_key=lambda a: (a["config"], a["agent"], a["world"]))
    _write_table(results_dir / "config_aggregate.csv", CONFIG_AGG_COLS, cw.values(),
                 sort_key=lambda a: (a["config"], a["world"]))
    write_ranking(results_dir / "ranking.csv", champs)
    write_report(results_dir / "report.md", cw, champs)

    # Per-config rollups (<config>/)
    configs = sorted({c for (c, w) in cw.keys()})
    for cfg in configs:
        cdir = results_dir / cfg
        cdir.mkdir(parents=True, exist_ok=True)
        cfg_eps = [r for r in episodes if r["config"] == cfg]
        write_episodes(cdir / "config_all_episodes.csv", cfg_eps)
        _write_table(cdir / "config_by_map.csv", CONFIG_AGG_COLS,
                     [v for (c, w), v in cw.items() if c == cfg],
                     sort_key=lambda a: a["world"])

        # Per-agent rollups (<config>/<agent>/)
        agents = sorted({a for (c, ag, w) in aw.keys() for a in [ag] if c == cfg})
        for ag in agents:
            adir = cdir / ag
            adir.mkdir(parents=True, exist_ok=True)
            ag_eps = [r for r in cfg_eps if r["agent"] == ag]
            write_episodes(adir / "all_episodes.csv", ag_eps)
            _write_table(adir / "by_map.csv", AGENT_AGG_COLS,
                         [v for (c, a2, w), v in aw.items()
                          if c == cfg and a2 == ag],
                         sort_key=lambda a: a["world"])

    print(f"[aggregate] {len(episodes)} episodes | "
          f"{len(aw)} (config,agent,world) | {len(cw)} (config,world) | "
          f"{len(configs)} configs")
    print(f"[aggregate] global  -> {results_dir}/(all_episodes.csv, aggregate.csv, "
          f"config_aggregate.csv, ranking.csv, report.md)")
    print(f"[aggregate] config  -> <config>/(config_all_episodes.csv, config_by_map.csv)")
    print(f"[aggregate] agent   -> <config>/<agent>/(all_episodes.csv, by_map.csv)")
    print("\nCombined championship (config level):")
    table = champs["Combined"]
    for pos, cfg in enumerate(sorted(table.keys(),
                                     key=lambda c: (-table[c]["points"], -table[c]["wins"]))):
        fl = table[cfg]["mean_fastest_lap_s"]
        print(f"  {pos+1}. {cfg:24s} {table[cfg]['points']:5.0f} pts  "
              f"wins={table[cfg]['wins']}  "
              f"mean_fastest_lap={'n/a' if math.isnan(fl) else f'{fl:.2f}s'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

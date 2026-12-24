"""Forecast 2027-2029 for every team from many independent simulations.

Each rollout starts from the league as it stood after the real 2025 season and
plays 2026 first. 2026 is a bridge: it is simulated, not real, and not reported.

Usage (from the repo root, after train.py and fit_event_models.py):
    python src/sim/run_forecast_3yr.py [--n-sims 1000] [--workers 7]

Writes data/processed/phase4b_forecast_3yr.json and
reports/phase4b/forecast_3yr_summary.csv. Fields ending in ``_pct`` are shares
from 0 to 1. Points are per game.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.sim import monte_carlo as mc

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "processed" / "phase4b_forecast_3yr.json"
SUMMARY = ROOT / "reports" / "phase4b" / "forecast_3yr_summary.csv"
SEASONS = (2027, 2028, 2029)
BASE_SEED = 20270
CHANCES = {"division_win_pct": "division", "playoff_pct": "playoffs",
           "conf_champ_pct": "conference", "super_bowl_pct": "title"}
AVERAGES = {"avg_points_for": "points_for", "avg_points_against": "points_against",
            "avg_roster_age": "roster_age", "avg_starting_qb_age": "qb_age",
            "avg_active_strength": "active_strength", "avg_qb_value": "qb_value",
            "avg_lineup_value": "lineup_value"}


def aggregate(rollouts, snapshot) -> dict:
    """season -> team -> the figures described above."""
    seasons, teams, _ = mc.stack(rollouts, SEASONS[0])
    start = rollouts[0]["seasons"].index(SEASONS[0])
    starters = np.array([r["quarterbacks"][start:] for r in rollouts])
    now = pickle.loads(snapshot)[0].teams
    current = {code: mc.starting_quarterback(now[code]) for code in mc.TEAMS}
    out = {}
    for y, season in enumerate(seasons):
        out[str(season)] = {}
        for t, code in enumerate(mc.TEAMS):
            wins = teams["wins"][:, y, t]
            p10, p25, median, p75, p90 = np.percentile(wins, [10, 25, 50, 75, 90])
            out[str(season)][code] = {
                "wins": {"mean": float(wins.mean()), "std": float(wins.std()),
                         "p10": float(p10), "p25": float(p25), "median": float(median),
                         "p75": float(p75), "p90": float(p90)},
                **{name: float(teams[field][:, y, t].mean())
                   for name, field in {**CHANCES, **AVERAGES}.items()},
                "starting_qb_turnover_pct": float(
                    (starters[:, y, t] != starters[:, 0, t]).mean()),
                "new_qb_since_2025_pct": float(
                    (starters[:, y, t] != current[code].player_id).mean()),
            }
    quarterbacks = {code: {"name": p.name, "age_in_2025": p.age}
                    for code, p in current.items()}
    records = {code: {"wins": team.wins + 0.5 * team.ties,
                      "point_difference_per_game":
                          (team.points_for - team.points_against) / 17}
               for code, team in now.items()}
    return {"teams": out, "quarterbacks_2025": quarterbacks, "records_2025": records}


def forecast(n_sims, workers=None, base_seed=BASE_SEED, snapshot=None,
             progress=True) -> dict:
    snapshot = snapshot or mc.build_snapshot()
    rollouts, timing = mc.run_rollouts(
        snapshot, n_sims, SEASONS[-1], base_seed, workers, progress=progress)
    return {
        "seed_season": mc.SEED_SEASON,
        "note": "Seeded from final 2025 rosters and results. 2026 is simulated in "
                "every rollout and not reported.",
        "definitions": {
            "starting_qb_turnover_pct": "share of rollouts whose Week 1 starting "
                                        "quarterback differs from the same rollout's in 2027",
            "new_qb_since_2025_pct": "the same against the real 2025 starter",
            "avg_active_strength": "lineup value on game days; 1.0 is that season's "
                                   "league average with everyone healthy",
            "avg_qb_value": "how well the Week 1 quarterback really plays that year; "
                            "0 is an average regular, 1 a standard deviation better",
            "avg_lineup_value": "the same, averaged over the other four units"},
        "n_sims": n_sims, "base_seed": base_seed, "runtime": timing,
        "seasons": list(SEASONS), **aggregate(rollouts, snapshot)}


def flat_table(report) -> pd.DataFrame:
    rows = []
    for season, teams in report["teams"].items():
        for code, values in teams.items():
            wins = {f"wins_{k}": v for k, v in values["wins"].items()}
            rest = {k: v for k, v in values.items() if k != "wins"}
            rows.append({"season": int(season), "team": code, **wins, **rest})
    return pd.DataFrame(rows).round(4)


def print_contenders(report, count=10):
    teams = report["teams"]
    order = sorted(mc.TEAMS, key=lambda c: -teams["2027"][c]["super_bowl_pct"])
    print(f"\n{'':6s}" + "".join(f"{s + ' wins':>12s}{'title':>8s}" for s in teams))
    for code in order[:count]:
        print(f"{code:6s}" + "".join(
            f"{teams[s][code]['wins']['mean']:12.1f}"
            f"{teams[s][code]['super_bowl_pct']:8.1%}" for s in teams))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mc.add_arguments(parser, 1000, BASE_SEED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    args = parser.parse_args(argv)
    report = forecast(args.n_sims, args.workers, args.base_seed)
    for path in (args.output, args.summary):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    flat_table(report).to_csv(args.summary, index=False)
    print_contenders(report)
    print(f"-> {args.output}\n-> {args.summary}")


if __name__ == "__main__":
    main()

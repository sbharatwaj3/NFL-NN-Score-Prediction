"""Stress test: does the simulated league stay healthy for ten years?

Each rollout starts after the real 2025 season, plays 2026 as a bridge and then
2027-2036 without a break. The report follows the league year by year.

Usage (from the repo root, after train.py and fit_event_models.py):
    python src/sim/run_drift_10yr.py [--n-sims 100] [--workers 7]

Writes data/processed/phase4b_drift_10yr.json.
"""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.constants import SEASONS as REAL_SEASONS
from src.data.roster_strength import BACKFILLED_SEASON
from src.sim import monte_carlo as mc
from src.sim import seeder
from src.sim.backtest_2024_2025 import actual_season

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "processed" / "phase4b_drift_10yr.json"
FIRST, LAST = 2027, 2036
BASE_SEED = 20360  # not the forecast's, so the two are independent
MAX_PPG_DRIFT = 1.5
# Year 10 must stay inside these.
BOUNDS = {"ppg": (20.5, 25.5), "win_std": (2.0, 4.2), "player_age": (24.5, 28.5)}
REAL_STATS = ("ppg", "mov", "home_win_rate", "win_std")


def real_ranges() -> dict:
    """Lowest, mean and highest real season since 2015, on the same definitions.

    Age is that of Week 1 active rosters. 2015 is left out of it because its
    roster statuses were filled in later.
    """
    seasons = [actual_season(season) for season in REAL_SEASONS]
    values = {stat: [s[stat] for s in seasons] for stat in REAL_STATS}
    values["player_age"] = []
    for season in REAL_SEASONS:
        if season == BACKFILLED_SEASON:
            continue
        rows = seeder._candidates(season)
        born = pd.to_datetime(rows.loc[rows["status"].isin(["ACT", "INA"]),
                                       "birth_date"]).dropna()
        birthday_to_come = (born.dt.month * 100 + born.dt.day) > 901
        values["player_age"].append(
            float((season - born.dt.year - birthday_to_come).mean()))
    return {stat: {"low": float(min(v)), "mean": float(np.mean(v)),
                   "high": float(max(v))} for stat, v in values.items()}


def year_by_year(seasons, teams, league) -> list:
    rows = []
    for y, season in enumerate(seasons):
        wins = teams["wins"][:, y]
        rows.append({
            "year": y + 1, "season": season,
            **{name: float(values[:, y].mean()) for name, values in league.items()},
            **{f"{name}_p10_p90": np.percentile(league[name][:, y], [10, 90]).tolist()
               for name in ("ppg", "mov", "win_std", "player_age")},
            "most_wins": float(wins.max(axis=1).mean()),
            "fewest_wins": float(wins.min(axis=1).mean()),
            "unbeaten_or_winless_teams": float(
                ((wins == 17) | (wins == 0)).sum(axis=1).mean()),
            "distinct_champions": int((teams["title"][:, y].sum(axis=0) > 0).sum()),
        })
    return rows


def champions(teams) -> dict:
    titles = teams["title"].sum(axis=1)  # rollouts x teams
    return {
        "unique_per_run": float((titles > 0).sum(axis=1).mean()),
        "fewest_unique_in_a_run": int((titles > 0).sum(axis=1).min()),
        "most_titles_per_run": float(titles.max(axis=1).mean()),
        "most_titles_in_any_run": int(titles.max()),
        "teams_with_a_title": int((titles.sum(axis=0) > 0).sum()),
    }


def verdict(years) -> dict:
    first, last = years[0], years[-1]
    drift = last["ppg"] - first["ppg"]
    checks = {"ppg_drift": abs(drift) <= MAX_PPG_DRIFT}
    for name, (low, high) in BOUNDS.items():
        checks[name] = low <= last[name] <= high
    return {"ppg_drift": drift, "checks": checks, "passed": all(checks.values())}


def stress_test(n_sims, workers=None, base_seed=BASE_SEED, snapshot=None,
                progress=True) -> dict:
    snapshot = snapshot or mc.build_snapshot()
    rollouts, timing = mc.run_rollouts(
        snapshot, n_sims, LAST, base_seed, workers, final_offseason=True,
        progress=progress)
    seasons, teams, league = mc.stack(rollouts, FIRST)
    years = year_by_year(seasons, teams, league)
    return {
        "seed_season": mc.SEED_SEASON,
        "note": "Seeded from final 2025 rosters and results. 2026 is simulated in "
                "every rollout and not reported.",
        "n_sims": n_sims, "base_seed": base_seed, "runtime": timing,
        "years": years, "champions": champions(teams), "verdict": verdict(years),
        "real_2015_2025": real_ranges()}


def print_report(report):
    columns = (("ppg", "PPG", 7, 2), ("mov", "margin", 8, 2),
               ("home_win_rate", "home win", 10, 3), ("win_std", "win SD", 8, 2),
               ("player_age", "age", 7, 2), ("impact_rating", "impact", 8, 3),
               ("roster_size", "roster", 8, 1), ("retirements", "retired", 9, 0),
               ("draftees", "drafted", 9, 0))
    print(f"\n{'season':8s}" + "".join(f"{label:>{w}s}" for _, label, w, _ in columns))
    for row in report["years"]:
        print(f"{row['season']:<8d}" + "".join(
            f"{row[name]:{w}.{d}f}" for name, _, w, d in columns))
    print("\nReal 2015-2025 range: " + ", ".join(
        f"{name} {r['low']:.2f}-{r['high']:.2f}"
        for name, r in report["real_2015_2025"].items()))
    c = report["champions"]
    print(f"Champions per run: {c['unique_per_run']:.1f} different teams; the most "
          f"successful wins {c['most_titles_per_run']:.1f} (record {c['most_titles_in_any_run']})")
    v = report["verdict"]
    print(f"PPG drift, year 1 to 10: {v['ppg_drift']:+.2f}. Checks: " + ", ".join(
        f"{name} {'ok' if ok else 'FAILED'}" for name, ok in v["checks"].items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mc.add_arguments(parser, 100, BASE_SEED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    report = stress_test(args.n_sims, args.workers, args.base_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print_report(report)
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()

"""Monte Carlo backtest on 2024 and 2025, seasons that nothing was fitted on.

Each run starts from the real Week 1 rosters and schedule with everything known
before that season, and plays it out with the locked GRU and the event engine
fitted through 2023. Run once, after every setting is final.

Usage (from the repo root, after train.py and calibrate_injuries.py):
    python src/sim/backtest_2024_2025.py [--sims 200] [--workers 10]

Writes data/processed/phase4a_backtest.json.
"""

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.constants import TEAM_MAP
from src.sim import seeder
from src.sim.development import PlayerDevelopment
from src.sim.engine import SeasonSimulator
from src.sim.event_engine import PARAMS_PATH, EmpiricalEventEngine
from src.sim.models import DIVISIONS

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "processed" / "phase4a_backtest.json"
SEASONS = (2024, 2025)
TEAMS = sorted(DIVISIONS)
LEAGUE_STATS = ("ppg", "mov", "home_win_rate", "win_std")
PLAYOFF_BINS = np.linspace(0, 1, 6)


def season_record(regular, playoffs) -> dict:
    """What one season came to. Games are (home, away, home points, away points)."""
    wins = dict.fromkeys(TEAMS, 0.0)
    for home, away, scored, allowed in regular:
        wins[home] += (scored > allowed) + 0.5 * (scored == allowed)
        wins[away] += (scored < allowed) + 0.5 * (scored == allowed)
    points = np.array([game[2:] for game in regular], float)
    margin = points[:, 0] - points[:, 1]
    home, away, scored, allowed = playoffs[-1]  # the Super Bowl
    return {
        "wins": wins,
        "playoffs": sorted({team for game in playoffs for team in game[:2]}),
        "finalists": [home, away], "champion": home if scored > allowed else away,
        "ppg": float(points.mean()), "mov": float(np.abs(margin).mean()),
        "home_win_rate": float((margin > 0).mean() + 0.5 * (margin == 0).mean()),
        "win_std": float(np.std(list(wins.values()))),
    }


def actual_season(season) -> dict:
    games = pd.read_parquet(seeder.RAW / "schedules.parquet")
    games = games[(games["season"] == season) & games["home_score"].notna()]
    games = games.sort_values(["week", "gameday"])
    for side in ("home_team", "away_team"):
        games[side] = games[side].replace(TEAM_MAP)
    columns = ["home_team", "away_team", "home_score", "away_score"]
    regular = games["game_type"] == "REG"
    return season_record(
        list(games.loc[regular, columns].itertuples(index=False, name=None)),
        list(games.loc[~regular, columns].itertuples(index=False, name=None)))


# -------------------------------------------------------------- simulation

@lru_cache(maxsize=None)
def _opening_league(season):
    league = seeder.seed_league(season)
    seeder._read.cache_clear()  # the play-by-play table is large; free it
    return league


def _simulate(job) -> dict:
    import torch

    from src.sim.gru_predictor import GRUScorePredictor
    torch.set_num_threads(1)  # one process per core already
    season, run, base_seed, params = job
    league = copy.deepcopy(_opening_league(season))
    sim = SeasonSimulator(
        league, np.random.default_rng([base_seed, season, run]),
        events=EmpiricalEventEngine(params), predictor=GRUScorePredictor(
            league=league, fast=True), development=PlayerDevelopment.from_file())
    games = sim.simulate_season().games
    rows = [[(g.home_team, g.away_team, g.home_score, g.away_score)
             for g in games if g.is_playoff == playoff] for playoff in (False, True)]
    return season_record(*rows)


def simulate_seasons(seasons, n_sims, base_seed=0, workers=10) -> dict:
    """season -> list of ``n_sims`` records. The seed of a run is its own, so the
    result does not depend on ``workers``."""
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    jobs = [(season, run, base_seed, params)
            for season in seasons for run in range(n_sims)]
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        records = pool.map(_simulate, jobs, chunksize=max(1, n_sims // 40))
    return {season: records[n * n_sims:(n + 1) * n_sims]
            for n, season in enumerate(seasons)}


# ----------------------------------------------------------------- scoring

def score_season(runs, actual) -> dict:
    """Compare one season's simulated distribution with what happened."""
    teams = {}
    inside_own = {50: [], 90: []}
    for team in TEAMS:
        wins = np.array([run["wins"][team] for run in runs])
        low90, low50, high50, high90 = np.percentile(wins, [5, 25, 75, 95])
        real = actual["wins"][team]
        inside_own[50].append(np.mean((wins >= low50) & (wins <= high50)))
        inside_own[90].append(np.mean((wins >= low90) & (wins <= high90)))
        teams[team] = {
            "actual": float(real), "mean": float(wins.mean()),
            "p5": float(low90), "p25": float(low50),
            "p75": float(high50), "p95": float(high90),
            "in_50": bool(low50 <= real <= high50),
            "in_90": bool(low90 <= real <= high90),
            "playoff_chance": float(np.mean([team in r["playoffs"] for r in runs])),
            "final_chance": float(np.mean([team in r["finalists"] for r in runs])),
            "title_chance": float(np.mean([r["champion"] == team for r in runs])),
            "made_playoffs": team in actual["playoffs"],
        }
    league = {}
    for stat in LEAGUE_STATS:
        values = np.array([run[stat] for run in runs])
        league[stat] = {
            "simulated": float(values.mean()), "actual": actual[stat],
            "p5": float(np.percentile(values, 5)),
            "p95": float(np.percentile(values, 95))}
    return {
        "league": league, "teams": teams, **team_scores(list(teams.values())),
        # Whole-number win totals land on the interval's ends, so even a perfect
        # simulator covers more than 50% and 90%.
        "expected_coverage_50": float(np.mean(inside_own[50])),
        "expected_coverage_90": float(np.mean(inside_own[90])),
        "champion": actual["champion"],
        "finalists": [{"team": team, **{k: teams[team][k] for k in (
            "playoff_chance", "final_chance", "title_chance")}}
            for team in actual["finalists"]],
    }


def team_scores(teams) -> dict:
    """Win-total and playoff figures over a list of team-seasons."""
    actual, mean, chance, made = (
        np.array([t[key] for t in teams], float)
        for key in ("actual", "mean", "playoff_chance", "made_playoffs"))
    band = np.clip(np.digitize(chance, PLAYOFF_BINS) - 1, 0, len(PLAYOFF_BINS) - 2)
    return {
        "coverage_50": float(np.mean([t["in_50"] for t in teams])),
        "coverage_90": float(np.mean([t["in_90"] for t in teams])),
        "win_mae": float(np.abs(actual - mean).mean()),
        "win_mae_constant_guess": float(np.abs(actual - 8.5).mean()),
        "win_correlation": float(np.corrcoef(actual, mean)[0, 1]),
        "playoff_brier": float(np.mean((chance - made) ** 2)),
        "playoff_brier_constant_guess": float(np.mean((14 / 32 - made) ** 2)),
        "playoff_bins": [
            {"from": float(PLAYOFF_BINS[b]), "to": float(PLAYOFF_BINS[b + 1]),
             "teams": int((band == b).sum()),
             "predicted": float(chance[band == b].mean()),
             "observed": float(made[band == b].mean())}
            for b in range(len(PLAYOFF_BINS) - 1) if (band == b).any()],
    }


def print_report(report):
    print(f"\n{'':28}" + "".join(f"{s + ' sim':>16}{'actual':>9}"
                                 for s in report["seasons"]))
    for stat in LEAGUE_STATS:
        cells = [out["league"][stat] for out in report["seasons"].values()]
        print(f"{stat:28}" + "".join(
            f"{c['simulated']:>16.3f}{c['actual']:>9.3f}" for c in cells))
    columns = {**report["seasons"], "both": report["pooled"]}
    print(f"\n{'':28}" + "".join(f"{name:>9}" for name in columns))
    for key in ("coverage_50", "coverage_90", "expected_coverage_50",
                "expected_coverage_90", "win_mae", "win_mae_constant_guess",
                "win_correlation", "playoff_brier", "playoff_brier_constant_guess"):
        print(f"{key:28}" + "".join(f"{out[key]:9.3f}" for out in columns.values()))
    for season, out in report["seasons"].items():
        gaps = sorted(out["teams"].items(), key=lambda t: t[1]["actual"] - t[1]["mean"])
        for name, rows in (("below", gaps[:5]), ("above", gaps[:-6:-1])):
            print(f"{season} furthest {name}: " + ", ".join(
                f"{t} {v['actual']:g} (sim {v['mean']:.1f})" for t, v in rows))
        print(f"{season} champion {out['champion']}; " + ", ".join(
            f"{f['team']}: playoffs {f['playoff_chance']:.0%}, final "
            f"{f['final_chance']:.0%}, title {f['title_chance']:.1%}"
            for f in out["finalists"]))
    print("playoff bins (predicted / observed / teams): " + "  ".join(
        f"{b['predicted']:.2f}/{b['observed']:.2f}/{b['teams']}"
        for b in report["pooled"]["playoff_bins"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seasons", type=int, nargs="+", default=list(SEASONS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    fitted = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))["through_season"]
    if fitted >= min(args.seasons) and args.output == OUTPUT:
        parser.error(f"event_params.json was fitted through {fitted}")

    started = time.perf_counter()
    runs = simulate_seasons(args.seasons, args.sims, args.seed, args.workers)
    seconds = time.perf_counter() - started
    seasons = {str(s): score_season(runs[s], actual_season(s)) for s in args.seasons}
    pooled = team_scores([t for out in seasons.values() for t in out["teams"].values()])
    for key in ("expected_coverage_50", "expected_coverage_90"):
        pooled[key] = float(np.mean([out[key] for out in seasons.values()]))
    report = {
        "sims_per_season": args.sims, "base_seed": args.seed,
        "events_fitted_through": fitted, "seasons": seasons, "pooled": pooled,
        "runtime": {"seconds": seconds, "workers": args.workers,
                    "seconds_per_100_seasons":
                        100 * seconds / (args.sims * len(args.seasons))}}
    print_report(report)
    print(f"{seconds:.0f} s, {report['runtime']['seconds_per_100_seasons']:.1f} s per "
          f"100 seasons with {args.workers} workers")
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()

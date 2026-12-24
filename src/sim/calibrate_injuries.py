"""Compare simulated injuries with real 2016-2023 seasons, on the same definitions.

A player counts as hurt when he is on a reserve list, ruled Out or Doubtful, or
Questionable and then not used. Two groups are kept apart:

* ``in_season``        he was on the 53-man roster at some point that season.
* ``opening_reserve``  he was already on reserve in Week 1. Only those the seeder
                       puts on its 53 count; the rest never existed for it.

2015 is left out: its roster statuses were filled in later (see
roster_strength.py). Nothing after 2023 is read, so 2024-2025 stays unseen.

Usage (from the repo root, after fit_event_models.py):
    python src/sim/calibrate_injuries.py [--offset-check]

Writes data/processed/phase4a_injuries.json. ``--offset-check`` also plays three
10-year GRU runs with and without the scoring anchor.
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.constants import TEAM_MAP
from src.data.roster_strength import OUTPUT as ROSTER_STRENGTH, START_DECAY, team_games
from src.sim.development import PlayerDevelopment
from src.sim.engine import SeasonSimulator
from src.sim.event_engine import PARAMS_PATH, EmpiricalEventEngine
from src.sim.fit_event_models import load_raw, mark_injured, snaps_with_ids
from src.sim.predictor import BaselineScorePredictor
from src.sim.seeder import seed_league

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "processed" / "phase4a_injuries.json"
BEFORE = ROOT / "data" / "benchmarks" / "phase4a_injuries_before.json"
SEASONS = range(2016, 2024)
GAMES = 17  # everything is per 17-game season, though 2016-2020 had 16
TEAM_GAMES = 32 * GAMES
WORKERS = 10
ROWS = {
    "in_season_per_week": "In-season injured per team-week",
    "opening_reserve_per_week": "Week 1 reserve still out per team-week",
    "out_ir_per_week": "Out/IR players per team-week",
    "man_games_per_team": "Player-games missed per team-season",
    "qb_games_missed": "Starting QB games missed, league-wide",
    "off_available": "Offensive lineup available",
    "def_available": "Defensive lineup available",
    "off_missing": "Offensive lineup missing (1 - available)",
    "def_missing": "Defensive lineup missing (1 - available)",
}


def summarise(in_season, opening, qb, off_missing, def_missing) -> dict:
    """The benchmark table from per-team-game averages."""
    return {
        "in_season_per_week": in_season,
        "opening_reserve_per_week": opening,
        "out_ir_per_week": in_season + opening,
        "man_games_per_team": GAMES * (in_season + opening),
        "qb_games_missed": TEAM_GAMES * qb,
        "off_available": 1 - off_missing, "def_available": 1 - def_missing,
        "off_missing": off_missing, "def_missing": def_missing,
    }


# ------------------------------------------------------------------- real

def starter_games_missed(games, hurt) -> pd.Series:
    """Per season, games a team's usual starting quarterback missed hurt.

    ``hurt`` holds (season, week, gsis_id). A spell starts when the usual starter
    is hurt and lasts until he is not, even once his backup is established.
    """
    missed, last_usual = {}, {}
    for (season, team), played in games.sort_values("week").groupby(["season", "team"]):
        starts, injured, count = {}, None, 0
        for game in played.itertuples(index=False):
            usual = max(starts, key=starts.get) if starts else last_usual.get(team)
            if injured and (season, game.week, injured) not in hurt:
                injured = None
            if not injured and usual != game.qb_id and (
                    season, game.week, usual) in hurt:
                injured = usual
            count += injured is not None
            starts = {q: s * START_DECAY for q, s in starts.items()}
            starts[game.qb_id] = starts.get(game.qb_id, 0) + 1
        last_usual[team] = max(starts, key=starts.get)
        missed[season] = missed.get(season, 0) + count
    return pd.Series(missed)


def real_benchmarks(seasons=SEASONS) -> dict:
    tables = load_raw(through=max(seasons))
    schedules = tables["schedules"]
    schedules = schedules[schedules["game_type"] == "REG"].assign(
        home_team=lambda d: d["home_team"].replace(TEAM_MAP),
        away_team=lambda d: d["away_team"].replace(TEAM_MAP))
    games = team_games(schedules)
    snaps = snaps_with_ids(tables["snap_counts"], tables["rosters_weekly"])
    rows = mark_injured(tables["rosters_weekly"], tables["injuries"], snaps)
    # Roster rows also exist for bye weeks, when no game can be missed.
    rows = rows.merge(games[["season", "week", "team"]], on=["season", "week", "team"])
    qb = starter_games_missed(games, set(
        rows.loc[rows["hurt"], ["season", "week", "gsis_id"]].itertuples(
            index=False, name=None)))

    rows = rows[rows["season"].isin(seasons)].sort_values("week")
    seen = rows.groupby(["season", "team", "gsis_id"])["on_53"].cummax()
    kept = {(season, p.player_id) for season in seasons
            for t in seed_league(season, h2h=False).teams.values()
            for p in t.roster if not p.available}
    opening = ~seen & np.array([k in kept for k in zip(rows["season"], rows["gsis_id"])])
    games = games[games["season"].isin(seasons)]
    strength = pd.read_parquet(ROSTER_STRENGTH).merge(games[["game_id", "team"]])
    return summarise(
        (rows["hurt"] & seen).sum() / len(games),
        (rows["hurt"] & opening).sum() / len(games),
        qb[qb.index.isin(seasons)].sum() / len(games),
        strength["off_missing"].mean(), strength["def_missing"].mean())


# -------------------------------------------------------------- simulated

class InjuryRecorder(BaselineScorePredictor):
    """Notes who is unavailable at each regular-season kickoff."""

    def __init__(self, league):
        self.rows = []
        self.opening = {p.player_id for t in league.teams.values()
                        for p in t.roster if not p.available}

    def predict_game(self, home, away, context, rng):
        if not context["is_playoff"]:
            for team in (home, away):
                self._record(team)
        return super().predict_game(home, away, context, rng)

    def _record(self, team):
        self.opening -= {p.player_id for p in team.roster if p.available}
        out = [p.player_id for p in team.roster if not p.available]
        opening = sum(player in self.opening for player in out)
        starter = min((p for p in team.roster if p.group == "QB"),
                      key=lambda p: (-p.impact_rating, p.player_id))
        self.rows.append((
            len(out) - opening, opening, not starter.available,
            team.lineup_missing("offense"), team.lineup_missing("defense")))


def _simulate(job):
    start, seed, seasons, params = job
    league = seed_league(start, h2h=False)
    recorder = InjuryRecorder(league)
    sim = SeasonSimulator(league, np.random.default_rng([start, seed]),
                          events=EmpiricalEventEngine(params), predictor=recorder)
    sim.simulate(seasons)
    return recorder.rows


def simulated_benchmarks(params, starts=SEASONS, runs=5, seasons=1,
                         workers=WORKERS) -> dict:
    """The same table from ``runs`` simulations of each opening roster."""
    jobs = [(start, seed, seasons, params) for start in starts for seed in range(runs)]
    if workers == 1:
        rows = [_simulate(job) for job in jobs]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            rows = pool.map(_simulate, jobs, chunksize=1)
    return summarise(*np.vstack(rows).astype(float).mean(axis=0).tolist())


# --------------------------------------------------------- scoring offset

def _long_run(job):
    import torch

    from src.sim.gru_predictor import GRUScorePredictor
    torch.set_num_threads(1)
    seed, anchor, params = job
    league = seed_league(max(SEASONS))
    predictor = GRUScorePredictor(league=league, scoring_anchor=anchor)
    sim = SeasonSimulator(league, np.random.default_rng(seed),
                          events=EmpiricalEventEngine(params), predictor=predictor,
                          development=PlayerDevelopment.from_file())
    return [float(np.mean([(g.home_score, g.away_score) for g in r.games
                           if not g.is_playoff])) for r in sim.simulate(10)]


def offset_check(params) -> dict:
    """League points per team per game, by season, with and without the anchor."""
    jobs = [(seed, anchor, params) for anchor in (False, True) for seed in range(3)]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        runs = pool.map(_long_run, jobs, chunksize=1)
    return {"without_anchor": runs[:3], "with_anchor": runs[3:]}


# ------------------------------------------------------------------ report

def print_table(columns: dict):
    print(f"{'':42}" + "".join(f"{name:>18}" for name in columns))
    real = columns["Real 2016-2023"]
    for key, label in ROWS.items():
        cells = []
        for table in columns.values():
            gap = "" if table is real else f" ({table[key] / real[key] - 1:+.0%})"
            cells.append(f"{f'{table[key]:.3f}' if real[key] < 1 else f'{table[key]:.1f}'}{gap}")
        print(f"{label:42}" + "".join(f"{cell:>18}" for cell in cells))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=PARAMS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--offset-check", action="store_true")
    args = parser.parse_args(argv)
    params = json.loads(args.params.read_text(encoding="utf-8"))
    if args.output == OUTPUT and params["through_season"] > max(SEASONS):
        parser.error(f"{args.params} was fitted through {params['through_season']}; "
                     "rerun fit_event_models.py")

    report = {"real": real_benchmarks(), "simulated": simulated_benchmarks(params),
              "simulated_ten_years": simulated_benchmarks(
                  params, starts=[max(SEASONS)], runs=4, seasons=10)}
    columns = {"Real 2016-2023": report["real"]}
    if BEFORE.exists():
        report["before"] = json.loads(BEFORE.read_text(encoding="utf-8"))
        columns["Before"] = report["before"]["simulated"]
    columns |= {"Simulated": report["simulated"],
                "10-year runs": report["simulated_ten_years"]}
    print_table(columns)
    if args.offset_check:
        report["offset"] = offset_check(params)
        for name, runs in report["offset"].items():
            print(f"{name}: {np.mean(runs):.2f} points per team, by year "
                  f"{np.round(np.mean(runs, axis=0), 1).tolist()}")
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()

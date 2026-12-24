"""Run many independent multi-year simulations in parallel.

    snapshot = build_snapshot()                       # the league after 2025
    rollouts, timing = run_rollouts(snapshot, n_sims=100, last_season=2029)

Every rollout starts from the same finished season, plays each following season
day by day and returns plain numbers. Rollout number ``i`` always draws from
``SeedSequence(base_seed, spawn_key=(i,))``, the ``i``-th child that
``SeedSequence(base_seed).spawn`` gives, so its result depends on neither the
number of workers nor the number of rollouts.

Runs are headless: events are counted, not kept, so memory stays flat.
"""

import json
import os
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from src.sim import seeder
from src.sim.backtest_2024_2025 import season_record
from src.sim.development import PlayerDevelopment
from src.sim.engine import SeasonSimulator
from src.sim.event_engine import PARAMS_PATH, EmpiricalEventEngine
from src.sim.gru_predictor import GRUScorePredictor
from src.sim.models import DIVISIONS

SEED_SEASON = 2025  # the last finished season in data/raw/
TEAMS = sorted(DIVISIONS)
INDEX = {team: n for n, team in enumerate(TEAMS)}
# One number per team and season.
TEAM_FIELDS = ("wins", "division", "playoffs", "conference", "title", "points_for",
               "points_against", "roster_age", "qb_age", "active_strength",
               "qb_value", "lineup_value")
# One number per season.
LEAGUE_FIELDS = ("ppg", "mov", "home_win_rate", "win_std", "player_age",
                 "impact_rating", "roster_size", "roster_size_end", "retirements",
                 "draftees", "trades")
# Each worker is one process per core already.
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


class CountingLog(list):
    """Stands in for ``league.event_log``: counts events by type, keeps none."""

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def extend(self, events):
        self.counts.update(event.event_type for event in events)

    def append(self, event):
        self.extend([event])


class HeadlessSimulator(SeasonSimulator):
    """Also averages each team's lineup strength over the games it plays."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.strength = {team: [] for team in TEAMS}

    def _play_game(self, game):
        if not game.is_playoff:
            for code in (game.home_team, game.away_team):
                strength = self.league.teams[code].get_active_strength()
                self.strength[code].append(
                    (strength["offense"] + strength["defense"]) / 2)
        super()._play_game(game)


def starting_quarterback(team):
    """The top quarterback on the depth chart, hurt or not."""
    return min((p for p in team.roster if p.group == "QB"),
               key=lambda p: (-p.impact_rating, p.player_id))


def division_winners(playoffs) -> set:
    """From (home, away, ...) playoff games in playing order.

    The first round has three games per conference. Its hosts won their divisions,
    and so did the top seeds, who only appear later.
    """
    first = playoffs[:6]
    away = {game[1] for game in first}
    return {team for game in playoffs for team in game[:2]} - away


def build_snapshot(season=SEED_SEASON) -> bytes:
    """The league after ``season`` and the locked model, ready to copy."""
    league = seeder.seed_finished_season(season)
    seeder._read.cache_clear()  # the play-by-play table is large
    predictor = GRUScorePredictor(fast=True)
    predictor.seed_history(league, before=season + 1)
    return pickle.dumps((league, predictor), protocol=pickle.HIGHEST_PROTOCOL)


def simulate_rollout(snapshot, params, seed, last_season, final_offseason=False) -> dict:
    """One continuous simulation up to ``last_season``.

    Returns ``seasons``, ``teams`` (season x team x TEAM_FIELDS), ``league``
    (season x LEAGUE_FIELDS) and ``quarterbacks`` (season x team: player IDs).
    Retirements, trades and draftees of a season include the offseason after it, so
    without ``final_offseason`` the last season's are incomplete.
    """
    league, predictor = pickle.loads(snapshot)
    log = league.event_log = CountingLog()
    rng = np.random.default_rng(seed)
    sim = HeadlessSimulator(league, rng, events=EmpiricalEventEngine(params),
                            predictor=predictor,
                            development=PlayerDevelopment.from_file())
    sim.run_offseason()  # out of the real season, into the first simulated one
    seasons = list(range(league.season, last_season + 1))
    teams = np.zeros((len(seasons), len(TEAMS), len(TEAM_FIELDS)))
    leagues = np.zeros((len(seasons), len(LEAGUE_FIELDS)))
    quarterbacks = []
    for n, season in enumerate(seasons):
        log.counts.clear()
        sim.strength = {team: [] for team in TEAMS}
        rosters = [league.teams[code].roster for code in TEAMS]
        starters = [starting_quarterback(league.teams[code]) for code in TEAMS]
        quarterbacks.append([p.player_id for p in starters])
        sim._draw_buckets()  # so that the opening outlooks are this season's
        lineups = [league.teams[code].lineup_values() for code in TEAMS]
        everyone = [p for roster in rosters for p in roster]
        opening = {
            "player_age": np.mean([p.age for p in everyone]),
            "impact_rating": np.mean([p.impact_rating for p in everyone]),
            "roster_size": len(everyone) / len(TEAMS)}
        ages = [np.mean([p.age for p in roster]) for roster in rosters]
        qb_ages = [p.age for p in starters]

        games = sim.simulate_season().games
        regular, playoffs = (
            [(g.home_team, g.away_team, g.home_score, g.away_score)
             for g in games if g.is_playoff == wanted] for wanted in (False, True))
        record = season_record(regular, playoffs)
        size = np.mean([len(league.teams[code].roster) for code in TEAMS])
        winners = division_winners(playoffs)
        for code in TEAMS:
            team = league.teams[code]
            played = team.wins + team.losses + team.ties
            teams[n, INDEX[code]] = (
                record["wins"][code], code in winners, code in record["playoffs"],
                code in record["finalists"], code == record["champion"],
                team.points_for / played, team.points_against / played,
                ages[INDEX[code]], qb_ages[INDEX[code]],
                np.mean(sim.strength[code]),
                lineups[INDEX[code]]["qb_value"],
                np.mean([v for k, v in lineups[INDEX[code]].items() if k != "qb_value"]))
        if season < last_season or final_offseason:
            sim.run_offseason()
        values = {**opening, **record, "roster_size_end": size,
                  "retirements": log.counts["RETIREMENT"],
                  "draftees": log.counts["DRAFT"], "trades": log.counts["TRADE"]}
        leagues[n] = [values[name] for name in LEAGUE_FIELDS]
    if not (np.isfinite(teams).all() and np.isfinite(leagues).all()):
        raise ValueError("a rollout produced a missing or infinite value")
    return {"seasons": seasons, "teams": teams, "league": leagues,
            "quarterbacks": quarterbacks}


# ---------------------------------------------------------------- parallel runs

_shared = {}


def _start_worker(snapshot, params):
    import torch
    torch.set_num_threads(1)
    _shared.update(snapshot=snapshot, params=params)


def _run(job):
    rollout, base_seed, last_season, final_offseason = job
    seed = np.random.SeedSequence(base_seed, spawn_key=(rollout,))
    return rollout, simulate_rollout(_shared["snapshot"], _shared["params"], seed,
                                     last_season, final_offseason)


def _finished(jobs, workers, snapshot, params):
    """Yield results as they come in."""
    if workers == 1:  # in this process, so a debugger works
        _start_worker(snapshot, params)
        yield from map(_run, jobs)
        return
    saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, "1"))  # read as workers start
    pool = ProcessPoolExecutor(workers, initializer=_start_worker,
                               initargs=(snapshot, params))
    try:
        futures = {pool.submit(_run, job) for job in jobs}
        for future in as_completed(futures):
            yield future.result()
            futures.discard(future)
    finally:
        pool.shutdown(cancel_futures=True)
        for name, value in saved.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})


def _progress(done, total, started, last):
    """A live bar in a terminal, a line every 5% in a log file."""
    live = sys.stdout.isatty()
    step = max(1, total // 20)
    if not live and done != total and done // step == last:
        return last
    elapsed = time.perf_counter() - started
    left = elapsed / done * (total - done)
    bar = "#" * (30 * done // total)
    print(f"{chr(13) if live else ''}[{bar:30s}] {done}/{total} rollouts, "
          f"{elapsed / 60:.1f} min gone, {left / 60:.1f} min left",
          end="\n" if done == total or not live else "", flush=True)
    return done // step


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def run_rollouts(snapshot, n_sims, last_season, base_seed=0, workers=None,
                 final_offseason=False, progress=True):
    """Return (rollouts in ID order, timing)."""
    workers = min(workers or default_workers(), n_sims)
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    jobs = [(i, base_seed, last_season, final_offseason) for i in range(n_sims)]
    results, last = [None] * n_sims, -1
    started = time.perf_counter()
    for done, (rollout, result) in enumerate(
            _finished(jobs, workers, snapshot, params), start=1):
        results[rollout] = result
        if progress:
            last = _progress(done, n_sims, started, last)
    seconds = time.perf_counter() - started
    seasons = n_sims * len(results[0]["seasons"])
    timing = {"seconds": seconds, "workers": workers, "seasons_simulated": seasons,
              "seconds_per_100_seasons": 100 * seconds / seasons}
    if progress:
        print(f"{seasons:,} seasons in {seconds / 60:.1f} min with {workers} workers: "
              f"{timing['seconds_per_100_seasons']:.1f} s per 100 seasons")
    return results, timing


def stack(rollouts, first_season):
    """(seasons, teams[field], league[field]) from ``first_season`` on.

    Team arrays are (rollouts, seasons, teams), league arrays (rollouts, seasons).
    """
    seasons = rollouts[0]["seasons"]
    start = seasons.index(first_season)
    teams = np.stack([r["teams"][start:] for r in rollouts])
    league = np.stack([r["league"][start:] for r in rollouts])
    return (seasons[start:],
            {name: teams[..., n] for n, name in enumerate(TEAM_FIELDS)},
            {name: league[..., n] for n, name in enumerate(LEAGUE_FIELDS)})


def add_arguments(parser, n_sims, base_seed):
    parser.add_argument("--n-sims", type=int, default=n_sims)
    parser.add_argument("--workers", type=int, default=default_workers(),
                        help="processes; 1 runs in this process for debugging")
    parser.add_argument("--base-seed", type=int, default=base_seed)

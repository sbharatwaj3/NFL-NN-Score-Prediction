"""Sync Point 2: the data-fitted engine inside the season simulator.

Needs the Phase 1 files and data/processed/event_params.json.
"""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.sim import fit_event_models as fm
from src.sim.engine import SeasonSimulator
from src.sim.event_engine import EmpiricalEventEngine
from src.sim.models import ROSTER_MINIMUMS, ROSTER_SIZE, Game
from src.sim.predictor import BaselineScorePredictor
from src.sim.seeder import seed_league

ROOT = Path(__file__).resolve().parents[1]
START = 2025


def football_week(day_index: int) -> int:
    """Weeks running Tuesday to Monday, so a Monday game ends its week."""
    return (day_index - 2) // 7


def play(seed, seasons=3):
    """Simulate, checking availability at every game and rosters every year."""
    league = seed_league(START)
    must_miss: dict = {}  # player_id -> football weeks he has to sit out
    seeded_out = {p.player_id for t in league.teams.values()
                  for p in t.roster if not p.available}
    games_checked = Counter()

    injure = league.injure

    def recording_injure(team, player, weeks):
        first = football_week(league.day_index) + (league.activity == "game")
        must_miss.setdefault(player.player_id, set()).update(
            range(first, first + weeks))
        return injure(team, player, weeks)

    league.injure = recording_injure

    class Checker(BaselineScorePredictor):
        def predict_game(self, home, away, context, rng):
            week = football_week(league.day_index)
            for team in (home, away):
                for player in team.roster:
                    if player.player_id in seeded_out:
                        continue
                    out = week in must_miss.get(player.player_id, ())
                    assert player.available != out, (player.name, week)
                    games_checked["out" if out else "available"] += 1
            return super().predict_game(home, away, context, rng)

    sim = SeasonSimulator(league, np.random.default_rng(seed),
                          events=EmpiricalEventEngine.from_file(),
                          predictor=Checker())
    results = []
    for _ in range(seasons):
        result = sim.simulate_season()
        regular = [g for g in result.games if not g.is_playoff]
        played = Counter(t for g in regular for t in (g.home_team, g.away_team))
        assert len(played) == 32 and set(played.values()) == {17}
        assert max(g.week for g in regular) == 18 and result.champion
        results.append(result)

        sim.run_offseason()
        must_miss.clear()  # everyone starts the new season healthy
        seeded_out.clear()
        ids = [p.player_id for p in league.free_agents]
        for team in league.teams.values():
            assert len(team.roster) == ROSTER_SIZE
            groups = Counter(p.group for p in team.roster)
            assert all(groups[g] >= n for g, n in ROSTER_MINIMUMS.items())
            ids += [p.player_id for p in team.roster]
        assert len(ids) == len(set(ids))
    return league, results, games_checked


def snapshot(league, results):
    return json.dumps({
        "events": [e.to_dict() for e in league.event_log],
        "champions": [r.champion for r in results],
        "standings": [sorted(r.standings.items()) for r in results],
    })


@pytest.fixture(scope="module")
def run():
    return play(42)


def test_three_seasons_sit_injured_players_for_exactly_as_long_as_rolled(run):
    league, results, games_checked = run
    assert league.season == START + 3
    assert games_checked["out"] > 3000 and games_checked["available"] > 50000


def test_every_kind_of_event_is_logged_and_volumes_are_realistic(run):
    events = run[0].event_log
    per_season = Counter((e.season, e.event_type) for e in events)
    costly = Counter(e.season for e in events if e.event_type == "INJURY"
                     and e.payload["weeks"] > 0 and e.week <= 19)
    for season in range(START, START + 3):
        # Real 2021-2025 seasons averaged about 900 injuries costing a game.
        assert 600 < costly[season] < 1300
        # About 16 during the season and 40 between seasons, as in 2019-2023.
        assert 30 < per_season[season, "TRADE"] < 85
        assert 100 < per_season[season, "RETIREMENT"] < 450
        assert 240 < per_season[season, "DRAFT"] < 275
    assert {e.payload["position"] for e in events if e.event_type == "DRAFT"} >= {
        "QB", "CB", "S", "K"}


def test_same_seed_same_history_different_seed_different():
    first = snapshot(*play(42, 1)[:2])
    assert snapshot(*play(42, 1)[:2]) == first
    assert snapshot(*play(7, 1)[:2]) != first


def test_determinism_holds_across_processes():
    code = ("import hashlib; from tests.test_sync_point_2 import play, snapshot;"
            "print(hashlib.sha256(snapshot(*play(42, 1)[:2]).encode()).hexdigest())")
    digests = {
        subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
            check=True, env={**os.environ, "PYTHONHASHSEED": hash_seed}).stdout
        for hash_seed in ("1", "2")}
    assert len(digests) == 1


@pytest.mark.parametrize("injury_day", ["Thu", "Sun", "Mon"])
def test_one_week_injury_costs_the_next_game_even_on_a_monday(injury_day):
    """Recovery must not run just before the Monday night game."""
    league = seed_league(2024)
    victim = league.teams["KC"].roster[0]
    seen = []

    class HurtOnce(EmpiricalEventEngine):
        def roll_injuries(self, league_, day, playing_teams, rng):
            if league_.activity == "game" and "KC" in playing_teams and len(seen) == 1:
                return [league_.injure("KC", victim, 1)]
            return []

        def roll_retirements(self, league_, is_offseason, rng):
            return []

        def roll_trades(self, league_, week, rng):
            return []

    class Watch(BaselineScorePredictor):
        def predict_game(self, home, away, context, rng):
            seen.append(victim.available)
            return 20, 17

    games = [Game("g1", 2024, 1, injury_day, "KC", "BUF"),
             Game("g2", 2024, 2, "Mon", "KC", "BUF"),
             Game("g3", 2024, 3, "Sun", "KC", "BUF")]
    sim = SeasonSimulator(league, np.random.default_rng(0),
                          events=HurtOnce({}), predictor=Watch())
    for week in (1, 2, 3, 4):
        sim.run_week(week, games)
    assert seen == [True, False, True]


def test_fitting_through_an_earlier_season_ignores_later_data():
    tables = fm.load_raw(through=2018)
    assert max(t["season"].max() for t in tables.values() if "season" in t) == 2018
    assert tables["contracts"]["year_signed"].max() <= 2018

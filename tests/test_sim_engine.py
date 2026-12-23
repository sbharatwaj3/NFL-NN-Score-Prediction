"""End-to-end checks of the day-by-day season engine. Needs the Phase 1 files."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.sim.engine import SeasonSimulator
from src.sim.events_interface import EventEngine, StubEventEngine
from src.sim.models import ROSTER_SIZE, STARTERS, Game
from src.sim.predictor import ScorePredictor
from src.sim.seeder import seed_league

ROOT = Path(__file__).resolve().parents[1]


class QuietEvents(EventEngine):
    """Nothing ever happens; records how it was called."""

    def __init__(self):
        self.calls = []

    def roll_injuries(self, league, day, playing_teams, rng):
        self.calls.append(("injuries", league.week, day, league.activity,
                           tuple(playing_teams)))
        return []

    def roll_trades(self, league, week, rng):
        self.calls.append(("trades", week, league.day))
        return []

    def roll_retirements(self, league, is_offseason, rng):
        self.calls.append(("retirements", is_offseason))
        return []

    def run_rookie_draft(self, league, rng):
        self.calls.append(("draft", league.season))
        return []


def snapshot(league):
    return json.dumps({
        "standings": {c: [t.wins, t.losses, t.ties, t.points_for, t.points_against]
                      for c, t in sorted(league.teams.items())},
        "games": [[g.game_id, g.home_score, g.away_score] for g in league.schedule],
        "events": [e.to_dict() for e in league.event_log],
    })


def run_one_season(seed):
    league = seed_league(2024)
    result = SeasonSimulator(league, np.random.default_rng(seed)).simulate_season()
    return league, result


@pytest.fixture(scope="module")
def season():
    return run_one_season(42)


# 1. Determinism ------------------------------------------------------------

def test_same_seed_gives_identical_season(season):
    assert snapshot(run_one_season(42)[0]) == snapshot(season[0])
    assert snapshot(run_one_season(43)[0]) != snapshot(season[0])


def test_determinism_holds_across_processes():
    """String hashing differs between processes; results must not."""
    code = ("import hashlib; from tests.test_sim_engine import run_one_season, snapshot;"
            "print(hashlib.sha256(snapshot(run_one_season(42)[0]).encode()).hexdigest())")
    digests = {
        subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
            check=True, env={**os.environ, "PYTHONHASHSEED": hash_seed}).stdout
        for hash_seed in ("1", "2")}
    assert len(digests) == 1


def test_season_has_a_full_slate_and_a_champion(season):
    league, result = season
    regular = [g for g in result.games if not g.is_playoff]
    playoffs = [g for g in result.games if g.is_playoff]
    assert len(regular) == 272 and len(playoffs) == 13
    assert [g.week for g in playoffs] == [19] * 6 + [20] * 4 + [21] * 2 + [22]
    assert all(g.home_score is not None for g in result.games)
    assert all(g.home_score != g.away_score for g in playoffs)

    final = playoffs[-1]
    winner = final.home_team if final.home_score > final.away_score else final.away_team
    assert result.champion == winner
    assert [e.payload["champion"] for e in league.event_log
            if "champion" in e.payload] == [winner]
    # Playoff games never count in the standings.
    assert all(sum(record[:3]) == 17 for record in result.standings.values())


def test_every_event_is_known_and_json_ready(season):
    events = season[0].event_log
    kinds = {e.event_type for e in events}
    # Trades are not required: the stub makes none in about one season in ten.
    assert {"INJURY", "RECOVERY", "GAME"} <= kinds
    assert kinds <= {"INJURY", "RECOVERY", "TRADE", "RETIREMENT", "DRAFT",
                     "GAME", "SIGNING"}
    json.dumps([e.to_dict() for e in events])


def test_rolling_stats_follow_the_phase1_definitions(season):
    league, result = season
    points = [g.home_score if g.home_team == "KC" else g.away_score
              for g in sorted(result.games, key=lambda g: g.week)
              if "KC" in (g.home_team, g.away_team)]
    stats = league.teams["KC"].rolling_stats
    assert stats["games_played"] == len(points)
    assert stats["ppg"] == pytest.approx(np.mean(points))
    for span in (3, 5):
        assert stats[f"ppg_ewm{span}"] == pytest.approx(
            pd.Series(points).ewm(span=span).mean().iloc[-1])


# 2. Multi-season -----------------------------------------------------------

def test_three_consecutive_seasons():
    league = seed_league(2024)
    sim = SeasonSimulator(league, np.random.default_rng(1))
    champions = []
    for expected_season in (2024, 2025, 2026):
        assert league.season == expected_season
        result = sim.simulate_season()
        played = Counter(t for g in result.games if not g.is_playoff
                         for t in (g.home_team, g.away_team))
        assert set(played.values()) == {17} and len(played) == 32
        champions.append(result.champion)
        assert all(ROSTER_SIZE <= len(t.roster) <= ROSTER_SIZE + 2
                   for t in league.teams.values())
        sim.run_offseason()
        assert {len(t.roster) for t in league.teams.values()} == {ROSTER_SIZE}
        ids = [p.player_id for t in league.teams.values() for p in t.roster]
        ids += [p.player_id for p in league.free_agents]
        assert len(ids) == len(set(ids))
    assert all(champions)


def test_simulate_runs_many_seasons_without_drifting():
    league = seed_league(2024)
    results = SeasonSimulator(league, np.random.default_rng(5)).simulate(8)
    assert [r.season for r in results] == list(range(2024, 2032))
    for result in results:
        points = [s for g in result.games for s in (g.home_score, g.away_score)]
        assert 17 < np.mean(points) < 28


def starter_impacts(league):
    """Mean impact of each team's starters, by position group."""
    out = {}
    for side in STARTERS.values():
        for group, (slots, _) in side.items():
            out[group] = np.mean([
                value for team in league.teams.values()
                for value in sorted((p.impact_rating for p in team.roster
                                     if p.group == group), reverse=True)[:slots]])
    return out


def test_starters_keep_a_starters_workload_over_ten_seasons():
    """Snap share is a role, so it must not fade as the real players retire."""
    league = seed_league(2024)
    before = starter_impacts(league)
    SeasonSimulator(league, np.random.default_rng(11)).simulate(10)
    after = starter_impacts(league)
    for group in before:
        assert after[group] == pytest.approx(before[group], abs=0.1), group


def test_a_finished_season_cannot_be_played_twice():
    sim = SeasonSimulator(seed_league(2024), np.random.default_rng(0))
    sim.simulate_season()
    with pytest.raises(RuntimeError, match="run_offseason"):
        sim.simulate_season()


# 3. Injuries and active strength -------------------------------------------

def test_injured_star_lowers_strength_until_he_returns():
    league = seed_league(2024)
    sim = SeasonSimulator(league, np.random.default_rng(0), events=QuietEvents())
    team = league.teams["KC"]
    groups = {g for side in STARTERS.values() for g in side}
    star = max((p for p in team.roster if p.available and p.group in groups),
               key=lambda p: p.impact_rating)
    side = next(s for s, slots in STARTERS.items() if star.group in slots)
    healthy = team.get_active_strength()[side]

    league.injure("KC", star, weeks=3)
    assert team.get_active_strength()[side] < healthy - 0.01
    for week, weeks_left in ((1, 2), (2, 1), (3, 0)):
        sim.run_week(week, [])
        assert star.injury_weeks_left == weeks_left
    assert star.injury_status == "Healthy"
    assert team.get_active_strength()[side] == pytest.approx(healthy)


@pytest.mark.parametrize("day", ["Thu", "Sun", "Mon"])
def test_one_week_in_game_injury_costs_exactly_one_game(day):
    league = seed_league(2024)
    victim = league.teams["KC"].roster[0]

    class HurtOnce(QuietEvents):
        def roll_injuries(self, league, day_, playing_teams, rng):
            if (league.activity == "game" and "KC" in playing_teams
                    and league.week == 1):
                return [league.injure("KC", victim, 1)]
            return []

    seen = []

    class Watch(ScorePredictor):
        def predict_game(self, home, away, context, rng):
            seen.append((context["week"], victim.available))
            return 20, 17

    games = [Game(f"g{week}", 2024, week, day if week == 1 else "Sun", "KC", "BUF")
             for week in (1, 2, 3)]
    sim = SeasonSimulator(league, np.random.default_rng(0), events=HurtOnce(),
                          predictor=Watch())
    for week in (1, 2, 3, 4):
        sim.run_week(week, games)
    assert seen == [(1, True), (2, False), (3, True)]


def test_a_position_with_nobody_healthy_gets_a_signing():
    league = seed_league(2024)
    sim = SeasonSimulator(league, np.random.default_rng(0), events=QuietEvents())
    team = league.teams["KC"]
    for player in [p for p in team.roster if p.group == "QB"]:
        league.injure("KC", player, weeks=10)
    sim.run_week(1, [])
    assert any(p.group == "QB" and p.available for p in team.roster)
    assert len(team.roster) == ROSTER_SIZE
    assert any(e.event_type == "SIGNING" and e.payload["kind"] == "depth"
               for e in league.event_log)


# 4. Offseason --------------------------------------------------------------

def test_offseason_rollover():
    league, result = run_one_season(3)
    sim = SeasonSimulator(league, np.random.default_rng(3))
    ages = {p.player_id: p.age for t in league.teams.values() for p in t.roster}
    expiring = {p.player_id for t in league.teams.values() for p in t.roster
                if p.contract_years_left == 1}
    before = len(league.event_log)

    sim.run_offseason()

    everyone = [p for t in league.teams.values() for p in t.roster] + league.free_agents
    survivors = [p for p in everyone if p.player_id in ages]
    assert survivors and all(p.age == ages[p.player_id] + 1 for p in survivors)
    assert all(p.contract_years_left >= 1
               for t in league.teams.values() for p in t.roster)
    new = league.event_log[before:]
    counts = Counter(e.event_type for e in new)
    assert counts["DRAFT"] == 224 and counts["RETIREMENT"] > 0
    handled = {e.payload["player_id"] for e in new
               if e.event_type in ("SIGNING", "RETIREMENT")}
    assert expiring <= handled
    assert league.season == 2025 and len(league.schedule) == 272
    for team in league.teams.values():
        assert (team.wins, team.losses, team.ties, team.points_for) == (0, 0, 0, 0)
        assert team.rolling_stats["games_played"] == 0
        assert all(player.injury_status == "Healthy" for player in team.roster)


def test_offseason_carries_half_of_last_season_forward():
    league, _ = run_one_season(9)
    ppg = {c: t.rolling_stats["ppg"] for c, t in league.teams.items()}
    games = {c: t.rolling_stats["games_played"] for c, t in league.teams.items()}
    mean = sum(ppg[c] * games[c] for c in ppg) / sum(games.values())
    SeasonSimulator(league, np.random.default_rng(9)).run_offseason()
    assert league.teams["KC"].rolling_stats["ppg"] == pytest.approx(
        0.5 * ppg["KC"] + 0.5 * mean)


# 5. Interface contract -----------------------------------------------------

def test_simulator_drives_any_event_engine():
    events = QuietEvents()
    league = seed_league(2024)
    sim = SeasonSimulator(league, np.random.default_rng(0), events=events)
    sim.simulate_season()
    sim.run_offseason()

    calls = {kind: [c for c in events.calls if c[0] == kind]
             for kind in ("injuries", "trades", "retirements", "draft")}
    assert [c[1:] for c in calls["trades"]] == [(w, "Tue") for w in range(1, 9)]
    assert {c[1] for c in calls["retirements"]} == {True, False}
    assert calls["draft"] == [("draft", 2024)]
    assert {c[3] for c in calls["injuries"]} == {"game", "practice"}
    assert all(c[4] == tuple(sorted(c[4])) for c in calls["injuries"])
    in_game = Counter(t for c in calls["injuries"] if c[3] == "game" and c[1] <= 18
                      for t in c[4])
    assert in_game["KC"] >= 17


def test_simulator_rejects_something_that_is_not_an_event_engine():
    with pytest.raises(TypeError):
        SeasonSimulator(seed_league(2024), np.random.default_rng(0), events=object())


def test_simulator_accepts_the_stub_explicitly():
    league = seed_league(2024)
    SeasonSimulator(league, np.random.default_rng(0),
                    events=StubEventEngine()).run_week(1, league.schedule)
    assert any(e.event_type == "GAME" for e in league.event_log)

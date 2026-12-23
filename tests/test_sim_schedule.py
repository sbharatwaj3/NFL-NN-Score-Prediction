"""Generated schedules and the playoff bracket."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.sim import schedule as sched
from src.sim.models import DIVISIONS
from tests.sim_fixtures import make_league

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "schedules.parquet"


@pytest.mark.parametrize("season,seed", [(2026, 0), (2027, 1), (2028, 2),
                                         (2029, 3), (2035, 99)])
def test_generated_schedule_is_nfl_shaped(season, seed):
    games = sched.generate_schedule(season, np.random.default_rng(seed))
    assert len(games) == 272
    assert len({g.game_id for g in games}) == 272

    weeks, opponents, homes = {}, {}, Counter()
    for game in games:
        homes[game.home_team] += 1
        for team, other in ((game.home_team, game.away_team),
                            (game.away_team, game.home_team)):
            weeks.setdefault(team, []).append(game.week)
            opponents.setdefault(team, []).append(other)

    for team in DIVISIONS:
        assert len(weeks[team]) == len(set(weeks[team])) == 17
        bye = (set(range(1, 19)) - set(weeks[team])).pop()
        assert 5 <= bye <= 14
        assert homes[team] in (8, 9)
        rivals = [t for t in DIVISIONS if DIVISIONS[t] == DIVISIONS[team] and t != team]
        faced = Counter(opponents[team])
        assert all(faced[r] == 2 for r in rivals)
        assert sorted(faced.values()) == [1] * 11 + [2] * 3
        hosted = Counter((g.away_team) for g in games if g.home_team == team)
        assert all(hosted[r] == 1 for r in rivals)

    for week in range(1, 18):
        days = Counter(g.day for g in games if g.week == week)
        assert (days["Thu"], days["Mon"]) == (1, 1)
        assert set(days) == {"Thu", "Sun", "Mon"}
    assert {g.day for g in games if g.week == 18} == {"Sun"}


def test_generated_schedule_depends_only_on_the_rng():
    def key(seed):
        games = sched.generate_schedule(2030, np.random.default_rng(seed))
        return [(g.week, g.day, g.away_team, g.home_team) for g in games]

    assert key(5) == key(5) != key(6)


def test_monday_games_fall_after_their_weeks_sunday():
    games = sched.generate_schedule(2030, np.random.default_rng(0))
    assert all(g.calendar_week == g.week + (g.day == "Mon") for g in games)


@pytest.mark.skipif(not RAW.exists(), reason="needs fetched schedules")
def test_real_schedules_keep_the_dates_and_drop_the_results():
    games = sched.load_real_schedule(2024)
    assert len(games) == 272
    assert all(g.home_score is None and not g.is_playoff for g in games)
    christmas = [g for g in games if g.week == 17 and g.day == "Wed"]
    assert len(christmas) == 2
    assert all(g.calendar_week == 17 for g in christmas)
    assert len(sched.load_real_schedule(2019)) == 256
    assert sched.load_real_schedule(2040) == []


def ranked_league():
    """Every team gets a distinct record, alphabetically best to worst."""
    league = make_league()
    for rank, code in enumerate(sorted(league.teams)):
        league.teams[code].wins, league.teams[code].losses = 32 - rank, rank
    return league


def test_seeds_put_division_winners_first():
    league = ranked_league()
    seeds = sched.playoff_seeds(league, "AFC", np.random.default_rng(0))
    assert len(seeds) == len(set(seeds)) == 7
    assert all(DIVISIONS[t][0] == "AFC" for t in seeds)
    assert len({DIVISIONS[t][1] for t in seeds[:4]}) == 4


def test_bracket_pairs_and_reseeds():
    seeds = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
    alive = {"AFC": seeds, "NFC": [s.upper() for s in seeds]}

    wild = sched.playoff_games(2030, 19, alive)
    assert [(g.home_team, g.away_team) for g in wild[:3]] == [
        ("s2", "s7"), ("s3", "s6"), ("s4", "s5")]
    assert len(wild) == 6 and all(g.is_playoff for g in wild)

    divisional = sched.playoff_games(2030, 20, {"AFC": ["s1", "s3", "s5", "s7"],
                                                "NFC": ["S1", "S2", "S3", "S4"]})
    assert [(g.home_team, g.away_team) for g in divisional[:2]] == [
        ("s1", "s7"), ("s3", "s5")]

    super_bowl = sched.playoff_games(2030, 22, {"AFC": ["s3"], "NFC": ["S4"]})
    assert len(super_bowl) == 1
    assert super_bowl[0].context["is_neutral"] is True

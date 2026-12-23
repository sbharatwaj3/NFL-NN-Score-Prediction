"""Models, events contract and predictor, on a synthetic league."""

import json

import numpy as np
import pytest

from src.sim.events_interface import EventEngine, StubEventEngine
from src.sim.predictor import BaselineScorePredictor
from tests.sim_fixtures import make_league


def qb(team):
    return next(p for p in team.roster if p.player_id.endswith("QB0"))


def test_league_has_32_teams_of_53():
    league = make_league()
    assert len(league.teams) == 32
    assert {len(t.roster) for t in league.teams.values()} == {53}


def test_losing_the_quarterback_lowers_offense_only():
    league = make_league()
    team = league.teams["KC"]
    before = team.get_active_strength()
    league.injure("KC", qb(team), weeks=3)
    after = team.get_active_strength()

    assert before == {"offense": 1.0, "defense": 1.0}
    assert after["offense"] < 0.95
    assert after["defense"] == 1.0


def test_injure_sets_status_by_length_and_describes_itself():
    league = make_league()
    team = league.teams["KC"]
    event = league.injure("KC", qb(team), weeks=3)

    assert (qb(team).injury_status, qb(team).injury_weeks_left) == ("Out", 3)
    assert (event.event_type, event.team) == ("INJURY", "KC")
    assert event.payload["player_id"] == "KC-QB0"
    assert league.event_log == []  # the engine logs what engines return
    other = next(p for p in team.roster if p.position == "RB")
    league.injure("KC", other, weeks=12)
    assert other.injury_status == "IR"


def test_base_event_engine_cannot_be_instantiated():
    with pytest.raises(TypeError):
        EventEngine()


def test_stub_events_are_reproducible_and_json_ready():
    def run():
        league, engine, rng = make_league(), StubEventEngine(), np.random.default_rng(7)
        league.activity = "game"
        events = engine.roll_injuries(league, "Sun", sorted(league.teams), rng)
        events += engine.run_rookie_draft(league, rng)
        return json.dumps([e.to_dict() for e in events])

    assert run() == run()
    assert len(json.loads(run())) > 224


def test_stub_injuries_only_touch_the_listed_teams():
    league, rng = make_league(), np.random.default_rng(0)
    league.activity = "game"
    events = []
    for _ in range(20):
        events += StubEventEngine().roll_injuries(league, "Thu", ["KC", "BUF"], rng)
    assert events and {e.team for e in events} <= {"KC", "BUF"}


def test_trades_swap_players_and_keep_roster_sizes():
    league, rng = make_league(), np.random.default_rng(3)
    for i, code in enumerate(sorted(league.teams)):
        team = league.teams[code]
        team.wins, team.losses = (6, 1) if i % 2 else (1, 6)
    events = []
    for _ in range(40):
        events += StubEventEngine().roll_trades(league, 6, rng)
    assert events
    assert {len(t.roster) for t in league.teams.values()} == {53}
    assert not StubEventEngine().roll_trades(league, 9, rng)  # past the deadline


def test_predictor_returns_valid_reproducible_scores_and_favours_the_better_team():
    league = make_league()
    home, away = league.teams["KC"], league.teams["BUF"]
    home.rolling_stats.update(ppg=30.0, papg=17.0, off_epa=0.15, def_epa=-0.08)
    away.rolling_stats.update(ppg=15.0, papg=28.0, off_epa=-0.10, def_epa=0.08)
    home.preseason_stats, away.preseason_stats = dict(home.rolling_stats), dict(away.rolling_stats)
    model = BaselineScorePredictor()

    def play(seed, context):
        rng = np.random.default_rng(seed)
        return [model.predict_game(home, away, context, rng) for _ in range(2000)]

    scores = play(1, {})
    assert scores == play(1, {})
    assert all(isinstance(s, int) and s >= 0 and s != 1 for game in scores for s in game)
    assert np.mean([h > a for h, a in scores]) > 0.8
    assert all(h != a for h, a in play(2, {"is_playoff": True}))
    assert 0 <= np.mean([h == a for h, a in scores]) < 0.01


def test_a_replacement_earns_the_starters_rating_and_hands_the_job_back():
    league = make_league()
    team = league.teams["KC"]
    backs = [p for p in team.roster if p.group == "RB"]  # 0.95, 0.75, 0.55, 0.35
    before = [p.impact_rating for p in backs]
    team.record_snaps()
    assert [p.current_rating for p in backs] == pytest.approx([0.95, 0.75, 0.55, 0.35])

    league.injure("KC", backs[0], 8)
    fresh = team.lineup_missing("offense")
    for _ in range(8):
        team.record_snaps()
    # Eight games in the starter's 0.95 role and one in his own, against a prior
    # worth four games.
    assert backs[1].current_rating == pytest.approx((5 * 0.75 + 8 * 0.95) / 13)
    assert backs[0].current_rating == pytest.approx(0.95)
    assert 0 < team.lineup_missing("offense") < fresh

    backs[0].injury_status = "Healthy"
    team.record_snaps()
    assert backs[0].snap_games == 2 and backs[0].current_rating == pytest.approx(0.95)
    assert [p.impact_rating for p in backs] == before

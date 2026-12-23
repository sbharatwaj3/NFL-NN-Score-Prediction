"""Unit tests for the data-fitted event engine and its fitting script.

No data files needed. tests/test_sync_point_2.py runs it inside the simulator.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from src.sim import fit_event_models as fm
from src.sim.event_engine import (
    SEASON_ENDING_WEEKS, EmpiricalEventEngine, rate_bucket)
from src.sim.events_interface import EventEngine
from src.sim.models import IR_WEEKS, POSITION_GROUPS, ROSTER_SIZE
from src.sim.positions import POSITIONS, position_bucket
from tests.sim_fixtures import make_league

BUCKETS = (*POSITIONS, "DB")
PARAMS = {
    "injuries": {
        "practice_fraction": 0.1, "practice_days_per_week": 2,
        "questionable_share": 0.5, "questionable_miss": 0.25,
        "base_rate": {b: 0.5 for b in BUCKETS},
        "workload_points": [0.0, 1.0], "workload_multiplier": [0.5, 1.5],
        "qb_backup_multiplier": 0.1,
        "age_points": [20, 40], "age_multiplier": [1.0, 1.0],
        "tier_probs_game": {b: [0, 0, 1] for b in BUCKETS},
        "tier_probs_practice": [1, 0, 0],
        "durations": {"1": {"2": 1.0}, "2": {"4": 1.0}},
    },
    "trades": {
        "per_season": 400, "week_share": [0.125] * 8, "seller_multiplier": 2.0,
        "losing_buyer_multiplier": 0.5, "expiring_multiplier": 2.0,
        "aggressiveness_multiplier": {"1": 0.5, "2": 1.0, "3": 1.5},
        "position_multiplier": {b: 1.0 for b in BUCKETS},
        "load_edges": [-0.01, 0.25, 0.6, 9.0], "load_multiplier": [1, 1, 1],
    },
    "retirements": {
        # A cliff: nobody goes at 35 or younger, everybody at 36 or older.
        "curves": {b: [-50 * 35.5, 50.0] for b in BUCKETS},
        "midseason_per_season": 1.0},
    "draft": {
        "picks_per_round": {str(r): [34] for r in range(1, 8)},
        "position_by_round": {
            str(r): {b: {"WR": 0.4, "S": 0.3, "ST": 0.3}.get(b, 0.0)
                     for b in POSITIONS} for r in range(1, 8)},
        "specialist_mix": {"K": 0.4, "LS": 0.2, "P": 0.4},
        "age_distribution": {"22": 1.0},
        "share_quantiles": {
            c: [0.5, 0.5] for c in
            ("R1 top 10", "R1 11+", "R2", "R3", "R4", "R5", "R6", "R7")},
        "contract_years": 4,
    },
}


def engine(**changes):
    params = copy.deepcopy(PARAMS)
    for section, values in changes.items():
        params[section].update(values)
    return EmpiricalEventEngine(params)


def rng(seed=1):
    return np.random.default_rng(seed)


def everyone(league):
    return [p for t in league.teams.values() for p in t.roster]


def test_it_is_an_event_engine():
    assert isinstance(engine(), EventEngine)


# ------------------------------------------------------------------ positions

@pytest.mark.parametrize("raw, depth, expected", [
    ("DB", "FS", "S"), ("DB", "CB", "CB"), ("DB", "DB", "CB"),
    ("OLB", None, "LB"), ("NT", None, "DL"), ("RB", "FB", "RB"),
    ("LS", "LS", "ST"), ("CB", "CB", "CB"),
])
def test_position_buckets(raw, depth, expected):
    assert position_bucket(raw, depth) == expected


def test_unknown_position_is_an_error():
    with pytest.raises(ValueError):
        position_bucket("XYZ")


def test_unspecified_defensive_backs_have_their_own_rates():
    assert [rate_bucket(p) for p in ("DB", "CB", "FS", "K")] == ["DB", "CB", "S", "ST"]


# ------------------------------------------------------------------- injuries

def test_game_and_practices_add_up_to_the_weekly_rate():
    league = make_league()
    player = next(p for p in league.teams["KC"].roster if p.group == "WR")
    player.impact_rating = 0.5
    game = engine().injury_probability(player, in_game=True)
    practice = engine().injury_probability(player, in_game=False)
    # Of practice knocks, half are Questionable and a quarter of those miss.
    costing_a_game = practice * (0.5 + 0.5 * 0.25)
    assert game + 2 * costing_a_game == pytest.approx(0.5)


def test_quarterback_risk_depends_on_starting_not_on_rating():
    league = make_league()
    rookie, veteran = [p for p in league.teams["KC"].roster if p.group == "QB"][:2]
    rookie.impact_rating = 0.1
    chance = engine().injury_probability
    assert chance(rookie, True) == pytest.approx(0.5 / 1.2)
    assert chance(veteran, True, starter=False) == pytest.approx(0.05 / 1.2)

    # The backup takes over the risk along with the job.
    def quarterbacks_hurt():
        hurt = engine(injuries={"base_rate": {b: 1.2 * (b == "QB") for b in BUCKETS},
                                "qb_backup_multiplier": 0.0})
        league.activity = "game"
        return [e.payload["player_id"]
                for e in hurt.roll_injuries(league, "Sun", ["KC"], rng())]

    rookie.impact_rating = 0.99
    assert quarterbacks_hurt() == [rookie.player_id]
    assert quarterbacks_hurt() == [veteran.player_id]


def test_only_listed_teams_get_hurt_and_the_length_suits_the_setting():
    hurt = engine(injuries={"base_rate": {b: 100.0 for b in BUCKETS}})
    league = make_league()
    league.activity = "game"
    events = hurt.roll_injuries(league, "Sun", ["KC"], rng())
    assert {e.team for e in events} == {"KC"}
    assert len(events) == ROSTER_SIZE
    assert {e.payload["weeks"] for e in events} == {SEASON_ENDING_WEEKS}
    assert SEASON_ENDING_WEEKS >= IR_WEEKS
    assert hurt.roll_injuries(league, "Sun", ["KC"], rng()) == []  # already out

    league.activity = "practice"
    weeks = [e.payload["weeks"] for e in
             hurt.roll_injuries(league, "Wed", ["BUF", "DAL"], rng())]
    assert set(weeks) == {0, 2}  # Questionable, or a tier-1 absence
    assert 0.3 < weeks.count(0) / len(weeks) < 0.7


# --------------------------------------------------------------------- trades

def test_trades_stop_after_week_eight_and_keep_every_position_group():
    league = make_league()
    assert engine().roll_trades(league, 9, rng()) == []

    def shape():
        return {c: sorted(p.group for p in t.roster)
                for c, t in league.teams.items()}

    hurt = league.teams["KC"].roster[0]
    league.injure("KC", hurt, 3)
    before, ids = shape(), sorted(p.player_id for p in everyone(league))
    events = engine().roll_trades(league, 8, rng())
    assert events and {e.event_type for e in events} == {"TRADE"}
    assert shape() == before
    assert sorted(p.player_id for p in everyone(league)) == ids
    assert hurt in league.teams["KC"].roster  # injured players stay put


def test_losing_aggressive_teams_with_expiring_deals_sell_more():
    about_one = engine(trades={"per_season": 8})
    base = make_league()
    base.teams = {c: base.teams[c] for c in ("BUF", "KC")}
    for team in base.teams.values():
        for player in team.roster:
            player.contract_years_left = 3
    base.teams["KC"].losses, base.teams["KC"].gm_tier = 8, 3
    base.teams["BUF"].wins = 8
    for player in base.teams["KC"].roster:
        player.contract_years_left = 1

    generator, sellers = rng(), []
    for _ in range(600):
        for event in about_one.roll_trades(copy.deepcopy(base), 4, generator):
            sellers.append(event.team)
    # Weights 1.5 x 2 x 2 = 6 against 1: KC is the seller about 86% of the time.
    assert 0.75 < sellers.count("KC") / len(sellers) < 0.95


# ---------------------------------------------------------------- retirements

def test_offseason_curve_uses_the_age_in_the_season_just_played():
    league = make_league()
    stays, goes = league.teams["KC"].roster[:2]
    stays.age, goes.age = 36, 37  # played last season at 35 and 36
    free = league.new_player("WR", 0.2, 40)
    league.free_agents.append(free)

    events = engine().roll_retirements(league, True, rng())

    assert {e.payload["player_id"] for e in events} == {goes.player_id, free.player_id}
    assert stays in league.teams["KC"].roster
    assert league.free_agents == []


def test_midseason_retirements_are_rare():
    generator, total = rng(), 0
    base = make_league()
    base.teams = {"KC": base.teams["KC"]}
    base.teams["KC"].roster[0].age = 40
    for _ in range(2300):  # a hundred seasons of Tuesdays
        league = copy.deepcopy(base)
        total += len(engine().roll_retirements(league, False, generator))
    assert 70 < total < 130  # one a season


# ---------------------------------------------------------------------- draft

def test_draft_orders_by_record_and_leaves_cuts_to_the_simulator():
    league = make_league()
    for team in league.teams.values():
        team.wins, team.losses = 8, 9
    league.teams["NYJ"].wins, league.teams["NYJ"].losses = 0, 17
    league.teams["KC"].wins, league.teams["KC"].losses = 17, 0

    events = engine().run_rookie_draft(league, rng())

    assert len(events) == 7 * 34
    assert [e.payload["pick"] for e in events] == list(range(1, 239))
    assert events[0].team == "NYJ" and events[31].team == "KC"
    assert sum(len(t.roster) for t in league.teams.values()) == 32 * 53 + 238
    rookies = [p for p in everyone(league) if p.player_id.startswith("SIM-")]
    assert {p.position for p in rookies} == {"WR", "S", "K", "P", "LS"}
    assert {(p.contract_years_left, p.age) for p in rookies} == {(4, 22)}
    assert {p.group for p in rookies} <= set(POSITION_GROUPS.values()) | {
        "WR", "K", "P", "LS"}


# -------------------------------------------------------------------- fitting

def test_logistic_fit_recovers_a_known_curve():
    generator = rng()
    ages = generator.integers(22, 40, 200_000)
    leave = generator.random(len(ages)) < 1 / (1 + np.exp(-(-12 + 0.35 * ages)))
    intercept, slope = fm.logistic_fit(ages, leave)
    assert slope == pytest.approx(0.35, abs=0.01)
    assert intercept == pytest.approx(-12, abs=0.3)


def exposures(statuses, reports=(), played=()):
    """Team KC plays weeks 1, 2, 4 and 5; ``statuses`` maps player -> status or
    (status, reserve code) in those weeks."""
    weeks = (1, 2, 4, 5)
    rosters = pd.DataFrame(
        [(2020, w, "REG", "KC", player, *(s if isinstance(s, tuple) else (s, None)), 0.5)
         for player, row in statuses.items() for w, s in zip(weeks, row)],
        columns=["season", "week", "game_type", "team", "gsis_id", "status",
                 "status_description_abbr", "rating"])
    snaps = pd.DataFrame([("z", 2020, "KC", w) for w in weeks]
                         + [(player, 2020, "KC", w) for player, w in played],
                         columns=["gsis_id", "season", "team", "week"])
    injuries = pd.DataFrame(
        [(2020, w, "REG", player, report) for player, w, report in reports],
        columns=["season", "week", "game_type", "gsis_id", "report_status"])
    return fm.injury_exposures(rosters, snaps, injuries)


def test_injury_spells_count_reserve_players_and_calendar_weeks():
    """x misses weeks 2 and 4 on reserve, over a bye; y is a healthy scratch."""
    out = exposures({"x": ["ACT", "RES", "RES", "ACT"],
                     "y": ["ACT", "INA", "INA", "ACT"]})
    x, y = out[out["gsis_id"] == "x"], out[out["gsis_id"] == "y"]
    assert x["onset"].tolist() == [True]  # healthy only in week 1
    assert (x["missed"].item(), x["weeks_out"].item()) == (2, 3)
    assert not x["season_ending"].item()
    assert y["onset"].tolist() == [False] * 3  # exposed though he never played


def test_questionable_players_who_sit_are_injured_and_covid_absences_are_not():
    questionable = [("sat", 2, "Questionable"), ("used", 2, "Questionable")]
    out = exposures({"sat": ["ACT", "INA", "ACT", "ACT"],
                     "used": ["ACT"] * 4,
                     "covid": ["ACT", ("RES", "R59"), "ACT", "ACT"],
                     "cut": ["ACT", "CUT", "CUT", "CUT"]},
                    questionable, played=[("used", 2)])
    onsets = out.groupby("gsis_id")["onset"].sum()
    assert (onsets["sat"], onsets["used"], onsets["covid"]) == (1, 0, 0)
    assert "cut" not in onsets.index  # unknown, so neither healthy nor hurt


def test_quarterback_rates_split_starters_from_backups():
    data = pd.DataFrame({
        "gsis_id": ["qb1"] * 100 + ["qb2"] * 100 + ["wr"] * 100, "season": 2020,
        "week": list(range(100)) * 3, "rating": 0.9,
        "onset": [n < 10 for n in range(100)] + [n < 2 for n in range(100)]
        + [n < 5 for n in range(100)],
        "missed": 1, "weeks_out": 1, "season_ending": False, "remaining": 10})
    info = pd.DataFrame({"gsis_id": ["qb1", "qb2", "wr"], "season": 2020,
                         "bucket": ["QB", "QB", "WR"], "age": 27})
    fitted = fm.fit_injuries(data, info, {(2020, w, "qb1") for w in range(100)})
    age = np.interp(27, fitted["age_points"], fitted["age_multiplier"])
    assert fitted["base_rate"]["QB"] * age == pytest.approx(0.10)
    assert fitted["qb_backup_multiplier"] == pytest.approx(0.2)


def test_game_day_tiers_plus_practice_tiers_match_history():
    history = [0.5, 0.25, 0.25]
    game = fm.calibrate_game_tiers(history, practice=[0.8, 0.15, 0.05],
                                   fraction=0.125)
    mixed = 0.8 * np.array(game) + 0.2 * np.array([0.8, 0.15, 0.05])
    assert mixed == pytest.approx(history)

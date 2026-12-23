"""Phase 4A: injury calibration, and the 2024-2025 Monte Carlo backtest code.

The simulations here use 2023 or earlier rosters, so running the tests never
scores the held-out seasons. Needs the Phase 1 files, models/gru_best.pt and
data/processed/event_params.json.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.sim import backtest_2024_2025 as bt
from src.sim import calibrate_injuries as ci
from src.sim.event_engine import PARAMS_PATH
from src.sim.models import DIVISIONS

TEAMS = sorted(DIVISIONS)


@pytest.fixture(scope="module")
def params():
    return json.loads(PARAMS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def real():
    return ci.real_benchmarks()


# ------------------------------------------------------- injury calibration

def test_parameters_never_saw_the_backtest_seasons(params):
    assert params["through_season"] <= 2023


def test_simulated_injuries_stay_within_real_bounds(params, real):
    """Two seasons from each of three opening rosters."""
    simulated = ci.simulated_benchmarks(params, starts=(2019, 2021, 2023), runs=2,
                                        seasons=2, workers=6)
    for key, tolerance in (("in_season_per_week", 0.20), ("qb_games_missed", 0.35),
                           ("off_missing", 0.25), ("def_missing", 0.25)):
        assert simulated[key] == pytest.approx(real[key], rel=tolerance), key
    assert 5 < simulated["out_ir_per_week"] < 11
    assert 0.90 < simulated["off_available"] < 0.97
    assert 0.90 < simulated["def_available"] < 0.97


def test_a_quarterback_spell_lasts_until_he_is_healthy_again():
    """QB1 is hurt for weeks 3-6. By week 6 his backup would count as the usual
    starter, but the games still count as missed; a benching never does."""
    starters = ["qb1", "qb1", "qb2", "qb2", "qb2", "qb2", "qb1", "qb3"]
    games = pd.DataFrame({"season": 2020, "team": "KC", "week": range(1, 9),
                          "qb_id": starters})
    hurt = {(2020, week, "qb1") for week in (3, 4, 5, 6)}
    assert ci.starter_games_missed(games, hurt).to_dict() == {2020: 4}


# ---------------------------------------------------------------- backtest

def fake_runs():
    """Four runs: BUF always wins 10-13, everyone else 8."""
    playoffs = [TEAMS[:14]] * 3 + [TEAMS[1:15]]
    return [dict(wins={t: 10 + n if t == "BUF" else 8 for t in TEAMS},
                 playoffs=playoffs[n], finalists=["BUF", "KC"], champion="BUF",
                 ppg=22.0 + n, mov=11.0, home_win_rate=0.5, win_std=3.0)
            for n in range(4)]


def test_scoring_a_season_against_what_happened():
    actual = dict(wins={t: 12 if t == "BUF" else 8 if t != "KC" else 15 for t in TEAMS},
                  playoffs=TEAMS[:14], finalists=["KC", "PHI"], champion="KC",
                  ppg=23.0, mov=11.5, home_win_rate=0.55, win_std=3.1)
    out = bt.score_season(fake_runs(), actual)
    buf, kc = out["teams"]["BUF"], out["teams"]["KC"]
    assert (buf["mean"], buf["p25"], buf["p75"]) == (11.5, 10.75, 12.25)
    assert buf["in_50"] and buf["in_90"] and not kc["in_90"]
    assert out["coverage_90"] == pytest.approx(31 / 32)
    assert out["win_mae"] == pytest.approx((0.5 + 7) / 32)
    assert out["league"]["ppg"]["simulated"] == 23.5
    chances = [out["teams"][t]["playoff_chance"] for t in TEAMS]
    assert sum(chances) == pytest.approx(14)
    assert out["playoff_brier"] == pytest.approx((0.25 ** 2 + 0.25 ** 2) / 32)
    assert out["teams"]["BUF"]["title_chance"] == 1
    assert [f["team"] for f in out["finalists"]] == ["KC", "PHI"]


def test_actual_results_come_from_the_schedule():
    actual = bt.actual_season(2023)
    assert actual["wins"]["BAL"] == 13 and actual["wins"]["CAR"] == 2
    assert len(actual["playoffs"]) == 14 and "BUF" in actual["playoffs"]
    assert (sorted(actual["finalists"]), actual["champion"]) == (["KC", "SF"], "KC")
    assert actual["ppg"] == pytest.approx(21.8, abs=0.1)


@pytest.fixture(scope="module")
def mini():
    return [bt.simulate_seasons([2023], n_sims=5, base_seed=7, workers=w)[2023]
            for w in (5, 3)]


def test_same_base_seed_gives_the_same_backtest(mini):
    """Also with a different number of workers."""
    first, again = mini
    assert first == again
    assert len({tuple(run["wins"].values()) for run in first}) == 5
    out = bt.score_season(first, bt.actual_season(2023))
    assert set(out) >= {"league", "teams", "coverage_50", "coverage_90", "win_mae",
                        "win_correlation", "playoff_brier", "finalists"}
    json.dumps(out)
    for run in first:
        assert len(run["wins"]) == 32 and sum(run["wins"].values()) == 272
        assert len(set(run["playoffs"])) == 14
        assert run["champion"] in run["finalists"]
        assert set(run["finalists"]) <= set(run["playoffs"])


def test_league_keeps_its_parity_and_scoring(mini):
    assert 21.5 <= np.mean([run["ppg"] for run in mini[0]]) <= 24.5
    assert 2.0 <= np.mean([run["win_std"] for run in mini[0]]) <= 4.0

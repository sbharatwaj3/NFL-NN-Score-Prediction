"""Phase 4B: parallel rollouts, the 2027-2029 forecast and the 10-year stress test.

Needs the Phase 1 files, models/gru_best.pt, data/processed/event_params.json and
the two JSON files from run_forecast_3yr.py and run_drift_10yr.py.
"""

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
import torch

from src.model.gru_model import load_checkpoint
from src.model.prepare_nn_data import SPLITS
from src.model.stacked_inference import StackedModel
from src.model.train import CHECKPOINT
from src.sim import monte_carlo as mc
from src.sim import plot_phase4b as plots
from src.sim import run_drift_10yr as drift
from src.sim import run_forecast_3yr as forecast
from src.sim.engine import SeasonSimulator
from src.sim.seeder import seed_finished_season, seed_league

YEARS = ("2027", "2028", "2029")
TOTALS = {"super_bowl_pct": 1.0, "conf_champ_pct": 2.0, "division_win_pct": 8.0,
          "playoff_pct": 14.0}


@pytest.fixture(scope="module")
def snapshot():
    return mc.build_snapshot()


@pytest.fixture(scope="module")
def small(snapshot):
    """The same six 3-year rollouts with one worker and with two."""
    return [forecast.forecast(6, workers=w, base_seed=11, snapshot=snapshot,
                              progress=False) for w in (1, 2)]


@pytest.fixture(scope="module")
def saved():
    for path in (forecast.OUTPUT, drift.OUTPUT):
        assert path.exists(), f"{path} is missing: run the Phase 4B scripts first"
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in (forecast.OUTPUT, drift.OUTPUT)]


# ------------------------------------------------------------- determinism

def test_worker_count_does_not_change_the_forecast(small):
    one, two = small
    for year in YEARS:
        for team in mc.TEAMS:
            a, b = one["teams"][year][team], two["teams"][year][team]
            assert a["wins"]["mean"] == b["wins"]["mean"]
            assert a["super_bowl_pct"] == b["super_bowl_pct"]
    assert one["teams"] == two["teams"]


def test_rollout_seeds_are_the_children_of_the_base_seed():
    """So a rollout's seed does not depend on how many are run."""
    for n, child in enumerate(np.random.SeedSequence(5).spawn(4)):
        own = np.random.SeedSequence(5, spawn_key=(n,))
        assert own.generate_state(4).tolist() == child.generate_state(4).tolist()


def test_rollouts_differ_from_each_other(small):
    assert max(t["wins"]["std"] for t in small[0]["teams"]["2027"].values()) > 1


# ------------------------------------------------------------ conservation

def check_totals(report):
    for year in YEARS:
        teams = report["teams"][year]
        assert len(teams) == 32
        for name, total in TOTALS.items():
            assert sum(t[name] for t in teams.values()) == pytest.approx(
                total, abs=1e-6), (year, name)
        assert sum(t["wins"]["mean"] for t in teams.values()) == pytest.approx(272)
        assert sum(t["avg_points_for"] for t in teams.values()) == pytest.approx(
            sum(t["avg_points_against"] for t in teams.values()))
        for t in teams.values():
            w = t["wins"]
            assert 0 <= w["p10"] <= w["p25"] <= w["median"] <= w["p75"] <= w["p90"] <= 17
            assert (t["super_bowl_pct"] <= t["conf_champ_pct"] <= t["playoff_pct"])
            assert t["division_win_pct"] <= t["playoff_pct"]


def test_probabilities_add_up(small, saved):
    check_totals(small[0])
    check_totals(saved[0])


def test_saved_forecast_is_the_full_run_and_matches_its_table(saved):
    report = saved[0]
    assert report["n_sims"] >= 1000 and report["seed_season"] == 2025
    table = pd.read_csv(forecast.SUMMARY)
    assert len(table) == 96 and not table.isna().any().any()
    row = table[(table["season"] == 2028) & (table["team"] == "KC")].iloc[0]
    assert row["wins_mean"] == pytest.approx(
        report["teams"]["2028"]["KC"]["wins"]["mean"], abs=1e-4)


def test_quarterback_turnover_is_measured_from_2027(small):
    teams = small[0]["teams"]
    assert all(t["starting_qb_turnover_pct"] == 0 for t in teams["2027"].values())
    assert np.mean([t["starting_qb_turnover_pct"] for t in teams["2029"].values()]) > 0


# --------------------------------------------------------------- stability

def check_stability(report):
    years = report["years"]
    assert [row["season"] for row in years] == list(range(2027, 2037))
    last = years[-1]
    assert 20.5 <= last["ppg"] <= 25.5
    assert 2.0 <= last["win_std"] <= 4.2
    assert 24.5 <= last["player_age"] <= 28.5
    for row in years:
        assert all(np.isfinite(np.asarray(v, float)).all() for v in row.values())
        assert row["roster_size"] == 53
        assert 0.45 < row["home_win_rate"] < 0.65


def test_ten_year_stress_test_stays_in_bounds(saved):
    report = saved[1]
    assert report["n_sims"] >= 100
    check_stability(report)
    assert abs(report["verdict"]["ppg_drift"]) <= 1.5
    assert report["verdict"]["passed"]
    assert report["champions"]["most_titles_in_any_run"] < 10
    assert report["champions"]["unique_per_run"] > 4


def test_a_fresh_ten_year_run_stays_in_bounds(snapshot):
    check_stability(drift.stress_test(2, workers=2, base_seed=3, snapshot=snapshot,
                                      progress=False))


def test_verdict_can_fail():
    good = {"ppg": 23.0, "win_std": 3.0, "player_age": 26.0}
    assert drift.verdict([good, good])["passed"]
    assert not drift.verdict([good, {**good, "ppg": 24.6}])["passed"]
    assert not drift.verdict([good, {**good, "win_std": 1.9}])["passed"]


# ------------------------------------------------------- the starting point

def test_finished_season_holds_the_real_results():
    league = seed_finished_season(2025)
    record = {c: (t.wins, t.losses, t.ties) for c, t in league.teams.items()}
    assert record["SEA"] == (14, 3, 0) and record["KC"] == (6, 11, 0)
    assert sum(t.points_for for t in league.teams.values()) == sum(
        t.points_against for t in league.teams.values())
    assert {len(t.roster) for t in league.teams.values()} == {53}
    with pytest.raises(ValueError):
        seed_finished_season(2026)


def test_offseason_carries_stats_over_exactly_as_phase_1_does():
    league = seed_finished_season(2024)
    SeasonSimulator(league, np.random.default_rng(0)).run_offseason()
    real = seed_league(2025)
    assert league.season == 2025
    for code, team in league.teams.items():
        expected = real.teams[code].preseason_stats
        assert set(expected) == set(team.preseason_stats)
        for name, value in expected.items():
            assert team.preseason_stats[name] == pytest.approx(value, abs=1e-9)


# ---------------------------------------------------------- headless pieces

def test_stacked_model_matches_pytorch():
    model, _ = load_checkpoint(CHECKPOINT)
    stacked = StackedModel(model)
    val = torch.load(SPLITS, weights_only=True)["val"]
    inputs = [val[key][:60] for key in ("home_seq", "away_seq", "context")]
    with torch.no_grad():
        expected = torch.cat(model(*inputs), dim=1).numpy()
    for i in range(60):
        got = stacked(*(x[i].numpy() for x in inputs))
        np.testing.assert_allclose(got, expected[i], atol=2e-6)


def test_counting_log_keeps_nothing():
    class Event:
        event_type = "DRAFT"

    log = mc.CountingLog()
    log.extend([Event(), Event()])
    log.append(Event())
    assert len(log) == 0 and log.counts == Counter(DRAFT=3)


def test_division_winners_come_from_the_bracket():
    first = [("S2", "S7"), ("S3", "S6"), ("S4", "S5"),
             ("N2", "N7"), ("N3", "N6"), ("N4", "N5")]
    later = [("S1", "S5"), ("S2", "S3"), ("N1", "N7"), ("N3", "N4"),
             ("S1", "S2"), ("N1", "N3"), ("S1", "N1")]
    games = [(*g, 20, 10) for g in first + later]
    assert mc.division_winners(games) == {f"{c}{n}" for c in "SN" for n in range(1, 5)}


def test_charts_are_drawn(saved, tmp_path):
    plots.main(["--output", str(tmp_path)])
    names = {path.name for path in tmp_path.glob("*.png")}
    assert names == {"win_distributions_2027.png", "super_bowl_odds_2027_2029.png",
                     "drift_10yr_health.png", "franchise_trajectories_3yr.png",
                     "factor_impact.png"}
    rows = plots.movers(saved[0], 5)
    assert len(rows) == 10 and rows[0][1] > 0 > rows[-1][1]

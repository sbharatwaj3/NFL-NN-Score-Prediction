"""Tests for staff history, rookie impact projections and feature scaling."""

import pandas as pd
import pytest

from src.data import rookie_impact as ri
from src.data import scale_features as sf
from src.data import staff_history as sh


def schedule(results):
    """(season, week, home_coach, home_score, away_score), KC hosting LV."""
    return pd.DataFrame([
        {"game_id": f"{season}_{week}", "season": season, "week": week,
         "gameday": f"{season}-09-{week:02d}", "home_team": "KC",
         "away_team": "OAK", "home_coach": coach, "away_coach": "Away",
         "home_score": home, "away_score": away}
        for season, week, coach, home, away in results
    ])


ARCHETYPES = pd.DataFrame({
    "team": ["KC", "LV"], "season_start": [2015, 2015],
    "season_end": [2016, 2016], "gm_name": ["Gina", "Omar"],
    "owner_name": ["Hunt", "Davis"], "owner_meddling_tier": [1, 3],
    "gm_aggressiveness_tier": [2, 2],
})
PRE_2015 = pd.DataFrame({
    "role": ["gm"], "team": ["KC"], "name": ["Gina"],
    "first_season": [2013], "last_season": [2014],
})
GAMES = [(2014, 1, "Ann", 20, 0), (2015, 1, "Ann", 0, 20),
         (2015, 2, "Ann", 10, 10), (2016, 1, "Bo", 30, 0)]


def kc(games=GAMES):
    history = sh.build_staff_history(schedule(games), ARCHETYPES, PRE_2015)
    return history[history["team"] == "KC"].reset_index(drop=True)


def test_history_counts_only_earlier_games_including_pre_2015():
    out = kc()
    assert out["season"].tolist() == [2015, 2015, 2016]  # 2014 feeds only
    assert out["coach_games"].tolist() == [1, 2, 0]
    assert out["coach_win_pct"].tolist() == pytest.approx([4 / 7, 4 / 8, 0.5])
    assert out["gm_games"].tolist() == [1, 2, 3]
    assert out["gm_win_pct"].iloc[2] == pytest.approx((1.5 + 3) / 9)
    assert out["gm_tenure_seasons"].tolist() == [2, 2, 3]


def test_a_new_coach_starts_a_new_stint():
    out = kc()
    assert out["coach_tenure_games"].tolist() == [1, 2, 0]
    assert out["coach_tenure_seasons"].tolist() == [1, 1, 0]
    assert out["owner_archetype"].tolist() == ["hands_off"] * 3


def test_a_games_own_result_never_reaches_its_history():
    changed = GAMES[:-1] + [(2016, 1, "Bo", 0, 30)]
    pd.testing.assert_frame_equal(kc(changed), kc())


def picks(rows):
    return pd.DataFrame(
        rows, columns=["season", "round", "pick", "team", "pfr_player_id"])


def snaps(rows):
    """(season, week, player, offense_pct)."""
    return pd.DataFrame(
        [(s, "REG", w, p, share, 0.0) for s, w, p, share in rows],
        columns=["season", "game_type", "week", "pfr_player_id",
                 "offense_pct", "defense_pct"])


PICKS = picks([(2013, 1, 1, "KAN", "a"), (2013, 1, 2, "GNB", "b"),
               (2014, 1, 3, "KAN", "c"), (2015, 1, 4, "KAN", "d")])
# Three weeks with one bye each, so a team plays two games.
SNAPS = snaps([(2013, 1, "a", 1.0), (2013, 2, "a", 0.8), (2013, 3, "x", 1.0),
               (2014, 1, "c", 0.4), (2014, 2, "x", 1.0), (2014, 3, "x", 1.0),
               (2015, 1, "d", 1.0), (2015, 2, "x", 1.0), (2015, 3, "x", 1.0)])


def test_projection_uses_only_earlier_draft_classes():
    table = ri.build_projection(PICKS, SNAPS, seasons=[2014, 2015])
    table = table.set_index("season")
    assert table.loc[2014, "prior_picks"] == 2
    assert table.loc[2014, "proj_snap_share"] == pytest.approx(0.45)
    assert table.loc[2014, "proj_starter_rate"] == 0.5
    assert table.loc[2015, "proj_snap_share"] == pytest.approx((0.9 + 0.2) / 3)

    # What a class does later never changes its own projection.
    silent = SNAPS[SNAPS["pfr_player_id"] != "d"]
    pd.testing.assert_frame_equal(
        ri.build_projection(PICKS, silent, seasons=[2014, 2015]),
        ri.build_projection(PICKS, SNAPS, seasons=[2014, 2015]))


def test_team_class_sums_projections_under_current_codes():
    projection = ri.build_projection(PICKS, SNAPS, seasons=[2014])
    classes = ri.build_team_classes(PICKS, projection)
    assert classes[["season", "team", "rookie_picks"]].values.tolist() == [
        [2014, "KC", 1]]
    assert classes["rookie_proj_snaps"].iloc[0] == pytest.approx(0.45)


def test_scaler_is_fitted_on_training_seasons_only():
    data = pd.DataFrame({
        "season": [2015, 2016, 2024], "home_ppg": [10.0, 20.0, 90.0],
        "home_owner_meddling_tier": [1, 2, 3], "h2h_sig_flag": [0, 1, 0],
        "home_score": [7, 14, 21],
    })
    scaled, parameters = sf.scale(data)
    assert list(parameters) == ["home_ppg"]
    assert parameters["home_ppg"] == {"mean": 15.0, "scale": 5.0}
    assert scaled["home_ppg"].tolist() == [-1.0, 1.0, 15.0]
    pd.testing.assert_frame_equal(
        scaled.drop(columns="home_ppg"), data.drop(columns="home_ppg"))


def test_real_outputs():
    history = pd.read_parquet(sh.OUTPUT)
    assert not history.duplicated(["game_id", "team"]).any()
    assert history.isna().sum().sum() == 0
    classes = pd.read_parquet(ri.CLASS_OUTPUT)
    assert len(classes) == 32 * history["season"].nunique()
    scaled = pd.read_parquet(sf.OUTPUT)
    train = scaled[scaled["season"].isin(sf.TRAIN_SEASONS)]
    columns = sf.continuous_columns(scaled)
    assert train[columns].mean().abs().max() < 1e-6

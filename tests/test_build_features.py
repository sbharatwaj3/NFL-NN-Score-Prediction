"""Tests for joining the coach, staff and rookie features."""

import pandas as pd
import pytest

from src.data import build_features as bf

ONFIELD = pd.DataFrame({
    "game_id": ["2019_01_KC_OAK", "2020_01_LV_KC"],
    "season": [2019, 2020],
    "home_team": ["LV", "KC"],
    "away_team": ["KC", "LV"],
    "home_score": [10, 20],
    "away_score": [28, 17],
})
H2H = ONFIELD[["game_id", "home_team", "away_team"]].assign(
    home_coach=["A", "B"], away_coach=["B", "A"], prior_games=[0, 1],
    h2h_shrunk_rate=[0.5, 4 / 7], h2h_pvalue=[1.0, 1.0], h2h_sig_flag=[0, 0])
ARCHETYPES = pd.DataFrame({
    "team": ["KC", "LV", "LV"],
    "season_start": [2019, 2019, 2020],
    "season_end": [2020, 2019, 2020],
    "owner_meddling_tier": [1, 2, 3],
    "gm_aggressiveness_tier": [3, 2, 1],
})

STAFF = pd.DataFrame([
    {"game_id": game, "team": team,
     **{c: value for c in bf.STAFF_FEATURES}}
    for value, (game, team) in enumerate(
        (g, t) for g in ONFIELD["game_id"] for t in ("KC", "LV"))
])
ROOKIES = pd.DataFrame([
    {"team": team, "season": season,
     **{c: season - 2000 + (team == "KC") for c in bf.ROOKIE_FEATURES}}
    for team in ("KC", "LV") for season in (2019, 2020)
])
LINEUPS = pd.DataFrame([
    {"game_id": game, "team": team,
     **{c: value / 10 for c in bf.ROSTER_FEATURES}}
    for value, (game, team) in enumerate(
        (g, t) for g in ONFIELD["game_id"] for t in ("KC", "LV"))
])


def join(h2h=H2H, archetypes=ARCHETYPES):
    return bf.build_features(ONFIELD, h2h, archetypes, STAFF, ROOKIES, LINEUPS)


def test_features_follow_the_team_season_and_game():
    out = join()
    # First game: LV at home (staff row 1), KC away (row 0).
    assert out["home_gm_games"].tolist() == [1, 2]
    assert out["away_gm_games"].tolist() == [0, 3]
    assert out["home_qb_out"].tolist() == [0.1, 0.2]
    assert out["away_off_missing"].tolist() == [0.0, 0.3]
    assert out["home_rookie_picks"].tolist() == [19, 21]
    assert out["home_owner_meddling_tier"].tolist() == [2, 1]
    assert out["away_owner_meddling_tier"].tolist() == [1, 3]
    assert out["away_gm_aggressiveness_tier"].tolist() == [3, 1]
    assert out["h2h_prior_games"].tolist() == [0, 1]
    assert list(out.columns[-2:]) == ["home_score", "away_score"]


def test_a_game_without_features_is_an_error():
    with pytest.raises(ValueError, match="missing"):
        join(h2h=H2H.iloc[:1])
    with pytest.raises(ValueError, match="missing"):
        join(archetypes=ARCHETYPES.iloc[:2])


def test_real_output_matches_the_onfield_dataset():
    assert bf.OUTPUT.exists(), "run `python src/data/build_features.py` first"
    onfield = pd.read_parquet(bf.ONFIELD)
    output = pd.read_parquet(bf.OUTPUT)
    pd.testing.assert_frame_equal(output[onfield.columns], onfield)
    assert int(output.isna().sum().sum()) == 0

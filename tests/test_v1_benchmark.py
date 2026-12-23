"""The V1 formula must reproduce V1's own published figures."""

import numpy as np
import pandas as pd
import pytest

from src.model import evaluate as ev


@pytest.fixture(scope="module")
def sheet():
    return ev.load_v1_games()


def score(picks):
    return ev.score_metrics(picks[["pred_home", "pred_away"]],
                            picks[["actual_home", "actual_away"]])


def test_formula_matches_every_row_of_the_sheet(sheet):
    for row in sheet.itertuples():
        metrics = ev.score_metrics([[row.pred_home, row.pred_away]],
                                   [[row.actual_home, row.actual_away]])
        assert metrics["margin_mae"] == row.margin_error
        assert metrics["total_mae"] == row.total_error
        assert metrics["v1_combined_error"] == row.combined
        assert metrics["win_accuracy"] == 100 * row.win


def test_published_week_11_figures(sheet):
    week = sheet[sheet["week"] == 11]
    v1 = score(week[week["who"] == "AI MODEL V1"])
    assert v1["games"] == 14
    assert v1["v1_combined_error"] == 14.5
    assert v1["win_accuracy"] == pytest.approx(64.29, abs=0.01)
    # The chart shows 9 winner points and 3 accuracy points: strictly under 10.
    assert round(v1["v1_within_10"] * 14 / 100) == 3
    espn = [score(p)["v1_combined_error"] for who, p in week.groupby("who")
            if who.endswith("ESPN")]
    assert len(espn) == 3 and np.mean(espn) == pytest.approx(11.0, abs=0.2)


def test_v1_scale_is_half_the_headline_scale():
    rng = np.random.default_rng(0)
    metrics = ev.score_metrics(rng.normal(22, 5, (50, 2)), rng.integers(0, 45, (50, 2)))
    assert metrics["combined_error"] == pytest.approx(2 * metrics["v1_combined_error"])


def test_v1_slate_lines_up_with_our_games(sheet):
    schedules = pd.read_parquet(ev.RAW_DIR / "schedules.parquet")
    games = schedules[(schedules["season"] == 2025) & (schedules["week"] == 11)]
    meta = {c: games[c].tolist() for c in
            ("game_id", "season", "week", "home_team", "away_team")}
    actual = games[["home_score", "away_score"]].to_numpy(float)
    result = ev.v1_comparison(meta, {"perfect": actual}, actual)
    assert len(result["games"]) == 14
    assert set(meta["game_id"]) - set(result["games"]) == {"2025_11_NYJ_NE"}
    assert result["metrics"]["perfect"]["v1_combined_error"] == 0
    assert not any(who.startswith("AI MODEL V2") for who in result["metrics"])


def test_paired_difference_has_the_right_sign():
    actual = np.array([[20.0, 10.0]] * 30)
    better, worse = actual + [1, 0], actual + [5, 0]
    result = ev.paired_difference(better, worse, actual)
    assert result["low"] <= result["improvement"] <= result["high"]
    assert result["improvement"] == pytest.approx(8.0)

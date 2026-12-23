"""Tests for the coach head-to-head features and the GM/owner lookup table.

The output checks need the parquet file (``python -m src.data.coach_h2h``).
The top-10 report downloads schedules and is skipped when offline.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.coach_h2h import (
    OUTPUT_PATH,
    build_h2h_features,
    final_pair_records,
    load_games,
)
from src.data.constants import SEASONS

ARCHETYPES_PATH = Path(__file__).resolve().parents[1] / "data" / "org_archetypes.csv"
TEAMS = set(
    "ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC "
    "LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split()
)


def make_games(results):
    """Build a schedule from (home_coach, away_coach, home_score, away_score)."""
    return pd.DataFrame(
        [
            {
                "game_id": f"g{i}",
                "season": 2015 + i,
                "week": 1,
                "gameday": f"{2015 + i}-09-10",
                "home_team": "OAK" if home == "Ann" else "SD",
                "away_team": "OAK" if away == "Ann" else "SD",
                "home_coach": home,
                "away_coach": away,
                "home_score": home_score,
                "away_score": away_score,
            }
            for i, (home, away, home_score, away_score) in enumerate(results)
        ]
    )


# Ann beats Bob at home, then away, then they tie, then Bob wins at home.
RESULTS = [
    ("Ann", "Bob", 21, 10),
    ("Bob", "Ann", 10, 21),
    ("Ann", "Bob", 17, 17),
    ("Bob", "Ann", 30, 3),
    ("Ann", "Bob", 14, 7),
]


@pytest.fixture
def features():
    return build_h2h_features(make_games(RESULTS))


def test_first_meeting_is_neutral(features):
    first = features.iloc[0]
    assert first["prior_games"] == 0
    assert first["h2h_shrunk_rate"] == 0.5
    assert first["h2h_pvalue"] == 1.0
    assert first["h2h_sig_flag"] == 0


def test_prior_games_counts_every_rematch_either_venue(features):
    assert features["prior_games"].tolist() == [0, 1, 2, 3, 4]


def test_rate_is_from_the_home_coach_and_flips_on_swap(features):
    # Row 1 is Bob at home after one Ann win; row 2 is Ann at home after two.
    assert features["h2h_shrunk_rate"].iloc[1] == pytest.approx(3 / 7)
    assert features["h2h_shrunk_rate"].iloc[2] == pytest.approx(5 / 8)

    swapped = build_h2h_features(make_games([RESULTS[0], ("Ann", "Bob", 0, 0)]))
    assert swapped["h2h_shrunk_rate"].iloc[1] == pytest.approx(4 / 7)
    assert 1 - swapped["h2h_shrunk_rate"].iloc[1] == pytest.approx(
        features["h2h_shrunk_rate"].iloc[1]
    )


def test_tie_is_half_a_win_and_not_decisive(features):
    after_tie = features.iloc[3]  # Bob at home: 0 wins, 2 losses, 1 tie
    assert after_tie["h2h_shrunk_rate"] == pytest.approx(3.5 / 9)
    assert after_tie["h2h_pvalue"] == pytest.approx(0.5)  # 0 of 2 decisive

    only_ties = build_h2h_features(make_games([("Ann", "Bob", 7, 7)] * 2))
    assert only_ties["h2h_pvalue"].iloc[1] == 1.0
    assert only_ties["h2h_shrunk_rate"].iloc[1] == pytest.approx(3.5 / 7)


def test_sig_flag_needs_five_meetings_and_a_low_pvalue():
    sweep = build_h2h_features(make_games([("Ann", "Bob", 20, 0)] * 6))
    assert sweep["h2h_sig_flag"].tolist() == [0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize("index", range(len(RESULTS)))
def test_a_games_own_score_never_reaches_its_features(features, index):
    home, away, home_score, away_score = RESULTS[index]
    changed = list(RESULTS)
    changed[index] = (home, away, away_score + 50, home_score)
    result = build_h2h_features(make_games(changed))
    pd.testing.assert_frame_equal(result.iloc[: index + 1], features.iloc[: index + 1])


def test_order_unplayed_games_and_team_codes():
    games = make_games(RESULTS + [("Ann", "Bob", None, None)])
    result = build_h2h_features(games.iloc[::-1])
    assert result["game_id"].tolist() == ["g0", "g1", "g2", "g3", "g4"]
    assert result["home_team"].iloc[0] == "LV"
    assert result["away_team"].iloc[0] == "LAC"


def test_real_output_is_complete():
    assert OUTPUT_PATH.exists(), "run `python -m src.data.coach_h2h` first"
    output = pd.read_parquet(OUTPUT_PATH)
    assert len(output) > 0
    assert int(output.isna().sum().sum()) == 0
    assert output["game_id"].is_unique
    assert set(output["home_team"]) | set(output["away_team"]) == TEAMS


def test_archetype_table():
    table = pd.read_csv(ARCHETYPES_PATH)
    assert list(table.columns) == [
        "team", "season_start", "season_end", "gm_name", "owner_name",
        "owner_meddling_tier", "gm_aggressiveness_tier",
    ]
    assert not table.isna().any().any()
    assert set(table["team"]) == TEAMS
    for column in ("owner_meddling_tier", "gm_aggressiveness_tier"):
        assert set(table[column]) <= {1, 2, 3}
    assert (table["season_start"] <= table["season_end"]).all()

    for team, rows in table.groupby("team"):
        rows = rows.sort_values("season_start")
        seasons = [
            season
            for row in rows.itertuples()
            for season in range(row.season_start, row.season_end + 1)
        ]
        assert seasons == SEASONS, f"{team} has a gap or overlap"
        # A new row is only justified when something actually changed.
        values = rows.drop(columns=["team", "season_start", "season_end"])
        assert not (values == values.shift()).all(axis=1).any(), team


def test_report_most_lopsided_pairs():
    try:
        games = load_games()
    except OSError as error:  # covers connection failures
        pytest.skip(f"could not download schedules: {error}")
    pairs = final_pair_records(games)
    pairs = pairs[pairs["games"] >= 5]
    order = (pairs["shrunk_rate"] - 0.5).abs().sort_values(ascending=False, kind="stable")
    top = pairs.loc[order.index].head(10)
    print("\nMost lopsided coach pairs (5+ meetings):")
    print(top.to_string(index=False, float_format="%.3f"))
    assert len(top) == 10

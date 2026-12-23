"""Verification suite for the Phase 1 on-field data pipeline.

Part 1 exercises the transformation functions on tiny hand-checkable frames.
Part 2 checks the real output in data/processed/ against the raw data, so run
fetch_nfl_data.py and clean_and_engineer.py first.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import clean_and_engineer as ce
from src.data.constants import TEAM_MAP

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "onfield_team_week.parquet"


# ---------------------------------------------------------------- unit tests

def games_frame(rows):
    columns = ["game_id", "season", "week", "gameday", "game_type",
               "home_team", "away_team", "home_score", "away_score",
               "roof", "stadium_id", "temp", "wind"]
    return pd.DataFrame(rows, columns=columns)


def team_games_frame(rows):
    """rows of (season, week, team, points_scored); other stats mirror points."""
    records = []
    for season, week, team, points in rows:
        record = {
            "game_id": f"{season}_{week:02d}_{team}",
            "season": season, "week": week,
            "gameday": f"{season}-09-{week:02d}", "team": team,
        }
        record.update({stat: float(points) for stat in ce.GAME_STATS})
        records.append(record)
    return pd.DataFrame(records)


BASELINE = {stat: 20.0 for stat in ce.GAME_STATS}


def test_standardize_teams_maps_legacy_codes():
    frame = pd.DataFrame({"team": ["OAK", "SD", "STL", "WSH", "KC", None]})
    out = ce.standardize_teams(frame, ["team"])
    assert out["team"].tolist()[:5] == ["LV", "LAC", "LA", "WAS", "KC"]
    assert pd.isna(out["team"].iloc[5])


def test_clean_weather_fills_indoor_and_outdoor_gaps():
    games = games_frame([
        ("g1", 2020, 1, "2020-09-13", "REG", "A", "B", 1, 0, "outdoors", "S1", 60, 4),
        ("g2", 2020, 2, "2020-09-20", "REG", "A", "B", 1, 0, "outdoors", "S1", 70, 6),
        ("g3", 2020, 3, "2020-09-27", "REG", "A", "B", 1, 0, "outdoors", "S1", None, None),
        ("g4", 2020, 4, "2020-10-04", "REG", "A", "B", 1, 0, "closed", "S2", 45, 9),
        ("g5", 2020, 19, "2021-01-09", "WC", "A", "B", 1, 0, "dome", "S3", None, None),
    ])
    out = ce.clean_weather(games).set_index("game_id")

    assert (out.loc["g3", "temp"], out.loc["g3", "wind"]) == (65.0, 5.0)
    assert out.loc["g3", "weather_imputed"] == 1
    for indoor in ("g4", "g5"):
        assert (out.loc[indoor, "temp"], out.loc[indoor, "wind"]) == (70.0, 0.0)
        assert out.loc[indoor, "is_dome"] == 1
        assert out.loc[indoor, "weather_imputed"] == 0
    assert out.loc["g5", "is_playoff"] == 1
    assert out.loc["g1", "is_playoff"] == 0


@pytest.mark.parametrize("report, temp, wind", [
    ("Sunny Temp: 36\ufffd F, Humidity: 28%, Wind: WNW 18 mph", 36, 18),
    ("Windy Temp: -6\ufffd F, Humidity: 38%, Wind: 10 WSW mph", -6, 10),
    ("Cloudy Temp: 35\ufffd F, Humidity: 58%, Wind: Calm mph", 35, 0),
    ("Clear Temp: 60\ufffd F, Humidity: 32%, Wind: nw 4mph mph", 60, 4),
    # Sustained speed, not the gusts.
    ("Rain Temp: 43\ufffd F, Humidity: 97%, Wind: NNW 10-20 mph", 43, 10),
    ("Sunny Temp: 76\ufffd F, Humidity: 19%, Wind: SouthEast 6G15 mph", 76, 6),
    # A dropped decimal point: nobody plays in 71 mph wind.
    ("Cloudy Temp: 43\ufffd F, Humidity: 56%, Wind: From SSE 71 mph", 43, 7.1),
    # Nothing usable in the report: keep the schedule's numbers.
    ("N/A Temp: Humidity: Wind: mph", 50, 9),
    (None, 50, 9),
])
def test_game_report_overrides_schedule_weather(report, temp, wind):
    games = pd.DataFrame({"game_id": ["g1"], "temp": [50.0], "wind": [9.0]})
    pbp = pd.DataFrame({"game_id": ["g1", "g1"], "weather": [report, report]})
    out = ce.use_game_reports(games, pbp).iloc[0]
    assert (out["temp"], out["wind"]) == (temp, pytest.approx(wind))


def test_impossible_schedule_wind_is_corrected_without_a_report():
    games = pd.DataFrame({"game_id": ["g1"], "temp": [52.0], "wind": [44.0]})
    pbp = pd.DataFrame({"game_id": ["g1"], "weather": [None]})
    assert ce.use_game_reports(games, pbp)["wind"].iloc[0] == pytest.approx(4.4)


def test_weather_imputation_ignores_later_games():
    games = games_frame([
        ("g1", 2020, 1, "2020-09-06", "REG", "A", "B", 1, 0, "outdoors", "S1", 60, 4),
        ("g2", 2020, 2, "2020-09-13", "REG", "A", "B", 1, 0, "outdoors", "S1", None, None),
        ("g3", 2020, 3, "2020-09-20", "REG", "A", "B", 1, 0, "outdoors", "S1", 100, 30),
    ])
    out = ce.clean_weather(games).set_index("game_id")
    assert (out.loc["g2", "temp"], out.loc["g2", "wind"]) == (60.0, 4.0)


def test_team_game_stats_attributes_turnovers_to_the_team_that_lost_the_ball():
    games = games_frame([
        ("g1", 2020, 1, "2020-09-13", "REG", "AAA", "BBB", 24, 17, "dome", "S", 70, 0),
    ])

    def play(posteam, defteam, epa, is_pass, **extra):
        row = {"game_id": "g1", "posteam": posteam, "defteam": defteam,
               "epa": epa, "success": float(epa > 0), "yards_gained": 10 * epa,
               "pass": float(is_pass), "rush": float(not is_pass),
               "interception": 0.0, "fumble_lost": 0.0,
               "fumbled_1_team": None, "fumbled_2_team": None,
               "fumble_recovery_1_team": None, "fumble_recovery_2_team": None}
        row.update(extra)
        return row

    pbp = pd.DataFrame([
        play("AAA", "BBB", 1.0, True),
        play("AAA", "BBB", -0.5, False),
        play("BBB", "AAA", -2.0, True, interception=1.0),
        play("BBB", "AAA", 0.4, False),
        # Muffed punt: AAA has possession, but BBB (receiving) loses the ball.
        {**play("AAA", "BBB", 3.0, True, fumble_lost=1.0, fumbled_1_team="BBB",
                fumble_recovery_1_team="AAA"), "pass": 0.0, "rush": 0.0},
    ])

    stats = ce.team_game_stats(pbp, games).set_index("team")
    a, b = stats.loc["AAA"], stats.loc["BBB"]

    assert a["off_epa_per_play"] == pytest.approx(0.25)  # punt excluded
    assert a["def_epa_per_play"] == pytest.approx(-0.8)
    # What a defence allows is what its opponent gained.
    for kind in ("pass", "rush"):
        assert a[f"def_{kind}_epa_per_play"] == pytest.approx(
            b[f"{kind}_epa_per_play"], nan_ok=True)
    assert a["yards_per_play"] == pytest.approx(10 * a["off_epa_per_play"])
    assert 0 <= a["pass_rate"] <= 1 and a["plays"] >= 1
    assert a["off_success_rate"] == pytest.approx(0.5)
    assert a["pass_epa_per_play"] == pytest.approx(1.0)
    assert a["rush_epa_per_play"] == pytest.approx(-0.5)
    assert (a["turnovers_committed"], a["turnovers_forced"]) == (0, 2)
    assert (b["turnovers_committed"], b["turnovers_forced"]) == (2, 0)
    assert (a["points_scored"], a["points_allowed"]) == (24, 17)
    assert (b["points_scored"], b["points_allowed"]) == (17, 24)


def test_two_lost_fumbles_on_one_play_charge_both_teams():
    games = games_frame([
        ("g1", 2020, 1, "2020-09-13", "REG", "AAA", "BBB", 24, 17, "dome", "S", 70, 0),
    ])
    base = {"game_id": "g1", "epa": 0.0, "success": 0.0, "yards_gained": 0.0, "pass": 1.0, "rush": 0.0,
            "interception": 0.0, "fumble_lost": 0.0, "fumbled_1_team": None,
            "fumbled_2_team": None, "fumble_recovery_1_team": None,
            "fumble_recovery_2_team": None}
    pbp = pd.DataFrame([
        # AAA fumbles to BBB, whose returner fumbles it straight back.
        {**base, "posteam": "AAA", "defteam": "BBB", "fumble_lost": 1.0,
         "fumbled_1_team": "AAA", "fumble_recovery_1_team": "BBB",
         "fumbled_2_team": "BBB", "fumble_recovery_2_team": "AAA"},
        {**base, "posteam": "BBB", "defteam": "AAA"},
    ])

    stats = ce.team_game_stats(pbp, games).set_index("team")

    assert stats.loc["AAA", "turnovers_committed"] == 1
    assert stats.loc["BBB", "turnovers_committed"] == 1


def test_fumble_out_through_the_end_zone_is_a_turnover():
    games = games_frame([
        ("g1", 2020, 1, "2020-09-13", "REG", "AAA", "BBB", 24, 17, "dome", "S", 70, 0),
    ])
    base = {"game_id": "g1", "epa": 0.0, "success": 0.0, "yards_gained": 0.0, "pass": 1.0, "rush": 0.0,
            "interception": 0.0, "fumble_lost": 0.0, "fumbled_1_team": None,
            "fumbled_2_team": None, "fumble_recovery_1_team": None,
            "fumble_recovery_2_team": None}
    pbp = pd.DataFrame([
        {**base, "posteam": "AAA", "defteam": "BBB", "fumble_lost": 1.0,
         "fumbled_1_team": "AAA"},  # touchback: nobody is credited with recovery
        {**base, "posteam": "BBB", "defteam": "AAA"},
    ])

    stats = ce.team_game_stats(pbp, games).set_index("team")

    assert stats.loc["AAA", "turnovers_committed"] == 1
    assert stats.loc["BBB", "turnovers_forced"] == 1


def test_pregame_features_use_only_prior_games():
    out = ce.pregame_features(
        team_games_frame([(2020, 1, "A", 10), (2020, 2, "A", 30), (2020, 3, "A", 50)]),
        BASELINE,
    ).sort_values("week")

    assert out["games_played"].tolist() == [0, 1, 2]
    assert out["ppg"].tolist() == [20.0, 10.0, 20.0]
    # pandas ewm(span=3): alpha = 0.5, so (30 + 0.5 * 10) / 1.5 after two games.
    assert out["ppg_ewm3"].tolist() == pytest.approx([20.0, 10.0, 35 / 1.5])


def test_pregame_features_regress_prior_season_halfway_to_league_mean():
    out = ce.pregame_features(
        team_games_frame([
            (2020, 1, "A", 30), (2020, 2, "A", 30),
            (2020, 1, "B", 10), (2020, 2, "B", 10),
            (2021, 1, "A", 0), (2021, 1, "B", 0), (2021, 1, "C", 0),
        ]),
        BASELINE,
    ).set_index(["season", "team"])

    # 2020 league mean is 20; A ended at 30 and B at 10.
    assert out.loc[(2021, "A"), "ppg"] == 25.0
    assert out.loc[(2021, "B"), "ppg"] == 15.0
    assert out.loc[(2021, "A"), "ppg_ewm5"] == 25.0
    assert out.loc[(2021, "C"), "ppg"] == 20.0  # no history: league mean
    assert out.loc[(2021, "A"), "games_played"] == 0


# --------------------------------------------------------- real-output tests

@pytest.fixture(scope="module")
def data():
    return pd.read_parquet(PROCESSED)


@pytest.fixture(scope="module")
def raw_schedules():
    frame = pd.read_parquet(RAW / "schedules.parquet")
    return frame.replace({"home_team": TEAM_MAP, "away_team": TEAM_MAP})


@pytest.fixture(scope="module")
def raw_pbp():
    frame = pd.read_parquet(
        RAW / "pbp.parquet",
        columns=["season", "week", "posteam", "epa", "pass", "rush"],
    )
    return frame.replace({"posteam": TEAM_MAP})


# Week 6 games. SF @ CLE 2023 also covers a bye: CLE was off in Week 5.
LEAKAGE_GAMES = ["2023_06_DEN_KC", "2023_06_SF_CLE", "2024_06_SF_SEA"]


@pytest.mark.parametrize("game_id", LEAKAGE_GAMES)
def test_zero_leakage(game_id, data, raw_schedules, raw_pbp):
    row = data.set_index("game_id").loc[game_id]
    season, week = int(row["season"]), int(row["week"])
    assert week == 6

    for side in ("home", "away"):
        team = row[f"{side}_team"]
        games = raw_schedules[
            (raw_schedules["season"] == season)
            & ((raw_schedules["home_team"] == team) | (raw_schedules["away_team"] == team))
        ]
        points = np.where(games["home_team"] == team,
                          games["home_score"], games["away_score"])
        prior = points[games["week"].to_numpy() < week]
        through_week = points[games["week"].to_numpy() <= week]

        plays = raw_pbp[
            (raw_pbp["season"] == season) & (raw_pbp["posteam"] == team)
            & ((raw_pbp["pass"] == 1) | (raw_pbp["rush"] == 1))
            & raw_pbp["epa"].notna()
        ]
        epa_by_week = plays.groupby("week")["epa"].mean()

        assert row[f"{side}_games_played"] == len(prior)
        assert row[f"{side}_ppg"] == pytest.approx(prior.mean())
        assert row[f"{side}_off_epa"] == pytest.approx(
            epa_by_week[epa_by_week.index < week].mean(), abs=1e-6)

        # Including the Week 6 result would give different numbers. (PPG can tie
        # by chance: CLE averaged 19.0 before Week 6 of 2023, then scored 19.)
        if not math.isclose(prior.mean(), through_week.mean()):
            assert not math.isclose(row[f"{side}_ppg"], through_week.mean())
        assert not math.isclose(
            row[f"{side}_off_epa"],
            epa_by_week[epa_by_week.index <= week].mean(), rel_tol=1e-6)


def test_exactly_32_franchises(data):
    teams = set(data["home_team"]) | set(data["away_team"])
    assert len(teams) == 32
    assert not teams & {"OAK", "SD", "STL", "WSH"}


@pytest.mark.parametrize("table", ["rosters_weekly", "injuries", "snap_counts"])
def test_every_raw_team_code_maps_to_a_current_franchise(table, data):
    codes = pd.read_parquet(RAW / f"{table}.parquet", columns=["team"])["team"]
    mapped = set(codes.dropna().replace(TEAM_MAP))
    assert mapped == set(data["home_team"])


def test_changing_later_games_never_changes_earlier_features(data):
    """Alter every result and weather reading from 2023 Week 6 on, rebuild, and
    require all features up to and including 2023 Week 6 to be identical."""
    schedules, warmup_schedules = (
        pd.read_parquet(RAW / f"{n}.parquet") for n in ("schedules", "schedules_warmup"))
    pbp, warmup_pbp = (
        pd.read_parquet(RAW / f"{n}.parquet", columns=ce.PBP_COLUMNS)
        for n in ("pbp", "pbp_warmup"))

    later = (schedules["season"] > 2023) | (
        (schedules["season"] == 2023) & (schedules["week"] >= 6))
    for column, bump in (("home_score", 7), ("temp", 9), ("wind", 5)):
        schedules.loc[later, column] += bump
    plays = pbp["game_id"].isin(schedules.loc[later, "game_id"])
    pbp.loc[plays, "epa"] += 1.0
    pbp.loc[plays, "interception"] = 1.0
    pbp.loc[plays, "weather"] = "Temp: 99 F, Humidity: 10%, Wind: N 39 mph"

    changed = ce.build_dataset(schedules, pbp, warmup_schedules, warmup_pbp)

    features = [c for c in data.columns
                if c.startswith(("home_", "away_")) and c not in ce.TARGET_COLUMNS]
    before = (data["season"] < 2023) | ((data["season"] == 2023) & (data["week"] <= 6))
    pd.testing.assert_frame_equal(
        changed.loc[before, features], data.loc[before, features])
    # The perturbation did reach the games that come afterwards.
    assert not changed.loc[~before, features].equals(data.loc[~before, features])


def test_no_nan_or_inf(data):
    assert data.isna().sum().sum() == 0
    numeric = data.select_dtypes(include="number")
    assert np.isfinite(numeric.to_numpy(dtype=float)).all()


def test_key_integrity(data, raw_schedules):
    assert data["game_id"].is_unique
    assert not data.duplicated(["season", "week", "home_team", "away_team"]).any()
    completed = raw_schedules.dropna(subset=["home_score", "away_score"])
    assert set(data["game_id"]) == set(completed["game_id"])


def test_range_sanity(data):
    assert data["temp"].between(-20, 120).all()
    assert data["wind"].between(0, ce.MAX_WIND).all()
    assert data["home_games_played"].between(0, 21).all()
    assert data["away_games_played"].between(0, 21).all()
    assert (data["home_score"] >= 0).all()
    assert (data["away_score"] >= 0).all()


def test_known_weather(data):
    """Two typos and three wrong or absent numbers, checked against an archive."""
    games = data.set_index("game_id")
    for game_id, temp, wind in [
            ("2016_13_NYG_PIT", 43, 7.1), ("2023_13_SF_PHI", 52, 4.4),
            ("2022_11_CAR_BAL", 36, 18), ("2022_13_DEN_BAL", 43, 3),
            ("2021_13_NE_BUF", 36, 27)]:  # the last one really was that windy
        assert games.loc[game_id, "temp"] == temp
        assert games.loc[game_id, "wind"] == pytest.approx(wind)
    assert data["weather_imputed"].sum() < 10


def test_no_same_game_outcome_columns(data):
    leaky = {"result", "total", "overtime", "points_scored", "points_allowed",
             "off_epa_per_play", "home_points_scored", "away_points_scored"}
    assert not leaky & set(data.columns)


def test_team_home_and_away_features_are_attached_to_the_right_team(data):
    """A team's first game of 2023 has zero games played whichever side it is on."""
    season = data[data["season"] == 2023]
    long = pd.concat([
        season[["week", f"{side}_team", f"{side}_games_played"]]
        .set_axis(["week", "team", "games_played"], axis=1)
        for side in ("home", "away")
    ]).sort_values(["team", "week"])
    assert (long.groupby("team").cumcount() == long["games_played"]).all()

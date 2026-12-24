"""Tests for the pre-game roster and quarterback features."""

import numpy as np
import pandas as pd
import pytest

from src.data import roster_strength as rs
from src.data.constants import TEAM_MAP
from src.sim.models import lineup_missing


@pytest.fixture(scope="module")
def table():
    return pd.read_parquet(rs.OUTPUT)


@pytest.fixture(scope="module")
def inputs():
    return rs.load_inputs()


def test_lineup_missing_counts_only_what_the_backup_does_not_replace():
    healthy = [("WR", 0.9, True), ("WR", 0.8, True), ("WR", 0.7, True),
               ("WR", 0.2, True), ("QB", 1.0, False)]
    assert lineup_missing(healthy, "offense") == 0  # quarterbacks are left out
    hurt = [("WR", 0.9, False), *healthy[1:]]
    # 0.9 is replaced by the 0.2 backup.
    assert lineup_missing(hurt, "offense") == pytest.approx(0.7 / 2.4)
    assert lineup_missing([], "defense") == 0


def test_quarterback_value_uses_earlier_games_only():
    games = pd.DataFrame({"passer_id": "A", "season": 2020, "week": [1, 2],
                          "dropbacks": [40, 40], "epa": [20.0, -400.0]})
    values = rs.quarterback_values(games)
    prior = rs.QB_PRIOR_DROPBACKS * rs.QB_PRIOR_VALUE
    assert rs.value_before(values, "A", 2020, 1) == rs.QB_PRIOR_VALUE
    assert rs.value_before(values, "A", 2020, 2) == pytest.approx(
        (20 + prior) / (40 + rs.QB_PRIOR_DROPBACKS))
    assert rs.value_before(values, "A", 2020, 3) < -0.5
    assert rs.value_before(values, "unknown", 2020, 3) == rs.QB_PRIOR_VALUE


def test_usual_starter_changes_only_after_enough_starts():
    def games(season, starters):
        return pd.DataFrame({
            "game_id": [f"{season}_{w}" for w in range(1, len(starters) + 1)],
            "season": season, "week": range(1, len(starters) + 1), "team": "KC",
            "qb_id": list(starters)})

    def flags(frame, absent=()):
        out = rs.quarterback_features(frame, {}, lambda *key: set(absent))
        return out["qb_out"].tolist()

    # One start in, the newcomer already has more recent weight than the starter.
    assert flags(games(2020, "ABB")) == [0, 1, 0]
    assert flags(games(2020, "AAAAAABBBB"))[:8] == [0, 0, 0, 0, 0, 0, 1, 1]
    both = pd.concat([games(2020, "AAA"), games(2021, "BBB")])
    # A new season's opener counts as a change only if the old starter is hurt.
    assert flags(both)[3] == 0
    assert flags(both, absent="A")[3] == 1


def test_covers_every_team_game_with_sane_values(table, inputs):
    games = rs.team_games(inputs["schedules"])
    assert len(table) == len(games) == 2 * inputs["schedules"][
        "home_score"].notna().sum()
    assert not table.duplicated(["game_id", "team"]).any()
    assert not table.isna().any().any()
    assert set(table["qb_out"].unique()) == {0.0, 1.0}
    assert (table.loc[table["qb_out"] == 0, "qb_delta"] == 0).all()
    assert table[["off_missing", "def_missing"]].to_numpy().min() >= 0
    assert table[["off_missing", "def_missing"]].to_numpy().max() < 0.8


def test_known_quarterback_changes(table):
    flag = table.set_index(["game_id", "team"])["qb_out"]
    assert flag["2023_02_NYJ_DAL", "NYJ"] == 1  # the week after Rodgers was hurt
    assert flag["2023_12_PIT_CIN", "CIN"] == 1  # Burrow out for the season
    assert flag["2023_18_KC_LAC", "KC"] == 1  # Mahomes rested
    assert flag["2023_17_CIN_KC", "KC"] == 0


def test_a_game_and_its_future_never_reach_its_own_row(table, inputs):
    """Rewrite snaps and passing from one week on; rows up to it must not move."""
    cutoff = (2021, 9)
    seasons = (2020, 2021)

    def keep(frame):
        return frame[frame["season"].isin(seasons)]

    def later(frame):
        return np.array([(s, w) >= cutoff for s, w in
                         zip(frame["season"], frame["week"])])

    snaps, passing = keep(inputs["snaps"]).copy(), inputs["passing"].copy()
    played = inputs["played"].copy()
    played.loc[later(played), "value"] += 5.0
    changed = later(snaps)
    snaps.loc[changed, ["offense_pct", "defense_pct", "st_pct"]] = (
        1 - snaps.loc[changed, ["offense_pct", "defense_pct", "st_pct"]])
    passing.loc[later(passing), "epa"] += 500.0
    common = dict(schedules=keep(inputs["schedules"]), rosters=keep(inputs["rosters"]),
                  injuries=keep(inputs["injuries"]), outlook=inputs["outlook"])
    before = rs.build_roster_strength(
        **common, snaps=keep(inputs["snaps"]), passing=inputs["passing"],
        played=inputs["played"])
    after = rs.build_roster_strength(**common, snaps=snaps, passing=passing,
                                     played=played)
    upto = np.array([(s, w) <= cutoff for s, w in
                     zip(before["season"], before["week"])])
    pd.testing.assert_frame_equal(before[upto], after[upto])
    assert not before[~upto].equals(after[~upto])  # the change does show later


def test_backfilled_2015_statuses_are_not_used(inputs):
    """2015 lists players who took snaps that week as reserve, traded or cut."""
    season = inputs["rosters"][inputs["rosters"]["season"] == 2015]
    rows = season.assign(impact=0.5, team=season["team"].replace(TEAM_MAP))
    snaps = inputs["snaps"][inputs["snaps"]["season"] == 2015]
    snaps = snaps.assign(team=snaps["team"].replace(TEAM_MAP))
    first = rows.assign(status="ACT")
    columns = ["gsis_id", "week", "team", "available"]
    one = rs.add_availability(rows, inputs["injuries"], snaps)[columns]
    two = rs.add_availability(first, inputs["injuries"], snaps)[columns]
    pd.testing.assert_frame_equal(one, two.loc[one.index])
